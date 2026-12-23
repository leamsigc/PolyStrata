"""Tests for lazy KV-cached vision skipping (PROBE_PREFIX + meta_cache),
IMAGE_CACHE_MISS race fallback, image-request Solo return, opt-in concurrent vision
encoding, and phase-split SLO logging.
"""
from __future__ import annotations

import contextlib
import gc
import io
import json
import os
import queue
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_ROOT = Path(__file__).resolve().parents[2]
if str(TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMINAL_ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.replicas import ReplicaEngine  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    Vision,
)
from serve.server_parts.vision_shm import (  # noqa: E402
    VisionMetaRef,
    VisionMixedRef,
    VisionShmEntry,
    VisionShmRef,
    read_sve1_single_header,
)


def _make_png(seed: int) -> bytes:
    """Create a tiny valid RGB PNG whose bytes vary uniquely by `seed`."""
    import zlib

    w, h = 4, 4
    rows = bytearray()
    for y in range(h):
        rows.append(0)  # filter type 0
        for x in range(w):
            rows.extend(((seed * 37 + x * 13) & 0xFF, (seed * 53 + y * 19) & 0xFF, (seed * 71 + x + y) & 0xFF))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")


def _write_sve1_file(path: Path, n: int, nx: int, n_embd: int = 8) -> None:
    ny = n // nx
    hdr = struct.pack("<5i", 0x31455653, n, nx, ny, n_embd)
    payload = struct.pack(f"<{n * n_embd}f", *[0.5] * (n * n_embd))
    path.write_bytes(hdr + payload)


class _FakeVisionProc:
    """In-process fake strata-vision subprocess writing valid single-record SVE1 files."""

    def __init__(self, work_dir: Path, n_tokens: int = 4, nx: int = 2, n_embd: int = 8):
        self.work_dir = work_dir
        self.n_tokens = n_tokens
        self.nx = nx
        self.n_embd = n_embd
        self.enc_calls = 0
        self._out_q: queue.Queue[str] = queue.Queue()
        self.stdin = self._Stdin(self)
        self.stdout = self._Stdout(self)
        self.returncode = None

    class _Stdin:
        def __init__(self, parent: _FakeVisionProc):
            self._p = parent

        def write(self, text: str) -> int:
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("ENC "):
                    _, _img_name, out_name = line.split(" ", 2)
                    self._p.enc_calls += 1
                    _write_sve1_file(self._p.work_dir / out_name, self._p.n_tokens, self._p.nx, self._p.n_embd)
                    ny = self._p.n_tokens // self._p.nx
                    self._p._out_q.put(f"OK {self._p.n_tokens} {self._p.nx} {ny} 1\n")
                elif line == "QUIT":
                    self._p.returncode = 0
                    self._p._out_q.put("")
            return len(text)

        def flush(self) -> None:
            pass

    class _Stdout:
        def __init__(self, parent: _FakeVisionProc):
            self._p = parent

        def readline(self) -> str:
            return self._p._out_q.get()

    def poll(self):
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9
        self._out_q.put("")

    def wait(self, timeout=None) -> int:
        return self.returncode if self.returncode is not None else 0


def _make_fake_vision(work_dir: Path, *, elastic: bool = False, cpu_only: bool = False,
                      n_tokens: int = 4, nx: int = 2) -> tuple[Vision, _FakeVisionProc]:
    v = Vision.__new__(Vision)
    v.max_size = None
    v.dir = work_dir
    v.spawn = (["fake-vision"], None, None)
    v.fallback = None
    v.gpu_spawn = v.spawn
    v.cpu_spawn = None
    v.on_cpu = cpu_only
    v.cpu_only = cpu_only
    v.cpu_note = None
    v.reader = "own"
    v.caps = set()
    v.supports_shm = False
    v._in_shm = None
    v.lock = threading.Lock()
    v.cache = {}
    v.meta_cache = __import__("collections").OrderedDict()
    v.max_tokens = 1024
    v.elastic = elastic
    v.elastic_mib = 2048
    v.elastic_idle_s = 120.0
    v.elastic_release_after_encode = False
    proc = _FakeVisionProc(work_dir, n_tokens=n_tokens, nx=nx)
    v.proc = proc
    v.stopped = False
    return v, proc


class _ProbeMockEngine(MockEngine):
    """MockEngine supporting probe_prefix, scripted IMAGE_CACHE_MISS, and stats."""

    def __init__(self, tok: ByteTokenizer, *, probe_resume: int = 0, miss_once: bool = False, batch: int = 0):
        super().__init__(tok, ["ok"])
        self.info = {"probe_prefix": 1, "slot_cache": 1, "vision_shm": 0}
        self.batch = batch
        self.probe_resume = probe_resume
        self.miss_once = miss_once
        self.probe_calls: list[tuple[int, list[tuple[int, int, str]]]] = []
        self.gen_embeddings: list[str | None] = []
        self._did_miss = False

    def alive(self) -> bool:
        return True

    def probe_prefix(self, ids, image_pad, img_meta, cancel=None, timeout=5.0):
        self.probe_calls.append((image_pad, list(img_meta)))
        return self.probe_resume

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.gen_embeddings.append(str(embeddings) if embeddings is not None else None)
        if self.miss_once and not self._did_miss:
            self._did_miss = True
            raise ValueError("IMAGE_CACHE_MISS 0")
        toks = self.tok.encode("</think>ok<|im_end|>", parse_special=True)
        try:
            for t in toks[:max_new]:
                yield t
        finally:
            self.last = {
                "generated": len(toks[:max_new]),
                "prompt_tokens": len(ids),
                "prompt_ms": 20.0,
                "decode_ms": 40.0,
                "finish": "stop",
                "reused": min(self.probe_resume, len(ids)),
                "prompt_read": max(1, len(ids) - min(self.probe_resume, len(ids))),
                "drafts_offered": 4,
                "drafts_accepted": 1,
                "solo_switches": 1,
            }


class VisionLazyProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work_dir = Path(self.tmp.name)
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate(TERMINAL_ROOT / "serve" / "chat_template.jinja")

    def _msg_with_images(self, imgs: list[bytes], text: str = "describe") -> list[dict]:
        import base64
        parts: list[dict] = [
            {"type": "image", "source": "data:image/png;base64," + base64.b64encode(b).decode("ascii")}
            for b in imgs
        ]
        parts.append({"type": "text", "text": text})
        return [{"role": "user", "content": parts}]

    def test_meta_cache_survives_lru_eviction_and_probe_prefix_skips_kv_cached_images(self):
        vis, proc = _make_fake_vision(self.work_dir, n_tokens=4, nx=2)
        eng = _ProbeMockEngine(self.tok, probe_resume=0)
        svc = Service(eng, self.tok, self.tpl, vision=vis)

        imgs = [_make_png(i) for i in range(4)]
        with mock.patch.dict(os.environ, {"STRATA_VISION_CACHE_MAX": "2"}):
            for img in imgs:
                vis.encode(img)

            # emb_cache capped at 2, while meta_cache retains all 4 images!
            self.assertEqual(len(vis.cache), 2)
            self.assertEqual(len(vis.meta_cache), 4)
            self.assertEqual(proc.enc_calls, 4)

            # Warm KV hit covering the 2 EVICTED images (imgs[0], imgs[1]): 0 GPU encodes!
            eng.probe_resume = 10_000
            ids, _, _ = svc.prepare(self._msg_with_images([imgs[0], imgs[1]], "follow up"), None, {})
            self.assertGreater(len(ids), 0)
            self.assertEqual(proc.enc_calls, 4, "KV-cached evicted images must NOT trigger vision encode")
            self.assertEqual(len(eng.probe_calls), 1)
            self.assertEqual(svc.embeddings.telemetry["vision_kv_skip"], 2)
            self.assertEqual(svc.embeddings.telemetry["vision_miss"], 0)
            self.assertIsInstance(svc.embeddings.path, VisionMixedRef)
            self.assertEqual(str(svc.embeddings.path), "mix:meta:4:2,meta:4:2")
            svc.drop_embeddings()

            # Mixed warm turn: 2 evicted KV-cached images + 1 brand-new image -> only 1 encode!
            img_new = _make_png(99)
            # Determine exact cutoff so first 2 images are covered and 3rd image is NOT covered.
            # After expansion, first two images are well before token 200; probe returns position right after img 1.
            def _probe_first_two(probe_ids, pad, img_meta, cancel=None, timeout=5.0):
                eng.probe_calls.append((pad, list(img_meta)))
                # Find end of 2nd pad run
                runs = []
                i = 0
                while i < len(probe_ids):
                    if probe_ids[i] == pad:
                        j = i
                        while j < len(probe_ids) and probe_ids[j] == pad:
                            j += 1
                        runs.append((i, j))
                        i = j
                    else:
                        i += 1
                self.assertEqual(len(runs), 3)
                return runs[1][1]

            eng.probe_prefix = _probe_first_two
            svc.prepare(self._msg_with_images([imgs[0], imgs[1], img_new], "what changed"), None, {})
            self.assertEqual(proc.enc_calls, 5, "Only the 1 brand-new image should be encoded")
            self.assertEqual(svc.embeddings.telemetry["vision_kv_skip"], 2)
            self.assertEqual(svc.embeddings.telemetry["vision_miss"], 1)
            spec = str(svc.embeddings.path)
            self.assertTrue(spec.startswith("mix:meta:4:2,meta:4:2,file:"), f"unexpected spec: {spec}")
            svc.drop_embeddings()

    def test_image_cache_miss_race_fallback_solo_and_batch(self):
        for batch in (0, 2):
            with self.subTest(batch=batch):
                sub_dir = self.work_dir / f"race_b{batch}"
                sub_dir.mkdir(parents=True, exist_ok=True)
                vis, proc = _make_fake_vision(sub_dir, n_tokens=4, nx=2)
                eng = _ProbeMockEngine(self.tok, probe_resume=10_000, miss_once=True, batch=batch)
                svc = Service(eng, self.tok, self.tpl, vision=vis)

                imgs = [_make_png(10 + batch), _make_png(20 + batch), _make_png(30 + batch)]
                with mock.patch.dict(os.environ, {"STRATA_VISION_CACHE_MAX": "1"}):
                    for img in imgs:
                        vis.encode(img)
                    # imgs[0] is evicted from emb_cache, still in meta_cache.
                    self.assertEqual(proc.enc_calls, 3)

                    ids, thinking, max_new = svc.prepare(self._msg_with_images([imgs[0]], "ask"), None, {})
                    self.assertEqual(proc.enc_calls, 3)
                    self.assertEqual(str(svc.embeddings.path), "mix:meta:4:2")

                    cancel = threading.Event()
                    events = list(svc.run(ids, thinking, None, max_new, {}, cancel))
                    done_ev = [v for k, v in events if k == "done"]
                    self.assertTrue(done_ev)
                    self.assertEqual(done_ev[-1]["finish"], "stop")
                    # First attempt used mix:meta:4:2, got IMAGE_CACHE_MISS 0, then re-encoded imgs[0] and retried!
                    self.assertEqual(len(eng.gen_embeddings), 2)
                    self.assertEqual(eng.gen_embeddings[0], "mix:meta:4:2")
                    self.assertIsNotNone(eng.gen_embeddings[1])
                    self.assertNotIn("meta:", eng.gen_embeddings[1])
                    self.assertEqual(proc.enc_calls, 4)

    def test_may_go_solo_unlocked_only_with_probe_prefix(self):
        e = StrataEngine.__new__(StrataEngine)
        e.slot_cv = threading.Condition()
        e.slot_busy = [True, False]
        e.slot_used = [0.0, 0.0]
        e.batch = 2
        e.waiting = 0
        e.ctl_waiters = 0

        # Backward compat: without probe_prefix, image request cannot go solo.
        e.info = {"slot_cache": 1}
        self.assertFalse(e._may_go_solo(64, 0, "some_emb.sve"))
        self.assertTrue(e._may_go_solo(64, 0, None))

        # With probe_prefix=1: image request MAY return to Solo!
        e.info = {"slot_cache": 1, "probe_prefix": 1}
        self.assertTrue(e._may_go_solo(64, 0, "some_emb.sve"))
        self.assertFalse(e._may_go_solo(16, 0, "some_emb.sve"))  # below SOLO_AGAIN_MIN_LEFT

        # Single-record SVE1 header parsing works for meta_cache hydration.
        sve = self.work_dir / "solo_conv.sve"
        _write_sve1_file(sve, 6, 3, n_embd=8)
        self.assertEqual(read_sve1_single_header(sve), (6, 3, 2))

    def test_strata_engine_probe_prefix_wire_protocol(self):
        e = StrataEngine.__new__(StrataEngine)
        e.info = {"probe_prefix": 1, "bin_tok": 0}
        e.batch = 0
        e.lines = queue.Queue()
        e.wlock = threading.Lock()
        e.ended = False
        e.closing = False
        sent: list[str] = []

        class _Proc:
            def __init__(self):
                self.stdin = self

            def write(self, s):
                sent.append(s)
                if "99999" in s:
                    e.lines.put("ERR PROBE_PREFIX: bad token ids\n")
                else:
                    e.lines.put("PROBE 128\n")
                return len(s)

            def flush(self):
                pass

            def poll(self):
                return None

        e.proc = _Proc()
        got = e.probe_prefix([1, 2, 99, 99, 99, 99, 3], 99, [(4, 2, "0123456789abcdef")])
        self.assertEqual(got, 128)
        self.assertEqual(
            sent[0].strip(),
            "PROBE_PREFIX image_pad=99 img_meta=4:2:0123456789abcdef 1,2,99,99,99,99,3",
        )
        bad = e.probe_prefix([99999], 99, [(4, 2, "0123456789abcdef")])
        self.assertIsNone(bad)

    def test_concurrent_vision_encode_guards_and_quiesce_skip(self):
        vis_gpu, _ = _make_fake_vision(self.work_dir, elastic=False, cpu_only=False)
        vis_elastic, _ = _make_fake_vision(self.work_dir, elastic=True, cpu_only=False)
        vis_cpu, _ = _make_fake_vision(self.work_dir, elastic=False, cpu_only=True)
        eng = _ProbeMockEngine(self.tok, batch=2)
        eng.info = {"probe_prefix": 0}  # force encode path directly

        svc_gpu = Service(eng, self.tok, self.tpl, vision=vis_gpu)
        svc_elastic = Service(eng, self.tok, self.tpl, vision=vis_elastic)
        svc_cpu = Service(eng, self.tok, self.tpl, vision=vis_cpu)

        # Default (unset / 0): disabled everywhere
        with mock.patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "0"}), mock.patch.object(sys, "platform", "linux"):
            self.assertFalse(svc_gpu._concurrent_vision_encode_enabled())

        # On darwin: ALWAYS disabled even when STRATA_VISION_CONCURRENT_ENCODE=1
        with mock.patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "1"}), mock.patch.object(sys, "platform", "darwin"):
            self.assertFalse(svc_gpu._concurrent_vision_encode_enabled())

        # On linux: enabled ONLY for non-elastic GPU vision
        with mock.patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "1"}), mock.patch.object(sys, "platform", "linux"):
            self.assertTrue(svc_gpu._concurrent_vision_encode_enabled())
            self.assertFalse(svc_elastic._concurrent_vision_encode_enabled())
            self.assertFalse(svc_cpu._concurrent_vision_encode_enabled())

            # Verify _quiesce_batch is NOT called during prepare() when enabled
            quiesce_calls = 0

            @contextlib.contextmanager
            def _spy_quiesce(*_a, **_kw):
                nonlocal quiesce_calls
                quiesce_calls += 1
                yield

            svc_gpu._quiesce_batch = _spy_quiesce
            svc_gpu.prepare(self._msg_with_images([_make_png(77)], "concurrent"), None, {})
            self.assertEqual(quiesce_calls, 0, "quiesce must be skipped when STRATA_VISION_CONCURRENT_ENCODE=1 on non-darwin non-elastic GPU")
            svc_gpu.drop_embeddings()

        # Verify _quiesce_batch IS called when STRATA_VISION_CONCURRENT_ENCODE=0
        with mock.patch.dict(os.environ, {"STRATA_VISION_CONCURRENT_ENCODE": "0"}), mock.patch.object(sys, "platform", "linux"):
            quiesce_calls = 0

            @contextlib.contextmanager
            def _spy_quiesce2(*_a, **_kw):
                nonlocal quiesce_calls
                quiesce_calls += 1
                yield

            svc_gpu._quiesce_batch = _spy_quiesce2
            svc_gpu.prepare(self._msg_with_images([_make_png(78)], "quiesced"), None, {})
            self.assertEqual(quiesce_calls, 1, "quiesce must remain active by default")
            svc_gpu.drop_embeddings()

    def test_phase_split_slo_logging(self):
        vis, _ = _make_fake_vision(self.work_dir, n_tokens=4, nx=2)
        eng = _ProbeMockEngine(self.tok, probe_resume=10_000)
        svc = Service(eng, self.tok, self.tpl, vision=vis)
        img = _make_png(55)
        vis.encode(img)

        # Default (STRATA_SLO_LOG unset): emits [strata] done: and NO [strata] slo:
        buf_off = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SLO_LOG", None)
            ids, thinking, max_new = svc.prepare(self._msg_with_images([img], "hello"), None, {})
            with contextlib.redirect_stdout(buf_off):
                list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        out_off = buf_off.getvalue()
        self.assertIn("[strata] done:", out_off)
        self.assertNotIn("[strata] slo:", out_off)

        # With STRATA_SLO_LOG=1: emits BOTH [strata] done: AND valid JSON [strata] slo:
        buf_on = io.StringIO()
        with mock.patch.dict(os.environ, {"STRATA_SLO_LOG": "1"}):
            ids, thinking, max_new = svc.prepare(self._msg_with_images([img], "hello"), None, {})
            with contextlib.redirect_stdout(buf_on):
                list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        out_on = buf_on.getvalue()
        self.assertIn("[strata] done:", out_on)
        slo_lines = [ln for ln in out_on.splitlines() if ln.startswith("[strata] slo: ")]
        self.assertEqual(len(slo_lines), 1, f"expected 1 slo line, got:\n{out_on}")
        payload = json.loads(slo_lines[0][len("[strata] slo: "):])
        required = (
            "queue_wait_ms",
            "vision_ms",
            "vision_hit",
            "vision_miss",
            "vision_kv_skip",
            "quiesce_ms",
            "prefill_ms",
            "prefill_tps",
            "decode_ms",
            "decode_tps",
            "solo_switches",
            "d_per_r",
        )
        for key in required:
            self.assertIn(key, payload, f"missing SLO key {key}")
        self.assertEqual(payload["vision_kv_skip"], 1)
        self.assertEqual(payload["vision_miss"], 0)
        self.assertEqual(payload["solo_switches"], 1)
        self.assertGreater(payload["prefill_tps"], 0.0)
        self.assertGreater(payload["decode_tps"], 0.0)
        self.assertGreater(payload["d_per_r"], 0.0)

    def test_replica_engine_hides_probe_prefix_and_never_touches_engines0_concurrently(self):
        eng0 = _ProbeMockEngine(self.tok, probe_resume=10_000)
        eng1 = _ProbeMockEngine(self.tok, probe_resume=10_000)
        probe_touched = False

        def _forbidden_probe(*_a, **_kw):
            nonlocal probe_touched
            probe_touched = True
            raise AssertionError("ReplicaEngine must never bypass run_locks via engines[0].probe_prefix()")

        eng0.probe_prefix = _forbidden_probe
        replica = ReplicaEngine([eng0, eng1])
        self.assertIn("probe_prefix", ReplicaEngine.NOT_HERE)
        self.assertFalse(hasattr(replica, "probe_prefix"))

        vis, proc = _make_fake_vision(self.work_dir, n_tokens=4, nx=2)
        svc = Service(replica, self.tok, self.tpl, vision=vis)
        self.assertFalse(svc._probe_prefix_supported())
        img = _make_png(61)
        vis.encode(img)
        svc.prepare(self._msg_with_images([img], "replica check"), None, {})
        self.assertFalse(probe_touched)
        self.assertEqual(proc.enc_calls, 1)
        svc.drop_embeddings()

    def test_probe_prefix_wakes_solo_and_times_out_ctl_gracefully(self):
        e = StrataEngine.__new__(StrataEngine)
        e.info = {"probe_prefix": 1, "bin_tok": 0}
        e.batch = 2
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.ctl_waiters = 0
        e._ctl_held = False
        e.lines = queue.Queue()
        e.wlock = threading.Lock()
        e.ended = False
        e.closing = False
        e.CONTROL_WAIT_S = 300.0

        class _AliveProc:
            def poll(self):
                return None

        e.proc = _AliveProc()

        # Hold ctl to simulate a busy solo/prefill leg; probe_prefix must wake_solo (increment ctl_waiters)
        # and return None quickly within ctl_wait_s instead of stalling for CONTROL_WAIT_S (300 s).
        saw_waiter = threading.Event()
        e.ctl.acquire()

        def _watch():
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if e.ctl_waiters > 0:
                    saw_waiter.set()
                    return
                time.sleep(0.005)

        t = threading.Thread(target=_watch)
        t.start()
        t0 = time.monotonic()
        try:
            got = e.probe_prefix([1, 2, 99, 99, 99, 99, 3], 99, [(4, 2, "0123456789abcdef")], ctl_wait_s=0.15)
        finally:
            e.ctl.release()
            t.join(timeout=2.0)
        elapsed = time.monotonic() - t0
        self.assertIsNone(got)
        self.assertTrue(saw_waiter.is_set(), "probe_prefix must pass wake_solo=True when batch > 0")
        self.assertLess(elapsed, 2.0, f"probe_prefix stalled too long waiting for ctl: {elapsed:.2f}s")
        self.assertEqual(e.ctl_waiters, 0)

    def test_going_solo_keeps_real_embeddings_intact_on_solo_geni(self):
        e = StrataEngine.__new__(StrataEngine)
        e.info = {"slot_cache": 1, "probe_prefix": 1, "bin_tok": 0}
        e.batch = 2
        e.gen = 1
        e.slot_cv = threading.Condition()
        e.slot_busy = [False, False]
        e.slot_order = [0, 1]
        e.slot_group = [0, 0]
        e.slot_groups = 1
        e.slot_used = [0.0, 0.0]
        e.slot_parked = set()
        e.slot_paused = set()
        e.active_decode_slots = set()
        e.decode_waiters = __import__("collections").deque()
        e._orphan_seen = {}
        e._last_output_at = time.monotonic()
        e.slot_parked_until = [0.0, 0.0]
        e.slot_held = [[], []]
        e.slot_active_prompt = [[], []]
        e.slot_co_ok = set()
        e.slot_co_ok_ts = {}
        e.slot_live = [None, None]
        e.slot_claims = set()
        e.slot_releasing = set()
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.lines = queue.Queue()
        e.ctl = threading.Lock()
        e._ctl_held = False
        e.ctl_epoch = 0
        e.ctl_waiters = 0
        e.waiting = 0
        e.wait_lens = []
        e.arrivals = __import__("collections").deque(maxlen=64)
        e.par_counters = {"queued": 0, "queue_wait_s": 0.0}
        e.cvec_gate = {}
        e._cvec_next_id = 0
        e._ctl_erred = False
        e._yielded = None
        e._solo_live = None
        e._tokenizing_reqs = 0
        e._tokenizing_tokens = {}
        e.admitting = 0
        e.wlock = threading.Lock()
        e.ended = False
        e.closing = False
        e.eos_ids = {999}
        e.last = None
        e.max_context = 4096
        e.known_ctx = 4096
        e.can_stop = True
        e.can_hold = False
        e.can_hold_batch = False
        e.split_engine = False
        e.hy4_engine = False
        e.slot_gs = 0
        e.max_active_decode = None
        e.progress = None
        e.progress_ms = 0
        e.reused = 0
        e.prefill_tok_s_mean = None
        e.SOLO_AGAIN_MIN_LEFT = 2
        sent_cmds: list[str] = []

        class _FakeBatchProc:
            def __init__(self):
                self.stdin = self

            def write(self, s):
                for ln in s.splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    sent_cmds.append(ln)
                    if ln.startswith("BGENI "):
                        e.lines.put("RESUME 0\n")
                        e.lines.put("T 10\n")
                        e.lines.put("DONE 1 8 5.0 2.0 length 0 0 0 0 0 0 0 0.0 8 0\n")
                        e.lines.put("BADM 0 1\n")
                        # Emit one slot token so _may_go_solo fires -> server sends BSTOP 0
                        e.slot_q[0].put("BT 0 11\n")
                    elif ln == "BSTOP 0":
                        e.slot_q[0].put("BDONE 0 2 cancel 3.0\n")
                    elif ln.startswith("GENI "):
                        e.lines.put("RESUME 9\n")
                        e.lines.put("T 12\n")
                        e.lines.put("T 999\n")
                        e.lines.put("DONE 2 10 1.0 4.0 stop 1 2 9 0 0 0 0 0.0 1 0\n")
                return len(s)

            def flush(self):
                pass

            def poll(self):
                return None

        e.proc = _FakeBatchProc()
        # Simulate another slot busy during admission so request enters BGENI slot 0, then slot 1 clears.
        e.slot_busy[1] = True
        real_emb = self.work_dir / "real_img.sve"
        _write_sve1_file(real_emb, 4, 2, n_embd=8)

        orig_send = e._send

        def _send_hook(text):
            if text.startswith("BGENI "):
                # Release slot 1 right after BGENI starts so slot 0 is alone when BT 0 11 arrives!
                with e.slot_cv:
                    e.slot_busy[1] = False
                    e.slot_cv.notify_all()
            return orig_send(text)

        e._send = _send_hook
        cancel = threading.Event()
        prompt = [1, 2, 99, 99, 99, 99, 3, 4]
        toks = [t for t in e.generate_batched(prompt, 40, {"image_pad": 99}, cancel, embeddings=real_emb) if t is not None]
        self.assertEqual(toks, [10, 11, 12, 999])
        geni_cmds = [c for c in sent_cmds if c.startswith("GENI ")]
        self.assertEqual(len(geni_cmds), 1, f"expected 1 solo GENI after going_solo, got: {sent_cmds}")
        self.assertIn(str(real_emb), geni_cmds[0], "going_solo must preserve real embeddings, not convert to mix:meta:")
        self.assertNotIn("mix:meta:", geni_cmds[0])
        self.assertEqual(e.last.get("solo_switches"), 1)

    def test_vision_mixed_ref_init_failure_does_not_double_release_on_gc(self):
        class _CountingShm(VisionShmEntry):
            def __init__(self, fail_retain: bool = False):
                self.name = "/sv_test"
                self.nbytes = 20 + 4 * 8 * 4
                self.key16 = "0123456789abcdef"
                self.tokens = 4
                self.meta = (4, 2, 2)
                self.refcount = 0
                self.evicted = False
                self._closed = False
                self._lock = threading.Lock()
                self._handle = None
                self.fail_retain = fail_retain
                self.release_calls = 0

            def retain(self):
                if self.fail_retain:
                    raise RuntimeError("already closed")
                self.refcount += 1

            def release(self):
                self.release_calls += 1
                self.refcount -= 1

            def close(self):
                self._closed = True

        good = _CountingShm(fail_retain=False)
        bad = _CountingShm(fail_retain=True)
        temp_file = self.work_dir / "orphan_temp.sve"
        temp_file.write_bytes(b"tmp")

        with self.assertRaises(RuntimeError):
            VisionMixedRef([good, bad], temp_files=[temp_file])
        gc.collect()
        self.assertEqual(good.release_calls, 1, "VisionMixedRef.__del__ must NOT double-release on __init__ failure")
        self.assertEqual(good.refcount, 0)
        self.assertFalse(temp_file.exists(), "temp_file must be unlinked on VisionMixedRef.__init__ failure")

        # Same check for VisionShmRef.__init__
        good2 = _CountingShm(fail_retain=False)
        bad2 = _CountingShm(fail_retain=True)
        with self.assertRaises(RuntimeError):
            VisionShmRef([good2, bad2])
        gc.collect()
        self.assertEqual(good2.release_calls, 1, "VisionShmRef.__del__ must NOT double-release on __init__ failure")
        self.assertEqual(good2.refcount, 0)

    def test_concurrent_eviction_between_phase1_and_build_does_not_close_inflight_shm(self):
        class _MockShmEntry(VisionShmEntry):
            def __init__(self, name: str, key16: str, tokens: int = 4, nx: int = 2, n_embd: int = 8):
                self.name = name
                self.nbytes = 20 + tokens * n_embd * 4
                self.key16 = key16
                self.tokens = tokens
                self.meta = (tokens, nx, tokens // nx)
                self.refcount = 0
                self.evicted = False
                self._closed = False
                self._lock = threading.Lock()
                self._handle = None

            def close(self):
                with self._lock:
                    self._closed = True

        vis, _ = _make_fake_vision(self.work_dir, n_tokens=4, nx=2)
        eng = _ProbeMockEngine(self.tok, probe_resume=0)
        eng.info = {"probe_prefix": 1, "slot_cache": 1, "vision_shm": 1}
        svc = Service(eng, self.tok, self.tpl, vision=vis)

        img0 = _make_png(81)
        img1 = _make_png(82)
        norm = vis.prepare_keys([img0, img1])
        (_, k32_0, k16_0), (_, k32_1, k16_1) = norm

        # img0 is KV-cached (meta_cache only); img1 is in emb_cache as a VisionShmEntry.
        vis.meta_cache[k16_0] = (4, 2, 2)
        vis.meta_cache[k16_1] = (4, 2, 2)
        shm1 = _MockShmEntry("/sv_inflight", k16_1)
        vis.cache[k32_1] = (shm1, 4)

        # Simulate concurrent eviction of shm1 RIGHT AFTER lookup_emb_cached() (before _build_embeddings_ref)!
        orig_build = svc._build_embeddings_ref

        def _build_with_eviction(*args, **kwargs):
            # Another thread evicts shm1 from Vision.cache while prepare() holds it in-flight.
            with vis.lock:
                vis.cache.pop(k32_1, None)
            shm1.mark_evicted()
            self.assertFalse(shm1._closed, "in-flight SHM entry must remain open while retained by prepare()")
            self.assertGreaterEqual(shm1.refcount, 1)
            return orig_build(*args, **kwargs)

        svc._build_embeddings_ref = _build_with_eviction

        # Probe covers img0 only, NOT img1 -> img1 comes from lookup_emb_cached()
        def _probe_img0_only(probe_ids, pad, img_meta, cancel=None, timeout=30.0):
            runs = []
            i = 0
            while i < len(probe_ids):
                if probe_ids[i] == pad:
                    j = i
                    while j < len(probe_ids) and probe_ids[j] == pad:
                        j += 1
                    runs.append((i, j))
                    i = j
                else:
                    i += 1
            return runs[0][1]

        eng.probe_prefix = _probe_img0_only
        with mock.patch("serve.server.shm_enabled", return_value=True):
            svc.prepare(self._msg_with_images([img0, img1], "eviction race"), None, {})
        self.assertIsInstance(svc.embeddings.path, VisionMixedRef)
        self.assertFalse(shm1._closed, "SHM entry must stay open until request finishes")
        self.assertEqual(shm1.refcount, 1)
        svc.drop_embeddings()
        self.assertTrue(shm1._closed, "evicted SHM entry must close cleanly once request releases it")
        self.assertEqual(shm1.refcount, 0)

    def test_build_embeddings_ref_cleans_up_partial_combined_file_on_write_error(self):
        vis, _ = _make_fake_vision(self.work_dir, n_tokens=4, nx=2)
        eng = _ProbeMockEngine(self.tok, probe_resume=0)
        svc = Service(eng, self.tok, self.tpl, vision=vis)
        src_sve = self.work_dir / "0123456789abcdef0123456789abcdef.sve"
        _write_sve1_file(src_sve, 4, 2, n_embd=8)

        created_paths: list[Path] = []

        def _failing_write(dst: Path, _parts: list) -> None:
            created_paths.append(Path(dst))
            Path(dst).write_bytes(b"partial-bytes")
            raise OSError("simulated disk full")

        with mock.patch("serve.server.write_temporary", side_effect=_failing_write):
            with self.assertRaises(OSError):
                svc._build_embeddings_ref([(src_sve, 4)], pad=99)
        self.assertEqual(len(created_paths), 1)
        self.assertFalse(created_paths[0].exists(), "partial combined .sve file must be unlinked on write error")

    def test_tool_image_encode_counted_in_slo_telemetry_without_double_hit(self):
        import base64

        vis, proc = _make_fake_vision(self.work_dir, n_tokens=4, nx=2)
        eng = _ProbeMockEngine(self.tok, probe_resume=0)
        svc = Service(eng, self.tok, self.tpl, vision=vis)

        tool_img = _make_png(91)
        data_url = "data:image/png;base64," + base64.b64encode(tool_img).decode("ascii")
        messages = [
            {"role": "user", "content": "read image"},
            {"role": "tool", "name": "read_img", "content": [{"type": "image", "source": data_url}]},
        ]
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"STRATA_SLO_LOG": "1"}):
            ids, thinking, max_new = svc.prepare(messages, None, {})
            with contextlib.redirect_stdout(buf):
                list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        self.assertEqual(proc.enc_calls, 1)
        slo_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[strata] slo: ")]
        self.assertEqual(len(slo_lines), 1)
        payload = json.loads(slo_lines[0][len("[strata] slo: "):])
        self.assertEqual(payload["vision_miss"], 1)
        self.assertEqual(payload["vision_hit"], 0, "tool-encoded image must not be double-counted as vision_hit")
        self.assertGreater(payload["vision_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
