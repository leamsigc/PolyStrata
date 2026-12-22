"""serve/test_strata_progress.py - opt-in per-request SSE progress (X-Strata-Progress: 1) and enriched /slots + /v1/status.

    python3 -m unittest serve.test_strata_progress -v
"""
from __future__ import annotations

import collections
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    _StrataProgressTracker,
    serve,
)

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096


def parse_sse(raw: str) -> list[tuple[str | None, str]]:
    """Parse standard SSE frames into (event_name, data) tuples."""
    events: list[tuple[str | None, str]] = []
    cur_event: str | None = None
    data_lines: list[str] = []
    for line in raw.splitlines():
        if line == "":
            if data_lines:
                events.append((cur_event, "\n".join(data_lines)))
            cur_event = None
            data_lines = []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    if data_lines:
        events.append((cur_event, "\n".join(data_lines)))
    return events


class FakeSoloProgressEngine(MockEngine):
    """Single-slot engine that emits RESUME + PP progress before tokens, with optional synchronization gate."""

    def __init__(self, tok, reply, max_context=CTX, reused=0, steps=(), gate: threading.Event | None = None):
        super().__init__(tok, reply, max_context=max_context)
        self._fake_reused = reused
        self._fake_steps = steps
        self._gate = gate
        self.entered_prefill = threading.Event()
        self.slots_snapshot_during_prefill = None
        self.status_snapshot_during_prefill = None
        self.on_prefill_hook = None

    def alive(self) -> bool:
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        tracker = getattr(cancel, "_strata_progress", None)
        total = len(ids)
        self.reused = self._fake_reused
        self.progress = (self._fake_reused, total)
        if tracker is not None and tracker.mark_resume(self._fake_reused, total):
            yield None
        self.entered_prefill.set()
        for idx, (at_tok, ms) in enumerate(self._fake_steps):
            self.progress = (at_tok, total)
            self.progress_ms = ms
            if tracker is not None:
                tracker.mark_prefill(at_tok, total)
            if idx == 0 and self.on_prefill_hook is not None:
                self.on_prefill_hook()
            yield None
            if self._gate is not None:
                self._gate.wait(timeout=5.0)
        if tracker is not None:
            tracker.close()
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class TrackerUnitTests(unittest.TestCase):
    def test_tracker_monotonic_throttled_and_closes_on_first_token(self):
        tr = _StrataProgressTracker(min_interval_s=10.0, min_percent_delta=5)
        self.assertTrue(tr.mark_queued())
        self.assertEqual(tr.take_pending(), {
            "stage": "queued", "prefill_done": 0, "prefill_total": 0, "cached_tokens": 0, "percent": 0,
        })
        # Duplicate queued is suppressed.
        self.assertFalse(tr.mark_queued())
        self.assertIsNone(tr.take_pending())

        # Entering prefill with 200 cached out of 1200 -> 1000 unread tokens.
        self.assertTrue(tr.mark_resume(200, 1200))
        self.assertEqual(tr.take_pending(), {
            "stage": "prefilling", "prefill_done": 0, "prefill_total": 1000, "cached_tokens": 200, "percent": 0,
        })

        # Small 2% jump within throttle window is suppressed.
        self.assertFalse(tr.mark_prefill(220, 1200))
        self.assertIsNone(tr.take_pending())

        # >= 5% jump emits immediately.
        self.assertTrue(tr.mark_prefill(300, 1200))
        self.assertEqual(tr.take_pending(), {
            "stage": "prefilling", "prefill_done": 100, "prefill_total": 1000, "cached_tokens": 200, "percent": 10,
        })

        # Near-end tail (within PP_DONE_TAIL) is skipped so 99%/100% doesn't flash right before first token.
        self.assertFalse(tr.mark_prefill(1180, 1200))
        self.assertIsNone(tr.take_pending())

        # Mid-prefill BYIELD back to queued, then resume at 500 -> stays at 30% instead of resetting to 0%.
        self.assertTrue(tr.mark_queued())
        self.assertEqual(tr.take_pending()["stage"], "queued")
        self.assertTrue(tr.mark_resume(500, 1200))
        self.assertEqual(tr.take_pending(), {
            "stage": "prefilling", "prefill_done": 300, "prefill_total": 1000, "cached_tokens": 200, "percent": 30,
        })

        # Close on first token: no more queued or prefill events ever emitted.
        tr.close()
        self.assertFalse(tr.mark_queued())
        self.assertFalse(tr.mark_resume(500, 1200))
        self.assertFalse(tr.mark_prefill(800, 1200))
        self.assertIsNone(tr.take_pending())

    def test_tracker_skips_tiny_uncached_prompt_on_resume(self):
        tr = _StrataProgressTracker()
        self.assertFalse(tr.mark_resume(980, 1000))
        self.assertIsNone(tr.take_pending())


class SoloProgressHTTPTests(unittest.TestCase):
    def _start_server(self, engine):
        tok = ByteTokenizer()
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return svc, base

    def _stream(self, base: str, body: dict, headers: dict | None = None) -> str:
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({**body, "stream": True}).encode(),
            headers=hdrs,
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.read().decode("utf-8")

    def _get_json(self, base: str, path: str):
        with urllib.request.urlopen(base + path, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    def test_opt_in_default_path_stays_byte_clean(self):
        tok = ByteTokenizer()
        eng = FakeSoloProgressEngine(tok, "</think>\n\nhello", reused=100, steps=[(300, 400), (600, 800)])
        _, base = self._start_server(eng)
        long_prompt = "a" * 800
        raw_default = self._stream(base, {"model": "m", "messages": [{"role": "user", "content": long_prompt}]})
        self.assertNotIn("strata_progress", raw_default)
        self.assertNotIn("event: strata_progress", raw_default)
        raw_zero = self._stream(
            base,
            {"model": "m", "messages": [{"role": "user", "content": long_prompt}]},
            headers={"X-Strata-Progress": "0"},
        )
        self.assertNotIn("strata_progress", raw_zero)

    def test_structured_output_streams_progress_unbuffered_before_json(self):
        tok = ByteTokenizer()
        eng = FakeSoloProgressEngine(tok, '</think>\n\n{"ok":true}', reused=50, steps=[(300, 400), (600, 800)])
        _, base = self._start_server(eng)
        raw = self._stream(
            base,
            {
                "model": "m",
                "messages": [{"role": "user", "content": "a" * 800}],
                "response_format": {"type": "json_object"},
            },
            headers={"X-Strata-Progress": "true"},
        )
        frames = parse_sse(raw)
        progress_indices = [i for i, (ev, _) in enumerate(frames) if ev == "strata_progress"]
        first_data_idx = next(i for i, (ev, d) in enumerate(frames) if ev is None and d != "[DONE]")
        self.assertGreaterEqual(len(progress_indices), 2)
        self.assertLess(max(progress_indices), first_data_idx)
        data_chunks = [json.loads(d) for ev, d in frames if ev is None and d != "[DONE]"]
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in data_chunks)
        self.assertEqual(json.loads(content), {"ok": True})

    def test_opt_in_header_emits_prefilling_progress_before_first_role_chunk(self):
        tok = ByteTokenizer()
        eng = FakeSoloProgressEngine(tok, "</think>\n\nhello", reused=100, steps=[(300, 400), (600, 800)])
        _, base = self._start_server(eng)
        long_prompt = "a" * 800
        raw = self._stream(
            base,
            {"model": "m", "messages": [{"role": "user", "content": long_prompt}]},
            headers={"X-Strata-Progress": "1"},
        )
        frames = parse_sse(raw)
        progress_frames = [(ev, json.loads(d)) for ev, d in frames if ev == "strata_progress"]
        self.assertGreaterEqual(len(progress_frames), 2)
        percents = []
        for ev, payload in progress_frames:
            self.assertEqual(ev, "strata_progress")
            sp = payload["strata_progress"]
            self.assertEqual(sp["stage"], "prefilling")
            self.assertEqual(sp["cached_tokens"], 100)
            self.assertGreater(sp["prefill_total"], 0)
            self.assertGreaterEqual(sp["percent"], 0)
            self.assertLessEqual(sp["percent"], 99)
            percents.append(sp["percent"])
        self.assertEqual(percents, sorted(percents))
        self.assertGreater(percents[-1], percents[0])

        # Progress events MUST arrive strictly before the first assistant role/content data chunk.
        first_data_idx = next(i for i, (ev, d) in enumerate(frames) if ev is None and d != "[DONE]")
        last_prog_idx = max(i for i, (ev, _) in enumerate(frames) if ev == "strata_progress")
        self.assertLess(last_prog_idx, first_data_idx)

        # Standard OpenAI chunks remain intact.
        data_chunks = [json.loads(d) for ev, d in frames if ev is None and d != "[DONE]"]
        self.assertEqual(data_chunks[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in data_chunks)
        self.assertEqual(content, "hello")

    def test_non_streaming_with_header_returns_plain_json(self):
        tok = ByteTokenizer()
        eng = FakeSoloProgressEngine(tok, "</think>\n\nok", reused=0, steps=[(300, 400)])
        _, base = self._start_server(eng)
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "a" * 500}], "stream": False}).encode(),
            headers={"Content-Type": "application/json", "X-Strata-Progress": "1"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            body = json.loads(r.read().decode("utf-8"))
        self.assertEqual(body["choices"][0]["message"]["content"], "ok")

    def test_concurrent_solo_queued_vs_prefilling_and_slots_status(self):
        tok = ByteTokenizer()
        gate = threading.Event()
        eng = FakeSoloProgressEngine(tok, "</think>\n\ndone", reused=100, steps=[(350, 400), (650, 800)], gate=gate)
        _, base = self._start_server(eng)

        results: dict[str, str] = {}
        errors: list[BaseException] = []

        def run_req(key: str, text: str):
            try:
                results[key] = self._stream(
                    base,
                    {"model": "m", "messages": [{"role": "user", "content": text}]},
                    headers={"X-Strata-Progress": "1"},
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=run_req, args=("r1", "a" * 800))
        t1.start()
        self.assertTrue(eng.entered_prefill.wait(timeout=5.0))

        # Start request 2 while request 1 is blocked in prefill -> request 2 must observe queued.
        t2 = threading.Thread(target=run_req, args=("r2", "b" * 800))
        t2.start()

        # Wait until /slots reflects 1 prefilling slot and 1 queued request.
        deadline = time.monotonic() + 5.0
        slots = []
        v1_status = {}
        while time.monotonic() < deadline:
            slots = self._get_json(base, "/slots")
            v1_status = self._get_json(base, "/v1/status")
            if slots and slots[0]["phase"] == "prefilling" and slots[0]["queued_requests"] >= 1:
                break
            time.sleep(0.02)

        try:
            self.assertEqual(len(slots), 1)
            self.assertEqual(slots[0]["phase"], "prefilling")
            self.assertTrue(slots[0]["is_processing"])
            self.assertGreater(slots[0]["prefill_total"], 0)
            self.assertGreater(slots[0]["prefill_done"], 0)
            self.assertEqual(slots[0]["queued_requests"], 1)
            self.assertEqual(v1_status["activity"]["queued_requests"], 1)
            self.assertEqual(v1_status["slots"][0]["phase"], "prefilling")
        finally:
            gate.set()

        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        self.assertEqual(errors, [])

        r1_prog = [json.loads(d)["strata_progress"] for ev, d in parse_sse(results["r1"]) if ev == "strata_progress"]
        r2_prog = [json.loads(d)["strata_progress"] for ev, d in parse_sse(results["r2"]) if ev == "strata_progress"]
        self.assertTrue(all(p["stage"] == "prefilling" for p in r1_prog))
        self.assertGreaterEqual(len(r2_prog), 2)
        self.assertEqual(r2_prog[0]["stage"], "queued")
        self.assertTrue(any(p["stage"] == "prefilling" for p in r2_prog[1:]))

        # After completion, /slots returns to idle with 0 queued.
        idle_slots = self._get_json(base, "/slots")
        self.assertEqual(idle_slots[0]["phase"], "idle")
        self.assertFalse(idle_slots[0]["is_processing"])
        self.assertEqual(idle_slots[0]["prefill_done"], 0)
        self.assertEqual(idle_slots[0]["prefill_total"], 0)
        self.assertEqual(idle_slots[0]["queued_requests"], 0)


FAKE_BATCH_PROGRESS_ENGINE = r"""
import os, sys, time

def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()

slots = 2
gate_file = None
argv = sys.argv[1:]
for i, a in enumerate(argv):
    if a == "--batch" and i + 1 < len(argv):
        slots = int(argv[i + 1])
    if a == "--gate-file" and i + 1 < len(argv):
        gate_file = argv[i + 1]

out(f"INFO engine=0.1.66 batch_slots={slots} slot_cache=0 co_read=0")
out("READY 4096 stop")

active = {}
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("STOP"):
        continue
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        active.pop(b, None)
        out(f"BDONE {b} 1 cancel 1.0")
        continue
    if line.startswith("GEN ") or line.startswith("BGEN "):
        parts = line.split()
        is_bgen = parts[0] == "BGEN"
        slot = int(parts[1]) if is_bgen else -1
        ids = [int(x) for x in parts[-1].split(",") if x]
        n = len(ids)
        out("RESUME 0")
        # Emit two PP chunks while optionally waiting on gate file for the first request.
        mid1 = max(1, n // 3)
        mid2 = max(mid1 + 1, (2 * n) // 3)
        out(f"PP {mid1} {n} 200 1500.0")
        if gate_file and os.path.exists(gate_file):
            deadline = time.monotonic() + 5.0
            while os.path.exists(gate_file) and time.monotonic() < deadline:
                time.sleep(0.02)
        out(f"PP {mid2} {n} 450 1500.0")
        out(f"PP {n} {n} 600 1500.0")
        # Emit </think>\n\n + token
        toks = [ord(c) for c in "</think>\n\nOK"]
        if is_bgen:
            out(f"T {toks[0]}")
            out(f"DONE 1 {n} 600.0 10.0 length 0 0 0")
            out(f"BADM {slot} 1")
            for t in toks[1:]:
                out(f"BT {slot} {t}")
            out(f"BDONE {slot} {len(toks)} stop 20.0")
        else:
            for t in toks:
                out(f"T {t}")
            out(f"DONE {len(toks)} {n} 600.0 20.0 stop 0 0 0")
"""


class BatchProgressIsolationTests(unittest.TestCase):
    def test_batch_concurrent_requests_do_not_crosstalk_and_report_slots(self):
        import serve.server as server

        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_batch_progress.py"
            script.write_text(FAKE_BATCH_PROGRESS_ENGINE, encoding="utf-8")
            gate = Path(tmp) / "hold.gate"
            gate.write_text("hold", encoding="utf-8")

            real_popen = server.subprocess.Popen
            with mock.patch.object(
                server.subprocess,
                "Popen",
                lambda cmd, **kw: real_popen([sys.executable, str(script), *cmd[1:]], **kw),
            ):
                eng = StrataEngine("strata-poly", ["--batch", "2", "--gate-file", str(gate)])
            self.addCleanup(eng.close)

            tok = ByteTokenizer()
            svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)

            results: dict[str, str] = {}
            errors: list[BaseException] = []

            def stream_req(name: str, prompt_len: int):
                try:
                    req = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps({
                            "model": "m",
                            "messages": [{"role": "user", "content": "x" * prompt_len}],
                            "stream": True,
                        }).encode(),
                        headers={"Content-Type": "application/json", "X-Strata-Progress": "1"},
                    )
                    with urllib.request.urlopen(req, timeout=15) as r:
                        results[name] = r.read().decode("utf-8")
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            # Request A has ~600 tokens; Request B has ~1200 tokens (distinct prefill_total!)
            t_a = threading.Thread(target=stream_req, args=("a", 600))
            t_a.start()

            # Wait until A is prefilling in slot 0 (solo leg inside --batch).
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with urllib.request.urlopen(base + "/slots", timeout=5) as r:
                    slots = json.loads(r.read())
                if any(s["phase"] == "prefilling" for s in slots):
                    break
                time.sleep(0.02)

            # Start B while A holds ctl during prefill -> B must report stage="queued".
            t_b = threading.Thread(target=stream_req, args=("b", 1200))
            t_b.start()

            deadline = time.monotonic() + 5.0
            observed_slots = None
            while time.monotonic() < deadline:
                with urllib.request.urlopen(base + "/slots", timeout=5) as r:
                    slots = json.loads(r.read())
                if any(s["phase"] == "prefilling" for s in slots) and slots[0]["queued_requests"] >= 1:
                    observed_slots = slots
                    break
                time.sleep(0.02)

            gate.unlink(missing_ok=True)
            t_a.join(timeout=10.0)
            t_b.join(timeout=10.0)

            self.assertEqual(errors, [])
            self.assertIsNotNone(observed_slots)
            self.assertEqual(observed_slots[0]["phase"], "prefilling")
            self.assertGreater(observed_slots[0]["prefill_total"], 500)
            self.assertGreaterEqual(observed_slots[0]["queued_requests"], 1)

            a_prog = [json.loads(d)["strata_progress"] for ev, d in parse_sse(results["a"]) if ev == "strata_progress"]
            b_prog = [json.loads(d)["strata_progress"] for ev, d in parse_sse(results["b"]) if ev == "strata_progress"]

            # A never received B's prompt length; B started queued and then received only B's prompt length.
            a_totals = {p["prefill_total"] for p in a_prog if p["stage"] == "prefilling"}
            b_totals = {p["prefill_total"] for p in b_prog if p["stage"] == "prefilling"}
            self.assertEqual(len(a_totals), 1)
            self.assertEqual(len(b_totals), 1)
            a_total = next(iter(a_totals))
            b_total = next(iter(b_totals))
            self.assertGreater(b_total, a_total + 400)
            self.assertEqual(b_prog[0]["stage"], "queued")
            self.assertTrue(all(p["stage"] == "prefilling" for p in a_prog))


class AstraRegressionTests(unittest.TestCase):
    def test_m3_monotonic_across_byield_retry_and_late_resume(self):
        tr = _StrataProgressTracker(min_interval_s=0.0, min_percent_delta=1)
        self.assertTrue(tr.mark_resume(200, 1200))
        self.assertEqual(tr.take_pending(), {
            "stage": "prefilling", "prefill_done": 0, "prefill_total": 1000, "cached_tokens": 200, "percent": 0,
        })
        self.assertTrue(tr.mark_prefill(500, 1200))
        self.assertEqual(tr.take_pending()["percent"], 30)
        # BYIELD queue + resume at position 500 must stay at 30% with original cached=200 (never 30 -> 0 -> 30).
        self.assertTrue(tr.mark_queued())
        self.assertEqual(tr.take_pending()["stage"], "queued")
        self.assertTrue(tr.mark_resume(500, 1200))
        resumed = tr.take_pending()
        self.assertEqual(resumed["percent"], 30)
        self.assertEqual(resumed["prefill_done"], 300)
        self.assertEqual(resumed["prefill_total"], 1000)
        self.assertEqual(resumed["cached_tokens"], 200)
        # Late RESUME after PP must not drop percent backwards.
        self.assertTrue(tr.mark_prefill(800, 1200))
        self.assertEqual(tr.take_pending()["percent"], 60)
        self.assertFalse(tr.mark_resume(200, 1200))
        # Cold nonfinite retry resets cached_tokens to 0 while keeping monotonic high-water percent >= 60.
        tr.reset_for_retry()
        self.assertTrue(tr.mark_resume(0, 1200))
        retried = tr.take_pending()
        self.assertEqual(retried["cached_tokens"], 0)
        self.assertEqual(retried["prefill_total"], 1200)
        self.assertEqual(retried["percent"], 60)
        self.assertEqual(retried["prefill_done"], 720)

    def test_h1_cvec_wait_disconnect_releases_claim(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.slot_cv = threading.Condition()
        eng.gen = 1
        eng.cvec_gate = {1: [1, 1, set(), None]}
        cancel = threading.Event()
        cancel._strata_progress = _StrataProgressTracker()
        gen = eng._cvec_wait(0, cancel, owner=99)
        self.assertIsNone(next(gen))  # suspended at queued yield with claim registered
        self.assertEqual(eng.cvec_gate[1][3], (0, 99))
        gen.close()  # simulates SSE disconnect (GeneratorExit)
        self.assertIsNone(eng.cvec_gate[1][3])

    def test_h2_and_m2_take_control_disconnect_and_cancel_cleanup(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.slot_cv = threading.Condition()
        eng.ctl = threading.Lock()
        eng.ctl.acquire()
        eng.gen = 1
        eng.waiting = 0
        eng.wait_lens = []
        eng.arrivals = collections.deque(maxlen=64)
        eng.ctl_epoch = 0
        eng.slot_busy = [False, True, False]
        eng.slot_claims = {1}
        eng.active_decode_slots = {1}
        eng.slot_paused = set()
        eng.alive = lambda: True

        # H2: follower gets coalesced preslot while suspended at queued yield, then disconnects.
        c1 = threading.Event()
        c1._strata_progress = _StrataProgressTracker()
        c1._strata_preslot = 1
        c1._strata_preslot_gen = 1
        g1 = eng._take_control(c1, 800, new=True)
        self.assertIsNone(next(g1))
        g1.close()
        self.assertFalse(eng.slot_busy[1])
        self.assertNotIn(1, eng.slot_claims)
        self.assertNotIn(1, eng.active_decode_slots)
        self.assertEqual(eng.waiting, 0)
        self.assertEqual(eng.wait_lens, [])

        # M2: cancelled waiter resumes when ctl becomes free -> must NOT acquire ctl.
        c2 = threading.Event()
        c2._strata_progress = _StrataProgressTracker()
        g2 = eng._take_control(c2, 800, new=True)
        self.assertIsNone(next(g2))
        c2.set()
        eng.ctl.release()
        with self.assertRaises(StopIteration) as cm:
            next(g2)
        self.assertFalse(cm.exception.value)
        self.assertTrue(eng.ctl.acquire(blocking=False))
        eng.ctl.release()

    def test_h3_return_progress_suppressed_when_strata_progress_opted_in(self):
        tok = ByteTokenizer()
        gate = threading.Event()
        eng = FakeSoloProgressEngine(tok, "</think>\n\nok", reused=100, steps=[(300, 400), (600, 800)], gate=gate)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        results: dict[str, str] = {}

        def send(key: str, prompt_len: int):
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({
                    "model": "m",
                    "messages": [{"role": "user", "content": "a" * prompt_len}],
                    "stream": True,
                    "return_progress": True,
                }).encode(),
                headers={"Content-Type": "application/json", "X-Strata-Progress": "1"},
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                results[key] = r.read().decode("utf-8")

        t1 = threading.Thread(target=send, args=("a", 600))
        t1.start()
        self.assertTrue(eng.entered_prefill.wait(timeout=5.0))
        t2 = threading.Thread(target=send, args=("b", 1000))
        t2.start()
        time.sleep(0.15)
        gate.set()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

        for key in ("a", "b"):
            frames = parse_sse(results[key])
            self.assertNotIn("prompt_progress", results[key])
            prog_idxs = [i for i, (ev, _) in enumerate(frames) if ev == "strata_progress"]
            first_data = next(i for i, (ev, d) in enumerate(frames) if ev is None and d != "[DONE]")
            self.assertTrue(prog_idxs)
            self.assertLess(max(prog_idxs), first_data)

    def test_m7_forced_tool_call_without_thinking_emits_prefill_progress_first(self):
        tok = ByteTokenizer()
        eng = FakeSoloProgressEngine(tok, '{"q":"hi"}</function></tool_call>', reused=0, steps=[(300, 400), (600, 800)])
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({
                "model": "m",
                "messages": [{"role": "user", "content": "x" * 800}],
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
                "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                "chat_template_kwargs": {"enable_thinking": False},
                "stream": True,
            }).encode(),
            headers={"Content-Type": "application/json", "X-Strata-Progress": "1"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read().decode("utf-8")
        frames = parse_sse(raw)
        prog_idxs = [i for i, (ev, _) in enumerate(frames) if ev == "strata_progress"]
        first_data = next(i for i, (ev, d) in enumerate(frames) if ev is None and d != "[DONE]")
        self.assertGreaterEqual(len(prog_idxs), 2)
        self.assertLess(max(prog_idxs), first_data)

    def test_h5_unbatched_replicas_queued_and_generating_phases(self):
        from serve.replicas import ReplicaEngine

        tok = ByteTokenizer()
        g0, g1 = threading.Event(), threading.Event()
        e0 = FakeSoloProgressEngine(tok, "</think>\n\nr0", reused=0, steps=[(300, 400)], gate=g0)
        e1 = FakeSoloProgressEngine(tok, "</think>\n\nr1", reused=0, steps=[(300, 400)], gate=g1)
        e0.last = {}
        e1.last = {}
        rep = ReplicaEngine([e0, e1])
        svc = Service(rep, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        results: dict[str, str] = {}

        def send(key: str):
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "x" * 700}], "stream": True}).encode(),
                headers={"Content-Type": "application/json", "X-Strata-Progress": "1"},
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                results[key] = r.read().decode("utf-8")

        t0 = threading.Thread(target=send, args=("r0",))
        t0.start()
        self.assertTrue(e0.entered_prefill.wait(timeout=5.0))
        with urllib.request.urlopen(base + "/slots", timeout=5) as r:
            slots_one = json.loads(r.read())
        self.assertEqual(slots_one[0]["phase"], "prefilling")
        self.assertEqual(slots_one[0]["queued_requests"], 0)

        t1 = threading.Thread(target=send, args=("r1",))
        t1.start()
        self.assertTrue(e1.entered_prefill.wait(timeout=5.0))
        # Third request must wait on a busy replica's run_lock and emit queued!
        t2 = threading.Thread(target=send, args=("r2",))
        t2.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with urllib.request.urlopen(base + "/slots", timeout=5) as r:
                slots_three = json.loads(r.read())
            if slots_three[0]["queued_requests"] >= 1:
                break
            time.sleep(0.02)
        self.assertGreaterEqual(slots_three[0]["queued_requests"], 1)
        g0.set()
        g1.set()
        t0.join(timeout=10.0)
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        r2_prog = [json.loads(d)["strata_progress"] for ev, d in parse_sse(results["r2"]) if ev == "strata_progress"]
        self.assertEqual(r2_prog[0]["stage"], "queued")

    def test_l3_maintenance_session_work_exposes_no_stale_prefill(self):
        tok = ByteTokenizer()
        eng = FakeSoloProgressEngine(tok, "</think>\n\nok", reused=100, steps=[(400, 800)])
        eng.progress = (400, 800)
        eng.reused = 100
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        with svc.status_lock:
            svc.status.update(busy=True, phase="saving the session", first_token=None, prompt_tokens=None)
        slots = svc.slots_status()
        self.assertEqual(slots[0]["is_processing"], True)
        self.assertEqual(slots[0]["phase"], "idle")
        self.assertEqual(slots[0]["prefill_done"], 0)
        self.assertEqual(slots[0]["prefill_total"], 0)

    def test_single_slot_strata_engine_retains_idle_prompt_tokens(self):
        tok = ByteTokenizer()
        eng = object.__new__(StrataEngine)
        eng.batch = 0
        eng.max_context = CTX
        eng._solo_live = None
        eng.alive = lambda: True
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        with svc.status_lock:
            svc.status.update(busy=False, prompt_tokens=838)
        slots = svc.slots_status()
        self.assertEqual(len(slots), 1)
        self.assertEqual(slots[0]["phase"], "idle")
        self.assertEqual(slots[0]["n_prompt_tokens"], 838)

    def test_split_engine_reports_prefill_slot_during_prefill_only(self):
        from serve.split import SplitEngine

        tok = ByteTokenizer()
        prefill = object.__new__(StrataEngine)
        prefill.batch = 0
        prefill.max_context = CTX
        prefill._solo_live = {
            "slot": 0, "request_id": "r-split", "state": "reading", "prefill_started": True,
            "prompt_tokens": 1000, "prompt_total": 1000, "prompt_read": 450,
            "prompt_reused": 100, "initial_reused": 100, "generated": 0,
            "started": time.time(), "first_token": None,
        }
        prefill.alive = lambda: True
        decode = object.__new__(StrataEngine)
        decode.batch = 0
        decode.max_context = CTX
        decode._solo_live = None
        decode.alive = lambda: True
        split_eng = SplitEngine(prefill, decode)
        split_eng.__dict__["cur"] = prefill
        svc = Service(split_eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        slots = svc.slots_status()
        self.assertEqual(len(slots), 1)
        self.assertEqual(slots[0]["phase"], "prefilling")
        self.assertEqual(slots[0]["is_processing"], True)
        self.assertEqual(slots[0]["prefill_done"], 350)
        self.assertEqual(slots[0]["prefill_total"], 900)

    def test_preslot_from_prior_engine_generation_is_ignored_on_restart(self):
        import queue as _q

        eng = object.__new__(StrataEngine)
        eng.batch = 2
        eng.gen = 2
        eng.split_engine = False
        eng.slot_order = [0, 1]
        eng.slot_groups = 1
        eng.slot_group = [0, 0]
        eng.slot_busy = [False, False]
        eng.slot_held = [[], []]
        eng.slot_used = [0.0, 0.0]
        eng.slot_live = [None, None]
        eng.slot_claims = set()
        eng.slot_releasing = set()
        eng._orphan_seen = {}
        eng.active_decode_slots = set()
        eng.slot_paused = set()
        eng.decode_waiters = collections.deque()
        eng.slot_cv = threading.Condition()
        eng.ctl = threading.Lock()
        eng.ctl_epoch = 0
        eng.waiting = 0
        eng.admitting = 0
        eng.wait_lens = []
        eng.arrivals = collections.deque(maxlen=32)
        eng.lines = _q.Queue()
        eng.slot_q = [_q.Queue(), _q.Queue()]
        eng.info = {"batch_slots": 2}
        eng.eos_ids = {2}
        eng.last = None
        eng._last_done = None
        eng._solo_live = None
        eng.alive = lambda: True
        eng._send_gen = lambda *a, **kw: None
        eng._send_for = lambda *a, **kw: None
        eng._send = lambda *a, **kw: None

        # Pre-seed a stale preslot from generation 1 on slot 1; slot 0 is free on gen 2.
        cancel = threading.Event()
        cancel._strata_preslot = 1
        cancel._strata_preslot_gen = 1
        cancel._strata_co = True

        # Solo leg finishes immediately with one token + stop.
        eng.lines.put("T 65")
        eng.lines.put("DONE 10 1 1.0 1.0 stop")

        out = [x for x in eng.generate_batched([1] * 10, 4, {}, cancel) if x is not None]
        self.assertEqual(out, [65])
        self.assertIsNone(cancel._strata_preslot)
        self.assertIsNone(cancel._strata_preslot_gen)
        self.assertFalse(cancel._strata_co)
        self.assertEqual(eng.active_decode_slots, set())

    def test_slot_read_without_admission_token_emits_prefilling_sse(self):
        import queue as _q

        eng = object.__new__(StrataEngine)
        eng.batch = 2
        eng.gen = 1
        eng.split_engine = False
        eng.slot_order = [0, 1]
        eng.slot_groups = 1
        eng.slot_group = [0, 0]
        eng.slot_busy = [True, False]  # slot 0 busy so alone == False -> BGEN path
        eng.slot_held = [[], []]
        eng.slot_used = [0.0, 0.0]
        eng.slot_live = [{"slot": 0, "state": "decoding", "prompt_tokens": 10, "generated": 1, "started": time.time(), "first_token": time.time()}, None]
        eng.slot_claims = {0}
        eng.slot_releasing = set()
        eng._orphan_seen = {}
        eng.active_decode_slots = {0}
        eng.slot_paused = set()
        eng.decode_waiters = collections.deque()
        eng.slot_cv = threading.Condition()
        eng.ctl = threading.Lock()
        eng.ctl_epoch = 0
        eng.waiting = 0
        eng.admitting = 0
        eng.wait_lens = []
        eng.arrivals = collections.deque(maxlen=32)
        eng.lines = _q.Queue()
        eng.slot_q = [_q.Queue(), _q.Queue()]
        eng.info = {"batch_slots": 2, "slot_read": 1}
        eng.eos_ids = {2}
        eng.last = None
        eng._last_done = None
        eng._solo_live = None
        eng.alive = lambda: True
        def fake_send_gen(cmd, *a, **kw):
            if cmd == "BGEN":
                eng.lines.put("DONE 0 500 1.0 0.0 cont 0 0 100")
                eng.lines.put("BADM 1 1")
                eng.slot_q[1].put("BT 1 65")
                eng.slot_q[1].put("BDONE 1 1 stop 5.0")
        eng._send_gen = fake_send_gen
        eng._send_for = lambda *a, **kw: None
        eng._send = lambda *a, **kw: None

        tracker = _StrataProgressTracker(min_interval_s=0.0, min_percent_delta=1)
        tracker.mark_queued()
        tracker.take_pending()
        cancel = threading.Event()
        cancel._strata_progress = tracker

        seen_events = []
        for x in eng.generate_batched([1] * 500, 4, {}, cancel):
            ev = tracker.take_pending()
            if ev is not None:
                seen_events.append(ev)
        self.assertTrue(any(e["stage"] == "prefilling" and e["prefill_total"] == 400 for e in seen_events), seen_events)

    def test_coalesce_publishes_live_reading_slot_and_transitions_tracker(self):
        eng = object.__new__(StrataEngine)
        eng.batch = 2
        eng.gen = 1
        eng.split_engine = False
        eng.slot_order = [0, 1]
        eng.slot_groups = 1
        eng.slot_group = [0, 0]
        eng.slot_busy = [True, False]
        eng.slot_held = [[], []]
        eng.slot_used = [0.0, 0.0]
        eng.slot_live = [{"slot": 0, "state": "reading", "prompt_tokens": 64, "generated": 0, "started": time.time(), "first_token": None}, None]
        eng.slot_claims = {0}
        eng.slot_releasing = set()
        eng._orphan_seen = {}
        eng.active_decode_slots = {0}
        eng.slot_paused = set()
        eng.decode_waiters = collections.deque()
        eng.slot_cv = threading.Condition()
        eng.info = {"batch_slots": 2, "co_read": 1}
        eng.arrivals = collections.deque([time.monotonic(), time.monotonic()], maxlen=32)
        bco_calls = []
        eng._send_bco = lambda slot, prompt, payload_bytes=None: bco_calls.append((slot, len(prompt)))

        lead_cancel = threading.Event()
        follower_cancel = threading.Event()
        follower_tracker = _StrataProgressTracker(min_interval_s=0.0, min_percent_delta=1)
        follower_tracker.mark_queued()
        follower_tracker.take_pending()
        follower_cancel._strata_progress = follower_tracker
        follower_cancel._strata_request_id = "req-follower"
        eng.wait_lens = [[64, time.monotonic(), True, [1] * 64, follower_cancel]]

        with mock.patch("serve.server.COALESCE_MIN_REQS", 2), mock.patch("serve.server.COALESCE_WAIT_MS", 0):
            eng._coalesce(lead_cancel, [1] * 64)

        self.assertEqual(bco_calls, [(1, 64)])
        self.assertEqual(follower_cancel._strata_preslot, 1)
        self.assertEqual(follower_cancel._strata_preslot_gen, 1)
        self.assertIsNotNone(eng.slot_live[1])
        self.assertEqual(eng.slot_live[1]["state"], "reading")
        ev = follower_tracker.take_pending()
        self.assertIsNotNone(ev)
        self.assertEqual(ev["stage"], "prefilling")
        # Releasing the preslot clears slot_live[1] cleanly.
        eng._release_preslot(follower_cancel)
        self.assertIsNone(eng.slot_live[1])
        self.assertFalse(eng.slot_busy[1])


if __name__ == "__main__":
    unittest.main()
