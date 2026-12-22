"""#533: POST /v1/vram (opt-in hot VRAM resize) - the engine command, the route, the config key, a reserve kept for
an unloaded engine and applied when it loads again."""
import io
import json
import queue
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, Service, StrataEngine, engine_args, serve
from serve.test_lifecycle import ResidentEngine


class VramEngine(ResidentEngine):
    """The resident test engine with an elastic cache: VRAM n frees what the reserve asks for, None takes the
    start's (700 MiB)."""
    def __init__(self, tok, elastic=True):
        super().__init__(tok)
        self.elastic, self.calls, self.devices = elastic, [], []
        self.info["vram_elastic"] = int(elastic)          # the PolyStrata engine's INFO line says it (0: VRAM is refused with the reason)

    def vram(self, reserve_mib, timeout=120.0, device=None):
        self.calls.append(reserve_mib)
        self.devices.append(device)
        if not self.elastic:
            raise ValueError("VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)")
        r = 700 if reserve_mib is None else reserve_mib
        out = {"reserve_mib": r, "expert_slots": max(100, 4000 - r), "expert_cache_mib": max(500, 6000 - r),
               "expert_cache_full_mib": 6000, "vram_free_mib": r, "prompt_chunk": 4096}
        if device is not None:
            out["device"] = device
        self.info["vram"] = out
        return out


class EngineCommand(unittest.TestCase):
    def engine(self, replies):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.proc.stdin = io.StringIO()
        e.ended = False
        e.lines = queue.Queue()
        for r in replies:
            e.lines.put(r)
        return e

    def test_the_line_and_the_answer(self):
        e = self.engine(["strata serve: something else\n",
                         "VRAM reserve_mib=6000 expert_slots=1200 expert_slots_full=3700 expert_cache_mib=1536 "
                         "expert_cache_full_mib=4900 vram_free_mib=6100 vram_used_mib=8400 prompt_chunk=2048\n"])
        before = e.info
        out = e.vram(6000)
        self.assertEqual(e.proc.stdin.getvalue(), "VRAM 6000\n")
        self.assertEqual(out["expert_slots"], 1200)
        self.assertEqual(out["prompt_chunk"], 2048)
        self.assertEqual(e.info["expert_slots"], 1200)
        self.assertEqual(e.info["expert_cache_mib"], 1536)
        self.assertEqual(e.info["expert_cache_full_mib"], 4900)
        self.assertEqual(e.info["vram_used_mib"], 8400)
        self.assertIsNot(e.info, before)                       # atomic dict replacement
        self.assertNotIn("expert_cache_mib", before)
        e = self.engine(["VRAM reserve_mib=700 expert_slots=3700\n"])
        e.vram(None)
        self.assertEqual(e.proc.stdin.getvalue(), "VRAM\n")

    def test_cstat_updates_info_atomically_notifies_slot_cv_and_ignores_malformed(self):
        import threading
        import types

        e = StrataEngine("missing-executable", [], lazy=True)
        e.lines = queue.Queue()
        e.slot_q = []
        e.slot_busy = []
        e.slot_cv = threading.Condition()
        e.info = {"experts": 128, "expert_slots": 128, "all_cached": 1, "expert_cache_mib": 4096}
        orig_info = e.info

        notify_count = 0
        orig_notify_all = e.slot_cv.notify_all

        def counting_notify():
            nonlocal notify_count
            notify_count += 1
            orig_notify_all()

        e.slot_cv.notify_all = counting_notify
        e.proc = types.SimpleNamespace(stdout=[
            # Malformed & non-whitelisted tokens are ignored without crashing or leaking to lines
            "CSTAT badtoken expert_slots=nope vram_used_mib=1.5 expert_slots=--1 evil=999\n",
            # Dynamic shrink: experts inherited from existing info -> recomputes all_cached=0 and notifies slot_cv
            "CSTAT expert_slots=64 expert_cache_mib=2048 vram_free_mib=1800 vram_used_mib=9100 evil=42 bad=x\n",
            # Another shrink with all_cached still 0 -> updates values, does NOT re-notify slot_cv
            "CSTAT expert_slots=48 experts=128 all_cached=1 expert_cache_mib=1536 vram_used_mib=8200\n",
            # Grow back to full -> all_cached flips 0 -> 1 and notifies slot_cv again
            "CSTAT expert_slots=128 experts=128 all_cached=1 expert_cache_mib=4096 expert_cache_full_mib=4096 vram_free_mib=700 vram_used_mib=11000\n",
        ])
        e._pump()

        self.assertEqual(list(e.lines.queue), [None])          # control lines never enter request stream
        self.assertIsNot(e.info, orig_info)                    # atomic replacement: earlier snapshot untouched
        self.assertEqual(orig_info["expert_slots"], 128)
        self.assertEqual(e.info["expert_slots"], 128)
        self.assertEqual(e.info["experts"], 128)
        self.assertEqual(e.info["all_cached"], 1)
        self.assertEqual(e.info["expert_cache_mib"], 4096)
        self.assertEqual(e.info["expert_cache_full_mib"], 4096)
        self.assertEqual(e.info["vram_free_mib"], 700)
        self.assertEqual(e.info["vram_used_mib"], 11000)
        self.assertNotIn("evil", e.info)
        self.assertNotIn("bad", e.info)
        self.assertEqual(notify_count, 2)                      # flipped 1->0, stayed 0, flipped 0->1

        # Verify partial shrink recomputes all_cached=0 even if line lied all_cached=1
        e2 = StrataEngine("missing-executable", [], lazy=True)
        e2.lines = queue.Queue()
        e2.slot_q = []
        e2.slot_busy = []
        e2.info = {"experts": 128, "expert_slots": 128, "all_cached": 1}
        e2.proc = types.SimpleNamespace(stdout=[
            "CSTAT expert_slots=64 experts=128 all_cached=1 expert_cache_mib=2048 vram_used_mib=7500\n",
        ])
        e2._pump()
        self.assertEqual(e2.info["all_cached"], 0)
        self.assertEqual(e2.info["expert_cache_mib"], 2048)
        self.assertEqual(e2.info["vram_used_mib"], 7500)

    def test_concurrent_cstat_and_vram_preserve_both_snapshots(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        e = self.engine(["VRAM expert_cache_full_mib=4096 vram_free_mib=800\n"])
        e.slot_q, e.slot_busy = [], []
        e.closing = True  # expected EOF after the control line
        e.proc.stdout = ["CSTAT expert_slots=64 expert_cache_mib=2048 vram_used_mib=9000\n"]
        before = e.info = {"experts": 128, "all_cached": 1}

        # Both writers must reach the same lock before either publishes. A snapshot
        # taken before acquiring the lock would lose the other writer's fields.
        lock = e._info_lock
        ready = threading.Barrier(2, timeout=5)

        class ContendedLock:
            def __enter__(self):
                ready.wait()
                lock.acquire()

            def __exit__(self, *exc):
                lock.release()

        e._info_lock = ContendedLock()
        with ThreadPoolExecutor(max_workers=2) as pool:
            pump = pool.submit(e._pump)
            resize = pool.submit(e._vram, 800)
            pump.result(timeout=10)
            reply = resize.result(timeout=10)

        self.assertEqual(before, {"experts": 128, "all_cached": 1})
        self.assertEqual(reply, {"expert_cache_full_mib": 4096, "vram_free_mib": 800})
        self.assertEqual(e.info, {
            "experts": 128, "expert_slots": 64, "all_cached": 0,
            "expert_cache_mib": 2048, "vram_used_mib": 9000,
            "expert_cache_full_mib": 4096, "vram_free_mib": 800, "vram": reply,
        })

    def test_the_line_for_one_device(self):
        e = self.engine(["VRAM reserve_mib=2048 expert_slots=900 expert_cache_mib=1536 expert_cache_full_mib=4900 "
                         "vram_free_mib=180 prompt_chunk=2048 cards=0:3800:180|1:1536:980 device=1 vram_free_on_device_mib=980\n"])
        out = e.vram(2048, device=1)
        self.assertEqual(e.proc.stdin.getvalue(), "VRAM 2048 1\n")
        self.assertEqual(out["per_device"], {"0": {"mapped_mib": 3800, "free_mib": 180}, "1": {"mapped_mib": 1536, "free_mib": 980}})
        self.assertEqual(out["vram_free_on_device_mib"], 980)
        self.assertEqual(out["expert_slots"], 900)
        self.assertEqual(out["expert_cache_mib"], 1536)
        self.assertEqual(out["device"], 1)

    def test_a_negative_card_entry_is_dropped(self):
        e = self.engine(["VRAM reserve_mib=2048 expert_slots=900 cards=-1:3800:180|1:1536:980\n"])
        out = e.vram(2048, device=1)
        self.assertEqual(out["per_device"], {"1": {"mapped_mib": 1536, "free_mib": 980}})   # a negative device is not trusted into per_device.

    def test_a_device_needs_an_explicit_reserve(self):
        e = self.engine([])
        with self.assertRaisesRegex(ValueError, "reserve_mib"):
            e.vram(None, device=1)

    def test_refused_and_died(self):
        e = self.engine(["ERR VRAM needs an engine started with --vram-elastic\n"])
        with self.assertRaisesRegex(ValueError, "--vram-elastic"):
            e.vram(100)
        e = self.engine([None])
        with self.assertRaises(EngineDied):
            e.vram(100)

    def test_config_key(self):
        cfg = {"args": ["--max-context", "8192"]}
        self.assertEqual(engine_args(cfg), ["--max-context", "8192"])           # off unless asked
        self.assertEqual(engine_args({**cfg, "vram_elastic": True, "vram_segment_mib": 256}),
                         ["--max-context", "8192", "--vram-elastic", "--vram-segment-mib", "256"])
        self.assertEqual(engine_args({**cfg, "vram_elastic": "yes"}), ["--max-context", "8192"])
        # strata-poly has no such option and ends at one it does not know: its cache is resized as it is
        poly = {**cfg, "exe": "engine-poly/strata-poly.exe", "vram_elastic": True, "vram_segment_mib": 256}
        self.assertEqual(engine_args(poly), ["--max-context", "8192"])


class Route(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = VramEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read().decode())

    def test_resize_and_status(self):
        self.engine.loaded = True
        code, body = self.request("/v1/vram", {"reserve_mib": 4000})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["expert_cache_mib"], 2000)
        self.assertEqual(self.request("/v1/status")[1]["vram"]["expert_cache_mib"], 2000)
        code, body = self.request("/v1/vram", {"reserve_mib": None})   # back to the start's reserve
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.calls, [4000, None])

    def test_per_device_frees_one_card_only(self):
        self.engine.loaded = True
        code, body = self.request("/v1/vram", {"reserve_mib": 4096, "device": 1})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(self.engine.calls[-1], 4096)
        self.assertEqual(self.engine.devices[-1], 1)
        for bad in ({"reserve_mib": 4096, "device": -1}, {"reserve_mib": 4096, "device": True}, {"reserve_mib": 4096, "device": "cuda"}):
            self.assertEqual(self.request("/v1/vram", bad)[0], 400, bad)
        self.assertEqual(self.request("/v1/vram", {"device": 1})[0], 400)   # device without a reserve

    def test_bad_input_busy_and_foreign_pages(self):
        self.engine.loaded = True
        for bad in ({"reserve_mib": -1}, {"reserve_mib": "8 GiB"}, {"reserve_mib": True}, {"reserve_mib": 1.5}):
            self.assertEqual(self.request("/v1/vram", bad)[0], 400, bad)
        self.assertEqual(self.request("/v1/vram", {"reserve_mib": 1}, {"Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.request("/v1/vram", {"reserve_mib": 1}, {"Content-Type": "text/plain"})[0], 415)
        self.svc.vram_wait_s = 0.2
        with self.svc.fifo:                                   # a request is running
            self.assertEqual(self.request("/v1/vram", {"reserve_mib": 1})[0], 409)
        self.assertEqual(self.engine.calls, [])

    def test_an_engine_without_the_flag_says_so(self):
        self.engine.loaded, self.engine.elastic = True, False
        code, body = self.request("/v1/vram", {"reserve_mib": 3000})
        self.assertEqual(code, 400)
        self.assertIn("--vram-elastic", body["error"]["message"])

    def test_unloaded_keeps_the_reserve_for_the_next_load(self):
        code, body = self.request("/v1/vram", {"reserve_mib": 5000})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "not loaded")
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(self.request("/v1/load", {})[0], 200)
        self.assertEqual(self.engine.calls, [5000])


if __name__ == "__main__":
    unittest.main()
