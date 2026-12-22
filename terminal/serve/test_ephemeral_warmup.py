"""Unit tests for non-evicting ephemeral Layer-2 warm-ups, /v1/status capability flags, and fast-poll STOP."""
import contextlib
import io
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import models as registry  # noqa: E402
from serve import replicas as rp  # noqa: E402
from serve import server  # noqa: E402
from serve import split as sp  # noqa: E402
from serve.model_gate import ModelGate  # noqa: E402
from serve.test_models import Stopped, install as install_model  # noqa: E402
from serve.test_server import ByteTokenizer, CTX  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

FAKE_ENGINE = r'''import queue, sys, threading, time
from pathlib import Path

args = sys.argv[1:]
def arg_val(flag, default=""):
    return args[args.index(flag) + 1] if flag in args else default

info_line = arg_val("--info", "")
log_path = arg_val("--log", "")
started_path = arg_val("--started", "")
would_evict = "--would-evict" in args
slow_prefill = "--slow-prefill" in args

def record(msg):
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()

cmds, stop = queue.Queue(), threading.Event()
def reader():
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        record(line)
        if line == "STOP":
            stop.set()
        else:
            cmds.put(line)
    cmds.put("QUIT")

threading.Thread(target=reader, daemon=True).start()
if info_line:
    print("INFO " + info_line, flush=True)
print("READY 4096 stop", flush=True)

req_no = 0
while True:
    line = cmds.get()
    if line == "QUIT":
        break
    if not line.startswith("GEN "):
        continue
    req_no += 1
    stop.clear()
    parts = line.split()
    is_prefill = "prefill=1" in parts
    is_ephemeral = "ephemeral=1" in parts
    if would_evict and is_ephemeral:
        print("ERR ephemeral_would_evict", flush=True)
        continue
    if is_prefill:
        if slow_prefill:
            if started_path:
                Path(started_path).write_text(str(req_no), encoding="utf-8")
            got_stop = stop.wait(5.0)
            finish = "cancel" if got_stop else "stop"
            print(f"DONE 0 5 1 1 {finish} 0 0 0", flush=True)
        else:
            print("RESUME 0", flush=True)
            print("DONE 0 5 1 1 stop 0 0 0", flush=True)
        continue
    marker = 100 + req_no
    print(f"T {marker}", flush=True)
    print(f"T {marker}", flush=True)
    print("DONE 2 5 1 1 stop 0 0 0", flush=True)
'''


class _FastCancel:
    """Cancel event with `_fast_poll = True`, mirroring `Service.pin_prefix._CombinedCancel`."""

    _fast_poll = True

    def __init__(self):
        self._ev = threading.Event()

    def set(self):
        self._ev.set()

    def is_set(self) -> bool:
        return self._ev.is_set()


class EphemeralWarmupTests(unittest.TestCase):
    def _spawn_engine(self, *, info: str = "", extra_args: list[str] | None = None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_engine.py"
        script.write_text(FAKE_ENGINE, encoding="utf-8")
        log_file = Path(tmp.name) / "wire.log"
        started_file = Path(tmp.name) / "started.txt"
        cmd_args = ["--log", str(log_file), "--started", str(started_file)]
        if info:
            cmd_args += ["--info", info]
        if extra_args:
            cmd_args += list(extra_args)
        real_popen = server.subprocess.Popen
        with mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real_popen(
                [sys.executable, str(script), *cmd[1:]]
                if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "strata-poly"
                else cmd,
                **kw,
            ),
        ):
            eng = server.StrataEngine("strata-poly", cmd_args)
        self.addCleanup(eng.close)
        return eng, log_file, started_file

    def _start_http(self, eng):
        tok = ByteTokenizer()
        svc = server.Service(eng, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = server.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        return svc, base

    def _post(self, base: str, body: dict):
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def _post_sse(self, base: str, body: dict):
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            status = r.status
            raw = r.read().decode("utf-8")
        events = []
        for line in raw.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[6:]))
        return status, raw, events

    def _get(self, base: str, path: str):
        with urllib.request.urlopen(base + path, timeout=15) as r:
            return r.status, json.loads(r.read())

    def test_cache_pin_emits_ephemeral_when_advertised_and_omits_for_legacy(self):
        # 1. Engine advertising ephemeral_prefill=1 receives ephemeral=1 on resident="cache" warm-up.
        eng_new, log_new, _ = self._spawn_engine(
            info="all_cached=1 ephemeral_prefill=1 engine=0.1.66"
        )
        _, base_new = self._start_http(eng_new)
        st, body = self._post(base_new, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Room Layer-2 context for ephemeral warm-up."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st, 200, body)
        self.assertEqual(body["strata_pin"]["resident"], "cache")
        self.assertIs(body["strata_pin"]["skipped"], False)

        # Non-ephemeral prefill_only call on the same engine must NOT emit ephemeral=1.
        list(eng_new.generate([1, 2, 3, 4], 0, {}, threading.Event(), prefill_only=True, ephemeral=False))

        gen_lines_new = [ln for ln in log_new.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines_new), 2)
        self.assertIn(" prefill=1 ", gen_lines_new[0])
        self.assertIn(" ephemeral=1 ", gen_lines_new[0])
        self.assertIn(" prefill=1 ", gen_lines_new[1])
        self.assertNotIn("ephemeral=1", gen_lines_new[1])

        # 2. Legacy engine without ephemeral_prefill in INFO must NOT receive ephemeral=1.
        eng_old, log_old, _ = self._spawn_engine(info="all_cached=0 engine=0.1.65")
        _, base_old = self._start_http(eng_old)
        st_old, body_old = self._post(base_old, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Legacy engine cache warm-up."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st_old, 200, body_old)
        self.assertIs(body_old["strata_pin"]["skipped"], False)

        # Direct ephemeral=True call on legacy engine also omits ephemeral=1.
        list(eng_old.generate([1, 2, 3, 4], 0, {}, threading.Event(), prefill_only=True, ephemeral=True))

        gen_lines_old = [ln for ln in log_old.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines_old), 2)
        for ln in gen_lines_old:
            self.assertIn(" prefill=1 ", ln)
            self.assertNotIn("ephemeral=", ln)

    def test_ephemeral_would_evict_returns_http_200_skipped_and_keeps_engine_in_step(self):
        eng, log_file, _ = self._spawn_engine(
            info="all_cached=1 ephemeral_prefill=1 engine=0.1.66",
            extra_args=["--would-evict"],
        )
        svc, base = self._start_http(eng)

        # Non-streaming warm-up refused by engine -> HTTP 200 with skipped=True, reason="would_evict"
        # and no 300 ms _swallow_trailing_done stall.
        t0 = time.monotonic()
        st, body = self._post(base, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Warm-up that would evict a long dialog."}],
            "strata_pin": {"name": "room-l2", "resident": "cache"},
        })
        non_stream_elapsed_s = time.monotonic() - t0
        self.assertEqual(st, 200, body)
        self.assertLess(
            non_stream_elapsed_s,
            0.15,
            f"ERR ephemeral_would_evict stalled unexpectedly: {non_stream_elapsed_s:.3f}s",
        )
        self.assertEqual(body["choices"][0]["message"]["content"], "")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"], {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0},
        })
        self.assertEqual(body["strata_pin"]["resident"], "cache")
        self.assertIs(body["strata_pin"]["skipped"], True)
        self.assertEqual(body["strata_pin"]["reason"], "would_evict")
        self.assertEqual(body["strata_pin"]["tokens"], 0)
        self.assertEqual(body["strata_pin"]["preempted"], 0)
        self.assertFalse(svc._pin_lock.locked())
        self.assertFalse(svc.fifo.locked())

        # Streaming warm-up refused by engine -> HTTP 200 SSE with skipped=True, reason="would_evict".
        t1 = time.monotonic()
        st_s, raw_s, evs_s = self._post_sse(base, {
            "model": "x",
            "max_tokens": 1,
            "stream": True,
            "messages": [{"role": "system", "content": "Streaming warm-up that would evict."}],
            "strata_pin": {"name": "room-l2", "resident": "cache"},
        })
        stream_elapsed_s = time.monotonic() - t1
        self.assertEqual(st_s, 200)
        self.assertLess(
            stream_elapsed_s,
            0.15,
            f"Streaming ERR ephemeral_would_evict stalled unexpectedly: {stream_elapsed_s:.3f}s",
        )
        self.assertIn("data: [DONE]", raw_s)
        pin_ev = next(e["strata_pin"] for e in evs_s if e.get("strata_pin") is not None)
        self.assertIs(pin_ev["skipped"], True)
        self.assertEqual(pin_ev["reason"], "would_evict")
        self.assertFalse(svc._pin_lock.locked())
        self.assertFalse(svc.fifo.locked())

        # Subsequent normal generation still gets its own answer (engine stays in step).
        got = list(eng.generate([10, 20, 30], 4, {}, threading.Event()))
        self.assertEqual(got, [103, 103])
        gen_lines = [ln for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines), 3)
        self.assertIn(" ephemeral=1 ", gen_lines[0])
        self.assertIn(" ephemeral=1 ", gen_lines[1])
        self.assertNotIn("ephemeral=1", gen_lines[2])

    def test_v1_status_reports_all_cached_and_ephemeral_non_evicting(self):
        cases = [
            ("all_cached=1 ephemeral_prefill=1 ephemeral_transactional=1 engine=0.1.66", True, True, True),
            ("expert_slots=0 experts=0 all_cached=1 ephemeral_prefill=1 ephemeral_transactional=1 engine=0.1.66", True, True, True),
            ("all_cached=1 ephemeral_prefill=1 engine=0.1.66", True, True, False),
            ("all_cached=0 ephemeral_prefill=1 engine=0.1.66", False, True, False),
            ("all_cached=1 ephemeral_transactional=1 engine=0.1.66", True, False, False),
            ("all_cached=1 engine=0.1.65", True, False, False),
            ("engine=0.1.64", None, False, False),
        ]
        for info_str, want_cached, want_eph, want_tx in cases:
            with self.subTest(info=info_str):
                eng, _, _ = self._spawn_engine(info=info_str)
                _, base = self._start_http(eng)
                st, status = self._get(base, "/v1/status")
                self.assertEqual(st, 200)
                self.assertIs(status["all_cached"], want_cached)
                self.assertIs(status["ephemeral_non_evicting"], want_eph)
                self.assertIs(status["ephemeral_transactional"], want_tx)

        # Unloaded / missing info engine reports unknown all_cached as None and ephemeral flags as False.
        tok = ByteTokenizer()
        mock_eng = server.MockEngine(tok, "</think>ok", max_context=CTX)
        svc = server.Service(mock_eng, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"))
        status_none = svc.v1_status()
        self.assertIsNone(status_none["all_cached"])
        self.assertIs(status_none["ephemeral_non_evicting"], False)
        self.assertIs(status_none["ephemeral_transactional"], False)

        mock_eng.info = {}
        status_empty = svc.v1_status()
        self.assertIsNone(status_empty["all_cached"])
        self.assertIs(status_empty["ephemeral_non_evicting"], False)
        self.assertIs(status_empty["ephemeral_transactional"], False)

        for raw_val, want in (
            (None, None),
            (1, True),
            (True, True),
            ("1", True),
            (0, False),
            (False, False),
            ("0", False),
        ):
            with self.subTest(raw_all_cached=raw_val):
                mock_eng.info = {"all_cached": raw_val}
                self.assertIs(svc.v1_status()["all_cached"], want)

    def test_v1_status_wrapper_forwarding_info_without_ephemeral_generate_reports_false(self):
        tok = ByteTokenizer()

        # Wrapper like ReplicaPool / SplitEngine forwarding info={"ephemeral_prefill": 1, "ephemeral_transactional": 1, "all_cached": 1}
        # while its generate() does not accept prefill_only or ephemeral.
        class _WrapperNoPrefill(server.MockEngine):
            def __init__(self):
                super().__init__(tok, "</think>ok", max_context=CTX)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1, "ephemeral_transactional": 1}

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                return super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        # Wrapper accepting prefill_only but NOT ephemeral.
        class _WrapperPrefillOnly(server.MockEngine):
            def __init__(self):
                super().__init__(tok, "</think>ok", max_context=CTX)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1, "ephemeral_transactional": 1}

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                return super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        for cls in (_WrapperNoPrefill, _WrapperPrefillOnly):
            with self.subTest(wrapper=cls.__name__):
                _, base = self._start_http(cls())
                st, status = self._get(base, "/v1/status")
                self.assertEqual(st, 200)
                self.assertIs(status["all_cached"], True)
                self.assertIs(status["ephemeral_non_evicting"], False)
                self.assertIs(status["ephemeral_transactional"], False)

    def test_fast_poll_cancel_sends_stop_promptly_and_keeps_engine_in_step(self):
        eng, log_file, started_file = self._spawn_engine(
            info="all_cached=1 ephemeral_prefill=1 engine=0.1.66",
            extra_args=["--slow-prefill"],
        )
        cancel = _FastCancel()
        err: list[BaseException] = []

        def run_warm():
            try:
                for _ in eng.generate([1, 2, 3, 4], 0, {}, cancel, prefill_only=True, ephemeral=True):
                    pass
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                err.append(exc)

        t = threading.Thread(target=run_warm, daemon=True)
        t.start()
        deadline = time.monotonic() + 5.0
        while not started_file.exists() and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(started_file.exists(), "fake engine did not start slow prefill")

        t0 = time.monotonic()
        cancel.set()
        t.join(timeout=5.0)
        elapsed_s = time.monotonic() - t0

        self.assertFalse(t.is_alive(), "warm-up did not exit after cancel")
        self.assertEqual(err, [])
        # 15 ms fast-poll delivers STOP well under the 0.5 s normal poll interval.
        self.assertLess(elapsed_s, 0.25, f"fast-poll cancel took too long: {elapsed_s:.3f}s")

        wire_lines = log_file.read_text(encoding="utf-8").splitlines()
        self.assertIn("STOP", wire_lines)

        # Two following requests receive their own marker tokens (engine remains in lockstep).
        r2 = list(eng.generate([5, 6, 7], 4, {}, threading.Event()))
        r3 = list(eng.generate([8, 9, 10], 4, {}, threading.Event()))
        self.assertEqual(r2, [102, 102])
        self.assertEqual(r3, [103, 103])

    def test_cache_pin_preempted_race_when_flag_clears_during_gen_close(self):
        """Regression: if pin_preempt clears during gen.close() while last['finish']=='cancel'
        (or pin_preempt was observed during iteration), pin_prefix must return skipped=True/'preempted'."""
        tok = ByteTokenizer()

        class _PreemptRaceEngine(server.MockEngine):
            def __init__(self, svc_holder, mode):
                super().__init__(tok, "ok", max_context=CTX)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1}
                self._svc_holder = svc_holder
                self._mode = mode

            def generate(self, ids, max_new, sampling, cancel, embeddings=None,
                         prefill_only=False, ephemeral=False):
                svc = self._svc_holder[0]
                if self._mode == "cancel_finish":
                    # Engine noticed STOP and exited with finish="cancel", then preempt cleared before pin_prefix checks.
                    svc.pin_preempt.clear()
                    self.last = {"finish": "cancel", "reused": 0, "prompt_ms": 4.0}
                    return
                    yield  # pragma: no cover - make this a generator
                # Mode "preempt_cleared_on_close": pin_preempt is set while yielding, then cleared in gen.close().
                try:
                    svc.pin_preempt.set()
                    yield 1
                finally:
                    svc.pin_preempt.clear()
                    self.last = {"finish": "stop", "reused": 0, "prompt_ms": 4.0}

        for mode in ("cancel_finish", "preempt_cleared_on_close"):
            with self.subTest(mode=mode):
                holder: list = []
                eng = _PreemptRaceEngine(holder, mode)
                svc, base = self._start_http(eng)
                holder.append(svc)
                st, body = self._post(base, {
                    "model": "x",
                    "max_tokens": 1,
                    "messages": [{"role": "system", "content": "Layer-2 warm-up preempted mid-prefill."}],
                    "strata_pin": {"name": "room-l2-race", "resident": "cache", "prefill_only": True},
                })
                self.assertEqual(st, 200, body)
                self.assertIs(body["strata_pin"]["skipped"], True)
                self.assertEqual(body["strata_pin"]["reason"], "preempted")

    def _setup_switchable_server(self, *, hold_switch: threading.Event | None = None,
                                 switch_started: threading.Event | None = None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cfg_a = install_model(root, "model-a", "qwen35moe", "model-a.gguf")
        install_model(root, "model-b", "gemma4", "model-b.gguf")
        install_model(root, "model-gone", "gemma4", "model-gone.gguf")
        (root / "model-gone.gguf").unlink()
        registry._seen.clear()

        tok = ByteTokenizer()

        class _SwitchableEngine(Stopped):
            def __init__(self, say: str):
                super().__init__(tok, say)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1}
                self.last = {"reused": 0, "prompt_ms": 1.0}

            def generate(self, ids, max_new, sampling, cancel, embeddings=None,
                         prefill_only=False, ephemeral=False):
                if prefill_only:
                    return
                yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        first = _SwitchableEngine("</think>from-a")
        svc = server.Service(first, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"),
                             model_name="model-a")
        svc.config_path = str(cfg_a)
        svc.models_root = root
        svc.switch_on_request = True
        started: list[str] = []

        def fake_start_model(cfg, t, lazy=False):
            started.append(cfg["model_name"])
            if switch_started is not None:
                switch_started.set()
            if hold_switch is not None:
                hold_switch.wait(5.0)
            return _SwitchableEngine(f"</think>from-{cfg['model_name']}"), None, {}, None, []

        p_tok = mock.patch.object(server, "load_tokenizer", lambda p: tok)
        p_start = mock.patch.object(server, "start_model", fake_start_model)
        p_tok.start()
        p_start.start()
        self.addCleanup(p_tok.stop)
        self.addCleanup(p_start.stop)

        httpd = server.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        return svc, first, base, started

    def test_switch_on_request_ephemeral_warmup_for_other_model_skips_without_switching(self):
        svc, first, base, started = self._setup_switchable_server()

        # Non-streaming ephemeral warmup naming unloaded installed model-b -> skipped model_not_loaded, no switch.
        st, body = self._post(base, {
            "model": "model-b",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Warmup for another installed model."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st, 200, body)
        self.assertIs(body["strata_pin"]["skipped"], True)
        self.assertEqual(body["strata_pin"]["reason"], "model_not_loaded")
        self.assertEqual(body["strata_pin"]["resident"], "cache")
        self.assertEqual(body["usage"], {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0},
        })
        self.assertEqual(svc.model, "model-a")
        self.assertTrue(first.running)
        self.assertEqual(first.stops, 0)
        self.assertEqual(started, [])

        # Streaming ephemeral warmup naming model-b -> SSE 200 skipped model_not_loaded, no switch.
        st_s, raw_s, evs_s = self._post_sse(base, {
            "model": "model-b",
            "max_tokens": 1,
            "stream": True,
            "messages": [{"role": "system", "content": "Streaming warmup for another installed model."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st_s, 200)
        self.assertIn("data: [DONE]", raw_s)
        pin_ev = next(e["strata_pin"] for e in evs_s if e.get("strata_pin") is not None)
        self.assertIs(pin_ev["skipped"], True)
        self.assertEqual(pin_ev["reason"], "model_not_loaded")
        self.assertEqual(svc.model, "model-a")
        self.assertTrue(first.running)
        self.assertEqual(first.stops, 0)
        self.assertEqual(started, [])

        # Unavailable installed model (requested_model raises ValueError) -> skipped model_not_loaded, no switch.
        st_g, body_g = self._post(base, {
            "model": "model-gone",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Warmup for unavailable model."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st_g, 200, body_g)
        self.assertIs(body_g["strata_pin"]["skipped"], True)
        self.assertEqual(body_g["strata_pin"]["reason"], "model_not_loaded")
        self.assertEqual(svc.model, "model-a")
        self.assertEqual(started, [])

        # Invalid strata_pin payload naming model-b returns HTTP 400 immediately without switching models.
        st_bad, _ = self._post(base, {
            "model": "model-b",
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "bad pin"}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": False},
        })
        self.assertEqual(st_bad, 400)
        self.assertEqual(svc.model, "model-a")
        self.assertEqual(first.stops, 0)
        self.assertEqual(started, [])

    def test_model_gate_busy_and_switching_skips_ephemeral_warmup_immediately(self):
        # Unit-check ModelGate.try_use_current directly.
        loaded = ["a"]
        gate = ModelGate(lambda: loaded[0])
        with gate.try_use_current("a") as ok:
            self.assertTrue(ok)
            self.assertEqual(gate.users, 1)
        self.assertEqual(gate.users, 0)
        with gate.try_use_current("b") as ok:
            self.assertFalse(ok)
            self.assertEqual(gate.users, 0)
        with gate.try_use_current(ModelGate.ANY) as ok:
            self.assertTrue(ok)
            self.assertEqual(gate.users, 1)
        self.assertEqual(gate.users, 0)

        # HTTP integration: both queued switch AND active switch must return skipped="busy" immediately.
        hold_switch = threading.Event()
        switch_started = threading.Event()
        svc, first, base, started = self._setup_switchable_server(
            hold_switch=hold_switch, switch_started=switch_started,
        )

        # Hold a lease on model-a so a real model-b request queues behind it in ModelGate._queue.
        lease_ready = threading.Event()
        release_lease = threading.Event()

        def hold_a_lease():
            with svc.use_model("model-a"):
                lease_ready.set()
                release_lease.wait(5.0)

        t_hold = threading.Thread(target=hold_a_lease, daemon=True)
        t_hold.start()
        self.assertTrue(lease_ready.wait(5.0))

        switch_result: dict = {}

        def run_real_switch():
            st, body = self._post(base, {
                "model": "model-b",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "switch to model-b"}],
            })
            switch_result["status"] = st
            switch_result["body"] = body

        t_switch = threading.Thread(target=run_real_switch, daemon=True)
        t_switch.start()
        deadline = time.monotonic() + 5.0
        while not svc.gate._queue and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(svc.gate._queue, "real model-b switch did not enqueue in ModelGate")

        # 1. Queued switch: ephemeral warmup for active model-a returns skipped="busy" immediately.
        t0 = time.monotonic()
        st_q, body_q = self._post(base, {
            "model": "model-a",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Warmup while switch is queued."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertEqual(st_q, 200, body_q)
        self.assertIs(body_q["strata_pin"]["skipped"], True)
        self.assertEqual(body_q["strata_pin"]["reason"], "busy")
        self.assertEqual(started, [])

        # Release model-a lease so the real switch becomes active (and blocks inside start_model).
        release_lease.set()
        t_hold.join(timeout=5.0)
        self.assertTrue(switch_started.wait(5.0), "model-b switch did not become active")
        self.assertIsNotNone(svc.gate.switching)

        # 2. Active switch: non-streaming & streaming ephemeral warmups return skipped="busy" immediately.
        t1 = time.monotonic()
        st_a, body_a = self._post(base, {
            "model": "model-a",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Warmup while switch is active."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertLess(time.monotonic() - t1, 0.5)
        self.assertEqual(st_a, 200, body_a)
        self.assertIs(body_a["strata_pin"]["skipped"], True)
        self.assertEqual(body_a["strata_pin"]["reason"], "busy")

        t2 = time.monotonic()
        st_as, raw_as, evs_as = self._post_sse(base, {
            "model": "model-a",
            "max_tokens": 1,
            "stream": True,
            "messages": [{"role": "system", "content": "Streaming warmup while switch is active."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertLess(time.monotonic() - t2, 0.5)
        self.assertEqual(st_as, 200)
        self.assertIn("data: [DONE]", raw_as)
        pin_as = next(e["strata_pin"] for e in evs_as if e.get("strata_pin") is not None)
        self.assertIs(pin_as["skipped"], True)
        self.assertEqual(pin_as["reason"], "busy")

        # Let the switch complete and verify it succeeded cleanly without delay or stuck leases.
        hold_switch.set()
        t_switch.join(timeout=5.0)
        self.assertFalse(t_switch.is_alive())
        self.assertEqual(switch_result.get("status"), 200, switch_result)
        self.assertEqual(svc.model, "model-b")
        self.assertEqual(svc.gate.users, 0)
        self.assertIsNone(svc.gate.switching)
        self.assertEqual(started, ["model-b"])

    def test_replica_and_split_engines_report_unsupported_without_type_error(self):
        tok = ByteTokenizer()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        class _MockWorker(server.MockEngine):
            def __init__(self):
                super().__init__(tok, "</think>ok", max_context=CTX)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1, "ephemeral_transactional": 1}
                self.last = {"reused": 0, "prompt_ms": 1.0}
                self.batch = 0
                self.waiting = 0
                self.unloaded = False
                self.starting = False
                self.known_ctx = CTX

            def alive(self) -> bool:
                return True

        replica_eng = rp.ReplicaEngine([_MockWorker(), _MockWorker()])
        split_eng = sp.SplitEngine(_MockWorker(), _MockWorker(), work_dir=tmp.name)

        for label, eng in (("ReplicaEngine", replica_eng), ("SplitEngine", split_eng)):
            with self.subTest(engine=label):
                svc, base = self._start_http(eng)

                # /v1/status must report ephemeral flags False even when workers advertise ephemeral_prefill=1 and ephemeral_transactional=1.
                st_info, status = self._get(base, "/v1/status")
                self.assertEqual(st_info, 200)
                self.assertIs(status["all_cached"], True)
                self.assertIs(status["ephemeral_non_evicting"], False)
                self.assertIs(status["ephemeral_transactional"], False)

                # Direct pin_prefix(resident="cache") skips cleanly with reason="unsupported" (no TypeError).
                direct = svc.pin_prefix("room-l2", [1, 2, 3, 4], resident="cache")
                self.assertIs(direct["skipped"], True)
                self.assertEqual(direct["reason"], "unsupported")
                self.assertFalse(svc._pin_lock.locked())
                self.assertFalse(svc.fifo.locked())

                # Non-streaming HTTP handler returns HTTP 200 skipped=True, reason="unsupported".
                st, body = self._post(base, {
                    "model": "x",
                    "max_tokens": 1,
                    "messages": [{"role": "system", "content": f"Warmup on {label}."}],
                    "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
                })
                self.assertEqual(st, 200, body)
                self.assertIs(body["strata_pin"]["skipped"], True)
                self.assertEqual(body["strata_pin"]["reason"], "unsupported")
                self.assertEqual(body["usage"], {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "prompt_tokens_details": {"cached_tokens": 0},
                })
                self.assertFalse(svc._pin_lock.locked())
                self.assertFalse(svc.fifo.locked())

                # Streaming HTTP handler returns HTTP 200 SSE skipped=True, reason="unsupported".
                st_s, raw_s, evs_s = self._post_sse(base, {
                    "model": "x",
                    "max_tokens": 1,
                    "stream": True,
                    "messages": [{"role": "system", "content": f"Streaming warmup on {label}."}],
                    "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
                })
                self.assertEqual(st_s, 200)
                self.assertIn("data: [DONE]", raw_s)
                pin_ev = next(e["strata_pin"] for e in evs_s if e.get("strata_pin") is not None)
                self.assertIs(pin_ev["skipped"], True)
                self.assertEqual(pin_ev["reason"], "unsupported")
                self.assertFalse(svc._pin_lock.locked())
                self.assertFalse(svc.fifo.locked())

    def test_pin_prefix_cache_preempt_clear_before_close_and_cancel_finish_return_preempted(self):
        tok = ByteTokenizer()

        # Case 1: pin_preempt triggers loop break and clears BEFORE gen.close() returns (warm_cancel never polled).
        eng1 = server.MockEngine(tok, "</think>ok", max_context=CTX)
        eng1.alive = lambda: True
        eng1.last = {"finish": "stop", "reused": 0, "prompt_ms": 1.0}
        svc1 = server.Service(eng1, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"))

        def gen_clears_on_close(ids, max_new, sampling, cancel, embeddings=None, prefill_only=False, ephemeral=False):
            try:
                svc1.pin_preempt.set()
                yield 0
            finally:
                svc1.pin_preempt.clear()

        eng1.generate = gen_clears_on_close
        res1 = svc1.pin_prefix("room-race", [1, 2, 3, 4], resident="cache")
        self.assertIs(res1["skipped"], True)
        self.assertEqual(res1["reason"], "preempted")
        self.assertEqual(res1["preempted"], 1)
        self.assertFalse(svc1._pin_lock.locked())
        self.assertFalse(svc1.fifo.locked())

        # Case 2: engine reports finish="cancel" or incomplete prefill (reused + prompt_read != len(prefix_ids))
        # without pin_preempt staying set.
        for last_state in (
            {"finish": "cancel", "reused": 0, "prompt_ms": 1.0},
            {"finish": "stop", "reused": 1, "prompt_read": 1, "prompt_ms": 1.0},
        ):
            with self.subTest(last=last_state):
                eng2 = server.MockEngine(tok, "</think>ok", max_context=CTX)
                eng2.alive = lambda: True
                eng2.last = dict(last_state)
                svc2 = server.Service(eng2, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"))

                def gen_cancelled(ids, max_new, sampling, cancel, embeddings=None, prefill_only=False, ephemeral=False):
                    return
                    yield  # pragma: no cover

                eng2.generate = gen_cancelled
                res2 = svc2.pin_prefix("room-cancel", [1, 2, 3, 4], resident="cache")
                self.assertIs(res2["skipped"], True)
                self.assertEqual(res2["reason"], "preempted")
                self.assertEqual(res2["preempted"], 1)
                self.assertFalse(svc2._pin_lock.locked())
                self.assertFalse(svc2.fifo.locked())

    def test_switch_on_request_ephemeral_skip_bypasses_cross_model_logit_bias_validation(self):
        svc, first, base, started = self._setup_switchable_server()
        # Simulate Model A having a tiny vocabulary (100 tokens) while Model B client sends logit_bias for token 99999.
        svc.tok.tokens = [f"t{i}" for i in range(100)]

        st, body = self._post(base, {
            "model": "model-b",
            "max_tokens": 1,
            "logit_bias": {"99999": 1.0},
            "messages": [{"role": "system", "content": "Cross-model warmup with Model B logit_bias."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st, 200, body)
        self.assertIs(body["strata_pin"]["skipped"], True)
        self.assertEqual(body["strata_pin"]["reason"], "model_not_loaded")
        self.assertEqual(body["model"], "model-b")
        self.assertEqual(svc.model, "model-a")
        self.assertEqual(first.stops, 0)
        self.assertEqual(started, [])

        st_s, raw_s, evs_s = self._post_sse(base, {
            "model": "model-b",
            "max_tokens": 1,
            "stream": True,
            "logit_bias": {"99999": 1.0},
            "messages": [{"role": "system", "content": "Streaming cross-model warmup with Model B logit_bias."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st_s, 200)
        self.assertIn("data: [DONE]", raw_s)
        pin_ev = next(e["strata_pin"] for e in evs_s if e.get("strata_pin") is not None)
        self.assertIs(pin_ev["skipped"], True)
        self.assertEqual(pin_ev["reason"], "model_not_loaded")
        self.assertEqual(started, [])

    def test_replica_engine_with_busy_batch_slot_returns_unsupported_not_busy(self):
        tok = ByteTokenizer()

        class _BusyBatchWorker(server.MockEngine):
            def __init__(self):
                super().__init__(tok, "</think>ok", max_context=CTX)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1}
                self.last = {"reused": 0, "prompt_ms": 1.0}
                self.batch = 1
                self.slot_busy = [True]
                self.waiting = 0
                self.unloaded = False
                self.starting = False
                self.known_ctx = CTX

            def alive(self) -> bool:
                return True

        replica_eng = rp.ReplicaEngine([_BusyBatchWorker(), _BusyBatchWorker()])
        svc, base = self._start_http(replica_eng)

        direct = svc.pin_prefix("room-l2", [1, 2, 3, 4], resident="cache")
        self.assertIs(direct["skipped"], True)
        self.assertEqual(direct["reason"], "unsupported")
        self.assertFalse(svc._pin_lock.locked())
        self.assertFalse(svc.fifo.locked())

        st, body = self._post(base, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Warmup on busy ReplicaEngine."}],
            "strata_pin": {"name": "room-l2", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st, 200, body)
        self.assertIs(body["strata_pin"]["skipped"], True)
        self.assertEqual(body["strata_pin"]["reason"], "unsupported")
        self.assertFalse(svc._pin_lock.locked())
        self.assertFalse(svc.fifo.locked())

    def test_inflight_ephemeral_warmup_preempted_by_waiting_model_gate_switch(self):
        svc, first, base, started = self._setup_switchable_server()
        prefill_started = threading.Event()
        prefill_canceled = threading.Event()

        def slow_prefill_generate(ids, max_new, sampling, cancel, embeddings=None,
                                  prefill_only=False, ephemeral=False):
            if prefill_only:
                prefill_started.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if cancel is not None and cancel.is_set():
                        prefill_canceled.set()
                        first.last = {"finish": "cancel", "reused": 0, "prompt_ms": 2.0}
                        return
                    time.sleep(0.005)
                first.last = {"finish": "stop", "reused": 0, "prompt_ms": 5000.0}
                return
                yield  # pragma: no cover - make this a generator
            yield from Stopped.generate(first, ids, max_new, sampling, cancel, embeddings=embeddings)

        first.generate = slow_prefill_generate

        warm_result: dict = {}

        def run_warmup():
            st, body = self._post(base, {
                "model": "model-a",
                "max_tokens": 1,
                "messages": [{"role": "system", "content": "Long Layer-2 warm-up on model-a."}],
                "strata_pin": {"name": "room-l2-switch", "resident": "cache", "prefill_only": True},
            })
            warm_result["status"] = st
            warm_result["body"] = body

        t_warm = threading.Thread(target=run_warmup, daemon=True)
        t_warm.start()
        self.assertTrue(prefill_started.wait(5.0), "ephemeral warmup did not enter prefill")
        self.assertEqual(svc.gate.users, 1)
        self.assertFalse(svc.pin_preempt.is_set())

        # Real interactive request for model-b queues in ModelGate without ever setting pin_preempt.
        t0 = time.monotonic()
        st_b, body_b = self._post(base, {
            "model": "model-b",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "Interactive switch to model-b"}],
        })
        elapsed_s = time.monotonic() - t0
        t_warm.join(timeout=5.0)

        self.assertFalse(t_warm.is_alive())
        self.assertTrue(prefill_canceled.is_set(), "waiting ModelGate switch did not preempt in-flight warmup")
        self.assertLess(elapsed_s, 1.5, f"switch waited on warmup prefill ({elapsed_s:.3f}s)")
        self.assertEqual(warm_result.get("status"), 200, warm_result)
        self.assertIs(warm_result["body"]["strata_pin"]["skipped"], True)
        self.assertEqual(warm_result["body"]["strata_pin"]["reason"], "preempted")
        self.assertEqual(st_b, 200, body_b)
        self.assertEqual(svc.model, "model-b")
        self.assertEqual(started, ["model-b"])
        self.assertEqual(svc.gate.users, 0)
        self.assertFalse(svc.gate.has_waiting_switch)

    def test_try_use_loaded_model_releases_gate_lease_before_yielding_skip(self):
        tok = ByteTokenizer()

        # Case 1: max_context == 0 and known_ctx == 0 triggers post-acquire "busy" skip.
        eng_zero_ctx = server.MockEngine(tok, "</think>ok", max_context=0)
        eng_zero_ctx.alive = lambda: True
        eng_zero_ctx.known_ctx = 0
        svc1 = server.Service(eng_zero_ctx, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"),
                              model_name="loaded-model")
        with svc1.try_use_loaded_model(None) as (ok, reason):
            self.assertFalse(ok)
            self.assertEqual(reason, "busy")
            self.assertEqual(svc1.gate.users, 0, "ModelGate lease must be released before yielding skip")
        self.assertEqual(svc1.gate.users, 0)

        # Case 2: engine unloads between pre-check and post-acquire check -> "unloaded" skip with users == 0.
        eng_race = server.MockEngine(tok, "</think>ok", max_context=CTX)
        eng_race.alive = lambda: True
        svc2 = server.Service(eng_race, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"),
                              model_name="loaded-model")
        loaded_calls = [0]

        def flaky_loaded():
            loaded_calls[0] += 1
            return loaded_calls[0] == 1

        svc2.loaded = flaky_loaded
        with svc2.try_use_loaded_model(None) as (ok, reason):
            self.assertFalse(ok)
            self.assertEqual(reason, "unloaded")
            self.assertEqual(svc2.gate.users, 0, "ModelGate lease must be released before yielding unloaded skip")
        self.assertEqual(svc2.gate.users, 0)

        # HTTP check for Nit 1: when req omits "model" on an ephemeral skip, response falls back to svc.model.
        httpd = server.serve(svc1, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        st, body = self._post(base, {
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Warmup with omitted model name."}],
            "strata_pin": {"name": "room-l2-empty-model", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st, 200, body)
        self.assertIs(body["strata_pin"]["skipped"], True)
        self.assertEqual(body["strata_pin"]["reason"], "busy")
        self.assertEqual(body["model"], "loaded-model")
        self.assertEqual(svc1.gate.users, 0)

    def test_cache_pin_client_disconnect_records_disconnected_without_500(self):
        tok = ByteTokenizer()
        eng = server.MockEngine(tok, "</think>ok", max_context=CTX)
        eng.alive = lambda: True
        eng.info = {"all_cached": 1, "ephemeral_prefill": 1}
        prefill_started = threading.Event()
        prefill_canceled = threading.Event()

        def slow_prefill(ids, max_new, sampling, cancel, embeddings=None,
                         prefill_only=False, ephemeral=False):
            if prefill_only:
                prefill_started.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if cancel is not None and cancel.is_set():
                        prefill_canceled.set()
                        eng.last = {"finish": "cancel", "reused": 0, "prompt_ms": 2.0}
                        return
                    time.sleep(0.005)
                eng.last = {"finish": "stop", "reused": 0, "prompt_ms": 5000.0}
                return
                yield  # pragma: no cover - make this a generator
            yield from server.MockEngine.generate(eng, ids, max_new, sampling, cancel, embeddings=embeddings)

        eng.generate = slow_prefill
        svc = server.Service(eng, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.api_monitor = True

        queue_cancelled_seen = threading.Event()
        real_pin_prefix = svc.pin_prefix

        def spy_pin_prefix(*args, **kwargs):
            try:
                return real_pin_prefix(*args, **kwargs)
            except server.QueueCancelled:
                queue_cancelled_seen.set()
                raise

        svc.pin_prefix = spy_pin_prefix

        httpd = server.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]

        payload = json.dumps({
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Layer-2 warm-up that disconnects mid-prefill."}],
            "strata_pin": {"name": "room-l2-disconnect", "resident": "cache", "prefill_only": True},
        }).encode("utf-8")
        raw_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\n".encode("ascii")
            + b"Connection: close\r\n\r\n"
            + payload
        )

        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            try:
                sock.sendall(raw_req)
                self.assertTrue(prefill_started.wait(5.0), "ephemeral warmup did not enter prefill")
            finally:
                sock.close()

            deadline = time.monotonic() + 5.0
            record = None
            while time.monotonic() < deadline:
                recs = svc.request_records()
                if recs and recs[0].get("finished_at") is not None:
                    record = recs[0]
                    break
                time.sleep(0.01)

        out = stdout_buf.getvalue()
        self.assertTrue(prefill_canceled.is_set(), "disconnect did not cancel in-flight warmup")
        self.assertTrue(queue_cancelled_seen.is_set(), "pin_prefix did not raise QueueCancelled on disconnect")
        self.assertIsNotNone(record, "request record did not finish after disconnect")
        self.assertNotIn("500 internal error", out)
        self.assertNotIn("QueueCancelled", out)
        self.assertEqual(record.get("outcome"), "disconnected")
        self.assertEqual(record.get("state"), "disconnected")
        self.assertIsNone(record.get("error"))
        self.assertFalse(svc._pin_lock.locked())
        self.assertFalse(svc.fifo.locked())
        self.assertEqual(svc.gate.users, 0)

    def test_resolve_pin_prefix_matched_anchor_raises_when_template_rejects_system_only(self):
        tok = ByteTokenizer()
        eng = server.MockEngine(tok, "</think>ok", max_context=CTX)
        eng.alive = lambda: True
        svc = server.Service(eng, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"))
        anchor = "<!-- PIN_END -->"

        # String-content and list-part system messages with a matched anchor must raise ValueError
        # instead of silently falling back to full system prefix (which would pin dynamic content).
        msg_variants = [
            (
                "string_content",
                [
                    {"role": "system", "content": f"Static rules.{anchor}Dynamic per-turn state."},
                    {"role": "user", "content": "hello"},
                ],
            ),
            (
                "list_content",
                [
                    {"role": "system", "content": [
                        {"type": "text", "text": f"Static rules.{anchor}Dynamic per-turn state."},
                    ]},
                    {"role": "user", "content": "hello"},
                ],
            ),
        ]
        for label, messages in msg_variants:
            with self.subTest(variant=label):
                ids = svc.encode_prompt(messages, None, {})
                with mock.patch.object(svc, "_head_prefix_ids",
                                       side_effect=ValueError("No user query found in messages.")), \
                     mock.patch.object(svc, "_system_turn_end",
                                       side_effect=AssertionError("must not widen past matched anchor")):
                    with self.assertRaisesRegex(
                        ValueError,
                        "strata_pin.anchor matched but chat template rejected system-only prefix split",
                    ):
                        svc.resolve_pin_prefix(messages, None, {}, ids, anchor=anchor)

        # Unmatched anchor still warns and falls back to full system prefix (_system_turn_end).
        messages_unmatched = [
            {"role": "system", "content": "Static system rules without anchor."},
            {"role": "user", "content": "hello"},
        ]
        ids_unmatched = svc.encode_prompt(messages_unmatched, None, {})
        expected_end = svc._system_turn_end(ids_unmatched)
        self.assertIsNotNone(expected_end)
        with mock.patch.object(svc, "_head_prefix_ids",
                               side_effect=ValueError("No user query found in messages.")):
            prefix_ids = svc.resolve_pin_prefix(
                messages_unmatched, None, {}, ids_unmatched, anchor="<!-- NOT_PRESENT -->",
            )
        self.assertEqual(prefix_ids, list(ids_unmatched[:expected_end]))

        # HTTP check: matched anchor with system-only rejection surfaces as HTTP 400 (not silent widening).
        _, base = self._start_http(eng)
        with mock.patch.object(server.Service, "_head_prefix_ids",
                               side_effect=ValueError("No user query found in messages.")):
            st, body = self._post(base, {
                "model": "x",
                "max_tokens": 1,
                "messages": [
                    {"role": "system", "content": f"Static rules.{anchor}Dynamic per-turn state."},
                    {"role": "user", "content": "hello"},
                ],
                "strata_pin": {"name": "room-l2-anchor", "resident": "cache", "prefill_only": True, "anchor": anchor},
            })
        self.assertEqual(st, 400, body)
        self.assertIn("strata_pin.anchor matched but chat template rejected system-only prefix split",
                      body["error"]["message"])

    def test_ephemeral_transactional_mixed_version_and_unloaded_matrix(self):
        # 1. poly.16-style binary (ephemeral_prefill=1 only) + new server ->
        #    ephemeral_non_evicting=True, ephemeral_transactional=False.
        eng_p16, _, _ = self._spawn_engine(
            info="context=4096 expert_slots=128 experts=128 all_cached=1 grammar=1 grammar_tool=1 "
                 "stage_fit=1 moe_agg=1 ephemeral_prefill=1 engine=0.1.66"
        )
        self.assertEqual(eng_p16.info.get("ephemeral_prefill"), 1)
        self.assertNotIn("ephemeral_transactional", eng_p16.info)
        _, base_p16 = self._start_http(eng_p16)
        st16, status16 = self._get(base_p16, "/v1/status")
        self.assertEqual(st16, 200)
        self.assertIs(status16["loaded"], True)
        self.assertIs(status16["ephemeral_non_evicting"], True)
        self.assertIs(status16["ephemeral_transactional"], False)

        # 2. poly.17-style binary (ephemeral_prefill=1 ephemeral_transactional=1) + new server ->
        #    both INFO fields parsed as int(1), ephemeral_non_evicting=True, ephemeral_transactional=True.
        eng_p17, log_p17, _ = self._spawn_engine(
            info="context=4096 expert_slots=128 experts=128 all_cached=1 grammar=1 grammar_tool=1 "
                 "stage_fit=1 moe_agg=1 ephemeral_prefill=1 ephemeral_transactional=1 engine=0.1.66"
        )
        self.assertEqual(eng_p17.info.get("ephemeral_prefill"), 1)
        self.assertEqual(eng_p17.info.get("ephemeral_transactional"), 1)
        svc_p17, base_p17 = self._start_http(eng_p17)
        st17, status17 = self._get(base_p17, "/v1/status")
        self.assertEqual(st17, 200)
        self.assertIs(status17["loaded"], True)
        self.assertIs(status17["ephemeral_non_evicting"], True)
        self.assertIs(status17["ephemeral_transactional"], True)

        # Warm-up on the poly.17-style binary still emits prefill=1 ephemeral=1 cleanly.
        st_warm, body_warm = self._post(base_p17, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "poly.17 transactional warmup."}],
            "strata_pin": {"name": "room-l2-p17", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st_warm, 200, body_warm)
        self.assertIs(body_warm["strata_pin"]["skipped"], False)
        gen_lines = [ln for ln in log_p17.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_lines), 1)
        self.assertIn(" prefill=1 ", gen_lines[0])
        self.assertIn(" ephemeral=1 ", gen_lines[0])

        # 3. Unloading a previously loaded poly.17 engine must flip ephemeral_transactional to False
        #    (even though StrataEngine retains its parsed info dict across unload).
        eng_p17.unload()
        self.assertEqual(eng_p17.info.get("ephemeral_transactional"), 1)
        st_unloaded, status_unloaded = self._get(base_p17, "/v1/status")
        self.assertEqual(st_unloaded, 200)
        self.assertIs(status_unloaded["loaded"], False)
        self.assertIs(status_unloaded["ephemeral_non_evicting"], False)
        self.assertIs(status_unloaded["ephemeral_transactional"], False)

        # 4. Lazy-unloaded StrataEngine (never spawned) also reports ephemeral_transactional=False.
        eng_lazy = server.StrataEngine("strata-poly", [], lazy=True)
        self.addCleanup(eng_lazy.close)
        _, base_lazy = self._start_http(eng_lazy)
        st_lazy, status_lazy = self._get(base_lazy, "/v1/status")
        self.assertEqual(st_lazy, 200)
        self.assertIs(status_lazy["loaded"], False)
        self.assertIs(status_lazy["ephemeral_non_evicting"], False)
        self.assertIs(status_lazy["ephemeral_transactional"], False)

        # 5. Unloaded MockEngine carrying ephemeral_transactional=1 reports False.
        tok = ByteTokenizer()
        mock_unloaded = server.MockEngine(tok, "</think>ok", max_context=CTX)
        mock_unloaded.info = {"all_cached": 1, "ephemeral_prefill": 1, "ephemeral_transactional": 1}
        mock_unloaded.alive = lambda: False
        svc_mock_unloaded = server.Service(
            mock_unloaded, tok, server.ChatTemplate(ROOT / "serve/chat_template.jinja"),
        )
        st_mu = svc_mock_unloaded.v1_status()
        self.assertIs(st_mu["loaded"], False)
        self.assertIs(st_mu["ephemeral_non_evicting"], False)
        self.assertIs(st_mu["ephemeral_transactional"], False)

        # 6. Mixed contract: new poly.17 binary + old poly.16 server behavior:
        #    an old server parses the poly.17 INFO line without error (retaining ephemeral_prefill=1
        #    and ignoring unknown ephemeral_transactional=1) and omits "ephemeral_transactional"
        #    from /v1/status so callers checking status.get("ephemeral_transactional") is True fail closed.
        poly16_status_view = {k: v for k, v in status17.items() if k != "ephemeral_transactional"}
        self.assertIs(poly16_status_view["ephemeral_non_evicting"], True)
        self.assertIs(poly16_status_view.get("ephemeral_transactional") is True, False)
        self.assertIs(status16.get("ephemeral_transactional") is True, False)
        self.assertIs(status17.get("ephemeral_transactional") is True, True)

    def test_parse_strata_pin_require_transactional_validation(self):
        # Accepted shapes: omitted and None preserve the 4-key dict; True/False preserved explicitly.
        self.assertEqual(
            server.parse_strata_pin({"strata_pin": {"name": "room-l2", "resident": "cache"}}),
            {"name": "room-l2", "prefill_only": True, "resident": "cache", "anchor": None},
        )
        self.assertEqual(
            server.parse_strata_pin({
                "strata_pin": {"name": "room-l2", "resident": "cache", "require_transactional": None},
            }),
            {"name": "room-l2", "prefill_only": True, "resident": "cache", "anchor": None},
        )
        self.assertEqual(
            server.parse_strata_pin({
                "strata_pin": {"name": "room-l2", "resident": "cache", "require_transactional": True},
            }),
            {
                "name": "room-l2",
                "prefill_only": True,
                "resident": "cache",
                "anchor": None,
                "require_transactional": True,
            },
        )
        self.assertEqual(
            server.parse_strata_pin({
                "strata_pin": {"name": "room-l2", "resident": "cache", "require_transactional": False},
            }),
            {
                "name": "room-l2",
                "prefill_only": True,
                "resident": "cache",
                "anchor": None,
                "require_transactional": False,
            },
        )
        for non_cache in ("ram", "disk"):
            self.assertEqual(
                server.parse_strata_pin({
                    "strata_pin": {"name": "keep", "resident": non_cache, "require_transactional": False},
                }),
                {
                    "name": "keep",
                    "prefill_only": None,
                    "resident": non_cache,
                    "anchor": None,
                    "require_transactional": False,
                },
            )

        # Rejected non-bool values.
        for bad_val in ("yes", 1, 0, ["true"]):
            with self.subTest(bad_val=bad_val):
                with self.assertRaisesRegex(ValueError, "strata_pin.require_transactional must be true or false"):
                    server.parse_strata_pin({
                        "strata_pin": {"name": "room-l2", "resident": "cache", "require_transactional": bad_val},
                    })

        # Rejected when require_transactional=True with non-cache residents.
        for bad_resident in ("ram", "disk", "spill"):
            with self.subTest(bad_resident=bad_resident):
                with self.assertRaisesRegex(ValueError, 'strata_pin.require_transactional requires resident="cache"'):
                    server.parse_strata_pin({
                        "strata_pin": {
                            "name": "keep",
                            "resident": bad_resident,
                            "require_transactional": True,
                        },
                    })

        # HTTP handler surfaces validation errors as HTTP 400 before touching the engine.
        tok = ByteTokenizer()
        eng = server.MockEngine(tok, "</think>ok", max_context=CTX)
        eng.alive = lambda: True
        _, base = self._start_http(eng)
        for bad_pin in (
            {"name": "room-l2", "resident": "cache", "require_transactional": "yes"},
            {"name": "room-l2", "resident": "cache", "require_transactional": 1},
            {"name": "keep", "resident": "ram", "require_transactional": True},
            {"name": "keep", "resident": "disk", "require_transactional": True},
        ):
            with self.subTest(http_bad_pin=bad_pin):
                st, body = self._post(base, {
                    "model": "x",
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "invalid pin"}],
                    "strata_pin": bad_pin,
                })
                self.assertEqual(st, 400, body)

    def test_restart_downgrade_clears_stale_capability_flags_and_blocks_gen(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_engine.py"
        script.write_text(FAKE_ENGINE, encoding="utf-8")
        real_popen = server.subprocess.Popen
        popen_patch = mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real_popen(
                [sys.executable, str(script), *cmd[1:]]
                if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "strata-poly"
                else cmd,
                **kw,
            ),
        )
        popen_patch.start()
        self.addCleanup(popen_patch.stop)

        log_1 = Path(tmp.name) / "wire_1.log"
        started_1 = Path(tmp.name) / "started_1.txt"
        eng = server.StrataEngine(
            "strata-poly",
            [
                "--log", str(log_1),
                "--started", str(started_1),
                "--info", "ephemeral_prefill=1 ephemeral_transactional=1 all_cached=0 engine=0.1.66",
            ],
        )
        self.addCleanup(eng.close)
        # Non-capability metadata attached by the server should still carry across restart().
        eng.info["vram_elastic"] = True

        svc, base = self._start_http(eng)
        st0, status0 = self._get(base, "/v1/status")
        self.assertEqual(st0, 200)
        self.assertIs(status0["ephemeral_non_evicting"], True)
        self.assertIs(status0["ephemeral_transactional"], True)
        self.assertIs(status0["all_cached"], False)

        # 1. Restart the SAME StrataEngine object into a poly.16-style binary emitting ephemeral_prefill=1 only
        #    (omitting ephemeral_transactional and all_cached).
        log_2 = Path(tmp.name) / "wire_2.log"
        started_2 = Path(tmp.name) / "started_2.txt"
        eng.spawn = (
            eng.spawn[0],
            [
                "--log", str(log_2),
                "--started", str(started_2),
                "--info", "ephemeral_prefill=1 engine=0.1.66",
            ],
            *eng.spawn[2:],
        )
        eng.restart()

        self.assertEqual(eng.info.get("ephemeral_prefill"), 1)
        self.assertNotIn("ephemeral_transactional", eng.info)
        self.assertNotIn("all_cached", eng.info)
        self.assertIs(eng.info.get("vram_elastic"), True)

        st1, status1 = self._get(base, "/v1/status")
        self.assertEqual(st1, 200)
        self.assertIs(status1["ephemeral_non_evicting"], True)
        self.assertIs(status1["ephemeral_transactional"], False)
        self.assertIsNone(status1["all_cached"])

        zero_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        st_req, body_req = self._post(base, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Layer-2 warm-up after restart downgrade to poly.16."}],
            "strata_pin": {
                "name": "room-l2-p16",
                "resident": "cache",
                "prefill_only": True,
                "require_transactional": True,
            },
        })
        self.assertEqual(st_req, 200, body_req)
        self.assertIs(body_req["strata_pin"]["skipped"], True)
        self.assertEqual(body_req["strata_pin"]["reason"], "unsupported")
        self.assertEqual(body_req["usage"], zero_usage)
        self.assertEqual(svc.gate.users, 0)

        st_sse, raw_sse, evs_sse = self._post_sse(base, {
            "model": "x",
            "max_tokens": 1,
            "stream": True,
            "messages": [{"role": "system", "content": "Streaming Layer-2 warm-up after restart downgrade."}],
            "strata_pin": {
                "name": "room-l2-p16",
                "resident": "cache",
                "prefill_only": True,
                "require_transactional": True,
            },
        })
        self.assertEqual(st_sse, 200)
        self.assertIn("data: [DONE]", raw_sse)
        pin_ev = next(e for e in evs_sse if e.get("strata_pin") is not None)
        self.assertIs(pin_ev["strata_pin"]["skipped"], True)
        self.assertEqual(pin_ev["strata_pin"]["reason"], "unsupported")
        self.assertEqual(pin_ev["usage"], zero_usage)

        log_2_lines = log_2.read_text(encoding="utf-8").splitlines() if log_2.exists() else []
        self.assertEqual([ln for ln in log_2_lines if ln.startswith("GEN ")], [])

        # 2. Restart the SAME StrataEngine object again into an older binary with neither ephemeral flag nor all_cached.
        log_3 = Path(tmp.name) / "wire_3.log"
        started_3 = Path(tmp.name) / "started_3.txt"
        eng.spawn = (
            eng.spawn[0],
            [
                "--log", str(log_3),
                "--started", str(started_3),
                "--info", "engine=0.1.64",
            ],
            *eng.spawn[2:],
        )
        eng.restart()

        self.assertNotIn("ephemeral_prefill", eng.info)
        self.assertNotIn("ephemeral_transactional", eng.info)
        self.assertNotIn("all_cached", eng.info)
        self.assertIs(eng.info.get("vram_elastic"), True)

        st2, status2 = self._get(base, "/v1/status")
        self.assertEqual(st2, 200)
        self.assertIs(status2["ephemeral_non_evicting"], False)
        self.assertIs(status2["ephemeral_transactional"], False)
        self.assertIsNone(status2["all_cached"])

        st_req2, body_req2 = self._post(base, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Layer-2 warm-up after restart downgrade to legacy."}],
            "strata_pin": {
                "name": "room-l2-legacy",
                "resident": "cache",
                "prefill_only": True,
                "require_transactional": True,
            },
        })
        self.assertEqual(st_req2, 200, body_req2)
        self.assertIs(body_req2["strata_pin"]["skipped"], True)
        self.assertEqual(body_req2["strata_pin"]["reason"], "unsupported")
        self.assertEqual(body_req2["usage"], zero_usage)
        self.assertEqual(svc.gate.users, 0)

        log_3_lines = log_3.read_text(encoding="utf-8").splitlines() if log_3.exists() else []
        self.assertEqual([ln for ln in log_3_lines if ln.startswith("GEN ")], [])

    def test_require_transactional_enforced_across_engine_swap_wrappers_and_direct_pin_prefix(self):
        zero_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        # 1. Capable poly.17 engine: GET /v1/status advertises ephemeral_transactional=True,
        #    and POST with require_transactional=True executes 1 GEN with prefill=1 ephemeral=1.
        eng_p17, log_p17, _ = self._spawn_engine(
            info="all_cached=1 ephemeral_prefill=1 ephemeral_transactional=1 engine=0.1.66",
        )
        svc, base = self._start_http(eng_p17)
        st_probe, status_probe = self._get(base, "/v1/status")
        self.assertEqual(st_probe, 200)
        self.assertIs(status_probe["ephemeral_transactional"], True)

        st_ok, body_ok = self._post(base, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Capable poly.17 transactional warm-up."}],
            "strata_pin": {
                "name": "room-l2-p17",
                "resident": "cache",
                "prefill_only": True,
                "require_transactional": True,
            },
        })
        self.assertEqual(st_ok, 200, body_ok)
        self.assertIs(body_ok["strata_pin"]["skipped"], False)
        gen_p17 = [ln for ln in log_p17.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_p17), 1)
        self.assertIn(" prefill=1 ", gen_p17[0])
        self.assertIn(" ephemeral=1 ", gen_p17[0])

        # 2. Swap svc.engine AFTER the client's /v1/status probe to a poly.16-style engine before POST.
        eng_p16, log_p16, _ = self._spawn_engine(
            info="all_cached=1 ephemeral_prefill=1 engine=0.1.66",
        )
        svc.engine = eng_p16

        with svc.try_use_loaded_model("x", require_transactional=True) as (acquired, reason):
            self.assertIs(acquired, False)
            self.assertEqual(reason, "unsupported")
            self.assertEqual(svc.gate.users, 0, "ModelGate lease must be released before yielding unsupported skip")

        st_swap, body_swap = self._post(base, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Warm-up racing a swap to poly.16."}],
            "strata_pin": {
                "name": "room-l2-swap",
                "resident": "cache",
                "prefill_only": True,
                "require_transactional": True,
            },
        })
        self.assertEqual(st_swap, 200, body_swap)
        self.assertIs(body_swap["strata_pin"]["skipped"], True)
        self.assertEqual(body_swap["strata_pin"]["reason"], "unsupported")
        self.assertEqual(body_swap["usage"], zero_usage)
        self.assertEqual(svc.gate.users, 0)

        st_swap_sse, raw_swap_sse, evs_swap_sse = self._post_sse(base, {
            "model": "x",
            "max_tokens": 1,
            "stream": True,
            "messages": [{"role": "system", "content": "Streaming warm-up racing a swap to poly.16."}],
            "strata_pin": {
                "name": "room-l2-swap",
                "resident": "cache",
                "prefill_only": True,
                "require_transactional": True,
            },
        })
        self.assertEqual(st_swap_sse, 200)
        self.assertIn("data: [DONE]", raw_swap_sse)
        pin_ev = next(e for e in evs_swap_sse if e.get("strata_pin") is not None)
        self.assertIs(pin_ev["strata_pin"]["skipped"], True)
        self.assertEqual(pin_ev["strata_pin"]["reason"], "unsupported")
        self.assertEqual(pin_ev["usage"], zero_usage)

        # Direct svc.pin_prefix(..., resident="cache", require_transactional=True) on poly.16 also sends 0 GEN.
        direct = svc.pin_prefix("room-l2-direct", [1, 2, 3, 4], resident="cache", require_transactional=True)
        self.assertIs(direct["skipped"], True)
        self.assertEqual(direct["reason"], "unsupported")
        self.assertFalse(svc._pin_lock.locked())
        self.assertFalse(svc.fifo.locked())

        # Mid-request TOCTOU: capability passes pre-lock check then flips False before fifo completes -> 0 GEN.
        with mock.patch.object(svc, "_engine_supports_ephemeral_transactional", side_effect=[True, False]):
            raced = svc.pin_prefix("room-l2-fifo-race", [1, 2, 3, 4], resident="cache", require_transactional=True)
        self.assertIs(raced["skipped"], True)
        self.assertEqual(raced["reason"], "unsupported")
        self.assertFalse(svc._pin_lock.locked())
        self.assertFalse(svc.fifo.locked())

        log_p16_before_opt_out = log_p16.read_text(encoding="utf-8").splitlines() if log_p16.exists() else []
        self.assertEqual([ln for ln in log_p16_before_opt_out if ln.startswith("GEN ")], [])

        # Existing callers omitting require_transactional preserve poly.16 warm-up behavior.
        st_compat, body_compat = self._post(base, {
            "model": "x",
            "max_tokens": 1,
            "messages": [{"role": "system", "content": "Legacy caller without require_transactional."}],
            "strata_pin": {"name": "room-l2-compat", "resident": "cache", "prefill_only": True},
        })
        self.assertEqual(st_compat, 200, body_compat)
        self.assertIs(body_compat["strata_pin"]["skipped"], False)
        gen_p16_after = [ln for ln in log_p16.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
        self.assertEqual(len(gen_p16_after), 1)
        self.assertIn(" prefill=1 ", gen_p16_after[0])
        self.assertIn(" ephemeral=1 ", gen_p16_after[0])

        # 3. Swapping to ReplicaEngine or SplitEngine wrappers also returns unsupported with 0 worker generate calls.
        tok = ByteTokenizer()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        worker_calls: list[int] = []

        class _CountingWorker(server.MockEngine):
            def __init__(self):
                super().__init__(tok, "</think>ok", max_context=CTX)
                self.info = {"all_cached": 1, "ephemeral_prefill": 1, "ephemeral_transactional": 1}
                self.last = {"reused": 0, "prompt_ms": 1.0}
                self.batch = 0
                self.waiting = 0
                self.unloaded = False
                self.starting = False
                self.known_ctx = CTX

            def alive(self) -> bool:
                return True

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, **kw):
                worker_calls.append(1)
                return super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        for label, wrapper in (
            ("ReplicaEngine", rp.ReplicaEngine([_CountingWorker(), _CountingWorker()])),
            ("SplitEngine", sp.SplitEngine(_CountingWorker(), _CountingWorker(), work_dir=tmp.name)),
        ):
            with self.subTest(wrapper=label):
                svc.engine = wrapper
                st_w, body_w = self._post(base, {
                    "model": "x",
                    "max_tokens": 1,
                    "messages": [{"role": "system", "content": f"Warm-up after swap to {label}."}],
                    "strata_pin": {
                        "name": "room-l2-wrap",
                        "resident": "cache",
                        "prefill_only": True,
                        "require_transactional": True,
                    },
                })
                self.assertEqual(st_w, 200, body_w)
                self.assertIs(body_w["strata_pin"]["skipped"], True)
                self.assertEqual(body_w["strata_pin"]["reason"], "unsupported")
                self.assertEqual(body_w["usage"], zero_usage)
                self.assertEqual(worker_calls, [])
                self.assertEqual(svc.gate.users, 0)


if __name__ == "__main__":
    unittest.main()
