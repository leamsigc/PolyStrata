"""Unit tests for POST /v1/cache/flush across solo, --batch, unsupported engines, and HTTP guards."""
import http.client
import json
import queue
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Server, Service, StrataEngine, make_handler

ROOT = Path(__file__).resolve().parent.parent


class _FakeFlushStdin:
    def __init__(self, on_write):
        self._on_write = on_write
        self.writes: list[str] = []

    def write(self, data: str):
        self.writes.append(data)
        self._on_write(data)

    def flush(self):
        pass


class _FakeFlushProc:
    def __init__(self, on_write):
        self.stdin = _FakeFlushStdin(on_write)

    def poll(self):
        return None


def _make_fake_engine(*, batch: bool = False, cache_flush: bool = True, reply: str = "FLUSHED 3 0 0 18.4\n"):
    eng = object.__new__(StrataEngine)
    eng.batch = 2 if batch else 0
    eng.ended = False
    eng.unloaded = False
    eng.info = {"cache_flush": 1} if cache_flush else {}
    eng.lines = queue.Queue()
    eng.wlock = threading.Lock()
    if batch:
        eng.ctl = threading.Lock()
        eng._ctl_held = False
        eng.CONTROL_WAIT_S = 5.0

    def _on_write(cmd: str):
        if cmd.startswith("FLUSH_CACHE "):
            eng.lines.put(reply)

    eng.proc = _FakeFlushProc(_on_write)
    eng.alive = lambda: not eng.ended and not eng.unloaded
    eng._engine_died = lambda: RuntimeError("died")
    eng._silent = lambda msg: RuntimeError(msg)
    eng._raise_if_fatal_gpu = lambda _line: None
    return eng


class CacheFlushTests(unittest.TestCase):
    def _start_http(self, engine, *, api_key: str = ""):
        svc = Service(engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.api_key = api_key
        httpd = Server(("127.0.0.1", 0), make_handler(svc))
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        return httpd.server_address[1], svc

    def _post(self, port: int, path: str, body: dict | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            hdrs = {"Content-Type": "application/json"}
            if headers:
                hdrs.update(headers)
            payload = json.dumps(body).encode("utf-8") if body is not None else b"{}"
            conn.request("POST", path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
        finally:
            conn.close()

    def test_solo_flush_ok(self):
        eng = _make_fake_engine(batch=False, cache_flush=True, reply="FLUSHED 2 0 0 12.5\n")
        port, _ = self._start_http(eng, api_key="secret")
        code, body = self._post(port, "/v1/cache/flush", {"timeout_ms": 1500}, {"Authorization": "Bearer secret"})
        self.assertEqual(code, 200)
        self.assertEqual(body, {"status": "ok", "flushed": 2, "skipped": 0, "timed_out": False, "ms": 12.5})
        self.assertEqual(eng.proc.stdin.writes, ["FLUSH_CACHE timeout_ms=1500\n"])

    def test_batch_flush_skips_active_and_reports_partial_timeout(self):
        eng = _make_fake_engine(batch=True, cache_flush=True, reply="FLUSHED 3 1 1 2500.0\n")
        port, _ = self._start_http(eng)
        code, body = self._post(port, "/v1/cache/flush", {"timeout_ms": 2500})
        self.assertEqual(code, 200)
        self.assertEqual(body, {"status": "partial", "flushed": 3, "skipped": 1, "timed_out": True, "ms": 2500.0})
        self.assertEqual(eng.proc.stdin.writes, ["FLUSH_CACHE timeout_ms=2500\n"])
        self.assertFalse(eng._ctl_held)

    def test_unsupported_old_engine_returns_clean_noop(self):
        eng = _make_fake_engine(batch=True, cache_flush=False)
        port, _ = self._start_http(eng)
        code, body = self._post(port, "/v1/cache/flush", {})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "unsupported")
        self.assertEqual(body["flushed"], 0)
        self.assertEqual(eng.proc.stdin.writes, [])

    def test_unloaded_engine_returns_not_loaded(self):
        eng = _make_fake_engine(batch=False, cache_flush=True)
        eng.unloaded = True
        port, _ = self._start_http(eng)
        code, body = self._post(port, "/v1/cache/flush", {})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "not_loaded")

    def test_auth_origin_and_timeout_validation(self):
        eng = _make_fake_engine(batch=False, cache_flush=True)
        port, _ = self._start_http(eng, api_key="secret")

        # Missing API key -> 401
        code, _ = self._post(port, "/v1/cache/flush", {})
        self.assertEqual(code, 401)

        # Foreign browser origin -> 403
        code, _ = self._post(
            port,
            "/v1/cache/flush",
            {},
            {"Authorization": "Bearer secret", "Origin": "https://evil.example"},
        )
        self.assertEqual(code, 403)

        # Out-of-range timeout_ms -> 400
        code, _ = self._post(port, "/v1/cache/flush", {"timeout_ms": 10}, {"Authorization": "Bearer secret"})
        self.assertEqual(code, 400)

    def test_disk_dir_only_profile_wires_conv_disk_env_and_flushes(self):
        """Regression: simplex-localmodels MR !208 configures only `conversation_cache_disk_dir`
        (not legacy `conversation_cache_dir`). Verify env wiring + POST /v1/cache/flush."""
        from serve.server import configure_conv_disk_env

        env: dict[str, str] = {}
        configure_conv_disk_env(
            env,
            {
                "conversation_cache_disk_dir": "/tmp/caches/qwen4/conversation-cache",
                "conversation_cache_disk_mib": 4096,
            },
        )
        self.assertEqual(env["STRATA_POLY_CONV_DISK_DIR"], "/tmp/caches/qwen4/conversation-cache")
        self.assertEqual(env["STRATA_POLY_CONV_DISK_MIB"], "4096")

        eng = _make_fake_engine(batch=True, cache_flush=True, reply="FLUSHED 2 0 0 9.1\n")
        port, _ = self._start_http(eng)
        code, body = self._post(port, "/v1/cache/flush", {"timeout_ms": 2000})
        self.assertEqual(code, 200)
        self.assertEqual(body, {"status": "ok", "flushed": 2, "skipped": 0, "timed_out": False, "ms": 9.1})
        self.assertEqual(eng.proc.stdin.writes, ["FLUSH_CACHE timeout_ms=2000\n"])

    def _make_fake_replicas(self, engines: list):
        class _FakeReplicas:
            def __init__(self, engs):
                self.engines = list(engs)
                self.run_locks = [threading.Lock() for _ in engs]
                self.unloaded = False
                self.batch = sum(int(getattr(e, "batch", 0) or 0) for e in engs)

            def alive(self) -> bool:
                return any(e.alive() for e in self.engines)

        return _FakeReplicas(engines)

    def test_multi_replica_solo_busy_skips_busy_and_flushes_idle(self):
        eng0 = _make_fake_engine(batch=False, cache_flush=True, reply="FLUSHED 1 0 0 5.0\n")
        eng1 = _make_fake_engine(batch=False, cache_flush=True, reply="FLUSHED 2 0 0 6.0\n")
        rep = self._make_fake_replicas([eng0, eng1])
        port, _ = self._start_http(rep)

        self.assertTrue(rep.run_locks[0].acquire(blocking=False))
        try:
            code, body = self._post(port, "/v1/cache/flush", {"timeout_ms": 200})
        finally:
            rep.run_locks[0].release()

        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "partial")
        self.assertEqual(body["flushed"], 2)
        self.assertEqual(body["skipped"], 1)
        self.assertTrue(body["timed_out"])
        self.assertEqual(eng0.proc.stdin.writes, [])
        self.assertEqual(len(eng1.proc.stdin.writes), 1)

    def test_multi_replica_batch_ctl_busy_skips_busy_and_flushes_idle(self):
        eng0 = _make_fake_engine(batch=True, cache_flush=True, reply="FLUSHED 1 0 0 5.0\n")
        eng1 = _make_fake_engine(batch=True, cache_flush=True, reply="FLUSHED 3 0 0 7.0\n")
        rep = self._make_fake_replicas([eng0, eng1])
        port, _ = self._start_http(rep)

        self.assertTrue(eng0.ctl.acquire(blocking=False))
        try:
            code, body = self._post(port, "/v1/cache/flush", {"timeout_ms": 200})
        finally:
            eng0.ctl.release()

        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "partial")
        self.assertEqual(body["flushed"], 3)
        self.assertEqual(body["skipped"], 1)
        self.assertTrue(body["timed_out"])
        self.assertEqual(eng0.proc.stdin.writes, [])
        self.assertEqual(len(eng1.proc.stdin.writes), 1)
        self.assertFalse(eng1._ctl_held)

    def test_multi_replica_all_busy_returns_200_busy(self):
        eng0 = _make_fake_engine(batch=False, cache_flush=True, reply="FLUSHED 1 0 0 5.0\n")
        eng1 = _make_fake_engine(batch=False, cache_flush=True, reply="FLUSHED 2 0 0 6.0\n")
        rep = self._make_fake_replicas([eng0, eng1])
        port, _ = self._start_http(rep)

        rep.run_locks[0].acquire()
        rep.run_locks[1].acquire()
        try:
            code, body = self._post(port, "/v1/cache/flush", {"timeout_ms": 150})
        finally:
            rep.run_locks[0].release()
            rep.run_locks[1].release()

        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "busy")
        self.assertEqual(body["flushed"], 0)
        self.assertEqual(body["skipped"], 2)
        self.assertTrue(body["timed_out"])
        self.assertEqual(eng0.proc.stdin.writes, [])
        self.assertEqual(eng1.proc.stdin.writes, [])

    def test_multi_replica_err_reply_returns_200_partial_not_400(self):
        eng0 = _make_fake_engine(batch=True, cache_flush=True, reply="ERR busy\n")
        eng1 = _make_fake_engine(batch=True, cache_flush=True, reply="FLUSHED 2 0 0 5.0\n")
        rep = self._make_fake_replicas([eng0, eng1])
        port, _ = self._start_http(rep)

        code, body = self._post(port, "/v1/cache/flush", {"timeout_ms": 500})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "partial")
        self.assertEqual(body["flushed"], 2)
        self.assertEqual(body["skipped"], 1)
        self.assertTrue(body["timed_out"])

    def test_evict_ram_json_and_query_and_validation(self):
        eng = _make_fake_engine(
            batch=True,
            cache_flush=True,
            reply="FLUSHED 2 0 0 18.4 evicted=2 freed_mib=642.5\n",
        )
        port, _ = self._start_http(eng)

        # JSON {"evict_ram": true}
        code, body = self._post(port, "/v1/cache/flush", {"timeout_ms": 1500, "evict_ram": True})
        self.assertEqual(code, 200)
        self.assertEqual(
            body,
            {"status": "ok", "flushed": 2, "skipped": 0, "timed_out": False, "ms": 18.4,
             "evicted": 2, "freed_mib": 642.5},
        )
        self.assertEqual(eng.proc.stdin.writes[-1], "FLUSH_CACHE timeout_ms=1500 evict_ram=1\n")

        # Query ?evict_ram=1 with empty JSON body
        code, body = self._post(port, "/v1/cache/flush?evict_ram=1", {})
        self.assertEqual(code, 200)
        self.assertEqual(body["evicted"], 2)
        self.assertEqual(body["freed_mib"], 642.5)
        self.assertEqual(eng.proc.stdin.writes[-1], "FLUSH_CACHE timeout_ms=2500 evict_ram=1\n")

        # Explicit false keeps legacy 5-token wire protocol and omits evict fields
        eng_plain = _make_fake_engine(batch=False, cache_flush=True, reply="FLUSHED 1 0 0 5.0\n")
        port_plain, _ = self._start_http(eng_plain)
        code, body = self._post(port_plain, "/v1/cache/flush?evict_ram=0", {})
        self.assertEqual(code, 200)
        self.assertEqual(body, {"status": "ok", "flushed": 1, "skipped": 0, "timed_out": False, "ms": 5.0})
        self.assertEqual(eng_plain.proc.stdin.writes, ["FLUSH_CACHE timeout_ms=2500\n"])

        # Older engine replying with 5 tokens degrades gracefully to evicted=0, freed_mib=0.0
        code, body = self._post(port_plain, "/v1/cache/flush", {"evict_ram": True})
        self.assertEqual(code, 200)
        self.assertEqual(body["evicted"], 0)
        self.assertEqual(body["freed_mib"], 0.0)

        # Invalid JSON type or query value -> 400
        code, _ = self._post(port, "/v1/cache/flush", {"evict_ram": "yes"})
        self.assertEqual(code, 400)
        code, _ = self._post(port, "/v1/cache/flush?evict_ram=maybe", {})
        self.assertEqual(code, 400)

    def test_multi_replica_evict_ram_aggregates_evicted_and_freed_mib(self):
        eng0 = _make_fake_engine(batch=True, cache_flush=True, reply="FLUSHED 1 0 0 5.0 evicted=1 freed_mib=320.2\n")
        eng1 = _make_fake_engine(batch=True, cache_flush=True, reply="FLUSHED 2 0 0 6.0 evicted=2 freed_mib=480.3\n")
        rep = self._make_fake_replicas([eng0, eng1])
        port, _ = self._start_http(rep)

        code, body = self._post(port, "/v1/cache/flush", {"timeout_ms": 1000, "evict_ram": True})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["flushed"], 3)
        self.assertEqual(body["evicted"], 3)
        self.assertEqual(body["freed_mib"], 800.5)
        self.assertEqual(eng0.proc.stdin.writes, ["FLUSH_CACHE timeout_ms=1000 evict_ram=1\n"])
        self.assertEqual(eng1.proc.stdin.writes, ["FLUSH_CACHE timeout_ms=1000 evict_ram=1\n"])


if __name__ == "__main__":
    unittest.main()
