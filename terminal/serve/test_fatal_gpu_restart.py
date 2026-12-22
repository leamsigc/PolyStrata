"""serve/test_fatal_gpu_restart.py: #4350.  After a fatal GPU error the DeepSeek engine ends itself (ERR fatal GPU error: ...) and the
server starts it again on the next request; three such deaths within ten minutes stop the restarts with a plain 503 text.
CPU only, no engine: the server's bookkeeping is called on a stand-in."""
import sys
import time
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as S  # noqa: E402


def stand_in(pid, last_err):
    return types.SimpleNamespace(engine=types.SimpleNamespace(last_err=last_err, proc=types.SimpleNamespace(pid=pid)))


class FatalGpuRestart(unittest.TestCase):
    def note(self, svc, code=3):
        S.Service._note_fatal_gpu_exit.__get__(svc)(code)

    def make(self, pid, err="fatal GPU error: cudaStreamSynchronize(s): an illegal memory access was encountered"):
        svc = stand_in(pid, err)
        svc.FATAL_GPU_MAX = S.Service.FATAL_GPU_MAX
        svc.FATAL_GPU_WINDOW_S = S.Service.FATAL_GPU_WINDOW_S
        return svc

    def test_one_fatal_death_is_restarted_with_one_plain_line(self):
        svc = self.make(100)
        self.note(svc)                      # no exception: the caller goes on to restart the engine

    def test_an_ordinary_death_is_not_counted(self):
        svc = self.make(100, err="the engine ran out of memory")
        for pid in range(10):
            svc.engine.proc.pid = pid
            self.note(svc)
        self.assertFalse(svc.__dict__.get("_fatal_gpu_times"))

    def test_the_same_death_seen_by_many_requests_counts_once(self):
        svc = self.make(100)
        for _ in range(8):
            self.note(svc)
        self.assertEqual(len(svc._fatal_gpu_times), 1)

    def test_three_fatal_deaths_in_ten_minutes_stop_the_restarts_and_say_so(self):
        svc = self.make(1)
        self.note(svc)
        svc.engine.proc.pid = 2
        self.note(svc)
        svc.engine.proc.pid = 3
        with self.assertRaises(S.EngineDied) as cm:
            self.note(svc)
        self.assertIn("3 times in 10 minutes", str(cm.exception))
        self.assertIn("not started again", str(cm.exception))
        with self.assertRaises(S.EngineDied):          # the same dead engine asked again: still refused
            self.note(svc)

    def test_after_the_window_it_tries_again(self):
        svc = self.make(1)
        self.note(svc)
        svc.engine.proc.pid = 2
        self.note(svc)
        svc._fatal_gpu_times[:] = [t - S.Service.FATAL_GPU_WINDOW_S - 1 for t in svc._fatal_gpu_times]
        svc.engine.proc.pid = 3
        self.note(svc)                      # the two old ones aged out: only this one counts

    def test_the_request_in_flight_fails_as_an_engine_death_not_a_bad_request(self):
        eng = types.SimpleNamespace(last_err=None, ended=False)
        with self.assertRaises(S.EngineDied) as cm:
            S.StrataEngine._raise_if_fatal_gpu(eng, "ERR fatal GPU error: cudaStreamSynchronize(s): an illegal memory access was encountered")
        self.assertIn("illegal memory access", str(cm.exception))
        self.assertTrue(eng.ended)                                  # the next request starts the engine at once
        self.assertTrue(eng.last_err.startswith("fatal GPU error"))

    def test_an_ordinary_engine_error_stays_a_bad_request(self):
        eng = types.SimpleNamespace(last_err=None, ended=False)
        S.StrataEngine._raise_if_fatal_gpu(eng, "ERR the prompt (9 tokens) and max_new 5 are more than the context 8")   # no exception
        self.assertFalse(eng.ended)

    def test_is_fatal_gpu_error_line_matches_all_sticky_phrases_and_skips_canonical_and_benign(self):
        self.assertTrue(S.is_fatal_gpu_error_line("ERR eval: SYCL kernel or command failed\n"))
        self.assertTrue(S.is_fatal_gpu_error_line("ERR eval: uncorrectable ECC error encountered\n"))
        for phrase in S.FATAL_GPU_ERR_SUBSTRINGS:
            self.assertTrue(S.is_fatal_gpu_error_line(f"ERR eval: {phrase}\n"), phrase)
            self.assertTrue(S.is_fatal_gpu_error_line(f"ERR eval: {phrase.upper()}\n"), phrase)
        # Canonical #4350 lines stay on _raise_if_fatal_gpu, not the legacy fallback
        self.assertFalse(S.is_fatal_gpu_error_line("ERR fatal GPU error: eval: command buffer failed\n"))
        # Non-ERR lines, bare "uncorrectable", host file/SHM/request prefixes, and recoverable errors must never match
        self.assertFalse(S.is_fatal_gpu_error_line("T 123\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("DONE 1 1 0 1 stop\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR eval: out of memory\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR eval: uncorrectable\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR prompt exceeds context\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR VRAM: invalid argument\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR cannot open /tmp/device lost/m.gguf\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR CANNOT OPEN /tmp/device lost/m.gguf\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR cannot write /tmp/uncorrectable ecc/profile.txt\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR bad shm picture segment: device lost\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR prompt mentions command buffer failed\n"))
        self.assertFalse(S.is_fatal_gpu_error_line("ERR unsupported model: /tmp/device lost/m.gguf\n"))

    def test_vram_fatal_gpu_error_raises_engine_died(self):
        import io
        import queue

        eng = types.SimpleNamespace(
            alive=lambda: True,
            proc=types.SimpleNamespace(stdin=io.StringIO()),
            lines=queue.Queue(),
            info={},
            last_err=None,
            ended=False,
        )
        eng._raise_if_fatal_gpu = S.StrataEngine._raise_if_fatal_gpu.__get__(eng)
        eng.lines.put("ERR fatal GPU error: VRAM: command buffer failed\n")
        with self.assertRaises(S.EngineDied) as cm:
            S.StrataEngine._vram(eng, 1024)
        self.assertIn("command buffer failed", str(cm.exception))
        self.assertTrue(eng.ended)
        self.assertEqual(eng.last_err, "fatal GPU error: VRAM: command buffer failed")

        # Ordinary non-fatal VRAM refusal stays ValueError and leaves engine alive
        eng2 = types.SimpleNamespace(
            alive=lambda: True,
            proc=types.SimpleNamespace(stdin=io.StringIO()),
            lines=queue.Queue(),
            info={},
            last_err=None,
            ended=False,
        )
        eng2._raise_if_fatal_gpu = S.StrataEngine._raise_if_fatal_gpu.__get__(eng2)
        eng2.lines.put("ERR VRAM: not elastic\n")
        with self.assertRaises(ValueError) as cm2:
            S.StrataEngine._vram(eng2, 1024)
        self.assertIn("not elastic", str(cm2.exception))
        self.assertFalse(eng2.ended)

    def test_session_file_fatal_gpu_error_raises_fatal_engine_died_and_keeps_circuit_breaker(self):
        import io
        import queue

        class FakeProc:
            def __init__(self):
                self.pid = 777
                self.stdin = io.StringIO()
                self.killed = False

            def kill(self):
                self.killed = True

            def wait(self, timeout=None):
                return 0

        proc = FakeProc()
        eng = types.SimpleNamespace(
            proc=proc,
            lines=queue.Queue(),
            silence_s=5.0,
            last_err=None,
            ended=False,
        )
        eng._raise_if_fatal_gpu = S.StrataEngine._raise_if_fatal_gpu.__get__(eng)
        eng.lines.put("ERR fatal GPU error: save_session: command buffer failed\n")
        with self.assertRaises(S.EngineDied) as cm:
            S.StrataEngine._session_file(eng, "save", "/tmp/session.bin")
        self.assertIn("command buffer failed", str(cm.exception))
        self.assertNotIn("answered a session", str(cm.exception))
        self.assertFalse(proc.killed)
        self.assertTrue(eng.ended)
        self.assertEqual(eng.last_err, "fatal GPU error: save_session: command buffer failed")

        # Circuit breaker accounts for this fatal GPU death cleanly
        svc = types.SimpleNamespace(
            engine=eng,
            FATAL_GPU_MAX=S.Service.FATAL_GPU_MAX,
            FATAL_GPU_WINDOW_S=S.Service.FATAL_GPU_WINDOW_S,
        )
        self.note(svc, code=3)
        self.assertEqual(len(svc._fatal_gpu_times), 1)

    def test_pump_fallback_preserves_fatal_gpu_prefix_in_last_err(self):
        import queue

        class FakeProc:
            def __init__(self):
                self.stdout = iter(["ERR eval: command buffer failed\n", "DONE 0 1 0 1 error\n"])
                self.terminated = False
                self.returncode = None

            def terminate(self):
                self.terminated = True

            def poll(self):
                return self.returncode

        proc = FakeProc()
        eng = types.SimpleNamespace(
            proc=proc,
            lines=queue.Queue(),
            slot_q=[],
            slot_busy=[],
            ended=False,
            closing=False,
            last_err=None,
            _last_exit_code=None,
            log=None,
        )
        S.StrataEngine._pump(eng)
        self.assertTrue(proc.terminated)
        self.assertTrue(eng.ended)
        self.assertEqual(eng.last_err, "fatal GPU error: eval: command buffer failed")
        self.assertIsNone(eng.lines.get_nowait())
        self.assertTrue(eng.lines.empty())

    def test_pump_fallback_publishes_eof_before_reaping_and_escalates_to_kill(self):
        import queue
        import subprocess

        events = []

        class WedgedProc:
            def __init__(self):
                self.stdout = iter(["ERR eval: command buffer failed\n", "BDONE 0 1 0 1 error\n"])
                self.terminated = False
                self.killed = False
                self.returncode = None
                self.wait_calls = []

            def terminate(self):
                self.terminated = True
                events.append("terminate")

            def kill(self):
                self.killed = True
                self.returncode = -9
                events.append("kill")

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                if len(self.wait_calls) == 1:
                    # EOF must already be published to lines & slot_q before reaping blocks
                    events.append(("eof_before_wait", not eng.lines.empty(), not eng.slot_q[0].empty()))
                    raise subprocess.TimeoutExpired("engine", timeout)
                return self.returncode

        proc = WedgedProc()
        eng = types.SimpleNamespace(
            proc=proc,
            lines=queue.Queue(),
            slot_q=[queue.Queue()],
            slot_busy=[True],
            ended=False,
            closing=False,
            last_err=None,
            _last_exit_code=None,
            log=None,
        )
        S.StrataEngine._pump(eng)
        self.assertTrue(proc.terminated)
        self.assertTrue(proc.killed)
        self.assertEqual(proc.wait_calls, [S.ENGINE_TERM_WAIT_S, S.ENGINE_KILL_WAIT_S])
        self.assertIn(("eof_before_wait", True, True), events)
        self.assertEqual(eng._last_exit_code, -9)
        self.assertTrue(eng.ended)
        self.assertEqual(eng.last_err, "fatal GPU error: eval: command buffer failed")
        self.assertIsNone(eng.lines.get_nowait())
        self.assertTrue(eng.lines.empty())
        self.assertIsNone(eng.slot_q[0].get_nowait())
        self.assertTrue(eng.slot_q[0].empty())

    def test_close_on_already_ended_proc_skips_stop_quit_and_escalates_to_kill(self):
        import subprocess

        class FakePipe:
            def __init__(self):
                self.written = []
                self.closed = False

            def write(self, data):
                self.written.append(data)

            def flush(self):
                pass

            def close(self):
                self.closed = True

        class WedgedProc:
            def __init__(self):
                self.stdin = FakePipe()
                self.stdout = FakePipe()
                self.terminated = False
                self.killed = False
                self.returncode = None
                self.wait_calls = []

            def poll(self):
                return self.returncode

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True
                self.returncode = -9

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                if len(self.wait_calls) == 1:
                    raise subprocess.TimeoutExpired("engine", timeout)
                return self.returncode

        proc = WedgedProc()
        eng = types.SimpleNamespace(
            proc=proc,
            ended=True,
            closing=False,
            pump=None,
            log=None,
            _last_exit_code=None,
            progress=None,
            last={},
            progress_ms=0,
            reused=0,
        )
        S.StrataEngine.close(eng)
        self.assertEqual(proc.stdin.written, [])
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.terminated)
        self.assertTrue(proc.killed)
        self.assertEqual(proc.wait_calls, [S.ENGINE_TERM_WAIT_S, S.ENGINE_KILL_WAIT_S])
        self.assertEqual(eng._last_exit_code, -9)
        self.assertIsNone(eng.proc)
        self.assertTrue(eng.ended)

    def test_close_lazy_engine_uses_graceful_stop_quit_while_started_ended_engine_fast_paths(self):
        class FakePipe:
            def __init__(self):
                self.written = []
                self.closed = False

            def write(self, data):
                self.written.append(data)

            def flush(self):
                pass

            def close(self):
                self.closed = True

        class ResponsiveProc:
            def __init__(self):
                self.stdin = FakePipe()
                self.stdout = FakePipe()
                self.terminated = False
                self.killed = False
                self.returncode = None
                self.wait_calls = []

            def poll(self):
                return self.returncode

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                self.returncode = 0
                return 0

        # Lazy engine (ended=True, unloaded=True) with attached proc keeps graceful STOP/QUIT path
        lazy_eng = S.StrataEngine("missing-executable", [], lazy=True)
        self.assertTrue(lazy_eng.ended)
        self.assertTrue(lazy_eng.unloaded)
        lazy_proc = ResponsiveProc()
        lazy_eng.proc = lazy_proc
        lazy_eng.close()
        self.assertEqual(lazy_proc.stdin.written, ["STOP\nQUIT\n"])
        self.assertTrue(lazy_proc.stdin.closed)
        self.assertTrue(lazy_proc.stdout.closed)
        self.assertFalse(lazy_proc.terminated)
        self.assertFalse(lazy_proc.killed)
        self.assertEqual(lazy_proc.wait_calls, [S.ENGINE_QUIT_WAIT_S])
        self.assertIsNone(lazy_eng.proc)

        # Already-started engine that later ended (unloaded=False, ended=True) fast-paths to terminate()
        started_eng = S.StrataEngine("missing-executable", [], lazy=True)
        started_eng.unloaded = False
        started_eng.ended = True
        started_proc = ResponsiveProc()
        started_eng.proc = started_proc
        started_eng.close()
        self.assertEqual(started_proc.stdin.written, [])
        self.assertTrue(started_proc.stdin.closed)
        self.assertTrue(started_proc.stdout.closed)
        self.assertTrue(started_proc.terminated)
        self.assertFalse(started_proc.killed)
        self.assertEqual(started_proc.wait_calls, [S.ENGINE_TERM_WAIT_S])
        self.assertIsNone(started_eng.proc)


if __name__ == "__main__":
    unittest.main()
