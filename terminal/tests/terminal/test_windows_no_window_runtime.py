"""Runtime unit tests for Windows CREATE_NO_WINDOW helpers and call sites.

Verifies:
1. Unified helpers in ``strata_control.childenv`` (bitwise OR flag preservation, POSIX no-op,
   valid OS stdio handle forwarding for passthrough CLI calls).
2. Wrapper propagation in ``serve.winjob``, ``serve.lifeline``, and ``serve.server.popen``
   (never dropping ``CREATE_NO_WINDOW`` via ``setdefault``, preserving ``CREATE_NEW_PROCESS_GROUP``,
   ``CREATE_BREAKAWAY_FROM_JOB``, and ``CREATE_SUSPENDED``).
3. Representative Windows-reachable subprocess call sites across ``terminal/serve``,
   ``terminal/strata_control``, ``terminal/strata_cli``, and ``terminal/polystrata.py``.
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from strata_control import childenv  # noqa: E402

NO_WINDOW = 0x08000000
NEW_GROUP = 0x00000200
BREAKAWAY = 0x01000000
SUSPENDED = 0x00000004
ABOVE_NORMAL = 0x00008000
DETACHED = 0x00000008
NEW_CONSOLE = 0x00000010


def _sim_windows():
    """Patch sys.platform to simulate Windows on any host without breaking pathlib.Path on POSIX."""
    return mock.patch.object(childenv.sys, "platform", "win32")


def _sim_posix():
    """Patch os.name and sys.platform to simulate Linux/POSIX on any host."""
    return (
        mock.patch.object(childenv.os, "name", "posix"),
        mock.patch.object(childenv.sys, "platform", "linux"),
    )


class ChildenvHelperTests(unittest.TestCase):
    def test_windows_no_window_flags_or_and_posix_zero(self) -> None:
        self.assertEqual(childenv.windows_no_window_flags(platform="win32"), NO_WINDOW)
        self.assertEqual(childenv.windows_no_window_flags(platform="nt"), NO_WINDOW)
        self.assertEqual(
            childenv.windows_no_window_flags(NEW_GROUP | BREAKAWAY, platform="win32"),
            NO_WINDOW | NEW_GROUP | BREAKAWAY,
        )
        # Conflicting console flags (DETACHED_PROCESS, CREATE_NEW_CONSOLE) are cleared on Windows
        self.assertEqual(
            childenv.windows_no_window_flags(DETACHED | NEW_GROUP, platform="win32"),
            NO_WINDOW | NEW_GROUP,
        )
        self.assertEqual(
            childenv.windows_no_window_flags(NEW_CONSOLE | BREAKAWAY, platform="win32"),
            NO_WINDOW | BREAKAWAY,
        )
        self.assertEqual(childenv.windows_no_window_flags(platform="linux"), 0)
        self.assertEqual(childenv.windows_no_window_flags(NEW_GROUP, platform="darwin"), 0)

        with _sim_windows():
            self.assertEqual(childenv.windows_no_window_flags(), NO_WINDOW)
            self.assertEqual(childenv.windows_no_window_flags(SUSPENDED), NO_WINDOW | SUSPENDED)

        p1, p2 = _sim_posix()
        with p1, p2:
            self.assertEqual(childenv.windows_no_window_flags(), 0)
            self.assertEqual(childenv.windows_no_window_flags(NEW_GROUP), 0)

    def test_windows_no_window_kwargs(self) -> None:
        self.assertEqual(childenv.windows_no_window_kwargs(platform="win32"), {"creationflags": NO_WINDOW})
        self.assertEqual(
            childenv.windows_no_window_kwargs(NEW_GROUP, platform="win32"),
            {"creationflags": NO_WINDOW | NEW_GROUP},
        )
        self.assertEqual(childenv.windows_no_window_kwargs(platform="linux"), {})
        self.assertEqual(childenv.windows_no_window_kwargs(NEW_GROUP, platform="darwin"), {})

    def test_merge_windows_no_window_kwargs_preserves_caller_flags_and_never_mutates(self) -> None:
        caller = {"cwd": "/tmp", "creationflags": BREAKAWAY | ABOVE_NORMAL}
        merged_win = childenv.merge_windows_no_window_kwargs(caller, NEW_GROUP, platform="win32")
        self.assertEqual(caller, {"cwd": "/tmp", "creationflags": BREAKAWAY | ABOVE_NORMAL})
        self.assertEqual(merged_win["cwd"], "/tmp")
        self.assertEqual(
            merged_win["creationflags"],
            NO_WINDOW | NEW_GROUP | BREAKAWAY | ABOVE_NORMAL,
        )

        # Caller passing creationflags=0 or None must still get CREATE_NO_WINDOW (never swallowed by setdefault)
        self.assertEqual(
            childenv.merge_windows_no_window_kwargs({"creationflags": 0}, platform="win32")["creationflags"],
            NO_WINDOW,
        )
        self.assertEqual(
            childenv.merge_windows_no_window_kwargs({"creationflags": None}, platform="win32")["creationflags"],
            NO_WINDOW,
        )
        self.assertEqual(
            childenv.merge_windows_no_window_kwargs({}, SUSPENDED, platform="win32")["creationflags"],
            NO_WINDOW | SUSPENDED,
        )
        # Conflicting caller flags are stripped so Windows honors CREATE_NO_WINDOW
        self.assertEqual(
            childenv.merge_windows_no_window_kwargs(
                {"creationflags": DETACHED | NEW_CONSOLE | BREAKAWAY},
                NEW_GROUP,
                platform="win32",
            )["creationflags"],
            NO_WINDOW | BREAKAWAY | NEW_GROUP,
        )

        # POSIX: shallow copy without injecting creationflags
        posix_in = {"cwd": "/tmp"}
        merged_posix = childenv.merge_windows_no_window_kwargs(posix_in, NEW_GROUP, platform="linux")
        self.assertEqual(merged_posix, {"cwd": "/tmp"})
        self.assertIsNot(merged_posix, posix_in)
        self.assertNotIn("creationflags", merged_posix)

    def test_windows_stdio_kwargs(self) -> None:
        self.assertEqual(childenv.windows_stdio_kwargs(platform="linux"), {})

        class _ValidStream:
            def __init__(self, fd: int):
                self._fd = fd

            def fileno(self) -> int:
                return self._fd

        fake_msvcrt = types.SimpleNamespace(get_osfhandle=lambda fd: 100 + fd if fd >= 0 else -2)
        valid_out = _ValidStream(1)
        invalid_err = _ValidStream(-1)
        with (
            mock.patch.dict(sys.modules, {"msvcrt": fake_msvcrt}),
            mock.patch.object(childenv.sys, "stdin", io.StringIO("x")),
            mock.patch.object(childenv.sys, "stdout", valid_out),
            mock.patch.object(childenv.sys, "stderr", invalid_err),
        ):
            got = childenv.windows_stdio_kwargs(platform="win32")
        self.assertEqual(got, {"stdout": valid_out})

    def test_has_attached_console_and_windows_passthrough_kwargs(self) -> None:
        self.assertFalse(childenv.has_attached_console(platform="linux"))
        self.assertEqual(childenv.windows_passthrough_kwargs(platform="linux"), {})
        self.assertEqual(childenv.windows_passthrough_kwargs(NEW_GROUP, platform="darwin"), {})

        class _FakeGetCW:
            def __init__(self, hwnd: int):
                self._hwnd = hwnd
                self.argtypes = None
                self.restype = None

            def __call__(self) -> int:
                return self._hwnd

        import ctypes

        fake_k32_yes = types.SimpleNamespace(GetConsoleWindow=_FakeGetCW(0x1234))
        with mock.patch.object(ctypes, "WinDLL", create=True, return_value=fake_k32_yes):
            self.assertTrue(childenv.has_attached_console(platform="win32"))

        fake_k32_no = types.SimpleNamespace(GetConsoleWindow=_FakeGetCW(0))
        with mock.patch.object(ctypes, "WinDLL", create=True, return_value=fake_k32_no):
            self.assertFalse(childenv.has_attached_console(platform="win32"))

        with mock.patch.object(ctypes, "WinDLL", create=True, side_effect=OSError("no kernel32")):
            self.assertFalse(childenv.has_attached_console(platform="win32"))

        # Attached console: share console (no CREATE_NO_WINDOW), preserve explicit extra flags if any
        with mock.patch.object(childenv, "has_attached_console", return_value=True):
            self.assertEqual(childenv.windows_passthrough_kwargs(platform="win32"), {})
            self.assertEqual(
                childenv.windows_passthrough_kwargs(NEW_GROUP, platform="win32"),
                {"creationflags": NEW_GROUP},
            )

        # Windowless parent: apply CREATE_NO_WINDOW + forward valid OS stdio handles
        sentinel_out = object()
        with (
            mock.patch.object(childenv, "has_attached_console", return_value=False),
            mock.patch.object(childenv, "windows_stdio_kwargs", return_value={"stdout": sentinel_out}),
        ):
            self.assertEqual(
                childenv.windows_passthrough_kwargs(platform="win32"),
                {"stdout": sentinel_out, "creationflags": NO_WINDOW},
            )
            self.assertEqual(
                childenv.windows_passthrough_kwargs(NEW_GROUP, platform="win32"),
                {"stdout": sentinel_out, "creationflags": NO_WINDOW | NEW_GROUP},
            )


class WrapperPropagationTests(unittest.TestCase):
    def test_winjob_start_contained_merges_flags_on_windows_and_omits_on_posix(self) -> None:
        from serve import winjob

        fake_proc = mock.Mock(pid=12345)
        with (
            _sim_windows(),
            mock.patch.object(winjob.os, "name", "nt"),
            mock.patch.object(winjob.subprocess, "Popen", return_value=fake_proc) as popen,
            mock.patch.object(winjob, "contain", return_value=True),
            mock.patch.object(winjob, "_resume", return_value=True),
        ):
            winjob.start_contained(["strata.exe"])
            self.assertEqual(popen.call_args.kwargs["creationflags"], NO_WINDOW | SUSPENDED)

            winjob.start_contained(["strata.exe"], creationflags=NEW_GROUP | BREAKAWAY)
            self.assertEqual(
                popen.call_args.kwargs["creationflags"],
                NO_WINDOW | SUSPENDED | NEW_GROUP | BREAKAWAY,
            )

        # require_job=True kills & waits (never resumes) when contain() returns False
        refused_proc = mock.Mock(pid=12346)
        with (
            _sim_windows(),
            mock.patch.object(winjob.os, "name", "nt"),
            mock.patch.object(winjob.subprocess, "Popen", return_value=refused_proc),
            mock.patch.object(winjob, "contain", return_value=False),
            mock.patch.object(winjob, "_resume") as resume,
        ):
            with self.assertRaises(OSError):
                winjob.start_contained(["strata.exe"], require_job=True)
            resume.assert_not_called()
            refused_proc.kill.assert_called_once_with()
            refused_proc.wait.assert_called_once_with(10)

        # Exception during _resume() kills & waits on the suspended child
        for exc_cls in (KeyboardInterrupt, OSError):
            interrupted_proc = mock.Mock(pid=12347)
            with (
                _sim_windows(),
                mock.patch.object(winjob.os, "name", "nt"),
                mock.patch.object(winjob.subprocess, "Popen", return_value=interrupted_proc),
                mock.patch.object(winjob, "contain", return_value=True),
                mock.patch.object(winjob, "_resume", side_effect=exc_cls("boom")),
            ):
                with self.assertRaises(exc_cls):
                    winjob.start_contained(["strata.exe"])
                interrupted_proc.kill.assert_called_once_with()
                interrupted_proc.wait.assert_called_once_with(10)

        p1, p2 = _sim_posix()
        with (
            p1,
            p2,
            mock.patch.object(winjob.os, "name", "posix"),
            mock.patch.object(winjob.subprocess, "Popen", return_value=fake_proc) as popen,
        ):
            winjob.start_contained(["strata"])
            self.assertNotIn("creationflags", popen.call_args.kwargs)

    def test_lifeline_popen_enforces_create_no_window_for_all_roles_and_preserves_flags(self) -> None:
        from serve import lifeline, winjob

        fake_proc = mock.Mock(pid=23456)
        with (
            _sim_windows(),
            mock.patch.object(lifeline.os, "name", "nt"),
            mock.patch.object(winjob.os, "name", "nt"),
            mock.patch.object(lifeline.procs, "write_record", return_value=None),
            mock.patch.object(winjob.subprocess, "Popen", return_value=fake_proc) as popen,
            mock.patch.object(winjob, "contain", return_value=True),
            mock.patch.object(winjob, "_resume", return_value=True),
        ):
            # Non-isolated roles (serve/images.py "image", tune_api.py "worker") must get CREATE_NO_WINDOW
            lifeline.popen(["sd-cli.exe"], role="image")
            self.assertEqual(popen.call_args.kwargs["creationflags"], NO_WINDOW | SUSPENDED)

            lifeline.popen(["python.exe", "-m", "serve.server"], role="worker")
            self.assertEqual(popen.call_args.kwargs["creationflags"], NO_WINDOW | SUSPENDED)

            # Isolated role ("engine") gets CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED
            lifeline.popen(["strata.exe"], role="engine")
            self.assertEqual(popen.call_args.kwargs["creationflags"], NO_WINDOW | NEW_GROUP | SUSPENDED)

            # Caller's extra flags preserved and creationflags=0 cannot suppress CREATE_NO_WINDOW
            lifeline.popen(["strata.exe"], role="engine", creationflags=BREAKAWAY)
            self.assertEqual(
                popen.call_args.kwargs["creationflags"],
                NO_WINDOW | NEW_GROUP | BREAKAWAY | SUSPENDED,
            )
            lifeline.popen(["mcp.exe"], role="mcp", creationflags=0)
            self.assertEqual(popen.call_args.kwargs["creationflags"], NO_WINDOW | SUSPENDED)

    def test_lifeline_watcher_and_start_token_on_windows(self) -> None:
        from serve import lifeline

        with (
            _sim_windows(),
            mock.patch.object(lifeline.os, "name", "nt"),
            mock.patch.object(lifeline.subprocess, "run") as run,
        ):
            self.assertEqual(lifeline._start_token(999), "")
            run.assert_not_called()

        fake_child = mock.Mock(pid=54321)
        with (
            _sim_windows(),
            mock.patch.object(lifeline.os, "name", "nt"),
            mock.patch.object(lifeline, "_REAL_POPEN", mock.Mock),
            mock.patch.object(lifeline.subprocess, "Popen") as popen,
        ):
            lifeline._watch(fake_child)
            self.assertTrue(popen.call_args.kwargs["creationflags"] & NO_WINDOW)
            lifeline._watchers.pop(fake_child.pid, None)

    def test_server_popen_and_helpers_on_windows(self) -> None:
        try:
            from serve import server
        except ImportError as exc:
            self.skipTest(f"serve.server optional runtime dependency missing: {exc}")

        fake_proc = mock.Mock(pid=34567)
        with (
            _sim_windows(),
            mock.patch.object(server.os, "name", "nt"),
            mock.patch.object(server.lifeline, "popen", return_value=fake_proc) as lp,
        ):
            server.popen("engine", ["strata.exe"], creationflags=0)
            self.assertEqual(lp.call_args.kwargs["creationflags"], NO_WINDOW)

            server.popen("engine", ["strata.exe"], creationflags=BREAKAWAY)
            self.assertEqual(lp.call_args.kwargs["creationflags"], NO_WINDOW | BREAKAWAY)

        # _ensure_shape_tokenizer passes CREATE_NO_WINDOW
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "strata-hy4.exe"
            exe.write_bytes(b"exe")
            model = root / "hy4-flash.strata"
            model.write_bytes(b"m")
            tdir = root / "tok"
            cfg = {"arch": "hy4flash", "exe": str(exe), "args": ["--native", str(model)], "cwd": str(root)}
            done = subprocess.CompletedProcess([str(exe)], 1, "", "")
            with _sim_windows(), mock.patch.object(server.subprocess, "run", return_value=done) as run:
                server._ensure_shape_tokenizer(cfg, tdir)
            self.assertIsNotNone(run.call_args, "_ensure_shape_tokenizer did not invoke subprocess.run")
            self.assertEqual(run.call_args.kwargs["creationflags"], NO_WINDOW)

        # Service.ensure_loaded before_load hook passes CREATE_NO_WINDOW
        svc = object.__new__(server.Service)
        svc.loaded = lambda: False
        svc._vision_down = lambda: False
        svc.before_load = ["echo", "hi"]
        svc.before_load_timeout_s = 5.0
        svc._start_locked = lambda: None
        done_hook = subprocess.CompletedProcess(["echo", "hi"], 1, b"", b"stop")
        with (
            _sim_windows(),
            mock.patch.object(server.subprocess, "run", return_value=done_hook) as run,
        ):
            try:
                svc.ensure_loaded()
            except Exception:
                pass
        self.assertIsNotNone(run.call_args, "before_load hook did not invoke subprocess.run")
        self.assertEqual(run.call_args.kwargs["creationflags"], NO_WINDOW)


class CallSiteRuntimeTests(unittest.TestCase):
    def _assert_no_window(self, mock_fn: mock.Mock) -> None:
        self.assertTrue(mock_fn.called, "expected subprocess call was not made")
        flags = mock_fn.call_args.kwargs.get("creationflags", 0)
        self.assertNotEqual(flags & NO_WINDOW, 0, f"missing CREATE_NO_WINDOW in {mock_fn.call_args.kwargs!r}")

    def test_serve_call_sites_pass_create_no_window_on_windows(self) -> None:
        from serve import hy4_kind, mcp, oomd_pacer, telemetry
        from serve.server_parts import engines

        done_ok = subprocess.CompletedProcess([], 0, "", "")

        with _sim_windows():
            # serve/server_parts/engines.py:1053 & :1226
            with mock.patch.object(engines.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "0 80 2000\n", "")) as run:
                self.assertEqual(engines.gpu_speed_scores([0]), {0: 160000.0})
                self._assert_no_window(run)

            with mock.patch.object(engines.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "0, 8.9\n", "")) as run:
                engines.engine_arch_note({"backend": "cuda"}, built={"archs": ["sm_89"]})
                self._assert_no_window(run)

            # serve/hy4_kind.py:91
            with tempfile.TemporaryDirectory() as tmp:
                exe = Path(tmp) / "strata-poly.exe"
                exe.write_bytes(b"x")
                model = Path(tmp) / "m.strata"
                model.write_bytes(b"m")
                hy4_kind._PROBES.clear()
                with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "arch=hy4\n", "")) as run:
                    hy4_kind.probe(str(exe), ["--native", str(model)])
                    self._assert_no_window(run)

            # serve/build_fast_stream.py skips Windows cleanly (mock extension_path so sysconfig
            # is not queried under simulated sys.platform='win32' on a fresh POSIX interpreter)
            from serve import build_fast_stream
            with (
                tempfile.TemporaryDirectory() as tmp,
                mock.patch.object(
                    build_fast_stream, "extension_path", return_value=Path(tmp) / "_fast_stream.pyd"
                ),
            ):
                ok, msg = build_fast_stream.build_fast_stream(force=True, quiet=True)
            self.assertFalse(ok)
            self.assertIn("Windows", msg)

            # serve/mcp.py:279 (taskkill)
            with (
                mock.patch.object(mcp.os, "name", "nt"),
                mock.patch.object(mcp.subprocess, "run", return_value=done_ok) as run,
            ):
                mcp.StdioTransport._kill_tree(mock.Mock(pid=777, wait=mock.Mock()))
                self._assert_no_window(run)

            # serve/oomd_pacer.py:83
            with mock.patch.object(oomd_pacer.subprocess, "run", return_value=done_ok) as run:
                oomd_pacer._run(["systemctl", "is-active", "systemd-oomd"])
                self._assert_no_window(run)

            # serve/telemetry.py:622
            with mock.patch.object(telemetry.subprocess, "run", return_value=done_ok) as run:
                telemetry._dm_link_query()
                self.assertEqual(run.call_args.kwargs["creationflags"], NO_WINDOW)

        # Verify telemetry._dm_link_query returns creationflags=0 off Windows (keeps test_telemetry_adl contract)
        q1, q2 = _sim_posix()
        with q1, q2, mock.patch.object(telemetry.subprocess, "run", return_value=done_ok) as run:
            telemetry._dm_link_query()
            self.assertEqual(run.call_args.kwargs["creationflags"], 0)

    def test_strata_control_call_sites_pass_create_no_window_on_windows(self) -> None:
        from strata_control import (
            doctor,
            gpu_roles,
            procs,
            runtime,
            shape_engine,
            split_engine,
            time_skip,
            tune_machine,
            tuning,
        )

        done_ok = subprocess.CompletedProcess([], 0, "", "")

        with _sim_windows():
            # doctor._nvidia_cards
            with (
                mock.patch.object(doctor.shutil, "which", return_value="nvidia-smi.exe"),
                mock.patch.object(doctor.subprocess, "run", return_value=done_ok) as run,
            ):
                doctor._nvidia_cards()
                self._assert_no_window(run)

            # gpu_roles.nvidia_speeds
            with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "0 40 1500\n", "")) as run:
                self.assertEqual(gpu_roles.nvidia_speeds(), {0: 60000.0})
                self._assert_no_window(run)

            # procs.end_one (Windows taskkill)
            with (
                mock.patch.object(procs, "WINDOWS", True),
                mock.patch.object(procs, "is_same", return_value=True),
                mock.patch.object(procs, "start_token", return_value=None),
                mock.patch.object(procs, "drop_record"),
                mock.patch.object(procs.subprocess, "run", return_value=done_ok) as run,
            ):
                procs.end_one({"pid": 888, "token": "w:1", "cmd": ["strata.exe"]})
                self._assert_no_window(run)

            # runtime.Host._kill_child_tree (Windows taskkill fallback)
            host = object.__new__(runtime.Host)
            host.child = mock.Mock(pid=999, kill=mock.Mock())
            with (
                mock.patch.object(runtime, "WINDOWS", True),
                mock.patch("serve.winjob.terminate", return_value=False),
                mock.patch.object(runtime.subprocess, "run", return_value=done_ok) as run,
            ):
                host._kill_child_tree()
                self._assert_no_window(run)

            # shape_engine._test_start & check_geometry
            with tempfile.TemporaryDirectory() as tmp:
                exe = Path(tmp) / "strata.exe"
                exe.write_bytes(b"x")
                with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "strata 0.2.20\n", "")) as run:
                    shape_engine._test_start(exe)
                    self._assert_no_window(run)
                with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "qwen4\n", "")) as run:
                    shape_engine.check_geometry(exe, "qwen4")
                    self._assert_no_window(run)

            # split_engine.probe_nvidia_cards
            with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run:
                split_engine.probe_nvidia_cards()
                self._assert_no_window(run)

            # time_skip._run_shell (Windows Popen + timeout taskkill)
            fake_ctx = mock.MagicMock()
            fake_ctx.__enter__.return_value = fake_ctx
            fake_ctx.pid = 4321
            fake_ctx.communicate.side_effect = [subprocess.TimeoutExpired("echo", 1), ("", "")]
            with (
                mock.patch.object(time_skip.os, "name", "nt"),
                mock.patch.object(time_skip.subprocess, "Popen", return_value=fake_ctx) as popen,
                mock.patch.object(time_skip.subprocess, "run", return_value=done_ok) as run,
            ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    time_skip._run_shell("echo hi", ".", 1.0, {})
                self._assert_no_window(popen)
                self._assert_no_window(run)

            # tune_machine._run
            with mock.patch.object(tune_machine.subprocess, "run", return_value=done_ok) as run:
                tune_machine._run(["nvidia-smi"])
                self._assert_no_window(run)

            # tuning.engine_flag_inventory & engine_accepts_flag
            with tempfile.TemporaryDirectory() as tmp:
                exe = Path(tmp) / "strata.exe"
                exe.write_bytes(b"x")
                with mock.patch.object(tuning.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "  --foo\n", "")) as run:
                    tuning.engine_flag_inventory(exe)
                    self._assert_no_window(run)
                with mock.patch.object(tuning.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run:
                    tuning.engine_accepts_flag(exe, "--foo")
                    self._assert_no_window(run)

    def test_strata_cli_and_polystrata_call_sites_pass_create_no_window_on_windows(self) -> None:
        from strata_cli import bench_facts, bench_standard, cli, handover
        from strata_cli.launch import access, params, runner

        done_ok = subprocess.CompletedProcess([], 0, "", "")

        with _sim_windows():
            # bench_facts.run_cmd
            with mock.patch.object(bench_facts.subprocess, "run", return_value=done_ok) as run:
                bench_facts.run_cmd(["powershell", "-Command", "1"])
                self._assert_no_window(run)

            # bench_standard.start_engine (must preserve CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW)
            fake_proc = mock.Mock(pid=1111, poll=mock.Mock(return_value=None))
            with tempfile.TemporaryDirectory() as tmp:
                log_path = Path(tmp) / "bench.log"
                with (
                    mock.patch.object(bench_standard.subprocess, "Popen", return_value=fake_proc) as popen,
                    mock.patch("serve.winjob.contain", return_value=True),
                    mock.patch.object(bench_standard, "_start_wait", return_value=True),
                ):
                    proc = bench_standard.start_engine("demo", mock.Mock(), log_path, lambda _m: None, 5.0)
                    proc._strata_log.close()
                self.assertEqual(popen.call_args.kwargs["creationflags"], NO_WINDOW | NEW_GROUP)

            # bench_standard.stop_engine (taskkill)
            stuck = mock.Mock(pid=2222, _strata_job=False, _strata_log=None)
            stuck.poll.side_effect = [None, None, 0, 0]
            with (
                mock.patch.object(bench_standard.os, "name", "nt"),
                mock.patch.object(bench_standard.subprocess, "run", return_value=done_ok) as run,
            ):
                bench_standard.stop_engine(stuck)
                self._assert_no_window(run)

            # cli._install: windowless gets CREATE_NO_WINDOW; attached console shares console
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "setup.py").write_text("# stub\n", encoding="utf-8")
                ns = argparse.Namespace(update=False, setup_args=["--yes"])
                with (
                    mock.patch.dict(os.environ, {"STRATA_INSTALL_DIR": tmp}),
                    mock.patch.object(childenv, "has_attached_console", return_value=False),
                    mock.patch.object(cli.subprocess, "call", return_value=0) as call,
                ):
                    self.assertEqual(cli._install(ns), 0)
                    self._assert_no_window(call)
                with (
                    mock.patch.dict(os.environ, {"STRATA_INSTALL_DIR": tmp}),
                    mock.patch.object(childenv, "has_attached_console", return_value=True),
                    mock.patch.object(cli.subprocess, "call", return_value=0) as call,
                ):
                    self.assertEqual(cli._install(ns), 0)
                    self.assertNotIn("creationflags", call.call_args.kwargs)

            # handover.maybe_hand_over (Windows path: windowless vs attached console)
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "control" / "9.9.9"
                py = d / "python" / "python.exe"
                with (
                    mock.patch.object(handover, "find_target", return_value=(d, "9.9.9", None)),
                    mock.patch.object(handover, "bundled_python", return_value=py),
                    mock.patch.object(handover.os, "name", "nt"),
                    mock.patch.object(childenv, "has_attached_console", return_value=False),
                    mock.patch.object(handover.subprocess, "call", return_value=0) as call,
                ):
                    rc = handover.maybe_hand_over(
                        ["--version"],
                        environ={handover.ENV_CHECKOUT: "1"},
                        running="0.1.0",
                    )
                    self.assertEqual(rc, 0)
                    self._assert_no_window(call)
                with (
                    mock.patch.object(handover, "find_target", return_value=(d, "9.9.9", None)),
                    mock.patch.object(handover, "bundled_python", return_value=py),
                    mock.patch.object(handover.os, "name", "nt"),
                    mock.patch.object(childenv, "has_attached_console", return_value=True),
                    mock.patch.object(handover.subprocess, "call", return_value=0) as call,
                ):
                    rc = handover.maybe_hand_over(
                        ["--version"],
                        environ={handover.ENV_CHECKOUT: "1"},
                        running="0.1.0",
                    )
                    self.assertEqual(rc, 0)
                    self.assertNotIn("creationflags", call.call_args.kwargs)

            # launch/access.py: _run, cloudflared_version, start_tunnel
            with mock.patch.object(access.subprocess, "run", return_value=done_ok) as run:
                access._run(["tailscale.exe", "status"])
                self._assert_no_window(run)

            access._cf_seen.clear()
            with tempfile.TemporaryDirectory() as tmp:
                cf = Path(tmp) / "cloudflared.exe"
                cf.write_bytes(b"cf")
                with (
                    mock.patch.object(access, "WINDOWS", True),
                    mock.patch.object(access.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "cloudflared version 2026.5.0", "")) as run,
                ):
                    self.assertEqual(access.cloudflared_version(str(cf)), "2026.5.0")
                    self._assert_no_window(run)

            tproc = mock.Mock(pid=3333)
            tproc.poll.return_value = None
            with (
                tempfile.TemporaryDirectory() as tmp,
                mock.patch.object(access, "WINDOWS", True),
                mock.patch.object(access, "find_cloudflared", return_value="cloudflared.exe"),
                mock.patch.object(access, "tunnel_info", return_value=None),
                mock.patch.object(access, "stop_tunnel"),
                mock.patch.object(access, "_state_dir", return_value=Path(tmp)),
                mock.patch.object(access, "cloudflared_procs", return_value=[]),
                mock.patch.object(
                    access.subprocess,
                    "Popen",
                    side_effect=lambda *a, **k: (
                        k["stdout"].write(b"https://demo-url.trycloudflare.com"),
                        k["stdout"].flush(),
                        tproc,
                    )[2],
                ) as popen,
                mock.patch("strata_control.procs.start_token", return_value="w:1"),
                mock.patch("strata_control.procs.command_line", return_value=["cloudflared.exe"]),
            ):
                url, _msg = access.start_tunnel("demo", 8080, wait=2)
                self.assertEqual(url, "https://demo-url.trycloudflare.com")
                self.assertEqual(popen.call_args.kwargs["creationflags"], NO_WINDOW | NEW_GROUP)

            # launch/params.py: engine_help_text
            with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "  --help\n", "")) as run:
                self.assertIn("--help", params.engine_help_text("strata.exe") or "")
                self._assert_no_window(run)

            # launch/runner.py: Runner._spawn
            r_obj = object.__new__(runner.Runner)
            r_obj.children = []
            r_obj.components_dir = None
            with mock.patch.object(runner.subprocess, "Popen", return_value=mock.Mock()) as popen:
                r_obj._spawn(["python.exe", "-c", "pass"])
                self._assert_no_window(popen)

            # terminal/polystrata.py: Server.__init__ launches via winjob.start_contained with CREATE_NO_WINDOW
            import polystrata
            from serve import winjob

            child = mock.Mock(pid=4444)
            child.poll.return_value = None
            with (
                mock.patch.object(winjob.os, "name", "nt"),
                mock.patch.object(polystrata.terminal, "api", side_effect=[(0, {}), (200, {"loaded": True})]),
                mock.patch.object(winjob.subprocess, "Popen", return_value=child) as popen,
                mock.patch.object(winjob, "contain", return_value=True) as contain,
                mock.patch.object(winjob, "_resume", return_value=True),
            ):
                polystrata.Server({"id": "demo", "config": "strata-demo.json"}, 8080, "", quiet=True)
                self.assertEqual(popen.call_args.kwargs["creationflags"], NO_WINDOW | SUSPENDED)
                contain.assert_called_once_with(child)

            # Server enforces require_job=True so refused containment terminates and never leaves an orphan
            refused = mock.Mock(pid=4445)
            with (
                mock.patch.object(winjob.os, "name", "nt"),
                mock.patch.object(polystrata.terminal, "api", return_value=(0, {})),
                mock.patch.object(winjob.subprocess, "Popen", return_value=refused),
                mock.patch.object(winjob, "contain", return_value=False),
                mock.patch.object(winjob, "_resume") as resume,
            ):
                with self.assertRaises(OSError):
                    polystrata.Server({"id": "demo", "config": "strata-demo.json"}, 8080, "", quiet=True)
                resume.assert_not_called()
                refused.kill.assert_called_once_with()
                refused.wait.assert_called_once_with(10)

    def test_polystrata_server_closes_child_if_interrupted_during_startup(self) -> None:
        import polystrata

        child = mock.Mock(pid=5555)
        child.poll.return_value = None
        with (
            mock.patch.object(
                polystrata.terminal,
                "api",
                side_effect=[(0, {}), (200, {"loaded": False}), KeyboardInterrupt()],
            ),
            mock.patch.object(polystrata.winjob, "start_contained", return_value=child),
            mock.patch.object(polystrata.time, "sleep"),
        ):
            with self.assertRaises(KeyboardInterrupt):
                polystrata.Server({"id": "demo", "config": "strata-demo.json"}, 8080, "", quiet=True)
        child.terminate.assert_called_once_with()
        child.wait.assert_called_once_with(timeout=90)

    def test_sysinfo_block_wmi_prevents_platform_syscmd_ver_console_flash(self) -> None:
        import platform
        from strata_control import sysinfo

        def fresh_unblocked_ver(*_a, **_k):
            raise AssertionError("original _syscmd_ver was called")

        def fresh_unblocked_wmi(*_a, **_k):
            raise AssertionError("original _wmi_query was called")

        class _FakeKey:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        vals = {
            "CurrentMajorVersionNumber": (10, 4),
            "CurrentMinorVersionNumber": (0, 4),
            "CurrentBuildNumber": ("26200", 1),
        }
        fake_winreg = types.SimpleNamespace(
            HKEY_LOCAL_MACHINE=0x80000002,
            OpenKeyEx=lambda _root, _sub: _FakeKey(),
            QueryValueEx=lambda _k, name: vals[name],
        )

        with (
            mock.patch.object(sysinfo.sys, "platform", "win32"),
            mock.patch.dict(sys.modules, {"winreg": fake_winreg}),
            mock.patch.object(platform, "_syscmd_ver", fresh_unblocked_ver, create=True),
            mock.patch.object(platform, "_wmi_query", fresh_unblocked_wmi, create=True),
            mock.patch.object(subprocess, "check_output", side_effect=AssertionError("cmd ver spawned")),
        ):
            self.assertTrue(sysinfo.block_wmi())
            first = platform._syscmd_ver
            self.assertIsNot(first, fresh_unblocked_ver)
            self.assertTrue(getattr(first, "strata_blocked", False))
            self.assertEqual(platform._syscmd_ver(), ("", "", "10.0.26200"))
            # Idempotent re-entry does not re-wrap
            self.assertTrue(sysinfo.block_wmi())
            self.assertIs(platform._syscmd_ver, first)

            # Registry error falls back cleanly without raising or spawning cmd.exe
            fake_winreg.OpenKeyEx = mock.Mock(side_effect=OSError("access denied"))
            self.assertEqual(platform._syscmd_ver("Windows", "11", "fallback"), ("Windows", "11", "fallback"))


if __name__ == "__main__":
    unittest.main()
