"""Fail-closed unit and integration tests for terminal/tools/run_unittest_parallel.py.

Pure stdlib only so this suite runs under both `python3 -m unittest` and `pytest`.

    python3 -m unittest -v terminal/tools/test_run_unittest_parallel.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = TOOLS_DIR.parent
REPO_ROOT = TERMINAL_DIR.parent
RUNNER_SCRIPT = TOOLS_DIR / "run_unittest_parallel.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import run_unittest_parallel as RUP  # noqa: E402

SERIAL_SUMMARY_RE = re.compile(
    r"(?:^|[\r\n])Ran (\d+) tests? in [0-9.]+s\r?\n\s*(OK(?:\s*\([^)]*\))?)\s*\Z"
)
SERIAL_SKIPPED_RE = re.compile(r"\bskipped=(\d+)\b")


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _run_runner(
    *args: str,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(RUNNER_SCRIPT), *args],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _parse_serial_unittest_summary(stderr_text: str) -> tuple[int, int]:
    match = SERIAL_SUMMARY_RE.search(stderr_text)
    if match is None:
        raise AssertionError(f"serial unittest summary not found in:\n{stderr_text}")
    tests_run = int(match.group(1))
    status = match.group(2)
    skip_match = SERIAL_SKIPPED_RE.search(status)
    skipped = int(skip_match.group(1)) if skip_match else 0
    return tests_run, skipped


class TestWorkerResultValidation(unittest.TestCase):
    def test_load_worker_result_rejects_missing_corrupt_mismatched_and_invalid_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = _write(root / "test_a.py", "")
            other = _write(root / "other.py", "")
            res_path = root / "result.json"

            # Missing file
            data, err = RUP._load_worker_result(res_path, "test_a", expected)
            self.assertIsNone(data)
            self.assertIn("missing worker result file", err)

            # Corrupt JSON
            _write(res_path, "{bad json")
            data, err = RUP._load_worker_result(res_path, "test_a", expected)
            self.assertIsNone(data)
            self.assertIn("invalid worker result JSON", err)

            # Non-dict JSON
            _write(res_path, "[]")
            data, err = RUP._load_worker_result(res_path, "test_a", expected)
            self.assertIsNone(data)
            self.assertIn("not an object", err)

            base = {
                "module": "test_a",
                "module_file": str(expected),
                "tests_run": 1,
                "skipped": 0,
                "failures": 0,
                "errors": 0,
                "expected_failures": 0,
                "unexpected_successes": 0,
                "was_successful": True,
                "passed_test_ids": ["test_a.Case.test_ok"],
                "failed_test_ids": [],
                "retryable_failures": False,
            }

            # Mismatched module name
            _write(res_path, json.dumps({**base, "module": "test_other"}))
            data, err = RUP._load_worker_result(res_path, "test_a", expected)
            self.assertIsNone(data)
            self.assertIn("module mismatch", err)

            # Mismatched module_file
            _write(res_path, json.dumps({**base, "module_file": str(other)}))
            data, err = RUP._load_worker_result(res_path, "test_a", expected)
            self.assertIsNone(data)
            self.assertIn("imported", err)

            # Invalid field types / values
            for bad_patch in (
                {"tests_run": True},
                {"skipped": -1},
                {"was_successful": 1},
                {"retryable_failures": 1},
                {"passed_test_ids": "not-a-list"},
                {"passed_test_ids": [""]},
                {"failed_test_ids": [123]},
            ):
                _write(res_path, json.dumps({**base, **bad_patch}))
                data, err = RUP._load_worker_result(res_path, "test_a", expected)
                self.assertIsNone(data, f"accepted invalid payload: {bad_patch}")
                self.assertIn("invalid", err)

            # Valid payload passes
            _write(res_path, json.dumps(base))
            data, err = RUP._load_worker_result(res_path, "test_a", expected)
            self.assertIsNotNone(data)
            self.assertEqual(err, "")

    def test_format_worker_status_variants(self):
        base = {
            "tests_run": 2,
            "skipped": 0,
            "failures": 0,
            "errors": 0,
            "expected_failures": 0,
            "unexpected_successes": 0,
            "was_successful": True,
        }
        self.assertEqual(RUP._format_worker_status(base), "OK")
        self.assertEqual(
            RUP._format_worker_status({**base, "skipped": 1, "expected_failures": 2}),
            "OK (skipped=1, expected failures=2)",
        )
        self.assertEqual(
            RUP._format_worker_status({**base, "was_successful": False, "failures": 1, "errors": 2}),
            "FAILED (failures=1, errors=2)",
        )


class TestDiscoveryAndReportLogic(unittest.TestCase):
    def test_lpt_size_ordering_and_tie_breaking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "test_small.py", "import unittest\n")
            _write(root / "test_large.py", "import unittest\n" + ("# pad\n" * 400))
            _write(root / "test_tie_b.py", "import unittest\n" + ("# mid\n" * 50))
            _write(root / "test_tie_a.py", "import unittest\n" + ("# mid\n" * 50))

            discovered = RUP.discover_test_modules(root, pattern="test_*.py")
            self.assertEqual(
                [m.module for m in discovered],
                ["test_large", "test_tie_a", "test_tie_b", "test_small"],
            )
            self.assertGreater(discovered[0].size_bytes, discovered[1].size_bytes)
            self.assertEqual(discovered[1].size_bytes, discovered[2].size_bytes)
            self.assertGreater(discovered[2].size_bytes, discovered[3].size_bytes)

    def test_top_level_dir_and_invalid_paths_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "pkg"
            _write(pkg / "__init__.py", "")
            _write(pkg / "test_alpha.py", "import unittest\n")

            discovered = RUP.discover_test_modules(pkg, pattern="test_*.py", top_level_dir=root)
            self.assertEqual([m.module for m in discovered], ["pkg.test_alpha"])

            other = root / "other"
            other.mkdir()
            with self.assertRaises(ValueError):
                RUP.discover_test_modules(pkg, pattern="test_*.py", top_level_dir=other)

            _write(pkg / "test-bad.py", "import unittest\n")
            with self.assertRaises(ValueError):
                RUP.discover_test_modules(pkg, pattern="test*.py", top_level_dir=root)

    def test_discovery_prunes_hidden_pycache_and_non_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "test_root.py", "import unittest\n")
            _write(root / ".hidden" / "__init__.py", "")
            _write(root / ".hidden" / "test_hidden.py", "import unittest\n")
            _write(root / "__pycache__" / "__init__.py", "")
            _write(root / "__pycache__" / "test_cached.py", "import unittest\n")
            _write(root / "nonpkg" / "test_nonpkg.py", "import unittest\n")
            _write(root / "sub" / "__init__.py", "")
            _write(root / "sub" / "test_sub.py", "import unittest\n")

            discovered = RUP.discover_test_modules(root, pattern="test_*.py")
            self.assertEqual(sorted(m.module for m in discovered), ["sub.test_sub", "test_root"])

    def test_build_report_zero_tests_rule(self):
        zero_ok = RUP.FileResult(
            module="test_zero",
            path=Path("/tmp/test_zero.py"),
            size_bytes=10,
            passed=True,
            returncode=0,
            timed_out=False,
            tests_run=0,
            skipped=0,
            status="OK",
            reason="",
            duration_s=0.01,
            output="",
        )
        one_ok = RUP.FileResult(
            module="test_one",
            path=Path("/tmp/test_one.py"),
            size_bytes=20,
            passed=True,
            returncode=0,
            timed_out=False,
            tests_run=1,
            skipped=0,
            status="OK",
            reason="",
            duration_s=0.01,
            output="",
        )
        only_zero = RUP.build_report(
            start_dir=Path("/tmp"),
            pattern="test_*.py",
            jobs=2,
            results=[zero_ok],
            duration_s=0.05,
        )
        self.assertFalse(only_zero["passed"])
        self.assertEqual(only_zero["tests_run"], 0)

        mixed = RUP.build_report(
            start_dir=Path("/tmp"),
            pattern="test_*.py",
            jobs=2,
            results=[zero_ok, one_ok],
            duration_s=0.05,
        )
        self.assertTrue(mixed["passed"])
        self.assertEqual(mixed["tests_run"], 1)
        self.assertEqual([r["module"] for r in mixed["results"]], ["test_one", "test_zero"])

    def test_real_repo_terminal_serve_discovery_parity(self):
        serve_dir = TERMINAL_DIR / "serve"
        modules = RUP.discover_test_modules(
            serve_dir, pattern="test_*.py", top_level_dir=TERMINAL_DIR
        )
        self.assertGreaterEqual(len(modules), 200)

        discovered_paths = {m.path.resolve() for m in modules}
        expected_paths = {p.resolve() for p in serve_dir.rglob("test_*.py")}
        self.assertEqual(discovered_paths, expected_paths)

        names = [m.module for m in modules]
        self.assertEqual(len(names), len(set(names)), "duplicate module names discovered")
        for item in modules:
            self.assertTrue(item.path.is_file(), f"missing path: {item.path}")
            self.assertEqual(item.path.suffix, ".py")
            self.assertTrue(item.module.startswith("serve."), item.module)
            self.assertTrue(
                all(part.isidentifier() for part in item.module.split(".")),
                f"invalid module name: {item.module}",
            )
        expected_order = sorted(modules, key=lambda m: (-m.size_bytes, m.module))
        self.assertEqual(modules, expected_order)

        # End-to-end check on a real stdlib-only terminal/serve test using --top-level-dir terminal.
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "serve_appendlog.json"
            proc = _run_runner(
                "--start-dir",
                "terminal/serve",
                "--top-level-dir",
                "terminal",
                "--pattern",
                "test_appendlog.py",
                "--jobs",
                "1",
                "--json",
                str(report_path),
                cwd=REPO_ROOT,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["files_total"], 1)
            self.assertGreaterEqual(report["tests_run"], 1)
            self.assertEqual(report["results"][0]["module"], "serve.test_appendlog")


class TestRunnerEndToEnd(unittest.TestCase):
    def test_happy_path_exact_parity_with_serial_unittest_discover(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "suite"
            report_path = root / "report.json"

            _write(
                fixture / "test_one.py",
                """import unittest

class OneTest(unittest.TestCase):
    def test_single(self):
        self.assertEqual(2 + 2, 4)
""",
            )
            _write(
                fixture / "test_many.py",
                """import unittest

class ManyTests(unittest.TestCase):
    def test_pass_a(self):
        self.assertTrue(True)

    @unittest.skip("intentional skip")
    def test_skipped(self):
        self.fail("should not execute")

    @unittest.expectedFailure
    def test_expected_failure(self):
        self.assertEqual(1, 2)
""",
            )
            _write(fixture / "sub" / "__init__.py", "")
            _write(
                fixture / "sub" / "test_nested.py",
                """import unittest

class NestedTests(unittest.TestCase):
    def test_nested_pass(self):
        self.assertEqual("ok", "ok")
""",
            )
            # Non-package and hidden directories must be ignored just like unittest discover.
            _write(
                fixture / "nonpkg" / "test_ignored.py",
                """import unittest

class Ignored(unittest.TestCase):
    def test_should_not_run(self):
        self.fail("non-package directory must not be discovered")
""",
            )
            _write(
                fixture / ".hidden" / "test_hidden.py",
                """import unittest

class Hidden(unittest.TestCase):
    def test_should_not_run(self):
        self.fail("hidden directory must not be discovered")
""",
            )

            serial = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", str(fixture), "-p", "test_*.py"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(serial.returncode, 0, serial.stdout + serial.stderr)
            serial_tests_run, serial_skipped = _parse_serial_unittest_summary(serial.stderr)

            parallel = _run_runner(
                "--start-dir",
                str(fixture),
                "--pattern",
                "test_*.py",
                "--jobs",
                "2",
                "--json",
                str(report_path),
                cwd=root,
            )
            self.assertEqual(parallel.returncode, 0, parallel.stdout + parallel.stderr)
            self.assertIn(
                f"Ran {serial_tests_run} tests across 3 files in ",
                parallel.stdout,
            )
            self.assertIn(f"OK (skipped={serial_skipped})", parallel.stdout)

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["schema_version"], 1)
            self.assertTrue(report["passed"])
            self.assertEqual(report["jobs"], 2)
            self.assertEqual(report["pattern"], "test_*.py")
            self.assertEqual(report["files_total"], 3)
            self.assertEqual(report["files_passed"], 3)
            self.assertEqual(report["files_failed"], 0)
            self.assertEqual(report["tests_run"], serial_tests_run)
            self.assertEqual(report["skipped"], serial_skipped)
            self.assertEqual(
                [r["module"] for r in report["results"]],
                ["sub.test_nested", "test_many", "test_one"],
            )

    def test_cwd_shadowing_runs_discovered_file_not_cwd_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Shadow file in cwd passes; discovered file in sub/ fails.
            _write(
                root / "test_shadow.py",
                """import unittest

class RootShadow(unittest.TestCase):
    def test_ok(self):
        self.assertTrue(True)
""",
            )
            _write(
                root / "sub" / "test_shadow.py",
                """import unittest

class SubShadow(unittest.TestCase):
    def test_must_run_sub(self):
        self.fail("sub shadow sentinel failure")
""",
            )
            report_path = root / "shadow.json"
            proc = _run_runner(
                "--start-dir",
                "sub",
                "--jobs",
                "1",
                "--json",
                str(report_path),
                cwd=root,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("sub shadow sentinel failure", proc.stdout)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(report["files_failed"], 1)

    def test_zero_testcase_file_alongside_real_test_passes_but_alone_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mixed_dir = root / "mixed"
            _write(
                mixed_dir / "test_real.py",
                """import unittest

class RealCase(unittest.TestCase):
    def test_passes(self):
        self.assertEqual(1, 1)
""",
            )
            # Pytest-style module with 0 unittest.TestCase subclasses (like test_trace_events.py).
            _write(
                mixed_dir / "test_pytest_style.py",
                """def test_plain_function():
    assert 1 + 1 == 2
""",
            )
            mixed_json = root / "mixed.json"
            mixed_proc = _run_runner(
                "--start-dir", str(mixed_dir), "--jobs", "2", "--json", str(mixed_json)
            )
            self.assertEqual(mixed_proc.returncode, 0, mixed_proc.stdout + mixed_proc.stderr)
            mixed_report = json.loads(mixed_json.read_text(encoding="utf-8"))
            self.assertTrue(mixed_report["passed"])
            self.assertEqual(mixed_report["files_total"], 2)
            self.assertEqual(mixed_report["files_passed"], 2)
            self.assertEqual(mixed_report["files_failed"], 0)
            self.assertEqual(mixed_report["tests_run"], 1)

            alone_dir = root / "alone"
            _write(
                alone_dir / "test_pytest_style.py",
                """def test_plain_function():
    assert 1 + 1 == 2
""",
            )
            alone_json = root / "alone.json"
            alone_proc = _run_runner(
                "--start-dir", str(alone_dir), "--jobs", "1", "--json", str(alone_json)
            )
            self.assertEqual(alone_proc.returncode, 1)
            self.assertIn("0 tests ran", alone_proc.stderr)
            alone_report = json.loads(alone_json.read_text(encoding="utf-8"))
            self.assertFalse(alone_report["passed"])
            self.assertEqual(alone_report["tests_run"], 0)

    def test_normal_assertion_failure_exits_1_and_prints_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "report.json"
            _write(
                root / "test_pass.py",
                """import unittest

class PassCase(unittest.TestCase):
    def test_ok(self):
        self.assertTrue(True)
""",
            )
            _write(
                root / "test_fail.py",
                """import unittest

class FailCase(unittest.TestCase):
    def test_boom(self):
        self.assertEqual(1, 2, "expected mismatch sentinel")
""",
            )
            proc = _run_runner(
                "--start-dir", str(root), "--jobs", "2", "--json", str(report_path)
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("=== FAIL: test_fail", proc.stdout)
            self.assertIn("AssertionError", proc.stdout)
            self.assertIn("expected mismatch sentinel", proc.stdout)
            self.assertIn("FAILED (failed_files=1, skipped=0)", proc.stdout)

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(report["files_passed"], 1)
            self.assertEqual(report["files_failed"], 1)

    def test_collection_import_and_syntax_errors_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "report.json"
            _write(root / "test_bad_import.py", "import definitely_missing_module_987654321\n")
            _write(root / "test_bad_syntax.py", "def broken(:\n    pass\n")

            proc = _run_runner(
                "--start-dir", str(root), "--jobs", "2", "--json", str(report_path)
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("=== FAIL: test_bad_import", proc.stdout)
            self.assertIn("ModuleNotFoundError", proc.stdout)
            self.assertIn("=== FAIL: test_bad_syntax", proc.stdout)
            self.assertIn("SyntaxError", proc.stdout)

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(report["files_failed"], 2)

    def test_hard_crash_and_deceptive_exit_zero_both_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crash_dir = root / "crash"
            _write(
                crash_dir / "test_crash.py",
                """import os, unittest

class CrashCase(unittest.TestCase):
    def test_hard_exit(self):
        os._exit(2)
""",
            )
            crash_report = root / "crash.json"
            crash_proc = _run_runner(
                "--start-dir", str(crash_dir), "--jobs", "1", "--json", str(crash_report)
            )
            self.assertEqual(crash_proc.returncode, 1)
            self.assertIn("=== FAIL: test_crash", crash_proc.stdout)
            crash_data = json.loads(crash_report.read_text(encoding="utf-8"))
            self.assertFalse(crash_data["passed"])
            self.assertEqual(crash_data["results"][0]["returncode"], 2)

            deceptive_dir = root / "deceptive"
            _write(
                deceptive_dir / "test_deceptive.py",
                """import os, sys, unittest

class DeceptiveCase(unittest.TestCase):
    def test_early_zero_exit(self):
        sys.stdout.write("Ran 1 test in 0.001s\\n\\nOK\\n")
        sys.stdout.flush()
        sys.stderr.write("Ran 1 test in 0.001s\\n\\nOK\\n")
        sys.stderr.flush()
        os._exit(0)
""",
            )
            deceptive_report = root / "deceptive.json"
            deceptive_proc = _run_runner(
                "--start-dir", str(deceptive_dir), "--jobs", "1", "--json", str(deceptive_report)
            )
            self.assertEqual(deceptive_proc.returncode, 1)
            self.assertIn("=== FAIL: test_deceptive", deceptive_proc.stdout)
            self.assertIn("missing worker result file", deceptive_proc.stdout)
            deceptive_data = json.loads(deceptive_report.read_text(encoding="utf-8"))
            self.assertFalse(deceptive_data["passed"])
            self.assertEqual(deceptive_data["files_failed"], 1)
            self.assertEqual(deceptive_data["results"][0]["returncode"], 0)
            self.assertIn("missing worker result file", deceptive_data["results"][0]["reason"])

    def test_subprocess_timeout_kills_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "timeout.json"
            _write(
                root / "test_slow.py",
                """import time, unittest

class SlowCase(unittest.TestCase):
    def test_hang(self):
        print("starting slow test", flush=True)
        time.sleep(30)
""",
            )
            t0 = time.monotonic()
            proc = _run_runner(
                "--start-dir",
                str(root),
                "--jobs",
                "1",
                "--timeout",
                "1.5",
                "--json",
                str(report_path),
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(proc.returncode, 1)
            self.assertLess(elapsed, 15.0, f"timeout took too long: {elapsed:.2f}s")
            self.assertIn("=== FAIL: test_slow", proc.stdout)
            self.assertIn("timed out", proc.stdout)
            self.assertIn("starting slow test", proc.stdout)

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(report["files_failed"], 1)
            self.assertTrue(report["results"][0]["timed_out"])
            self.assertIn("timed out", report["results"][0]["reason"])

    @unittest.skipIf(os.name == "nt", "POSIX process group test")
    def test_posix_timeout_kills_sigterm_ignoring_grandchild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid_file = root / "grandchild.pid"
            report_path = root / "grandchild_timeout.json"
            _write(
                root / "test_grandchild.py",
                f"""from pathlib import Path
import subprocess, sys, time, unittest

GRANDCHILD_CODE = '''
import os, signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
p = Path({str(pid_file)!r})
tmp = p.with_suffix(".tmp")
tmp.write_text(str(os.getpid()), encoding="utf-8")
os.replace(tmp, p)
time.sleep(60)
'''

class GrandchildCase(unittest.TestCase):
    def test_spawns_sigterm_ignoring_grandchild(self):
        subprocess.Popen(
            [sys.executable, "-c", GRANDCHILD_CODE],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 5.0
        while not Path({str(pid_file)!r}).is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(60)
""",
            )
            proc = _run_runner(
                "--start-dir",
                str(root),
                "--jobs",
                "1",
                "--timeout",
                "1.5",
                "--json",
                str(report_path),
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["results"][0]["timed_out"])
            self.assertTrue(pid_file.is_file(), "grandchild did not start before timeout")
            grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())

            dead = False
            try:
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    try:
                        os.kill(grandchild_pid, 0)
                    except ProcessLookupError:
                        dead = True
                        break
                    time.sleep(0.05)
                self.assertTrue(
                    dead,
                    f"SIGTERM-ignoring grandchild PID {grandchild_pid} survived timeout cleanup",
                )
            finally:
                if not dead:
                    try:
                        os.kill(grandchild_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_empty_discovery_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_dir = root / "empty"
            empty_dir.mkdir()
            empty_json = root / "empty.json"

            proc_empty = _run_runner(
                "--start-dir", str(empty_dir), "--jobs", "2", "--json", str(empty_json)
            )
            self.assertEqual(proc_empty.returncode, 1)
            self.assertIn("discovered 0 test files", proc_empty.stderr)
            empty_report = json.loads(empty_json.read_text(encoding="utf-8"))
            self.assertFalse(empty_report["passed"])
            self.assertEqual(empty_report["files_total"], 0)

    def test_isolation_guards_forbid_module_and_require_venv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "ran.marker"
            _write(
                root / "test_marker.py",
                f"""from pathlib import Path
import unittest

class MarkerCase(unittest.TestCase):
    def test_write(self):
        Path({str(marker)!r}).write_text("executed", encoding="utf-8")
""",
            )

            # --forbid-module sys must fail with exit 2 before running any test.
            proc = _run_runner(
                "--start-dir", str(root), "--forbid-module", "sys", "--jobs", "1"
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("sys", proc.stderr)
            self.assertFalse(marker.exists(), "tests ran despite --forbid-module failure")

            # --require-venv must fail with exit 2 when sys.prefix == sys.base_prefix.
            stderr_buf = io.StringIO()
            with mock.patch.object(sys, "prefix", sys.base_prefix):
                with contextlib.redirect_stderr(stderr_buf):
                    rc = RUP.main(["--start-dir", str(root), "--require-venv", "--jobs", "1"])
            self.assertEqual(rc, 2)
            self.assertIn("--require-venv", stderr_buf.getvalue())
            self.assertFalse(marker.exists(), "tests ran despite --require-venv failure")

            # Passing venv check (prefix != base_prefix) executes the test normally.
            stdout_buf = io.StringIO()
            with mock.patch.object(sys, "prefix", sys.base_prefix + "_simulated_venv"):
                with contextlib.redirect_stdout(stdout_buf):
                    rc_ok = RUP.main(["--start-dir", str(root), "--require-venv", "--jobs", "1"])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(marker.exists())

    def test_workers_receive_distinct_temp_dirs_and_exact_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_a = root / "worker_a.json"
            out_b = root / "worker_b.json"

            template = """import json, os, sys, unittest
from pathlib import Path

class EnvProbe(unittest.TestCase):
    def test_probe(self):
        payload = {
            "TMP": os.environ.get("TMP"),
            "TEMP": os.environ.get("TEMP"),
            "TMPDIR": os.environ.get("TMPDIR"),
            "executable": sys.executable,
            "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
            "PYTHONUNBUFFERED": os.environ.get("PYTHONUNBUFFERED"),
            "PYTHONUTF8": os.environ.get("PYTHONUTF8"),
            "PYTHONPATH": os.environ.get("PYTHONPATH"),
        }
        Path(%r).write_text(json.dumps(payload), encoding="utf-8")
"""
            _write(root / "test_probe_a.py", template % str(out_a))
            _write(root / "test_probe_b.py", template % str(out_b))

            env = dict(os.environ)
            sentinel_pp = str(root / "existing_pp")
            env["PYTHONPATH"] = sentinel_pp
            proc = _run_runner("--start-dir", str(root), "--jobs", "2", env=env)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

            data_a = json.loads(out_a.read_text(encoding="utf-8"))
            data_b = json.loads(out_b.read_text(encoding="utf-8"))

            for data in (data_a, data_b):
                self.assertTrue(data["TMP"])
                self.assertEqual(data["TMP"], data["TEMP"])
                self.assertEqual(data["TMP"], data["TMPDIR"])
                self.assertIn("unittest-worker-", Path(data["TMP"]).name)
                self.assertFalse(Path(data["TMP"]).exists(), "worker temp dir was not cleaned up")
                self.assertEqual(
                    Path(data["executable"]).resolve(),
                    Path(sys.executable).resolve(),
                )
                self.assertEqual(data["PYTHONDONTWRITEBYTECODE"], "1")
                self.assertEqual(data["PYTHONUNBUFFERED"], "1")
                self.assertEqual(data["PYTHONUTF8"], "1")
                pp_parts = data["PYTHONPATH"].split(os.pathsep)
                self.assertEqual(Path(pp_parts[0]).resolve(), root.resolve())
                self.assertIn(sentinel_pp, pp_parts[1:])

            self.assertNotEqual(data_a["TMPDIR"], data_b["TMPDIR"])

    def test_atexit_stdout_and_stderr_output_do_not_break_passing_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "atexit.json"
            _write(
                root / "test_atexit_output.py",
                """import atexit, sys, unittest

atexit.register(lambda: sys.stdout.write("late atexit stdout without newline"))
atexit.register(lambda: sys.stderr.write("late atexit stderr warning\\n"))

class LateOutputCase(unittest.TestCase):
    def test_writes_stdout_and_registers_atexit(self):
        sys.stdout.write("during test stdout without newline")
        self.assertTrue(True)
""",
            )
            proc = _run_runner(
                "--start-dir", str(root), "--jobs", "1", "--json", str(report_path)
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["tests_run"], 1)

    def test_module_level_skip_test_alongside_passing_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "mod_skip.json"
            _write(
                root / "test_ok.py",
                """import unittest

class OkCase(unittest.TestCase):
    def test_pass(self):
        self.assertTrue(True)
""",
            )
            _write(
                root / "test_mod_skip.py",
                """import unittest
raise unittest.SkipTest("platform-specific module skip")
""",
            )
            proc = _run_runner(
                "--start-dir", str(root), "--jobs", "2", "--json", str(report_path)
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["files_total"], 2)
            self.assertEqual(report["files_passed"], 2)
            self.assertEqual(report["tests_run"], 1)
            self.assertGreaterEqual(report["skipped"], 1)

    def test_nested_fake_summary_does_not_fool_worker_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "nested.json"
            _write(
                root / "test_nested_output.py",
                """import sys, unittest

class NestedOutputCase(unittest.TestCase):
    def test_prints_fake_summary(self):
        print("Ran 999 tests in 0.01s\\n\\nOK (skipped=77)", flush=True)
        print("Ran 888 tests in 0.02s\\n\\nOK (skipped=55)", file=sys.stderr, flush=True)
        self.assertTrue(True)
""",
            )
            proc = _run_runner(
                "--start-dir", str(root), "--jobs", "1", "--json", str(report_path)
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["tests_run"], 1)
            self.assertEqual(report["skipped"], 0)

    def test_retry_flakes_disabled_by_default_never_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counter = root / "count.txt"
            report_path = root / "report.json"
            _write(
                root / "test_transient.py",
                f"""from pathlib import Path
import unittest

COUNTER = Path({str(counter)!r})

class TransientCase(unittest.TestCase):
    def test_flips_on_second_run(self):
        n = int(COUNTER.read_text(encoding="utf-8")) if COUNTER.exists() else 0
        n += 1
        COUNTER.write_text(str(n), encoding="utf-8")
        if n == 1:
            self.fail("transient first-run failure")
""",
            )
            proc = _run_runner("--start-dir", str(root), "--jobs", "1", "--json", str(report_path))
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(int(counter.read_text(encoding="utf-8")), 1)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(report["flaky"], [])

    def test_retry_flakes_recovers_transient_failure_without_inflating_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            steady_counter = root / "steady.txt"
            flaky_counter = root / "flaky.txt"
            report_path = root / "report.json"
            _write(
                root / "test_flaky.py",
                f"""from pathlib import Path
import unittest

STEADY = Path({str(steady_counter)!r})
FLAKY = Path({str(flaky_counter)!r})

def _bump(path: Path) -> int:
    n = int(path.read_text(encoding="utf-8")) if path.exists() else 0
    n += 1
    path.write_text(str(n), encoding="utf-8")
    return n

class FlakyCase(unittest.TestCase):
    def test_steady_pass(self):
        _bump(STEADY)
        self.assertTrue(True)

    @unittest.skip("always skipped")
    def test_skipped(self):
        self.fail("should never run")

    def test_flaky_once(self):
        if _bump(FLAKY) == 1:
            self.fail("transient failure on parallel pass")
""",
            )

            env_local = dict(os.environ)
            env_local.pop("GITHUB_ACTIONS", None)
            proc = _run_runner(
                "--start-dir",
                str(root),
                "--jobs",
                "2",
                "--retry-flakes",
                "1",
                "--json",
                str(report_path),
                env=env_local,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(int(steady_counter.read_text(encoding="utf-8")), 1)
            self.assertEqual(int(flaky_counter.read_text(encoding="utf-8")), 2)

            expected_tid = "test_flaky.FlakyCase.test_flaky_once"
            self.assertIn("FLAKY (passed on serial retry):", proc.stdout)
            self.assertIn(f"  {expected_tid}", proc.stdout)
            self.assertNotIn("::warning title=Flaky test retried::", proc.stdout)
            self.assertIn("Ran 3 tests across 1 files in ", proc.stdout)
            self.assertIn("OK (skipped=1)", proc.stdout)

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["tests_run"], 3)
            self.assertEqual(report["skipped"], 1)
            self.assertEqual(report["flaky"], [expected_tid])
            self.assertEqual(report["results"][0]["flaky"], [expected_tid])

            # With GITHUB_ACTIONS=true, workflow warning annotation must be emitted.
            steady_counter.unlink()
            flaky_counter.unlink()
            env_gha = dict(os.environ, GITHUB_ACTIONS="true")
            proc_gha = _run_runner(
                "--start-dir",
                str(root),
                "--jobs",
                "2",
                "--retry-flakes",
                "1",
                env=env_gha,
            )
            self.assertEqual(proc_gha.returncode, 0, proc_gha.stdout + proc_gha.stderr)
            self.assertIn(
                f"::warning title=Flaky test retried::{expected_tid} passed on serial retry",
                proc_gha.stdout,
            )

    def test_retry_flakes_deterministic_failure_stays_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counter = root / "count.txt"
            report_path = root / "report.json"
            _write(
                root / "test_always_fail.py",
                f"""from pathlib import Path
import unittest

COUNTER = Path({str(counter)!r})

class AlwaysFailCase(unittest.TestCase):
    def test_broken(self):
        n = int(COUNTER.read_text(encoding="utf-8")) if COUNTER.exists() else 0
        COUNTER.write_text(str(n + 1), encoding="utf-8")
        self.fail("deterministic failure")
""",
            )
            proc = _run_runner(
                "--start-dir",
                str(root),
                "--jobs",
                "1",
                "--retry-flakes",
                "1",
                "--json",
                str(report_path),
            )
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(int(counter.read_text(encoding="utf-8")), 2)
            self.assertIn("serial retry attempt 1/1", proc.stdout)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(report["flaky"], [])

    def test_retry_flakes_exceeding_max_failed_skips_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counter_a = root / "a.txt"
            counter_b = root / "b.txt"
            report_path = root / "report.json"
            _write(
                root / "test_two_flakes.py",
                f"""from pathlib import Path
import unittest

def _bump(path: Path) -> int:
    n = int(path.read_text(encoding="utf-8")) if path.exists() else 0
    n += 1
    path.write_text(str(n), encoding="utf-8")
    return n

class TwoFlakesCase(unittest.TestCase):
    def test_a(self):
        if _bump(Path({str(counter_a)!r})) == 1:
            self.fail("fail a")

    def test_b(self):
        if _bump(Path({str(counter_b)!r})) == 1:
            self.fail("fail b")
""",
            )
            proc = _run_runner(
                "--start-dir",
                str(root),
                "--jobs",
                "1",
                "--retry-flakes",
                "1",
                "--retry-flakes-max-failed",
                "1",
                "--json",
                str(report_path),
            )
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(int(counter_a.read_text(encoding="utf-8")), 1)
            self.assertEqual(int(counter_b.read_text(encoding="utf-8")), 1)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(report["flaky"], [])

    def test_retry_flakes_test_becoming_skipped_on_retry_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counter = root / "count.txt"
            report_path = root / "report.json"
            _write(
                root / "test_skip_on_retry.py",
                f"""from pathlib import Path
import unittest

COUNTER = Path({str(counter)!r})

class SkipOnRetryCase(unittest.TestCase):
    def test_turns_into_skip(self):
        n = int(COUNTER.read_text(encoding="utf-8")) if COUNTER.exists() else 0
        n += 1
        COUNTER.write_text(str(n), encoding="utf-8")
        if n == 1:
            self.fail("failed first time")
        self.skipTest("skipped on retry must not count as recovered")
""",
            )
            proc = _run_runner(
                "--start-dir",
                str(root),
                "--jobs",
                "1",
                "--retry-flakes",
                "2",
                "--json",
                str(report_path),
            )
            self.assertEqual(proc.returncode, 1)
            # Must abort immediately after the first retry skips (never loop to retry 2).
            self.assertEqual(int(counter.read_text(encoding="utf-8")), 2)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(report["flaky"], [])

    def test_retry_flakes_never_retries_non_retryable_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                (
                    "hard_crash",
                    "test_crash.py",
                    """from pathlib import Path
import os, unittest

COUNTER = Path({counter!r})

class CrashCase(unittest.TestCase):
    def test_boom(self):
        n = int(COUNTER.read_text(encoding="utf-8")) if COUNTER.exists() else 0
        COUNTER.write_text(str(n + 1), encoding="utf-8")
        os._exit(2)
""",
                    "30",
                ),
                (
                    "import_error",
                    "test_import_err.py",
                    """from pathlib import Path

COUNTER = Path({counter!r})
n = int(COUNTER.read_text(encoding="utf-8")) if COUNTER.exists() else 0
COUNTER.write_text(str(n + 1), encoding="utf-8")
import definitely_missing_module_retry_guard_12345
""",
                    "30",
                ),
                (
                    "timeout",
                    "test_timeout_err.py",
                    """from pathlib import Path
import time, unittest

COUNTER = Path({counter!r})

class TimeoutCase(unittest.TestCase):
    def test_hang(self):
        n = int(COUNTER.read_text(encoding="utf-8")) if COUNTER.exists() else 0
        COUNTER.write_text(str(n + 1), encoding="utf-8")
        time.sleep(30)
""",
                    "1.5",
                ),
                (
                    "setup_class_error",
                    "test_setup_class.py",
                    """from pathlib import Path
import unittest

COUNTER = Path({counter!r})

class BadSetupClassCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n = int(COUNTER.read_text(encoding="utf-8")) if COUNTER.exists() else 0
        COUNTER.write_text(str(n + 1), encoding="utf-8")
        raise RuntimeError("setUpClass boom")

    def test_never_runs(self):
        self.assertTrue(True)
""",
                    "30",
                ),
            ]
            for label, filename, body, timeout_arg in cases:
                with self.subTest(kind=label):
                    case_dir = root / label
                    counter = root / f"{label}.count"
                    report_path = root / f"{label}.json"
                    _write(case_dir / filename, body.format(counter=str(counter)))
                    proc = _run_runner(
                        "--start-dir",
                        str(case_dir),
                        "--jobs",
                        "1",
                        "--timeout",
                        timeout_arg,
                        "--retry-flakes",
                        "1",
                        "--json",
                        str(report_path),
                    )
                    self.assertEqual(proc.returncode, 1)
                    self.assertEqual(
                        int(counter.read_text(encoding="utf-8")),
                        1,
                        f"{label} should never have been retried",
                    )
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    self.assertFalse(report["passed"])
                    self.assertEqual(report["flaky"], [])

    def test_shadowed_self_id_attribute_passes_and_retries_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pass_dir = root / "passing"
            pass_file = _write(
                pass_dir / "test_shadowed_pass.py",
                """import unittest

class ShadowedPassCase(unittest.TestCase):
    def setUp(self):
        self.id = {"tok": 0}

    def test_ok(self):
        self.assertEqual(self.id["tok"], 0)
""",
            )
            discovered = RUP.DiscoveredModule(
                module="test_shadowed_pass",
                path=pass_file,
                size_bytes=pass_file.stat().st_size,
            )
            pass_res = RUP.run_test_module(discovered, pass_dir.resolve(), str(root), 30.0)
            self.assertTrue(pass_res.passed, pass_res.output)
            self.assertEqual(
                pass_res.passed_test_ids,
                ("test_shadowed_pass.ShadowedPassCase.test_ok",),
            )

            retry_dir = root / "retry"
            counter = root / "shadow_flaky.count"
            report_path = root / "shadow_retry.json"
            _write(
                retry_dir / "test_shadowed_flaky.py",
                f"""from pathlib import Path
import unittest

COUNTER = Path({str(counter)!r})

class ShadowedFlakyCase(unittest.TestCase):
    def setUp(self):
        self.id = {{"tok": 0}}

    def test_steady_ok(self):
        self.assertEqual(self.id["tok"], 0)

    def test_flaky_once(self):
        n = int(COUNTER.read_text(encoding="utf-8")) if COUNTER.exists() else 0
        n += 1
        COUNTER.write_text(str(n), encoding="utf-8")
        if n == 1:
            self.fail("transient failure with shadowed self.id")
""",
            )
            proc = _run_runner(
                "--start-dir",
                str(retry_dir),
                "--jobs",
                "1",
                "--retry-flakes",
                "1",
                "--json",
                str(report_path),
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["tests_run"], 2)
            self.assertEqual(
                report["flaky"],
                ["test_shadowed_flaky.ShadowedFlakyCase.test_flaky_once"],
            )

    def test_invalid_cli_arguments_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad_args in (
                (),
                ("--start-dir", tmp, "--jobs", "0"),
                ("--start-dir", tmp, "--jobs", "-2"),
                ("--start-dir", tmp, "--timeout", "0"),
                ("--start-dir", tmp, "--timeout", "-1.5"),
                ("--start-dir", tmp, "--retry-flakes", "-1"),
                ("--start-dir", tmp, "--retry-flakes-max-failed", "0"),
                ("--start-dir", tmp, "--retry-flakes-max-failed", "-3"),
            ):
                with self.subTest(bad_args=bad_args):
                    proc = _run_runner(*bad_args)
                    self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
