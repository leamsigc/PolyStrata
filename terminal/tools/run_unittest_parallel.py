#!/usr/bin/env python3
"""Run unittest test modules in parallel subprocesses using only the stdlib.

Discovers test modules matching `unittest discover -s <start_dir> -t <top_level_dir> -p <pattern>`,
schedules them in longest-processing-time (LPT) file-size order across a worker pool, enforces
per-file isolation (dedicated worker temp directory, exact module.__file__ verification, structured
JSON worker results, and process-group timeout cleanup), optionally retries a bounded set of
retryable test failures serially (`--retry-flakes`), and fails closed unless every file exits 0
with a valid passing result and at least one test ran across the suite.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass, replace
import fnmatch
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import unittest

WIN = os.name == "nt"
CREATE_NEW_PROCESS_GROUP = 0x00000200


@dataclass(frozen=True)
class DiscoveredModule:
    module: str
    path: Path
    size_bytes: int


@dataclass(frozen=True)
class FileResult:
    module: str
    path: Path
    size_bytes: int
    passed: bool
    returncode: int | None
    timed_out: bool
    tests_run: int
    skipped: int
    status: str | None
    reason: str
    duration_s: float
    output: str
    failures: int = 0
    errors: int = 0
    expected_failures: int = 0
    unexpected_successes: int = 0
    passed_test_ids: tuple[str, ...] = ()
    failed_test_ids: tuple[str, ...] = ()
    retryable_failures: bool = False
    valid_worker_result: bool = False
    flaky: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "module": self.module,
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "passed": self.passed,
            "returncode": self.returncode,
            "timed_out": self.timed_out,
            "tests_run": self.tests_run,
            "skipped": self.skipped,
            "status": self.status,
            "reason": self.reason,
            "duration_s": round(self.duration_s, 3),
            "flaky": list(self.flaky),
        }


def _safe_test_id(test: object) -> str:
    """Return a test's dotted ID even if a TestCase shadows `self.id` with a data attribute."""
    if isinstance(test, unittest.TestCase) and type(test).__name__ not in ("_ErrorHolder", "_SubTest"):
        return unittest.TestCase.id(test)
    id_attr = getattr(test, "id", None)
    if callable(id_attr):
        try:
            res = id_attr()
        except Exception:
            res = None
        if isinstance(res, str) and res:
            return res
    return str(test) or repr(test)


class _TrackingTextTestResult(unittest.TextTestResult):
    """TextTestResult that records every passing test ID."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.passed_ids: list[str] = []

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self.passed_ids.append(_safe_test_id(test))

    def addExpectedFailure(self, test: unittest.TestCase, err: object) -> None:
        super().addExpectedFailure(test, err)
        self.passed_ids.append(_safe_test_id(test))


def default_jobs() -> int:
    return min(4, max(1, os.cpu_count() or 1))


def _module_is_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False
    except ValueError:
        return name in sys.modules


def check_isolation(require_venv: bool, forbid_modules: list[str]) -> str | None:
    """Verify interpreter isolation invariants before running any tests."""
    if require_venv and sys.prefix == sys.base_prefix:
        return "preflight failed: --require-venv set, but interpreter is not running inside a virtualenv"
    present: list[str] = []
    for mod in forbid_modules:
        if not mod or not mod.strip():
            return "preflight failed: --forbid-module must not be empty"
        if _module_is_available(mod):
            present.append(mod)
    if present:
        joined = ", ".join(present)
        return f"preflight failed: forbidden module(s) importable in this environment: {joined}"
    return None


def discover_test_modules(
    start_dir: Path,
    pattern: str = "test_*.py",
    top_level_dir: Path | None = None,
) -> list[DiscoveredModule]:
    """Discover test modules matching unittest discover semantics, sorted in LPT order."""
    start = Path(start_dir).resolve()
    if not start.exists() or not start.is_dir():
        raise ValueError(f"--start-dir is not an existing directory: {start_dir}")

    top = start if top_level_dir is None else Path(top_level_dir).resolve()
    if not top.exists() or not top.is_dir():
        raise ValueError(f"--top-level-dir is not an existing directory: {top_level_dir}")

    try:
        rel_start = start.relative_to(top)
    except ValueError as exc:
        raise ValueError(
            f"--start-dir ({start}) must be inside or equal to --top-level-dir ({top})"
        ) from exc

    if start != top:
        cur = top
        for part in rel_start.parts:
            cur = cur / part
            if not part.isidentifier() or not (cur / "__init__.py").is_file():
                raise ValueError(
                    f"start directory is not an importable package under --top-level-dir: {cur}"
                )

    found: list[DiscoveredModule] = []
    seen: dict[str, Path] = {}

    for dirpath, dirnames, filenames in os.walk(start):
        cur_dir = Path(dirpath)
        # Match unittest discover: only descend into non-hidden package directories.
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d != "__pycache__"
            and (cur_dir / d / "__init__.py").is_file()
        )
        for filename in sorted(filenames):
            if filename == "__init__.py" or not fnmatch.fnmatch(filename, pattern):
                continue
            full_path = cur_dir / filename
            if not full_path.is_file() or not filename.endswith(".py"):
                continue
            rel = full_path.relative_to(top)
            parts = (*rel.parent.parts, rel.stem)
            if not parts or not all(part.isidentifier() for part in parts):
                raise ValueError(
                    f"discovered test file is not a valid dotted Python module path: {full_path}"
                )
            module_name = ".".join(parts)
            if module_name in seen:
                raise ValueError(
                    f"duplicate test module {module_name!r}: {seen[module_name]} and {full_path}"
                )
            seen[module_name] = full_path
            found.append(
                DiscoveredModule(
                    module=module_name,
                    path=full_path,
                    size_bytes=full_path.stat().st_size,
                )
            )

    # Longest-processing-time (LPT) heuristic: start the largest files first.
    found.sort(key=lambda item: (-item.size_bytes, item.module))
    return found


def _norm_resolved_path(path: Path | str) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def _is_retryable_test_case(test: object, module_name: str) -> bool:
    if not isinstance(test, unittest.TestCase):
        return False
    if type(test).__name__ in ("_ErrorHolder", "_SubTest"):
        return False
    tid = _safe_test_id(test)
    prefix = f"{module_name}."
    if not tid.startswith(prefix):
        return False
    rel_parts = tid[len(prefix) :].split(".")
    return len(rel_parts) >= 2 and all(part.isidentifier() for part in rel_parts)


def _write_worker_result(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream)
        stream.flush()
    os.replace(tmp_path, path)


def _run_worker(
    module_name: str,
    expected_file: Path,
    top_level_dir: Path,
    result_path: Path,
    selected_tests_json: str | None = None,
) -> int:
    """Execute one test module inside the worker subprocess and write structured JSON results."""
    selected_rel_names: list[str] | None = None
    if selected_tests_json is not None:
        try:
            raw_ids = json.loads(selected_tests_json)
        except json.JSONDecodeError as exc:
            print(f"ERROR: invalid --_worker-tests JSON: {exc}", file=sys.stderr, flush=True)
            return 1
        if (
            not isinstance(raw_ids, list)
            or not raw_ids
            or not all(type(tid) is str and tid for tid in raw_ids)
        ):
            print(
                "ERROR: --_worker-tests must be a non-empty JSON list of test IDs",
                file=sys.stderr,
                flush=True,
            )
            return 1
        prefix = f"{module_name}."
        selected_rel_names = []
        for tid in raw_ids:
            if not tid.startswith(prefix):
                print(
                    f"ERROR: test ID {tid!r} does not belong to module {module_name!r}",
                    file=sys.stderr,
                    flush=True,
                )
                return 1
            rel = tid[len(prefix) :]
            rel_parts = rel.split(".")
            if len(rel_parts) < 2 or not all(part.isidentifier() for part in rel_parts):
                print(f"ERROR: invalid test ID {tid!r}", file=sys.stderr, flush=True)
                return 1
            selected_rel_names.append(rel)

    top_resolved = Path(top_level_dir).resolve()
    expected_resolved = Path(expected_file).resolve()
    script_dir = Path(__file__).resolve().parent

    # Put top_level_dir at sys.path[0] (matching unittest discover) and drop the
    # runner script's own directory unless it is the requested top_level_dir.
    if sys.path and _norm_resolved_path(sys.path[0]) == _norm_resolved_path(script_dir):
        if _norm_resolved_path(script_dir) != _norm_resolved_path(top_resolved):
            sys.path[0] = str(top_resolved)
    else:
        sys.path.insert(0, str(top_resolved))

    try:
        mod = importlib.import_module(module_name)
    except unittest.SkipTest as exc:
        _write_worker_result(
            result_path,
            {
                "module": module_name,
                "module_file": str(expected_resolved),
                "tests_run": 0,
                "skipped": 1,
                "failures": 0,
                "errors": 0,
                "expected_failures": 0,
                "unexpected_successes": 0,
                "was_successful": True,
                "passed_test_ids": [],
                "failed_test_ids": [],
                "retryable_failures": False,
                "module_skipped": str(exc),
            },
        )
        return 0
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return 1

    raw_mod_file = getattr(mod, "__file__", None)
    if not raw_mod_file:
        print(
            f"ERROR: imported module {module_name!r} has no __file__; expected {expected_resolved}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    actual_path = Path(raw_mod_file).resolve()
    if actual_path.suffix == ".pyc":
        spec = getattr(mod, "__spec__", None)
        origin = getattr(spec, "origin", None) if spec is not None else None
        if origin and Path(origin).suffix == ".py":
            actual_path = Path(origin).resolve()

    if _norm_resolved_path(actual_path) != _norm_resolved_path(expected_resolved):
        print(
            f"ERROR: module {module_name!r} imported from {actual_path}, expected {expected_resolved}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    loader = unittest.TestLoader()
    if selected_rel_names is not None:
        try:
            suite = loader.loadTestsFromNames(selected_rel_names, module=mod)
        except BaseException:
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            return 1
    else:
        suite = loader.loadTestsFromModule(mod)

    runner = unittest.TextTestRunner(
        stream=sys.stderr,
        verbosity=1,
        resultclass=_TrackingTextTestResult,
    )
    result = runner.run(suite)

    failed_entries = (
        [t for t, _ in result.failures]
        + [t for t, _ in result.errors]
        + list(result.unexpectedSuccesses)
    )
    failed_test_ids = list(dict.fromkeys(_safe_test_id(t) for t in failed_entries))
    failed_id_set = set(failed_test_ids)
    passed_test_ids = [
        tid
        for tid in dict.fromkeys(getattr(result, "passed_ids", ()))
        if tid not in failed_id_set
    ]
    retryable_failures = bool(failed_entries) and all(
        _is_retryable_test_case(t, module_name) for t in failed_entries
    )

    was_successful = bool(result.wasSuccessful())
    _write_worker_result(
        result_path,
        {
            "module": module_name,
            "module_file": str(actual_path),
            "tests_run": result.testsRun,
            "skipped": len(result.skipped),
            "failures": len(result.failures),
            "errors": len(result.errors),
            "expected_failures": len(result.expectedFailures),
            "unexpected_successes": len(result.unexpectedSuccesses),
            "was_successful": was_successful,
            "passed_test_ids": passed_test_ids,
            "failed_test_ids": failed_test_ids,
            "retryable_failures": retryable_failures,
        },
    )
    return 0 if was_successful else 1


def _load_worker_result(
    result_path: Path,
    expected_module: str,
    expected_file: Path,
) -> tuple[dict[str, object] | None, str]:
    if not result_path.is_file():
        return None, "missing worker result file"
    try:
        raw = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid worker result JSON: {exc}"
    if not isinstance(raw, dict):
        return None, "worker result JSON is not an object"
    if raw.get("module") != expected_module:
        return None, f"worker result module mismatch: {raw.get('module')!r} != {expected_module!r}"
    raw_file = raw.get("module_file")
    if not isinstance(raw_file, str) or not raw_file:
        return None, "worker result missing module_file"
    if _norm_resolved_path(raw_file) != _norm_resolved_path(expected_file):
        return None, f"worker imported {raw_file!r} instead of {str(expected_file)!r}"

    for key in (
        "tests_run",
        "skipped",
        "failures",
        "errors",
        "expected_failures",
        "unexpected_successes",
    ):
        val = raw.get(key)
        if type(val) is not int or val < 0:
            return None, f"worker result has invalid {key!r}: {val!r}"
    for key in ("was_successful", "retryable_failures"):
        val = raw.get(key)
        if type(val) is not bool:
            return None, f"worker result has invalid {key!r}: {val!r}"
    for key in ("passed_test_ids", "failed_test_ids"):
        val = raw.get(key)
        if not isinstance(val, list) or not all(type(item) is str and item for item in val):
            return None, f"worker result has invalid {key!r}: {val!r}"
    return raw, ""


def _format_worker_status(data: dict[str, object]) -> str:
    failures = int(data["failures"])
    errors = int(data["errors"])
    skipped = int(data["skipped"])
    expected_failures = int(data["expected_failures"])
    unexpected_successes = int(data["unexpected_successes"])
    was_successful = bool(data["was_successful"])

    infos: list[str] = []
    if not was_successful or failures or errors or unexpected_successes:
        label = "FAILED"
        if failures:
            infos.append(f"failures={failures}")
        if errors:
            infos.append(f"errors={errors}")
    else:
        label = "OK"
    if skipped:
        infos.append(f"skipped={skipped}")
    if expected_failures:
        infos.append(f"expected failures={expected_failures}")
    if unexpected_successes:
        infos.append(f"unexpected successes={unexpected_successes}")
    return f"{label} ({', '.join(infos)})" if infos else label


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if WIN:
        try:
            subprocess.call(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
            except OSError:
                pass
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    # Sleep briefly BEFORE reaping proc so proc.pid / its PGID remains reserved
    # in the kernel process table and SIGKILL unconditionally terminates any
    # SIGTERM-ignoring grandchildren in the same process group.
    time.sleep(0.5)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _cleanup_tempdir(tmpdir_obj: tempfile.TemporaryDirectory[str], path: str) -> None:
    try:
        tmpdir_obj.cleanup()
    except OSError:
        shutil.rmtree(path, ignore_errors=True)


def run_test_module(
    item: DiscoveredModule,
    top_level_dir: Path,
    cwd: str,
    timeout: float,
    selected_tests: list[str] | None = None,
) -> FileResult:
    """Execute one discovered test module (or selected test IDs) in an isolated subprocess."""
    started = time.monotonic()
    worker_tmpdir_obj = tempfile.TemporaryDirectory(
        prefix="unittest-worker-",
        ignore_cleanup_errors=True,
    )
    result_tmpdir_obj = tempfile.TemporaryDirectory(
        prefix="unittest-result-",
        ignore_cleanup_errors=True,
    )
    worker_tmpdir = worker_tmpdir_obj.name
    result_tmpdir = result_tmpdir_obj.name
    result_file = Path(result_tmpdir) / "result.json"
    try:
        env = dict(os.environ)
        top_str = str(top_level_dir)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{top_str}{os.pathsep}{existing_pp}" if existing_pp else top_str
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["TMP"] = worker_tmpdir
        env["TEMP"] = worker_tmpdir
        env["TMPDIR"] = worker_tmpdir

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker-module",
            item.module,
            "--_worker-file",
            str(item.path),
            "--_worker-top-dir",
            str(top_level_dir),
            "--_worker-result",
            str(result_file),
        ]
        if selected_tests is not None:
            cmd.extend(["--_worker-tests", json.dumps(selected_tests)])

        popen_kwargs: dict[str, object] = {
            "cwd": cwd,
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if WIN:
            popen_kwargs["creationflags"] = CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            return FileResult(
                module=item.module,
                path=item.path,
                size_bytes=item.size_bytes,
                passed=False,
                returncode=-1,
                timed_out=False,
                tests_run=0,
                skipped=0,
                status="LAUNCH_ERROR",
                reason=f"failed to launch subprocess: {exc}",
                duration_s=time.monotonic() - started,
                output="",
            )

        timed_out = False
        try:
            raw_stdout, raw_stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            _kill_process_tree(proc)
            try:
                raw_stdout, raw_stderr = proc.communicate(timeout=3.0)
            except subprocess.TimeoutExpired:
                if not WIN:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
                raw_stdout = exc.output if isinstance(exc.output, bytes) else b""
                raw_stderr = exc.stderr if isinstance(exc.stderr, bytes) else b""

        elapsed = time.monotonic() - started
        stdout_text = (raw_stdout or b"").decode("utf-8", errors="replace")
        stderr_text = (raw_stderr or b"").decode("utf-8", errors="replace")
        if stdout_text and stderr_text:
            sep = "" if stdout_text.endswith("\n") else "\n"
            output = f"{stdout_text}{sep}{stderr_text}"
        else:
            output = stdout_text or stderr_text
        returncode = proc.returncode

        if timed_out:
            return FileResult(
                module=item.module,
                path=item.path,
                size_bytes=item.size_bytes,
                passed=False,
                returncode=returncode,
                timed_out=True,
                tests_run=0,
                skipped=0,
                status="TIMEOUT",
                reason=f"timed out after {timeout:g}s",
                duration_s=elapsed,
                output=output,
            )

        data, load_err = _load_worker_result(result_file, item.module, item.path)
        if data is None:
            reason = (
                f"{load_err} despite exit code 0"
                if returncode == 0
                else f"{load_err} (exit {returncode})"
            )
            return FileResult(
                module=item.module,
                path=item.path,
                size_bytes=item.size_bytes,
                passed=False,
                returncode=returncode,
                timed_out=False,
                tests_run=0,
                skipped=0,
                status=None,
                reason=reason,
                duration_s=elapsed,
                output=output,
            )

        tests_run = int(data["tests_run"])
        skipped = int(data["skipped"])
        failures = int(data["failures"])
        errors = int(data["errors"])
        expected_failures = int(data["expected_failures"])
        unexpected_successes = int(data["unexpected_successes"])
        was_successful = bool(data["was_successful"])
        passed_test_ids = tuple(data["passed_test_ids"])
        failed_test_ids = tuple(data["failed_test_ids"])
        retryable_failures = bool(data["retryable_failures"])
        status = _format_worker_status(data)

        passed = (
            returncode == 0
            and was_successful
            and failures == 0
            and errors == 0
            and unexpected_successes == 0
        )
        if passed:
            reason = ""
        elif (
            returncode != 0
            and was_successful
            and failures == 0
            and errors == 0
            and unexpected_successes == 0
        ):
            reason = f"nonzero exit code {returncode} despite {status}"
        else:
            reason = status

        return FileResult(
            module=item.module,
            path=item.path,
            size_bytes=item.size_bytes,
            passed=passed,
            returncode=returncode,
            timed_out=False,
            tests_run=tests_run,
            skipped=skipped,
            status=status,
            reason=reason,
            duration_s=elapsed,
            output=output,
            failures=failures,
            errors=errors,
            expected_failures=expected_failures,
            unexpected_successes=unexpected_successes,
            passed_test_ids=passed_test_ids,
            failed_test_ids=failed_test_ids,
            retryable_failures=retryable_failures,
            valid_worker_result=True,
        )
    finally:
        _cleanup_tempdir(worker_tmpdir_obj, worker_tmpdir)
        _cleanup_tempdir(result_tmpdir_obj, result_tmpdir)


def _can_retry_failed_files(failed_files: list[FileResult], max_failed: int) -> bool:
    """Fail-closed eligibility check before attempting bounded serial flake retries."""
    if not failed_files:
        return False
    for res in failed_files:
        if (
            res.timed_out
            or not res.valid_worker_result
            or not res.retryable_failures
            or not res.failed_test_ids
            or res.returncode != 1
        ):
            return False
    raw_failed = sum(r.failures + r.errors + r.unexpected_successes for r in failed_files)
    unique_failed = {tid for r in failed_files for tid in r.failed_test_ids}
    return 1 <= raw_failed <= max_failed and 1 <= len(unique_failed) <= max_failed


def _retry_failed_files_serially(
    results: list[FileResult],
    *,
    retry_flakes: int,
    retry_flakes_max_failed: int,
    top_level_dir: Path,
    cwd: str,
    timeout: float,
) -> list[FileResult]:
    """Serially retry a bounded set of retryable test failures; fail closed on any ambiguity."""
    if retry_flakes <= 0:
        return results
    failed_files = [r for r in results if not r.passed]
    if not _can_retry_failed_files(failed_files, retry_flakes_max_failed):
        return results

    updated: list[FileResult] = []
    for res in results:
        if res.passed:
            updated.append(res)
            continue

        item = DiscoveredModule(module=res.module, path=res.path, size_bytes=res.size_bytes)
        remaining = list(res.failed_test_ids)
        recovered: list[str] = []
        combined_output = res.output
        total_duration = res.duration_s
        final_res = res

        for attempt in range(1, retry_flakes + 1):
            retry = run_test_module(
                item,
                top_level_dir,
                cwd,
                timeout,
                selected_tests=remaining,
            )
            total_duration += retry.duration_s
            prefix_nl = "" if not combined_output or combined_output.endswith("\n") else "\n"
            banner = f"--- serial retry attempt {attempt}/{retry_flakes} ({len(remaining)} test(s)) ---\n"
            combined_output = (
                f"{combined_output}{prefix_nl}{banner}"
                f"{retry.output or '(no output captured)'}"
            )

            if retry.timed_out or not retry.valid_worker_result:
                final_res = replace(
                    res,
                    duration_s=total_duration,
                    output=combined_output,
                    reason=f"{res.reason}; retry {attempt} failed: {retry.reason}",
                )
                break

            remaining_set = set(remaining)
            retry_failed_set = set(retry.failed_test_ids)
            retry_passed_set = set(retry.passed_test_ids)
            unexpected = [tid for tid in retry.failed_test_ids if tid not in remaining_set]
            if unexpected:
                final_res = replace(
                    res,
                    duration_s=total_duration,
                    output=combined_output,
                    reason=f"{res.reason}; unexpected failure on retry: {', '.join(unexpected)}",
                )
                break

            newly_recovered = [
                tid
                for tid in remaining
                if tid in retry_passed_set and tid not in retry_failed_set
            ]
            for tid in newly_recovered:
                if tid not in recovered:
                    recovered.append(tid)
            newly_recovered_set = set(newly_recovered)
            remaining = [tid for tid in remaining if tid not in newly_recovered_set]

            if not remaining:
                if retry.passed:
                    status_data: dict[str, object] = {
                        "failures": 0,
                        "errors": 0,
                        "skipped": res.skipped,
                        "expected_failures": res.expected_failures,
                        "unexpected_successes": 0,
                        "was_successful": True,
                    }
                    final_res = FileResult(
                        module=res.module,
                        path=res.path,
                        size_bytes=res.size_bytes,
                        passed=True,
                        returncode=0,
                        timed_out=False,
                        tests_run=res.tests_run,
                        skipped=res.skipped,
                        status=_format_worker_status(status_data),
                        reason="",
                        duration_s=total_duration,
                        output=combined_output,
                        failures=0,
                        errors=0,
                        expected_failures=res.expected_failures,
                        unexpected_successes=0,
                        passed_test_ids=tuple(dict.fromkeys((*res.passed_test_ids, *recovered))),
                        failed_test_ids=(),
                        retryable_failures=False,
                        valid_worker_result=True,
                        flaky=tuple(sorted(recovered)),
                    )
                else:
                    final_res = replace(
                        res,
                        duration_s=total_duration,
                        output=combined_output,
                    )
                break

            # Still have unrecovered test(s): fail closed if retry did not end in a normal retryable failure
            # (e.g. a failing test silently became skipped or dropped).
            if retry.returncode != 1 or not retry.failed_test_ids or not retry.retryable_failures:
                final_res = replace(
                    res,
                    duration_s=total_duration,
                    output=combined_output,
                )
                break

            final_res = replace(
                res,
                duration_s=total_duration,
                output=combined_output,
            )

        updated.append(final_res)
    return updated


def build_report(
    *,
    start_dir: Path,
    pattern: str,
    jobs: int,
    results: list[FileResult],
    duration_s: float,
) -> dict[str, object]:
    ordered = sorted(results, key=lambda r: r.module)
    files_total = len(ordered)
    files_passed = sum(1 for r in ordered if r.passed)
    files_failed = files_total - files_passed
    tests_run = sum(r.tests_run for r in ordered)
    skipped = sum(r.skipped for r in ordered)
    flaky = sorted({tid for r in ordered for tid in r.flaky})
    suite_passed = files_total > 0 and files_failed == 0 and tests_run > 0
    return {
        "schema_version": 1,
        "start_dir": str(start_dir),
        "pattern": pattern,
        "jobs": jobs,
        "python": platform.python_version(),
        "files_total": files_total,
        "files_passed": files_passed,
        "files_failed": files_failed,
        "tests_run": tests_run,
        "skipped": skipped,
        "duration_s": round(duration_s, 3),
        "passed": suite_passed,
        "flaky": flaky,
        "results": [r.to_dict() for r in ordered],
    }


def _write_json_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run unittest modules in parallel isolated subprocesses (stdlib-only)."
    )
    parser.add_argument(
        "--start-dir",
        type=Path,
        default=None,
        help="directory to discover test files in (matches unittest discover -s)",
    )
    parser.add_argument(
        "--pattern",
        default="test_*.py",
        help="filename glob to match (default: test_*.py)",
    )
    parser.add_argument(
        "--top-level-dir",
        type=Path,
        default=None,
        help="import root directory (default: --start-dir; matches unittest discover -t)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=default_jobs(),
        help="maximum parallel worker subprocesses (default: min(4, cpu_count))",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="per-file timeout in seconds (default: 300.0)",
    )
    parser.add_argument(
        "--retry-flakes",
        type=int,
        default=0,
        help="serially retry up to N times when at most --retry-flakes-max-failed tests fail (default: 0)",
    )
    parser.add_argument(
        "--retry-flakes-max-failed",
        type=int,
        default=3,
        help="maximum failing tests eligible for --retry-flakes (default: 3)",
    )
    parser.add_argument(
        "--require-venv",
        action="store_true",
        help="fail fast if Python is not running inside a virtual environment",
    )
    parser.add_argument(
        "--forbid-module",
        action="append",
        default=[],
        metavar="MOD",
        help="fail fast if MOD is importable in this Python environment (repeatable)",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        metavar="PATH",
        help="write a JSON summary report to PATH",
    )
    # Internal worker mode flags used when spawning per-file subprocesses.
    parser.add_argument("--_worker-module", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-top-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-result", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-tests", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    required_worker_args = (
        args._worker_module,
        args._worker_file,
        args._worker_top_dir,
        args._worker_result,
    )
    if any(val is not None for val in (*required_worker_args, args._worker_tests)):
        if not all(val is not None for val in required_worker_args):
            parser.error("incomplete internal worker arguments")
        return _run_worker(
            module_name=args._worker_module,
            expected_file=args._worker_file,
            top_level_dir=args._worker_top_dir,
            result_path=args._worker_result,
            selected_tests_json=args._worker_tests,
        )

    if args.start_dir is None:
        parser.error("the following arguments are required: --start-dir")
    if args.jobs <= 0:
        parser.error("--jobs must be > 0")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite number > 0")
    if args.retry_flakes < 0:
        parser.error("--retry-flakes must be >= 0")
    if args.retry_flakes_max_failed < 1:
        parser.error("--retry-flakes-max-failed must be >= 1")

    isolation_error = check_isolation(args.require_venv, args.forbid_module)
    if isolation_error is not None:
        print(isolation_error, file=sys.stderr, flush=True)
        return 2

    started = time.monotonic()
    try:
        start_dir = args.start_dir.resolve()
        top_level_dir = start_dir if args.top_level_dir is None else args.top_level_dir.resolve()
        modules = discover_test_modules(
            start_dir=args.start_dir,
            pattern=args.pattern,
            top_level_dir=args.top_level_dir,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    if not modules:
        elapsed = time.monotonic() - started
        report = build_report(
            start_dir=start_dir,
            pattern=args.pattern,
            jobs=args.jobs,
            results=[],
            duration_s=elapsed,
        )
        if args.json is not None:
            _write_json_report(args.json, report)
        print(
            f"ERROR: discovered 0 test files in {start_dir} matching {args.pattern!r}; failing closed.",
            file=sys.stderr,
            flush=True,
        )
        print(f"Ran 0 tests across 0 files in {elapsed:.2f}s (jobs={args.jobs})", flush=True)
        print("FAILED (failed_files=0, skipped=0)", flush=True)
        return 1

    cwd = os.getcwd()
    results: list[FileResult] = []
    max_workers = min(args.jobs, len(modules))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(run_test_module, item, top_level_dir, cwd, args.timeout)
            for item in modules
        ]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: r.module)
    if args.retry_flakes > 0:
        results = _retry_failed_files_serially(
            results,
            retry_flakes=args.retry_flakes,
            retry_flakes_max_failed=args.retry_flakes_max_failed,
            top_level_dir=top_level_dir,
            cwd=cwd,
            timeout=args.timeout,
        )

    elapsed = time.monotonic() - started
    report = build_report(
        start_dir=start_dir,
        pattern=args.pattern,
        jobs=args.jobs,
        results=results,
        duration_s=elapsed,
    )

    if args.json is not None:
        _write_json_report(args.json, report)

    for res in results:
        if not res.passed:
            rc_label = "None" if res.returncode is None else str(res.returncode)
            detail = f", {res.reason}" if res.reason else ""
            print(
                f"=== FAIL: {res.module} (exit={rc_label}, {res.duration_s:.2f}s{detail}) ===",
                flush=True,
            )
            if res.output:
                print(res.output, end="" if res.output.endswith("\n") else "\n", flush=True)
            else:
                print("(no output captured)", flush=True)

    flaky = list(report["flaky"])
    if flaky:
        print("FLAKY (passed on serial retry):", flush=True)
        for tid in flaky:
            print(f"  {tid}", flush=True)
        if os.environ.get("GITHUB_ACTIONS", "").lower() == "true":
            for tid in flaky:
                clean_tid = tid.replace("\r", " ").replace("\n", " ")
                print(
                    f"::warning title=Flaky test retried::{clean_tid} passed on serial retry",
                    flush=True,
                )

    files_total = int(report["files_total"])
    files_failed = int(report["files_failed"])
    tests_run = int(report["tests_run"])
    skipped = int(report["skipped"])
    suite_passed = bool(report["passed"])

    if files_failed == 0 and tests_run == 0:
        print(
            f"ERROR: 0 tests ran across {files_total} file(s); failing closed.",
            file=sys.stderr,
            flush=True,
        )

    print(
        f"Ran {tests_run} tests across {files_total} files in {elapsed:.2f}s (jobs={args.jobs})",
        flush=True,
    )
    if suite_passed:
        if skipped > 0:
            print(f"OK (skipped={skipped})", flush=True)
        else:
            print("OK", flush=True)
        return 0

    print(f"FAILED (failed_files={files_failed}, skipped={skipped})", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
