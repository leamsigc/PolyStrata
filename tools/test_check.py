"""Unit tests for tools/check: worker defaults (CI vs local vs explicit --jobs), xdist dispatch mode, fallback without xdist, JUnit parsing, controlled serial flake retry, --cmake-define, and --shard partitioning.

    python -m pytest tools/test_check.py      (python tools/check --only py-tools runs it)
"""
from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import ntpath
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load_check():
    path = str(ROOT / "tools" / "check")
    loader = importlib.machinery.SourceFileLoader("polystrata_tools_check", path)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


CHK = _load_check()


class WorkerDefaults(unittest.TestCase):
    def test_is_ci_distinguishes_truthy_and_falsy_values(self):
        for val in ("true", "True", "1", "yes"):
            self.assertTrue(CHK.is_ci({"CI": val}), val)
        for val in ("", "0", "false", "False", "no", "off", "  "):
            self.assertFalse(CHK.is_ci({"CI": val}), val)
        self.assertFalse(CHK.is_ci({}))

    def test_ci_default_fills_available_cores_up_to_eight(self):
        ctx = CHK.Ctx(None, 1.0, jobs=None)
        self.assertEqual(CHK.pytest_workers(ctx, env={"CI": "true"}, cpus=4), 4)
        self.assertEqual(CHK.pytest_workers(ctx, env={"CI": "1"}, cpus=2), 2)
        self.assertEqual(CHK.pytest_workers(ctx, env={"CI": "true"}, cpus=16), 8)
        self.assertEqual(CHK.default_build_jobs(env={"CI": "true"}, cpus=4), 4)

    def test_local_default_leaves_headroom_and_caps_at_eight(self):
        ctx = CHK.Ctx(None, 1.0, jobs=None)
        self.assertEqual(CHK.pytest_workers(ctx, env={}, cpus=4), 2)
        self.assertEqual(CHK.pytest_workers(ctx, env={"CI": "false"}, cpus=8), 4)
        self.assertEqual(CHK.pytest_workers(ctx, env={"CI": "0"}, cpus=24), 8)
        self.assertEqual(CHK.pytest_workers(ctx, env={}, cpus=1), 1)
        self.assertEqual(CHK.default_build_jobs(env={}, cpus=24), 12)

    def test_explicit_jobs_overrides_ci_and_local_defaults(self):
        self.assertEqual(CHK.pytest_workers(CHK.Ctx(None, 1.0, jobs=1), env={"CI": "true"}, cpus=4), 1)
        self.assertEqual(CHK.pytest_workers(CHK.Ctx(None, 1.0, jobs=6), env={}, cpus=4), 6)
        self.assertEqual(CHK.pytest_workers(CHK.Ctx(None, 1.0, jobs=0), env={"CI": "true"}, cpus=4), 0)


class StepPytestCommand(unittest.TestCase):
    def _run_step(self, step_name, *, jobs=None, env_over=None, has_xdist=True, cpus=4, shard=None):
        seen = {}

        def fake_have(mod):
            return mod == "pytest" or (mod == "xdist" and has_xdist)

        def fake_run(cmd, cwd, env, timeout, logfile, shell=False):
            seen["cmd"] = list(cmd)
            seen["cwd"] = cwd
            seen["env"] = dict(env)
            for arg in cmd:
                if arg.startswith("--junitxml="):
                    Path(arg.split("=", 1)[1]).write_text(
                        '<?xml version="1.0" encoding="utf-8"?>'
                        '<testsuites><testsuite tests="1">'
                        '<testcase classname="a" name="test_ok" time="0.01"/>'
                        "</testsuite></testsuites>",
                        encoding="utf-8",
                    )
            return 0, 0.1

        with tempfile.TemporaryDirectory() as tmp:
            scratch = CHK.Scratch(tmp, keep=True)
            ctx = CHK.Ctx(scratch, 1.0, jobs=jobs, shard=shard)
            base_env = {k: v for k, v in os.environ.items() if k not in ("CI", "STRATA_SNAPSHOT_UPDATE")}
            if env_over:
                base_env.update(env_over)
            with mock.patch.dict(os.environ, base_env, clear=True), \
                    mock.patch.object(CHK, "have_module", fake_have), \
                    mock.patch.object(CHK, "available_cpus", lambda: cpus), \
                    mock.patch.object(CHK, "run_cmd", fake_run):
                res = CHK.STEP_FUNCS[step_name](ctx)
        return res, seen["cmd"]

    def test_standard_suites_use_loadfile_in_ci(self):
        for step in ("py-tests", "py-serve", "py-tools"):
            res, cmd = self._run_step(step, env_over={"CI": "true"}, cpus=4)
            self.assertEqual(res.status, "passed")
            i = cmd.index("-n")
            self.assertEqual(cmd[i:i + 4], ["-n", "4", "--dist", "loadfile"], step)

    def test_two_way_ci_shards_dispatch_slow_files_first_only_with_xdist(self):
        for jobs, installed in ((4, True), (4, False), (1, True)):
            _, cmd = self._run_step("py-tests", jobs=jobs, has_xdist=installed,
                                    shard=(1, 2), env_over={"CI": "true"})
            self.assertEqual("--no-loadscope-reorder" in cmd, installed and jobs > 1)
        _, cmd = self._run_step("py-tests", jobs=4, shard=(2, 3), env_over={"CI": "true"})
        self.assertNotIn("--no-loadscope-reorder", cmd)

    def test_snapshot_uses_worksteal_by_default_and_serial_when_updating(self):
        res, cmd = self._run_step("snapshot", env_over={"CI": "true"}, cpus=4)
        self.assertEqual(res.status, "passed")
        i = cmd.index("-n")
        self.assertEqual(cmd[i:i + 4], ["-n", "4", "--dist", "worksteal"])

        res_upd, cmd_upd = self._run_step("snapshot", jobs=4, env_over={"CI": "true", "STRATA_SNAPSHOT_UPDATE": "1"}, cpus=4)
        self.assertEqual(res_upd.status, "passed")
        self.assertNotIn("-n", cmd_upd)
        self.assertNotIn("--dist", cmd_upd)

    def test_jobs_one_runs_single_process_even_in_ci(self):
        res, cmd = self._run_step("py-tools", jobs=1, env_over={"CI": "true"}, cpus=4)
        self.assertEqual(res.status, "passed")
        self.assertNotIn("-n", cmd)
        self.assertNotIn("--dist", cmd)

    def test_missing_xdist_falls_back_to_single_process(self):
        res, cmd = self._run_step("py-tests", env_over={"CI": "true"}, has_xdist=False, cpus=4)
        self.assertEqual(res.status, "passed")
        self.assertNotIn("-n", cmd)
        self.assertNotIn("--dist", cmd)

    def test_shard_preserves_xdist_and_clamps_loadfile_to_file_count(self):
        res, cmd = self._run_step("py-tools", jobs=4, shard=(1, 4))
        self.assertEqual(res.status, "passed")
        i = cmd.index("-n")
        self.assertEqual(cmd[i:i + 4], ["-n", "4", "--dist", "loadfile"])

        res_snap, cmd_snap = self._run_step("snapshot", jobs=4, shard=(1, 6))
        self.assertEqual(res_snap.status, "passed")
        i = cmd_snap.index("-n")
        self.assertEqual(cmd_snap[i:i + 4], ["-n", "4", "--dist", "worksteal"])

    def test_parse_junit_handles_xdist_module_skip_and_outcomes(self):
        xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<testsuites name="pytest tests">'
            '<testsuite name="pytest" errors="0" failures="1" skipped="1" tests="3">'
            '<testcase classname="" name="tools.test_mod" time="0.000">'
            '<skipped message="collection skipped">'
            "('tools/test_mod.py', 21, 'Skipped: torch is not installed')"
            "</skipped></testcase>"
            '<testcase classname="pkg.TestA" name="test_ok" time="0.1"/>'
            '<testcase classname="pkg.TestA" name="test_bad" time="0.1"><failure message="boom"/></testcase>'
            "</testsuite></testsuites>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.xml"
            p.write_text(xml, encoding="utf-8")
            r = CHK.Result("py-tools")
            self.assertTrue(CHK.parse_junit(str(p), r))
        self.assertEqual((r.passed, r.failed, r.skipped), (1, 1, 1))
        self.assertEqual(r.failures, ["pkg.TestA::test_bad"])
        self.assertEqual(r.skips, {"('tools/test_mod.py', 21, 'torch is not installed')": 1})

    def test_parse_junit_counts_skipped_with_teardown_error_as_failed(self):
        xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<testsuites><testsuite tests="1">'
            '<testcase classname="pkg.TestA" name="test_skip_teardown_err" time="0.01">'
            '<skipped message="xfail"/>'
            '<error message="failed on teardown">RuntimeError: boom</error>'
            "</testcase>"
            "</testsuite></testsuites>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.xml"
            p.write_text(xml, encoding="utf-8")
            r = CHK.Result("py-tools")
            errs = []
            self.assertTrue(CHK.parse_junit(str(p), r, error_msgs_out=errs))
        self.assertEqual((r.passed, r.failed, r.skipped), (0, 1, 0))
        self.assertEqual(r.failures, ["pkg.TestA::test_skip_teardown_err"])
        self.assertEqual(len(errs), 1)
        self.assertIn("failed on teardown", errs[0])


def _junit_xml(cases):
    """Build xunit2 JUnit XML from (classname, name, outcome) tuples."""
    parts = ['<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite>']
    for cls, name, outcome in cases:
        if outcome == "pass":
            parts.append(f'<testcase classname="{cls}" name="{name}" time="0.01"/>')
        elif outcome == "fail":
            parts.append(f'<testcase classname="{cls}" name="{name}" time="0.01"><failure message="boom"/></testcase>')
        elif outcome == "error":
            parts.append(f'<testcase classname="{cls}" name="{name}" time="0.01"><error message="err"/></testcase>')
        elif outcome == "skip":
            parts.append(f'<testcase classname="{cls}" name="{name}" time="0.01"><skipped message="skipped"/></testcase>')
        else:
            raise ValueError(outcome)
    parts.append("</testsuite></testsuites>")
    return "".join(parts)


def _find_arg_value(cmd, prefix):
    for arg in cmd:
        if arg.startswith(prefix):
            return arg.split("=", 1)[1]
    return None


class FlakeRetryPytest(unittest.TestCase):
    def _run_pytest_step(
        self,
        responses,
        *,
        step_name="py-tools",
        retry_flakes=1,
        retry_flakes_max_failed=3,
        env_over=None,
        has_xdist=True,
        cpus=4,
        precreate_cache=False,
    ):
        calls = []
        idx = {"n": 0}

        def fake_have(mod):
            return mod == "pytest" or (mod == "xdist" and has_xdist)

        def fake_run(cmd, cwd, env, timeout, logfile, shell=False):
            i = idx["n"]
            idx["n"] += 1
            calls.append(list(cmd))
            if i >= len(responses):
                raise AssertionError(f"unexpected extra run_cmd call #{i}: {cmd}")
            rc, payload = responses[i]
            junit_path = _find_arg_value(cmd, "--junitxml=")
            if junit_path is not None and payload is not None:
                Path(junit_path).write_text(payload, encoding="utf-8")
            with open(logfile, "ab") as lf:
                lf.write(f"call {i} rc={rc}\n".encode("utf-8"))
            return rc, 0.1

        with tempfile.TemporaryDirectory() as tmp:
            scratch = CHK.Scratch(tmp, keep=True)
            stale_marker = Path(scratch.path(step_name + ".pytest_cache")) / "stale.txt"
            if precreate_cache:
                stale_marker.parent.mkdir(parents=True, exist_ok=True)
                stale_marker.write_text("old", encoding="utf-8")
            ctx = CHK.Ctx(
                scratch, 1.0, jobs=None, shard=None,
                retry_flakes=retry_flakes, retry_flakes_max_failed=retry_flakes_max_failed,
            )
            base_env = {k: v for k, v in os.environ.items() if k not in ("CI", "STRATA_SNAPSHOT_UPDATE")}
            base_env["CI"] = "true"
            if env_over:
                base_env.update(env_over)
            with mock.patch.dict(os.environ, base_env, clear=True), \
                    mock.patch.object(CHK, "have_module", fake_have), \
                    mock.patch.object(CHK, "available_cpus", lambda: cpus), \
                    mock.patch.object(CHK, "run_cmd", fake_run):
                res = CHK.STEP_FUNCS[step_name](ctx)
            log_text = Path(res.log).read_text(encoding="utf-8") if res.log and Path(res.log).exists() else ""
            stale_removed = not stale_marker.exists()
        return res, calls, log_text, stale_removed

    def test_actions_summary_ranks_first_attempt_and_reports_retry(self):
        first = """<testsuite>
          <testcase file="tests/a.py" classname="a.C" name="test_x" time="2.0"/>
          <testcase file="tests/a.py" classname="a.D" name="test_y" time="2.5"/>
          <testcase file="tests/b.py" classname="b" name="test_z[&lt;tag&gt;]" time="3.0"><failure/></testcase>
          <testcase file="skip.py" name="skipped" time="60"><skipped/></testcase>
        </testsuite>"""
        retry = _junit_xml([("b", "test_z[&lt;tag&gt;]", "pass")])
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.md"
            result, calls, _, _ = self._run_pytest_step(
                [(1, first), (0, retry)], env_over={"GITHUB_STEP_SUMMARY": str(summary)})
            self.assertEqual(result.status, "passed")
            report = summary.read_text(encoding="utf-8")
        self.assertIn("junit_family=xunit1", calls[0])  # pytest includes file paths
        self.assertLess(report.index("tests/a.py"), report.index("tests/b.py"))
        self.assertIn("4.50", report)
        self.assertLess(report.index("b::test_z"), report.index("a.D::test_y"))
        self.assertNotIn("skip.py", report)
        self.assertNotIn("<tag>", report)
        self.assertIn("Passed on retry", report)

    def test_summary_write_error_preserves_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _, _, _ = self._run_pytest_step(
                [(1, _junit_xml([("a", "test_x", "fail")]))], retry_flakes=0,
                env_over={"GITHUB_STEP_SUMMARY": tmp})
        self.assertEqual(result.failures, ["a::test_x"])
        self.assertEqual(result.status, "failed")

    def test_summary_keeps_top_files_and_tests_for_a_failing_shard(self):
        cases = "".join(
            f'<testcase file="file{i}.py" classname="m" name="test_{i}" time="{i}"/>'
            for i in range(1, 35)
        )
        xml = f'<testsuite>{cases}<testcase name="broken" time="NaN"><failure/></testcase></testsuite>'
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.md"
            result, _, _, _ = self._run_pytest_step(
                [(1, xml)], retry_flakes=0, env_over={"GITHUB_STEP_SUMMARY": str(summary)})
            report = summary.read_text(encoding="utf-8")
        self.assertEqual(result.status, "failed")
        self.assertEqual(report.count(".py\n"), 20)
        self.assertEqual(report.count("m::test_"), 30)
        self.assertIn("file15.py", report)
        self.assertIn("m::test_5", report)

    def test_default_retry_zero_keeps_no_cacheprovider_and_never_retries(self):
        fail_xml = _junit_xml([("m", "test_ok", "pass"), ("m", "test_flaky", "fail")])
        res, calls, _, _ = self._run_pytest_step([(1, fail_xml)], retry_flakes=0)
        self.assertEqual(len(calls), 1)
        self.assertIn("-p", calls[0])
        self.assertEqual(calls[0][calls[0].index("-p") + 1], "no:cacheprovider")
        self.assertFalse(any(a.startswith("cache_dir=") for a in calls[0]))
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])
        self.assertEqual(res.failures, ["m::test_flaky"])

    def test_transient_failure_retries_serially_cleans_cache_and_passes(self):
        first_xml = _junit_xml([("m", "test_ok", "pass"), ("m", "test_flaky", "fail")])
        retry_xml = _junit_xml([("m", "test_flaky", "pass")])
        res, calls, log_text, stale_removed = self._run_pytest_step(
            [(1, first_xml), (0, retry_xml)],
            retry_flakes=1,
            precreate_cache=True,
        )
        self.assertTrue(stale_removed)
        self.assertEqual(len(calls), 2)
        # Initial run uses xdist and scratch cache_dir (no -p no:cacheprovider)
        self.assertNotIn("no:cacheprovider", calls[0])
        self.assertIn("-n", calls[0])
        self.assertIn("--dist", calls[0])
        cache_opt = [a for a in calls[0] if a.startswith("cache_dir=")]
        self.assertEqual(len(cache_opt), 1)
        # Retry run is strictly serial, reuses same cache_dir, and passes --lf --lfnf=none
        self.assertNotIn("-n", calls[1])
        self.assertNotIn("--dist", calls[1])
        self.assertIn(cache_opt[0], calls[1])
        self.assertIn("--lf", calls[1])
        self.assertIn("--lfnf=none", calls[1])
        self.assertNotEqual(_find_arg_value(calls[0], "--junitxml="), _find_arg_value(calls[1], "--junitxml="))
        self.assertIn("[tools/check: retrying 1 failed test(s) serially (attempt 1/1)]", log_text)
        self.assertEqual(res.status, "passed")
        self.assertEqual(res.flaky, ["m::test_flaky"])
        self.assertEqual(res.failures, [])
        self.assertEqual((res.passed, res.failed, res.skipped), (2, 0, 0))

    def test_deterministic_failure_stays_failed_after_retry(self):
        first_xml = _junit_xml([("m", "test_ok", "pass"), ("m", "test_broken", "fail")])
        retry_xml = _junit_xml([("m", "test_broken", "fail")])
        res, calls, _, _ = self._run_pytest_step([(1, first_xml), (1, retry_xml)], retry_flakes=1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])
        self.assertEqual(res.failures, ["m::test_broken"])
        self.assertEqual((res.passed, res.failed), (1, 1))

    def test_exceeding_max_failed_skips_retry(self):
        first_xml = _junit_xml([
            ("m", "test_1", "fail"),
            ("m", "test_2", "fail"),
            ("m", "test_3", "fail"),
            ("m", "test_4", "fail"),
        ])
        res, calls, _, _ = self._run_pytest_step(
            [(1, first_xml)], retry_flakes=1, retry_flakes_max_failed=3,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])
        self.assertEqual(res.failed, 4)

    def test_retry_skipped_test_fails_closed(self):
        first_xml = _junit_xml([("m", "test_flaky", "fail")])
        retry_xml = _junit_xml([("m", "test_flaky", "skip")])
        res, calls, _, _ = self._run_pytest_step([(1, first_xml), (0, retry_xml)], retry_flakes=1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])
        self.assertEqual(res.failures, ["m::test_flaky"])

    def test_retry_missing_test_fails_closed(self):
        first_xml = _junit_xml([("m", "test_flaky", "fail")])
        retry_xml = _junit_xml([("m", "test_other", "pass")])
        res, calls, _, _ = self._run_pytest_step([(1, first_xml), (0, retry_xml)], retry_flakes=1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])
        self.assertEqual(res.failures, ["m::test_flaky"])

    def test_retry_malformed_junit_fails_closed(self):
        first_xml = _junit_xml([("m", "test_flaky", "fail")])
        res, calls, _, _ = self._run_pytest_step([(1, first_xml), (0, "<not valid xml")], retry_flakes=1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])
        self.assertEqual(res.failures, ["m::test_flaky"])

    def test_retry_missing_junit_file_fails_closed(self):
        first_xml = _junit_xml([("m", "test_flaky", "fail")])
        res, calls, _, _ = self._run_pytest_step([(1, first_xml), (0, None)], retry_flakes=1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])
        self.assertEqual(res.failures, ["m::test_flaky"])

    def test_retry_timeout_fails_closed(self):
        first_xml = _junit_xml([("m", "test_flaky", "fail")])
        res, calls, _, _ = self._run_pytest_step([(1, first_xml), (None, None)], retry_flakes=1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.status, "failed")
        self.assertIn("timed out", res.reason)
        self.assertIn("timeout", res.failures)
        self.assertEqual(res.flaky, [])

    def test_nonzero_exit_with_zero_parsed_failures_does_not_retry(self):
        empty_xml = _junit_xml([("m", "test_ok", "pass")])
        for bad_rc in (1, 2):
            res, calls, _, _ = self._run_pytest_step([(bad_rc, empty_xml)], retry_flakes=1)
            self.assertEqual(len(calls), 1, bad_rc)
            self.assertEqual(res.status, "failed", bad_rc)
            self.assertEqual(res.flaky, [], bad_rc)

    def test_retry_passes_target_but_exits_nonzero_or_adds_new_failure_fails_closed(self):
        first_xml = _junit_xml([("m", "test_flaky", "fail")])
        # Case 1: target passed, no failures in XML, but pytest process exited 1
        retry_ok_xml = _junit_xml([("m", "test_flaky", "pass")])
        res1, _, _, _ = self._run_pytest_step([(1, first_xml), (1, retry_ok_xml)], retry_flakes=1)
        self.assertEqual(res1.status, "failed")
        # Case 2: target passed, but another unexpected failure appeared
        retry_new_fail_xml = _junit_xml([("m", "test_flaky", "pass"), ("m", "test_new_err", "error")])
        res2, _, _, _ = self._run_pytest_step([(1, first_xml), (1, retry_new_fail_xml)], retry_flakes=1)
        self.assertEqual(res2.status, "failed")
        self.assertIn("m::test_new_err", res2.failures)

    def test_snapshot_update_never_retries(self):
        first_xml = _junit_xml([("snap", "test_golden", "fail")])
        res, calls, _, _ = self._run_pytest_step(
            [(1, first_xml)],
            step_name="snapshot",
            retry_flakes=1,
            env_over={"STRATA_SNAPSHOT_UPDATE": "1"},
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])

    def test_multi_attempt_recovers_tests_across_two_retries(self):
        first_xml = _junit_xml([("m", "test_ok", "pass"), ("m", "test_a", "fail"), ("m", "test_b", "fail")])
        retry1_xml = _junit_xml([("m", "test_a", "pass"), ("m", "test_b", "fail")])
        retry2_xml = _junit_xml([("m", "test_b", "pass")])
        res, calls, _, _ = self._run_pytest_step(
            [(1, first_xml), (1, retry1_xml), (0, retry2_xml)],
            retry_flakes=2,
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(res.status, "passed")
        self.assertEqual(res.flaky, ["m::test_a", "m::test_b"])
        self.assertEqual(res.failures, [])
        self.assertEqual((res.passed, res.failed), (3, 0))

    def test_windows_backslashes_normalized_in_cache_dir_option(self):
        first_xml = _junit_xml([("m", "test_flaky", "fail")])
        retry_xml = _junit_xml([("m", "test_flaky", "pass")])
        calls = []
        responses = [(1, first_xml), (0, retry_xml)]
        idx = {"n": 0}

        def fake_run(cmd, cwd, env, timeout, logfile, shell=False):
            i = idx["n"]
            idx["n"] += 1
            calls.append(list(cmd))
            rc, payload = responses[i]
            Path(_find_arg_value(cmd, "--junitxml=")).write_text(payload, encoding="utf-8")
            return rc, 0.1

        with tempfile.TemporaryDirectory() as tmp:
            scratch = CHK.Scratch(tmp, keep=True)
            orig_path = scratch.path

            def fake_path(*parts):
                if parts == ("py-tools.pytest_cache",):
                    return r"C:\Users\runner\Temp\check\py-tools.pytest_cache"
                return orig_path(*parts)

            scratch.path = fake_path
            ctx = CHK.Ctx(scratch, 1.0, jobs=2, retry_flakes=1)
            with mock.patch.object(CHK, "have_module", lambda mod: mod in ("pytest", "xdist")), \
                    mock.patch.object(CHK.shutil, "rmtree"), \
                    mock.patch.object(CHK, "run_cmd", fake_run):
                res = CHK.STEP_FUNCS["py-tools"](ctx)
        self.assertEqual(res.status, "passed")
        self.assertEqual(len(calls), 2)
        expected = "cache_dir=C:/Users/runner/Temp/check/py-tools.pytest_cache"
        self.assertIn(expected, calls[0])
        self.assertIn(expected, calls[1])

    def test_pytest_non_test_failure_exit_codes_do_not_retry(self):
        first_xml = _junit_xml([("m", "test_ok", "pass"), ("m", "test_flaky", "fail")])
        for bad_rc in (2, 3, 4):
            res, calls, _, _ = self._run_pytest_step([(bad_rc, first_xml)], retry_flakes=1)
            self.assertEqual(len(calls), 1, bad_rc)
            self.assertEqual(res.status, "failed", bad_rc)
            self.assertEqual(res.flaky, [], bad_rc)

    def test_pytest_xdist_worker_crash_never_retries(self):
        single_crash = (
            '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite>'
            '<testcase classname="a" name="test_1" time="0.01">'
            '<error message=\'failed on setup with "worker &#39;gw0&#39; crashed while running &#39;a.py::test_1&#39;"\'>'
            "worker crashed</error></testcase>"
            "</testsuite></testsuites>"
        )
        repeated_crashes = (
            '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite>'
            + "".join(
                '<testcase classname="a" name="test_1" time="0.01">'
                '<error message="worker \'gw0\' crashed while running \'a.py::test_1\'"/>'
                "</testcase>"
                for _ in range(9)
            )
            + "</testsuite></testsuites>"
        )
        node_down_crash = (
            '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite>'
            '<testcase classname="a" name="test_2" time="0.01">'
            '<error message="node down: Not properly terminated"/>'
            "</testcase></testsuite></testsuites>"
        )
        max_crashed = (
            '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite>'
            '<testcase classname="a" name="test_3" time="0.01">'
            '<error message="session error">Maximum crashed workers reached: 8</error>'
            "</testcase></testsuite></testsuites>"
        )
        for xml in (single_crash, repeated_crashes, node_down_crash, max_crashed):
            res, calls, _, _ = self._run_pytest_step([(1, xml)], retry_flakes=1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(res.status, "failed")
            self.assertEqual(res.flaky, [])

    def test_raw_failure_count_exceeding_max_failed_skips_retry(self):
        # 4 raw failure entries for 1 unique test ID exceeds retry_flakes_max_failed=3
        first_xml = _junit_xml([("m", "test_dup", "fail")] * 4)
        res, calls, _, _ = self._run_pytest_step([(1, first_xml)], retry_flakes=1, retry_flakes_max_failed=3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])
        self.assertEqual(res.failed, 4)

    def test_stale_initial_pytest_junit_removed_before_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = CHK.Scratch(tmp, keep=True)
            stale_xml = Path(scratch.path("py-tools.xml"))
            stale_xml.write_text(_junit_xml([("m", "test_old", "pass")]), encoding="utf-8")
            seen_exists = {}

            def fake_run(cmd, cwd, env, timeout, logfile, shell=False):
                seen_exists["before_write"] = stale_xml.exists()
                return 1, 0.1  # simulates crash before writing new JUnit

            ctx = CHK.Ctx(scratch, 1.0, jobs=1, retry_flakes=1)
            with mock.patch.object(CHK, "have_module", lambda mod: mod == "pytest"), \
                    mock.patch.object(CHK, "run_cmd", fake_run):
                res = CHK.STEP_FUNCS["py-tools"](ctx)
        self.assertFalse(seen_exists["before_write"])
        self.assertEqual(res.status, "failed")
        self.assertTrue(any("wrote no result file" in f for f in res.failures))

    def test_multi_attempt_unexpected_failure_stops_immediately_and_retains_failure(self):
        first_xml = _junit_xml([("m", "test_a", "fail"), ("m", "test_b", "fail")])
        retry1_xml = _junit_xml([
            ("m", "test_a", "pass"),
            ("m", "test_b", "fail"),
            ("m", "test_teardown_err", "error"),
        ])
        res, calls, _, _ = self._run_pytest_step(
            [(1, first_xml), (1, retry1_xml)],
            retry_flakes=2,
        )
        # Must NOT proceed to attempt 2 once an unexpected new failure appears
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, ["m::test_a"])
        self.assertIn("m::test_b", res.failures)
        self.assertIn("m::test_teardown_err", res.failures)
        self.assertEqual(res.failed, 2)


class FlakeRetryCmake(unittest.TestCase):
    def _run_cmake_step(self, responses, *, retry_flakes=1, retry_flakes_max_failed=3):
        calls = []
        idx = {"n": 0}

        def fake_which(name, path=None):
            if name in ("cmake", "ninja", "ctest", "c++", "g++", "clang++", "cl"):
                return "/usr/bin/" + name
            return None

        def fake_run(cmd, cwd, env, timeout, logfile, shell=False):
            i = idx["n"]
            idx["n"] += 1
            calls.append(list(cmd))
            if i >= len(responses):
                raise AssertionError(f"unexpected extra run_cmd call #{i}: {cmd}")
            rc, payload = responses[i]
            if "--output-junit" in cmd:
                junit_path = cmd[cmd.index("--output-junit") + 1]
                if payload is not None:
                    Path(junit_path).write_text(payload, encoding="utf-8")
            with open(logfile, "ab") as lf:
                if i == 0:
                    lf.write(b"-- strata tests: 10 cpu\n")
                lf.write(f"call {i} rc={rc}\n".encode("utf-8"))
            return rc, 0.1

        with tempfile.TemporaryDirectory() as tmp:
            scratch = CHK.Scratch(tmp, keep=True)
            ctx = CHK.Ctx(
                scratch, 1.0, jobs=4, shard=None,
                retry_flakes=retry_flakes, retry_flakes_max_failed=retry_flakes_max_failed,
            )
            with mock.patch.object(CHK.shutil, "which", fake_which), \
                    mock.patch.object(CHK, "run_cmd", fake_run):
                res = CHK.step_cmake(ctx)
            log_text = Path(res.log).read_text(encoding="utf-8") if res.log and Path(res.log).exists() else ""
        return res, calls, log_text

    def test_transient_ctest_failure_retries_serially_and_passes(self):
        first_xml = _junit_xml([("poly_grammar_test", "poly_grammar_test", "fail"), ("spill_test", "spill_test", "pass")])
        retry_xml = _junit_xml([("poly_grammar_test", "poly_grammar_test", "pass")])
        res, calls, log_text = self._run_cmake_step(
            [(0, None), (0, None), (8, first_xml), (0, retry_xml)],
            retry_flakes=1,
        )
        self.assertEqual(len(calls), 4)
        retry_cmd = calls[3]
        self.assertIn("--rerun-failed", retry_cmd)
        self.assertEqual(retry_cmd[retry_cmd.index("--parallel") + 1], "1")
        self.assertIn("--output-on-failure", retry_cmd)
        self.assertIn("--no-tests=error", retry_cmd)
        self.assertIn("[tools/check: retrying 1 failed test(s) serially (attempt 1/1)]", log_text)
        self.assertEqual(res.status, "passed")
        self.assertEqual(res.flaky, ["poly_grammar_test::poly_grammar_test"])
        self.assertEqual(res.failures, [])
        self.assertEqual((res.passed, res.failed), (2, 0))

    def test_ctest_failure_persisting_on_retry_stays_failed(self):
        first_xml = _junit_xml([("poly_grammar_test", "poly_grammar_test", "fail")])
        retry_xml = _junit_xml([("poly_grammar_test", "poly_grammar_test", "fail")])
        res, calls, _ = self._run_cmake_step(
            [(0, None), (0, None), (8, first_xml), (8, retry_xml)],
            retry_flakes=1,
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])
        self.assertEqual(res.failures, ["poly_grammar_test::poly_grammar_test"])

    def test_ctest_exceeding_max_failed_skips_retry(self):
        first_xml = _junit_xml([(f"t{i}", f"t{i}", "fail") for i in range(4)])
        res, calls, _ = self._run_cmake_step(
            [(0, None), (0, None), (8, first_xml)],
            retry_flakes=1,
            retry_flakes_max_failed=3,
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.failed, 4)

    def test_cmake_build_failure_does_not_retry(self):
        res, calls, _ = self._run_cmake_step([(0, None), (1, None)], retry_flakes=1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.failures, ["cmake build"])

    def test_ctest_retry_timeout_fails_closed(self):
        first_xml = _junit_xml([("poly_grammar_test", "poly_grammar_test", "fail")])
        res, calls, _ = self._run_cmake_step(
            [(0, None), (0, None), (8, first_xml), (None, None)],
            retry_flakes=1,
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(res.status, "failed")
        self.assertIn("timed out", res.reason)
        self.assertIn("timeout", res.failures)

    def test_ctest_non_eight_exit_code_does_not_retry(self):
        first_xml = _junit_xml([("poly_grammar_test", "poly_grammar_test", "fail")])
        res, calls, _ = self._run_cmake_step(
            [(0, None), (0, None), (1, first_xml)],
            retry_flakes=1,
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.flaky, [])

    def test_stale_ctest_junit_and_last_tests_failed_removed_before_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = CHK.Scratch(tmp, keep=True)
            build = Path(scratch.path("build-cpu-check"))
            stale_junit = Path(scratch.path("ctest.xml"))
            stale_last = build / "Testing" / "Temporary" / "LastTestsFailed.log"
            stale_last.parent.mkdir(parents=True, exist_ok=True)
            stale_junit.write_text(_junit_xml([("t", "t", "pass")]), encoding="utf-8")
            stale_last.write_text("1:old_test\n", encoding="utf-8")
            seen = {}
            idx = {"n": 0}

            def fake_which(name, path=None):
                return "/usr/bin/" + name if name in ("cmake", "ninja", "ctest", "c++", "g++", "clang++", "cl") else None

            def fake_run(cmd, cwd, env, timeout, logfile, shell=False):
                i = idx["n"]
                idx["n"] += 1
                if i == 2:  # initial ctest call: verify stale artifacts were deleted, write no JUnit
                    seen["junit_exists"] = stale_junit.exists()
                    seen["last_exists"] = stale_last.exists()
                    return 8, 0.1
                return 0, 0.1

            ctx = CHK.Ctx(scratch, 1.0, jobs=4, retry_flakes=1)
            with mock.patch.object(CHK.shutil, "which", fake_which), \
                    mock.patch.object(CHK, "run_cmd", fake_run):
                res = CHK.step_cmake(ctx)
        self.assertFalse(seen["junit_exists"])
        self.assertFalse(seen["last_exists"])
        self.assertEqual(res.status, "failed")
        self.assertIn("ctest wrote no result file", res.failures)


class FlakeRetryCliAndOutput(unittest.TestCase):
    def test_cli_rejects_invalid_retry_args(self):
        for bad_args in (["--retry-flakes", "-1"], ["--retry-flakes-max-failed", "0"]):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    CHK.main(bad_args)
            self.assertEqual(cm.exception.code, 2, bad_args)

    def test_real_cli_subprocess_rejects_invalid_args(self):
        check_script = str(ROOT / "tools" / "check")
        for bad_args in (["--retry-flakes", "-1"], ["--retry-flakes-max-failed", "0"]):
            proc = subprocess.run([sys.executable, check_script, *bad_args], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2, (bad_args, proc.stderr))

    def test_table_and_main_output_json_and_github_warning(self):
        def fake_step(ctx):
            self.assertEqual(ctx.retry_flakes, 1)
            self.assertEqual(ctx.retry_flakes_max_failed, 2)
            r = CHK.Result("py-tools")
            r.status = "passed"
            r.passed = 5
            r.seconds = 12.3
            r.flaky = ["pkg.TestA::test_flaky"]
            return r

        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "result.json"
            # Without GITHUB_ACTIONS: FLAKY section and table note appear, no ::warning
            buf_local = io.StringIO()
            clean_env = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                    mock.patch.dict(CHK.STEP_FUNCS, {"py-tools": fake_step}), \
                    contextlib.redirect_stdout(buf_local):
                rc_local = CHK.main([
                    "--only", "py-tools",
                    "--retry-flakes", "1",
                    "--retry-flakes-max-failed", "2",
                    "--json", str(json_path),
                ])
            self.assertEqual(rc_local, 0)
            out_local = buf_local.getvalue()
            self.assertIn("1 flaky (passed on serial retry)", out_local)
            self.assertIn("FLAKY (passed on serial retry):", out_local)
            self.assertIn("  py-tools  pkg.TestA::test_flaky", out_local)
            self.assertNotIn("::warning title=Flaky test retried::", out_local)
            rows = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["flaky"], ["pkg.TestA::test_flaky"])

            # With GITHUB_ACTIONS=true: also emits ::warning annotation
            buf_gha = io.StringIO()
            gha_env = dict(clean_env, GITHUB_ACTIONS="true")
            with mock.patch.dict(os.environ, gha_env, clear=True), \
                    mock.patch.dict(CHK.STEP_FUNCS, {"py-tools": fake_step}), \
                    contextlib.redirect_stdout(buf_gha):
                rc_gha = CHK.main([
                    "--only", "py-tools",
                    "--retry-flakes", "1",
                    "--retry-flakes-max-failed", "2",
                ])
            self.assertEqual(rc_gha, 0)
            self.assertIn(
                "::warning title=Flaky test retried::py-tools: pkg.TestA::test_flaky passed on serial retry",
                buf_gha.getvalue(),
            )

        # Verify table() keeps reason for failed steps even when flaky is non-empty
        failed_res = CHK.Result("py-serve")
        failed_res.status = "failed"
        failed_res.reason = "boom"
        failed_res.flaky = ["a::b"]
        tbl = CHK.table([failed_res])
        self.assertIn("boom", tbl)
        self.assertNotIn("passed on serial retry", tbl)


class CmakeDefineAndShard(unittest.TestCase):
    def _run_cmake_capture(self, cmake_defines=None):
        calls = []
        ok_xml = _junit_xml([("poly_spill_test", "poly_spill_test", "pass")])

        def fake_which(name, path=None):
            if name in ("cmake", "ninja", "ctest", "c++", "g++", "clang++", "cl"):
                return "/usr/bin/" + name
            return None

        def fake_run(cmd, cwd, env, timeout, logfile, shell=False):
            calls.append(list(cmd))
            if "--output-junit" in cmd:
                junit_path = cmd[cmd.index("--output-junit") + 1]
                Path(junit_path).write_text(ok_xml, encoding="utf-8")
            with open(logfile, "ab") as lf:
                lf.write(b"-- strata tests: 1 cpu\n")
            return 0, 0.1

        with tempfile.TemporaryDirectory() as tmp:
            scratch = CHK.Scratch(tmp, keep=True)
            build = scratch.path("build-cpu-check")
            if cmake_defines is None:
                ctx = CHK.Ctx(scratch, 1.0, jobs=4)
            else:
                ctx = CHK.Ctx(scratch, 1.0, jobs=4, cmake_defines=cmake_defines)
            with mock.patch.object(CHK.shutil, "which", fake_which), \
                    mock.patch.object(CHK, "run_cmd", fake_run):
                res = CHK.step_cmake(ctx)
        return res, calls, build, ctx.cmake_defines

    def test_step_cmake_default_defines_keeps_exact_configure_command(self):
        res, calls, build, defines = self._run_cmake_capture(cmake_defines=None)
        self.assertEqual(defines, ())
        self.assertEqual(res.status, "passed")
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0], ["/usr/bin/cmake", "--preset", "cpu-check", "-B", build])
        self.assertFalse(any(arg.startswith("-D") for arg in calls[0]))

    def test_step_cmake_appends_cmake_defines_to_configure_only(self):
        defs = ("STRATA_POLY_MSVC_Z7=ON", "CMAKE_CXX_COMPILER_LAUNCHER=ccache")
        res, calls, build, stored = self._run_cmake_capture(cmake_defines=defs)
        self.assertEqual(stored, defs)
        self.assertEqual(res.status, "passed")
        self.assertEqual(len(calls), 3)
        self.assertEqual(
            calls[0],
            [
                "/usr/bin/cmake",
                "--preset",
                "cpu-check",
                "-B",
                build,
                "-DSTRATA_POLY_MSVC_Z7=ON",
                "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
            ],
        )
        # Build and ctest commands must never receive -D configure defines
        for later_cmd in (calls[1], calls[2]):
            self.assertFalse(any(arg.startswith("-D") for arg in later_cmd), later_cmd)

    def test_cli_parses_repeatable_cmake_define_and_forwards_to_ctx(self):
        seen = []

        def fake_cmake(ctx):
            seen.append(ctx.cmake_defines)
            r = CHK.Result("cmake-cpu")
            r.status = "passed"
            r.passed = 1
            return r

        buf = io.StringIO()
        with mock.patch.dict(CHK.STEP_FUNCS, {"cmake-cpu": fake_cmake}), \
                contextlib.redirect_stdout(buf):
            rc_default = CHK.main(["--only", "cmake-cpu"])
            rc_multi = CHK.main([
                "--only", "cmake-cpu",
                "--cmake-define", "FOO=a=b",
                "--cmake-define", r"CMAKE_CXX_COMPILER_LAUNCHER=C:\tools\ccache.exe",
                "--cmake-define=STRATA_POLY_MSVC_Z7=ON",
            ])
        self.assertEqual(rc_default, 0)
        self.assertEqual(rc_multi, 0)
        self.assertEqual(
            seen,
            [
                (),
                ("FOO=a=b", r"CMAKE_CXX_COMPILER_LAUNCHER=C:\tools\ccache.exe", "STRATA_POLY_MSVC_Z7=ON"),
            ],
        )

    def test_cli_rejects_invalid_cmake_define_in_process_and_subprocess(self):
        bad_values = ("NO_EQUALS", "=VALUE", "-DFOO=BAR", "BAD KEY=1")
        check_script = str(ROOT / "tools" / "check")
        for bad in bad_values:
            # Test both --cmake-define=VAL (always reaches explicit validation, including -DFOO=BAR)
            # and --cmake-define VAL.
            for argv in (["--cmake-define=" + bad], ["--cmake-define", bad]):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit) as cm:
                        CHK.main(argv)
                self.assertEqual(cm.exception.code, 2, argv)
                self.assertIn("--cmake-define", err.getvalue(), argv)

                proc = subprocess.run([sys.executable, check_script, *argv], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 2, (argv, proc.stderr))

    def test_weighted_shards_keep_long_files_apart_and_cover_unknown_files(self):
        files = ["a", "b", "c", "d", "e", "f"]
        weights = {"a": 80, "c": 60, "e": 20, "removed": 300}
        left, right = CHK.balance_test_files(files, weights)
        self.assertEqual(sorted(left + right), files)
        self.assertIn("a", left)
        self.assertIn("c", right)
        self.assertIn("e", right)
        self.assertLessEqual(abs(len(set(left) - weights.keys()) - len(set(right) - weights.keys())), 1)
        self.assertEqual(CHK.balance_test_files(list(reversed(files)), weights), (left, right))
        self.assertEqual(CHK.balance_test_files(files, {}), (files[::2], files[1::2]))

    def test_mixed_windows_separators_use_the_same_shard_weights(self):
        # The py-tests target contains a slash. glob appends backslashes on Windows.
        root = r"D:\work\terminal/tests"
        files = [ntpath.join(root, "terminal", name) for name in ("test_a.py", "test_b.py", "test_slow.py")]
        weights = {ntpath.normpath(files[-1]): 20}
        with mock.patch.object(CHK.os, "path", ntpath):
            left, right = CHK.balance_test_files(files, weights)
        self.assertEqual(left, files[-1:])
        self.assertEqual(right, files[:2])

    def test_py_tests_two_way_shard_partitions_real_tree_disjointly_without_snapshot(self):
        ignore_arg = "--ignore=" + os.path.join(CHK.ROOT, "terminal", "tests", "snapshot")
        captured = {}

        for shard_idx in (1, 2):
            def fake_run(cmd, cwd, env, timeout, logfile, shell=False, _idx=shard_idx):
                i = cmd.index(ignore_arg)
                captured[_idx] = list(cmd[i + 1:])
                junit_path = _find_arg_value(cmd, "--junitxml=")
                Path(junit_path).write_text(_junit_xml([("m", "test_ok", "pass")]), encoding="utf-8")
                return 0, 0.1

            with tempfile.TemporaryDirectory() as tmp:
                scratch = CHK.Scratch(tmp, keep=True)
                ctx = CHK.Ctx(scratch, 1.0, jobs=4, shard=(shard_idx, 2))
                with mock.patch.object(CHK, "have_module", lambda mod: mod in ("pytest", "xdist")), \
                        mock.patch.object(CHK, "run_cmd", fake_run):
                    res = CHK.STEP_FUNCS["py-tests"](ctx)
            self.assertEqual(res.status, "passed")

        shard1 = [os.path.normpath(p) for p in captured[1]]
        shard2 = [os.path.normpath(p) for p in captured[2]]
        self.assertGreater(len(shard1), 0)
        self.assertGreater(len(shard2), 0)
        self.assertEqual(len(shard1), len(set(shard1)))
        self.assertEqual(len(shard2), len(set(shard2)))
        self.assertEqual(Path(shard1[0]).name, "test_update_with_model.py")
        self.assertEqual(Path(shard2[0]).name, "test_launch_tui_walk.py")
        self.assertEqual(set(shard1) & set(shard2), set())

        tests_root = ROOT / "terminal" / "tests"
        snapshot_dir = os.path.normpath(str(tests_root / "snapshot"))
        snapshot_prefix = snapshot_dir + os.sep
        for path in shard1 + shard2:
            self.assertFalse(path.startswith(snapshot_prefix), path)

        expected = []
        for p in tests_root.rglob("*.py"):
            rel = p.relative_to(tests_root)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if not (p.name.startswith("test_") or p.name.endswith("_test.py")):
                continue
            norm = os.path.normpath(str(p))
            if norm.startswith(snapshot_prefix):
                continue
            expected.append(norm)
        expected = sorted(set(expected))

        self.assertGreaterEqual(len(expected), 300)
        self.assertEqual(set(shard1) | set(shard2), set(expected))
        self.assertEqual(sorted(shard1 + shard2), expected)

    def test_heavy_workflows_resume_on_ready_and_allow_draft_opt_in(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("requires PyYAML")
        for name in ("check", "check-macos", "snapshot", "terminal-minimal-server", "terminal-portable-monitor"):
            with self.subTest(workflow=name):
                workflow = ROOT / ".github" / "workflows" / (name + ".yml")
                data = yaml.safe_load(workflow.read_text(encoding="utf-8"))
                events = data[True]
                self.assertEqual(set(events["pull_request"]["types"]),
                                 {"opened", "reopened", "synchronize", "ready_for_review", "labeled"})
                self.assertIn("workflow_dispatch", events)
                self.assertIn("github.run_id", data["concurrency"]["group"])
                self.assertEqual(data["concurrency"]["cancel-in-progress"],
                                 "${{ github.event_name == 'pull_request' }}")
                for job in data["jobs"].values():
                    self.assertIn("run-ci", job["if"])
                    self.assertIn("github.event.pull_request.draft", job["if"])
                    for step in job["steps"]:
                        options = step.get("with", {})
                        if options.get("cache") == "pip":
                            self.assertEqual(options["cache-dependency-path"], "terminal/requirements*.txt")
                            for event in ("push", "pull_request"):
                                self.assertIn("terminal/requirements*.txt", events[event]["paths"])

    def test_check_workflow_structure_sanity(self):
        wf_path = ROOT / ".github" / "workflows" / "check.yml"
        text = wf_path.read_text(encoding="utf-8")
        # YAML forbids tabs anywhere in leading indentation
        for lineno, line in enumerate(text.splitlines(), 1):
            leading = line[:len(line) - len(line.lstrip(" \t"))]
            self.assertNotIn("\t", leading, f"tab indent on line {lineno}")
        for needle in (
            "max-parallel: 2",
            "shard: '1/2'",
            "shard: '2/2'",
            "STRATA_POLY_MSVC_Z7=ON",
            "CMAKE_C_COMPILER_LAUNCHER=ccache",
            "CMAKE_CXX_COMPILER_LAUNCHER=ccache",
            "ccache-cpu-linux-v1-${{ steps.ccache.outputs.env_id }}-",
            "ccache-cpu-win-v1-${{ steps.ccache.outputs.env_id }}-",
        ):
            self.assertIn(needle, text)
        try:
            import yaml  # type: ignore
        except ImportError:
            yaml = None
        if yaml is not None:
            data = yaml.safe_load(text)
            win = data["jobs"]["windows"]
            self.assertEqual(win["strategy"]["max-parallel"], 3)
            self.assertEqual(data["jobs"]["linux"]["strategy"]["max-parallel"], 2)
            self.assertNotIn("macos", data["jobs"])
            mac = yaml.safe_load(wf_path.with_name("check-macos.yml").read_text(encoding="utf-8"))
            self.assertNotEqual(mac["concurrency"]["group"], data["concurrency"]["group"])
            self.assertTrue(any("--only py-tools" in step.get("run", "") for step in mac["jobs"]["macos"]["steps"]))
            # PyYAML parses the unquoted workflow key 'on' as True.
            self.assertEqual(set(mac[True]["push"]["paths"]),
                             set(data[True]["push"]["paths"]) | {".github/workflows/check-macos.yml"})
            mac_pr = mac[True]["pull_request"]["paths"]
            self.assertNotIn("engine/src/**", mac_pr)
            self.assertNotIn("engine/metal/**", mac_pr)
            for pattern in ("terminal/tools/**", "tools/packaging/**", "engine/metal/setup_mac.py",
                            "terminal/requirements*.txt", "tools/check", "tools/test_*.py"):
                self.assertIn(pattern, mac_pr)
            inc = win["strategy"]["matrix"]["include"]
            self.assertEqual([(e["only"], e.get("shard")) for e in inc[:2]], [("py-tests", "1/2"), ("py-tests", "2/2")])
            self.assertEqual(inc[2]["only"], "cmake-cpu")
            self.assertEqual({e["only"] for e in inc}, {"py-tests", "py-serve", "py-tools", "cmake-cpu"})


if __name__ == "__main__":
    unittest.main()
