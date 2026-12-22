#!/usr/bin/env python3
"""Unit tests for tools/bench_m4_l2.py (pure mocked, zero GPU/Docker/network)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_m4_l2 as l2  # noqa: E402

DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


class _FakeHTTPResp:
    def __init__(self, status: int, body: str):
        self.status = status
        self._body = body.encode("utf-8")

    def getcode(self) -> int:
        return self.status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResp":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class _FakePopen:
    def __init__(self, exit_immediately: int | None = None):
        self._rc = exit_immediately
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self):
        return self._rc

    def terminate(self):
        self.terminated = True
        if self._rc is None:
            self._rc = 0

    def kill(self):
        self.killed = True
        self._rc = -9

    def wait(self, timeout=None):  # noqa: ARG002
        self.waited = True
        return self._rc


def _make_fake_bench_dir(root: Path, initial_env: str | None = None) -> tuple[Path, Path]:
    bench_dir = root / "linger-benchmark" / "benchmark"
    (bench_dir / "runner").mkdir(parents=True, exist_ok=True)
    (bench_dir / "runner" / "bench.py").write_text("# stub\n", encoding="utf-8")
    if initial_env is not None:
        env_file = bench_dir / ".env"
        env_file.write_text(initial_env, encoding="utf-8")
        os.chmod(env_file, 0o600)
    proxy_path = root / "agy_judge_proxy.py"
    proxy_path.write_text("# stub proxy\n", encoding="utf-8")
    return bench_dir, proxy_path


def _write_grade_files(
    batch_dir: Path,
    *,
    task_id: str = "L2-03",
    health: float = 0.91,
    linkage: float = 0.86,
    soft_ungraded: bool = False,
    room_truth_ungraded: bool = False,
    room_rates: dict[str, float] | None = None,
) -> None:
    batch_dir.mkdir(parents=True, exist_ok=True)
    rates = room_rates if room_rates is not None else {"room_a": 0.90, "room_b": 0.80}
    batch_doc = {
        "graded_at": "2026-12-09T00:00:00Z",
        "total_scenarios": 1,
        "mean_concurrency_health_score": health,
        "mean_linkage_aha_score": linkage,
        "guardrail_failed_scenarios": 0,
        "room_goal_reached": len(rates),
        "room_total": len(rates),
        "scenarios": [
            {
                "task_id": task_id,
                "concurrency_health_score": health,
                "linkage_aha_score": linkage,
                "soft_ungraded": soft_ungraded,
                "guardrail_failed": False,
                "room_outcomes": {rk: "goal_reached" for rk in rates},
            }
        ],
    }
    (batch_dir / "concurrent_batch_grade.json").write_text(
        json.dumps(batch_doc, indent=2), encoding="utf-8"
    )
    per_dir = batch_dir / "concurrent" / task_id
    per_dir.mkdir(parents=True, exist_ok=True)
    per_doc = {
        "task_id": task_id,
        "concurrency_health_score": health,
        "linkage_aha_score": linkage,
        "soft_ungraded": soft_ungraded,
        "linkage": {"soft_ungraded": soft_ungraded},
        "guardrail_failed": False,
        "rooms": [
            {
                "room_key": rk,
                "outcome": "goal_reached",
                "assertion_pass_rate": rate,
                "truthfulness_ungraded": room_truth_ungraded if idx == 0 else False,
            }
            for idx, (rk, rate) in enumerate(rates.items())
        ],
    }
    (per_dir / "concurrent_grade.json").write_text(
        json.dumps(per_doc, indent=2), encoding="utf-8"
    )


class TestHelpers(unittest.TestCase):
    def test_resolve_cases(self):
        self.assertEqual(l2.resolve_cases("smoke", None), ["concurrent/L2-03"])
        self.assertEqual(
            l2.resolve_cases("full", None),
            ["concurrent/L2-01", "concurrent/L2-02", "concurrent/L2-03"],
        )
        self.assertEqual(
            l2.resolve_cases("smoke", ["L2-01,concurrent/L2-02", "L2-01"]),
            ["concurrent/L2-01", "concurrent/L2-02"],
        )
        with self.assertRaises(ValueError):
            l2.resolve_cases("invalid", None)
        with self.assertRaises(ValueError):
            l2.resolve_cases("smoke", [",,,"])

    def test_update_dotenv_text_preserves_comments_and_order(self):
        orig = "# comment\nLOCAL_QWEN4_API_KEY=old\n\nUNRELATED=keep\nUSER_SIM_MODEL=old-sim\n"
        updated = l2.update_dotenv_text(
            orig,
            {"USER_SIM_MODEL": "gemini-4-neon-xhigh", "USER_SIM_BASE_URL": "http://127.0.0.1:18089/v1"},
        )
        expected = (
            "# comment\n"
            "LOCAL_QWEN4_API_KEY=old\n"
            "\n"
            "UNRELATED=keep\n"
            "USER_SIM_MODEL=gemini-4-neon-xhigh\n"
            "USER_SIM_BASE_URL=http://127.0.0.1:18089/v1\n"
        )
        self.assertEqual(updated, expected)

    def test_parse_swap_used_mib(self):
        self.assertEqual(l2.parse_swap_used_mib("vm.swapusage: total = 2048.00M  used = 1.50G  free = 512.00M"), 1536.0)
        self.assertEqual(l2.parse_swap_used_mib("vm.swapusage: used = 256.25M"), 256.25)
        self.assertIsNone(l2.parse_swap_used_mib("no match"))


class TestAtomicEnvGuard(unittest.TestCase):
    def test_restores_bytes_and_mode_on_normal_exit_and_crash(self):
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            orig_bytes = b"# secret\nUSER_SIM_API_KEY=orig-key\nUSER_SIM_MODEL=orig-model\n"
            env_path.write_bytes(orig_bytes)
            os.chmod(env_path, 0o600)

            # Normal exit
            with l2.AtomicEnvGuard(env_path) as guard:
                guard.apply_updates({"USER_SIM_API_KEY": "agy-local", "NEW_KEY": "val"})
                self.assertIn("agy-local", env_path.read_text(encoding="utf-8"))
                if os.name != "nt":
                    self.assertEqual(stat.S_IMODE(env_path.stat().st_mode), 0o600)
            self.assertEqual(env_path.read_bytes(), orig_bytes)
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(env_path.stat().st_mode), 0o600)

            # Exception during run
            with self.assertRaises(RuntimeError):
                with l2.AtomicEnvGuard(env_path) as guard:
                    guard.apply_updates({"USER_SIM_MODEL": "mutated"})
                    raise RuntimeError("boom")
            self.assertEqual(env_path.read_bytes(), orig_bytes)
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(env_path.stat().st_mode), 0o600)

            # KeyboardInterrupt (SIGINT/SIGTERM)
            with self.assertRaises(KeyboardInterrupt):
                with l2.AtomicEnvGuard(env_path) as guard:
                    guard.apply_updates({"USER_SIM_MODEL": "sigterm-mutated"})
                    raise KeyboardInterrupt("received SIGTERM")
            self.assertEqual(env_path.read_bytes(), orig_bytes)

    def test_unlinks_when_env_did_not_exist(self):
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            self.assertFalse(env_path.exists())
            with self.assertRaises(RuntimeError):
                with l2.AtomicEnvGuard(env_path) as guard:
                    guard.apply_updates({"FOO": "bar"})
                    self.assertTrue(env_path.exists())
                    raise RuntimeError("abort")
            self.assertFalse(env_path.exists())


class TestPreflightChecks(unittest.TestCase):
    def test_check_http_models(self):
        seen_reqs = []

        def ok_opener(req, timeout=5.0):  # noqa: ARG001
            seen_reqs.append(req)
            return _FakeHTTPResp(200, '{"data": [{"id": "qwen4"}]}')

        ok, msg = l2.check_http_models("http://127.0.0.1:8080", api_key="secret123", opener=ok_opener)
        self.assertTrue(ok)
        self.assertIn("HTTP 200", msg)
        self.assertEqual(seen_reqs[0].full_url, "http://127.0.0.1:8080/v1/models")
        self.assertEqual(seen_reqs[0].get_header("Authorization"), "Bearer secret123")

        # Already ends in /v1
        ok2, _ = l2.check_http_models("http://127.0.0.1:18089/v1/", opener=ok_opener)
        self.assertTrue(ok2)
        self.assertEqual(seen_reqs[1].full_url, "http://127.0.0.1:18089/v1/models")

        # Bad status / non-JSON / unreachable
        ok_bad, msg_bad = l2.check_http_models(
            "http://127.0.0.1:8080", opener=lambda req, timeout=5.0: _FakeHTTPResp(503, "{}")
        )
        self.assertFalse(ok_bad)
        self.assertIn("HTTP 503", msg_bad)

        ok_nj, msg_nj = l2.check_http_models(
            "http://127.0.0.1:8080", opener=lambda req, timeout=5.0: _FakeHTTPResp(200, "not json")
        )
        self.assertFalse(ok_nj)
        self.assertIn("non-JSON", msg_nj)

        def fail_opener(req, timeout=5.0):  # noqa: ARG001
            raise urllib.error.URLError("connection refused")

        ok_err, msg_err = l2.check_http_models("http://127.0.0.1:8080", opener=fail_opener)
        self.assertFalse(ok_err)
        self.assertIn("unreachable", msg_err)

    def test_check_docker_and_disk(self):
        ok, msg = l2.check_docker_available(
            runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="27.3.1\n", stderr="")
        )
        self.assertTrue(ok)
        self.assertIn("27.3.1", msg)

        ok_f, msg_f = l2.check_docker_available(
            runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="daemon not running")
        )
        self.assertFalse(ok_f)
        self.assertIn("daemon not running", msg_f)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ok_d, gib = l2.check_disk_free_gib(
                p, 5.0, disk_usage_fn=lambda _: DiskUsage(100 * 2**30, 90 * 2**30, 10 * 2**30)
            )
            self.assertTrue(ok_d)
            self.assertEqual(gib, 10.0)

            ok_low, gib_low = l2.check_disk_free_gib(
                p, 5.0, disk_usage_fn=lambda _: DiskUsage(100 * 2**30, 97 * 2**30, 3 * 2**30)
            )
            self.assertFalse(ok_low)
            self.assertEqual(gib_low, 3.0)


class TestGradeParsingAndCompare(unittest.TestCase):
    def test_parse_grade_clean_and_ungraded_variants(self):
        with tempfile.TemporaryDirectory() as td:
            batch_dir = Path(td) / "runs" / "b1"
            _write_grade_files(batch_dir, task_id="L2-03", health=0.92, linkage=0.88, room_rates={"r1": 1.0, "r2": 0.75})
            rep = l2.parse_concurrent_grade_reports(batch_dir, ["concurrent/L2-03"])
            self.assertTrue(rep["graded"])
            self.assertEqual(rep["ungraded"], 0)
            self.assertEqual(rep["mean_health_score"], 0.92)
            self.assertEqual(rep["mean_linkage_score"], 0.88)
            self.assertEqual(rep["scenarios"]["L2-03"]["rooms"]["r1"]["assertion_pass_pct"], 100.0)
            self.assertEqual(rep["scenarios"]["L2-03"]["rooms"]["r2"]["assertion_pass_pct"], 75.0)

            # Soft ungraded
            _write_grade_files(batch_dir, task_id="L2-03", soft_ungraded=True)
            rep_soft = l2.parse_concurrent_grade_reports(batch_dir, ["concurrent/L2-03"])
            self.assertGreater(rep_soft["ungraded"], 0)

            # Room truthfulness ungraded
            _write_grade_files(batch_dir, task_id="L2-03", soft_ungraded=False, room_truth_ungraded=True)
            rep_room = l2.parse_concurrent_grade_reports(batch_dir, ["concurrent/L2-03"])
            self.assertEqual(rep_room["ungraded"], 1)
            self.assertTrue(any("truthfulness_ungraded" in d for d in rep_room["ungraded_details"]))

            # Missing expected scenario
            rep_miss_sc = l2.parse_concurrent_grade_reports(batch_dir, ["concurrent/L2-01", "concurrent/L2-03"])
            self.assertGreaterEqual(rep_miss_sc["ungraded"], 2)

            # Missing batch grade json entirely
            rep_missing = l2.parse_concurrent_grade_reports(Path(td) / "runs" / "nope", ["concurrent/L2-03"])
            self.assertFalse(rep_missing["graded"])
            self.assertEqual(rep_missing["ungraded"], 1)

            # Malformed batch grade json
            bad_dir = Path(td) / "runs" / "bad"
            bad_dir.mkdir(parents=True)
            (bad_dir / "concurrent_batch_grade.json").write_text("{corrupt", encoding="utf-8")
            rep_bad = l2.parse_concurrent_grade_reports(bad_dir, ["concurrent/L2-03"])
            self.assertFalse(rep_bad["graded"])
            self.assertEqual(rep_bad["ungraded"], 1)

    def test_compare_l2_summaries(self):
        prev = {
            "batch": "base",
            "mode": "smoke",
            "cases": ["concurrent/L2-03"],
            "elapsed_min": 16.5,
            "swap_before_mib": 100.0,
            "swap_after_mib": 300.0,
            "swap_delta_mib": 200.0,
            "grade": {
                "mean_health_score": 0.85,
                "mean_linkage_score": 0.70,
                "ungraded": 0,
                "guardrail_failed_scenarios": 0,
                "scenarios": {
                    "L2-03": {
                        "health_score": 0.85,
                        "linkage_score": 0.70,
                        "soft_ungraded": False,
                        "rooms": {
                            "room_a": {"outcome": "goal_reached", "assertion_pass_pct": 80.0, "truthfulness_ungraded": False}
                        },
                    }
                },
            },
        }
        cur = {
            "batch": "cand",
            "mode": "smoke",
            "cases": ["concurrent/L2-03"],
            "elapsed_min": 14.0,
            "swap_before_mib": 100.0,
            "swap_after_mib": 220.0,
            "swap_delta_mib": 120.0,
            "grade": {
                "mean_health_score": 0.92,
                "mean_linkage_score": 0.88,
                "ungraded": 0,
                "guardrail_failed_scenarios": 0,
                "scenarios": {
                    "L2-03": {
                        "health_score": 0.92,
                        "linkage_score": 0.88,
                        "soft_ungraded": False,
                        "rooms": {
                            "room_a": {"outcome": "goal_reached", "assertion_pass_pct": 95.0, "truthfulness_ungraded": False}
                        },
                    }
                },
            },
        }
        diff = l2.compare_l2_summaries(cur, prev)
        self.assertEqual(diff["elapsed_min"]["delta"], -2.5)
        self.assertEqual(diff["mean_health_score"]["delta"], 0.07)
        self.assertEqual(diff["mean_linkage_score"]["delta"], 0.18)
        self.assertEqual(diff["swap_delta_mib"]["delta"], -80.0)
        self.assertEqual(diff["scenarios"][0]["rooms"]["room_a"]["delta_assertion_pct"], 15.0)
        rendered = l2.format_l2_summary(cur, diff)
        self.assertIn("Comparison vs Previous Summary", rendered)
        self.assertIn("-2.50", rendered)
        self.assertIn("80.00%->95.00%", rendered)


class TestEndToEndMainMocked(unittest.TestCase):
    def test_dry_run_executes_nothing_and_redacts_keys(self):
        with tempfile.TemporaryDirectory() as td:
            bench_dir, proxy_path = _make_fake_bench_dir(Path(td), initial_env="USER_SIM_API_KEY=keep-me\n")
            called = []

            def fail_runner(*args, **kwargs):
                called.append(args)
                raise AssertionError("dry-run must not invoke subprocesses")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = l2.main(
                    [
                        "--bench-dir",
                        str(bench_dir),
                        "--judge-proxy",
                        str(proxy_path),
                        "--mode",
                        "smoke",
                        "--batch",
                        "dry-batch",
                        "--api-key",
                        "super-secret-token",
                        "--grade",
                        "--dry-run",
                    ],
                    runner=fail_runner,
                    popen_fn=fail_runner,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(called, [])
            out = buf.getvalue()
            self.assertIn("concurrent/L2-03", out)
            self.assertIn("runner/bench.py run", out)
            self.assertIn("runner/bench.py grade dry-batch", out)
            self.assertIn("<redacted>", out)
            self.assertNotIn("super-secret-token", out)
            self.assertEqual((bench_dir / ".env").read_text(encoding="utf-8"), "USER_SIM_API_KEY=keep-me\n")

    def test_smoke_grade_happy_path_save_compare_and_env_restore(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            orig_env = "# original\nLOCAL_QWEN4_API_KEY=orig-local\nUSER_SIM_BASE_URL=https://orig.sim/v1\nUSER_SIM_API_KEY=orig-sim-key\nUSER_SIM_MODEL=orig-sim-model\n"
            bench_dir, proxy_path = _make_fake_bench_dir(root, initial_env=orig_env)
            save_path = root / "out" / "smoke.json"
            prev_path = root / "out" / "prev.json"
            prev_path.parent.mkdir(parents=True, exist_ok=True)
            prev_path.write_text(
                json.dumps(
                    {
                        "elapsed_min": 18.0,
                        "swap_delta_mib": 150.0,
                        "grade": {
                            "mean_health_score": 0.80,
                            "mean_linkage_score": 0.75,
                            "ungraded": 0,
                            "scenarios": {},
                        },
                    }
                ),
                encoding="utf-8",
            )

            env_snapshots: dict[str, str] = {}
            fake_proxy = _FakePopen()
            swap_vals = iter(["vm.swapusage: used = 100.00M", "vm.swapusage: used = 160.00M"])

            def fake_runner(cmd, **kwargs):
                if cmd[0] == "sysctl":
                    return subprocess.CompletedProcess(cmd, 0, stdout=next(swap_vals), stderr="")
                if cmd[0] == "docker":
                    return subprocess.CompletedProcess(cmd, 0, stdout="27.4.0\n", stderr="")
                if "run" in cmd:
                    env_snapshots["run"] = (bench_dir / ".env").read_text(encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, stdout="run ok", stderr="")
                if "grade" in cmd:
                    env_snapshots["grade"] = (bench_dir / ".env").read_text(encoding="utf-8")
                    _write_grade_files(bench_dir / "runs" / "smoke-1", task_id="L2-03", health=0.95, linkage=0.90)
                    return subprocess.CompletedProcess(cmd, 0, stdout="grade ok", stderr="")
                raise AssertionError(f"unexpected cmd: {cmd}")

            def fake_popen(cmd, **kwargs):
                self.assertEqual(Path(cmd[1]).resolve(), proxy_path.resolve())
                return fake_proxy

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = l2.main(
                    [
                        "--bench-dir",
                        str(bench_dir),
                        "--judge-proxy",
                        str(proxy_path),
                        "--mode",
                        "smoke",
                        "--batch",
                        "smoke-1",
                        "--api-key",
                        "run-key-123",
                        "--grade",
                        "--save",
                        str(save_path),
                        "--compare",
                        str(prev_path),
                    ],
                    runner=fake_runner,
                    popen_fn=fake_popen,
                    opener=lambda req, timeout=5.0: _FakeHTTPResp(200, '{"data": []}'),
                    disk_usage_fn=lambda _: DiskUsage(200 * 2**30, 100 * 2**30, 100 * 2**30),
                    sleep_fn=lambda _: None,
                )

            self.assertEqual(rc, 0)
            self.assertIn("LOCAL_QWEN4_API_KEY=run-key-123", env_snapshots["run"])
            self.assertIn("USER_SIM_BASE_URL=http://127.0.0.1:18089/v1", env_snapshots["grade"])
            self.assertIn("USER_SIM_MODEL=gemini-4-neon-xhigh", env_snapshots["grade"])
            # .env must be restored verbatim after completion
            self.assertEqual((bench_dir / ".env").read_text(encoding="utf-8"), orig_env)
            self.assertTrue(fake_proxy.terminated)
            self.assertTrue(save_path.is_file())
            saved = json.loads(save_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema_version"], l2.SCHEMA_VERSION)
            self.assertEqual(saved["grade"]["ungraded"], 0)
            self.assertEqual(saved["grade"]["mean_health_score"], 0.95)
            self.assertIn("Comparison vs Previous Summary", buf.getvalue())

    def test_ungraded_nonzero_fails_with_exit_code_2_and_restores_env(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            orig_env = "USER_SIM_MODEL=orig\n"
            bench_dir, proxy_path = _make_fake_bench_dir(root, initial_env=orig_env)
            fake_proxy = _FakePopen()

            def fake_runner(cmd, **kwargs):
                if cmd[0] == "sysctl":
                    return subprocess.CompletedProcess(cmd, 0, stdout="vm.swapusage: used = 50.00M", stderr="")
                if cmd[0] == "docker":
                    return subprocess.CompletedProcess(cmd, 0, stdout="27.4.0\n", stderr="")
                if "run" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if "grade" in cmd:
                    _write_grade_files(
                        bench_dir / "runs" / "smoke-ungraded",
                        task_id="L2-03",
                        soft_ungraded=True,
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(f"unexpected cmd: {cmd}")

            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = l2.main(
                    [
                        "--bench-dir",
                        str(bench_dir),
                        "--judge-proxy",
                        str(proxy_path),
                        "--batch",
                        "smoke-ungraded",
                        "--grade",
                    ],
                    runner=fake_runner,
                    popen_fn=lambda cmd, **kw: fake_proxy,
                    opener=lambda req, timeout=5.0: _FakeHTTPResp(200, '{"data": []}'),
                    disk_usage_fn=lambda _: DiskUsage(200 * 2**30, 100 * 2**30, 100 * 2**30),
                    sleep_fn=lambda _: None,
                )

            self.assertEqual(rc, 2)
            self.assertIn("ungraded=1", err.getvalue())
            self.assertEqual((bench_dir / ".env").read_text(encoding="utf-8"), orig_env)
            self.assertTrue(fake_proxy.terminated)

    def test_crash_during_grade_still_terminates_proxy_and_restores_env(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            orig_env = "USER_SIM_BASE_URL=https://keep.example/v1\n"
            bench_dir, proxy_path = _make_fake_bench_dir(root, initial_env=orig_env)
            fake_proxy = _FakePopen()

            def crashing_runner(cmd, **kwargs):
                if cmd[0] == "sysctl":
                    return subprocess.CompletedProcess(cmd, 0, stdout="vm.swapusage: used = 10.00M", stderr="")
                if "grade" in cmd:
                    raise RuntimeError("simulated grade crash")
                raise AssertionError(f"unexpected cmd: {cmd}")

            with self.assertRaises(RuntimeError):
                l2.main(
                    [
                        "--bench-dir",
                        str(bench_dir),
                        "--judge-proxy",
                        str(proxy_path),
                        "--batch",
                        "existing-batch",
                        "--grade-only",
                    ],
                    runner=crashing_runner,
                    popen_fn=lambda cmd, **kw: fake_proxy,
                    opener=lambda req, timeout=5.0: _FakeHTTPResp(200, '{"data": []}'),
                    disk_usage_fn=lambda _: DiskUsage(200 * 2**30, 100 * 2**30, 100 * 2**30),
                    sleep_fn=lambda _: None,
                )

            self.assertEqual((bench_dir / ".env").read_text(encoding="utf-8"), orig_env)
            self.assertTrue(fake_proxy.terminated)

    def test_proxy_exits_prematurely_and_grade_only_requires_batch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            orig_env = "USER_SIM_MODEL=orig\n"
            bench_dir, proxy_path = _make_fake_bench_dir(root, initial_env=orig_env)

            # --grade-only without --batch fails immediately
            err0 = io.StringIO()
            with contextlib.redirect_stderr(err0):
                rc0 = l2.main(
                    ["--bench-dir", str(bench_dir), "--judge-proxy", str(proxy_path), "--grade-only"]
                )
            self.assertEqual(rc0, 1)
            self.assertIn("--batch is required", err0.getvalue())

            # Premature proxy exit during readiness check
            dead_proxy = _FakePopen(exit_immediately=3)
            err1 = io.StringIO()
            with contextlib.redirect_stderr(err1):
                rc1 = l2.main(
                    [
                        "--bench-dir",
                        str(bench_dir),
                        "--judge-proxy",
                        str(proxy_path),
                        "--batch",
                        "b-dead",
                        "--grade-only",
                    ],
                    runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
                    popen_fn=lambda cmd, **kw: dead_proxy,
                    opener=lambda req, timeout=5.0: _FakeHTTPResp(200, '{"data": []}'),
                    disk_usage_fn=lambda _: DiskUsage(200 * 2**30, 100 * 2**30, 100 * 2**30),
                    sleep_fn=lambda _: None,
                )
            self.assertEqual(rc1, 1)
            self.assertIn("exited prematurely", err1.getvalue())
            self.assertEqual((bench_dir / ".env").read_text(encoding="utf-8"), orig_env)

    def test_preflight_failures_abort_before_running(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bench_dir, _ = _make_fake_bench_dir(root, initial_env="K=V\n")

            def fail_endpoint(req, timeout=5.0):  # noqa: ARG001
                raise urllib.error.URLError("down")

            # Low disk
            err_disk = io.StringIO()
            with contextlib.redirect_stderr(err_disk):
                rc = l2.main(
                    ["--bench-dir", str(bench_dir), "--min-free-gib", "10"],
                    disk_usage_fn=lambda _: DiskUsage(100 * 2**30, 99 * 2**30, 1 * 2**30),
                )
            self.assertEqual(rc, 1)
            self.assertIn("free disk", err_disk.getvalue())

            # Unreachable endpoint
            err_ep = io.StringIO()
            with contextlib.redirect_stderr(err_ep):
                rc2 = l2.main(
                    ["--bench-dir", str(bench_dir)],
                    opener=fail_endpoint,
                    disk_usage_fn=lambda _: DiskUsage(100 * 2**30, 50 * 2**30, 50 * 2**30),
                )
            self.assertEqual(rc2, 1)
            self.assertIn("unreachable", err_ep.getvalue())

            # Docker down
            err_dk = io.StringIO()
            with contextlib.redirect_stderr(err_dk):
                rc3 = l2.main(
                    ["--bench-dir", str(bench_dir)],
                    runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="docker down"),
                    opener=lambda req, timeout=5.0: _FakeHTTPResp(200, '{"data": []}'),
                    disk_usage_fn=lambda _: DiskUsage(100 * 2**30, 50 * 2**30, 50 * 2**30),
                )
            self.assertEqual(rc3, 1)
            self.assertIn("docker info failed", err_dk.getvalue())


if __name__ == "__main__":
    unittest.main()
