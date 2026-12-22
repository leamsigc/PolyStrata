#!/usr/bin/env python3
"""Pure mocked unit tests for tools/bench_m4_ops.py (zero GPU / zero real binaries)."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_m4_ops as ops  # noqa: E402


SAMPLE_MV_BASELINE = """\
type       shape                 opt0 us  opt1 us opt0 GB/s opt1 GB/s   check
q5_K       2048->6144 r=1          310.0    160.0     31.20     60.45      OK

type       moe shape             opt0 us  opt1 us opt0 GB/s opt1 GB/s   check
iq2_xs     k1 512->2048 c=8        210.0     95.0     11.40     25.20      OK
iq2_s      k1 512->2048 c=8        230.0    102.0     11.50     25.93      OK
iq3_xxs    k1 512->2048 c=8        260.0    112.0     12.10     28.09      OK
"""

SAMPLE_MV_IQ3S_K1 = """\
type       shape                 opt0 us  opt1 us opt0 GB/s opt1 GB/s   check
q5_K       2048->6144 r=1          310.0    160.0     31.20     60.45      OK

type       moe shape             opt0 us  opt1 us opt0 GB/s opt1 GB/s   check
iq2_xs     k1 512->2048 c=8        210.0     95.0     11.40     25.20      OK
iq2_s      k1 512->2048 c=8        230.0    102.0     11.50     25.93      OK
iq3_xxs    k1 512->2048 c=8        260.0    112.0     12.10     28.09      OK
iq3_s      k1 512->2048 c=8        520.0    130.0      6.80     27.20      OK
iq3_s      gu_q8 2048->512 c=8     980.0    245.0      7.20     28.80      OK
iq2_xxs    k1 512->2048 c=8        340.0     85.0      6.20     24.80      OK
"""


def _touch_fake_bins(build_dir: Path) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "poly_qwen4_parity",
        "poly_basinkv_parity",
        "poly_memory_growth",
        "poly_advanced_parity",
        "poly_quantized_parity",
        "quant_selftest",
        "poly_cpu_x4_test",
        "poly_mv_bench",
    ):
        p = build_dir / name
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")


class BenchM4OpsTests(unittest.TestCase):
    def test_parse_swap_used_mib(self):
        self.assertEqual(
            ops.parse_swap_used_mib("vm.swapusage: total = 2048.00M  used = 512.50M  free = 1535.50M"),
            512.5,
        )
        self.assertEqual(
            ops.parse_swap_used_mib("vm.swapusage: total = 4.00G  used = 1.50G  free = 2.50G"),
            1536.0,
        )
        self.assertIsNone(ops.parse_swap_used_mib("invalid"))

    def test_parse_running_procs_filters_safely(self):
        ps_out = "\n".join(
            [
                "  100 grep grep strata-poly",
                "  200 zsh /bin/zsh -c ps aux | grep llama-server",
                "  300 strata-poly /opt/bin/strata-poly --serve --model foo.gguf",
                "  400 llama-server /opt/homebrew/bin/llama-server -m foo.gguf",
                "  500 python3 tools/bench_m4_ops.py --checks parity",
            ]
        )
        hits = ops.parse_running_procs(ps_out, self_pid=500)
        self.assertEqual([(h["pid"], h["name"]) for h in hits], [(300, "strata-poly"), (400, "llama-server")])
        # Self PID ignored even if named strata-poly
        self.assertEqual(ops.parse_running_procs("  300 strata-poly strata-poly", self_pid=300), [])

    def test_resolve_build_dir_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eng_b = root / "engine" / "build-metal"
            eng_b.mkdir(parents=True)
            self.assertEqual(ops.resolve_build_dir(None, root, cwd=root), eng_b)
            top_b = root / "build-metal"
            top_b.mkdir(parents=True)
            self.assertEqual(ops.resolve_build_dir(None, root, cwd=root), top_b)
            explicit = root / "custom-build"
            self.assertEqual(ops.resolve_build_dir(str(explicit), root, cwd=root), explicit.resolve())

    def test_parse_mv_bench_and_summarize(self):
        base_rows = ops.parse_mv_bench_output(SAMPLE_MV_BASELINE)
        k1_rows = ops.parse_mv_bench_output(SAMPLE_MV_IQ3S_K1)
        self.assertEqual(len(base_rows), 4)
        self.assertEqual(len(k1_rows), 7)
        summary = ops.summarize_mv_bench(base_rows, k1_rows)
        self.assertEqual(summary["check_failures"], 0)
        iq3s = summary["rows"]["iq3_s|k1 512->2048 c=8"]
        self.assertEqual(iq3s["section"], "moe")
        self.assertAlmostEqual(iq3s["speedup_opt1_vs_opt0"], 4.0)
        self.assertAlmostEqual(iq3s["opt1_gbps"], 27.20)
        iq2xs = summary["rows"]["iq2_xs|k1 512->2048 c=8"]
        self.assertAlmostEqual(iq2xs["k1_vs_base_ratio"], 1.0)
        self.assertIn("iq2_xxs|k1 512->2048 c=8", summary["rows"])

    def test_dry_run_invokes_nothing_and_prints_plan(self):
        calls = []

        def fake_runner(*args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("dry-run must not execute any subprocess")

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "build-metal"
            _touch_fake_bins(bdir)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = ops.main(["--build-dir", str(bdir), "--checks", "all", "--dry-run"], runner=fake_runner)
            self.assertEqual(rc, 0)
            self.assertEqual(calls, [])
            out = buf.getvalue()
            self.assertIn("MTL_DEBUG_LAYER=1", out)
            self.assertIn("STRATA_NEON_DOT_ROWS=1", out)
            self.assertIn("STRATA_EXPERIMENT_DOWN_MULTIROW=1", out)
            self.assertIn("STRATA_METAL_IQ3S_K1=1", out)
            self.assertIn("poly_mv_bench", out)

    def test_process_guard_blocks_and_allow_overrides(self):
        def busy_runner(cmd, **kwargs):
            if cmd[0] == "ps":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="  999 strata-poly /usr/local/bin/strata-poly --serve\n", stderr=""
                )
            if cmd[0] == "sysctl":
                return subprocess.CompletedProcess(cmd, 0, stdout="vm.swapusage: total = 2048.00M  used = 100.00M", stderr="")
            if cmd[0] == "git":
                return subprocess.CompletedProcess(cmd, 0, stdout="0162200\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "build-metal"
            _touch_fake_bins(bdir)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = ops.main(["--build-dir", str(bdir), "--checks", "neon"], runner=busy_runner)
            self.assertEqual(rc, 1)
            self.assertIn("strata-poly(pid=999)", err.getvalue())

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc2 = ops.main(
                    ["--build-dir", str(bdir), "--checks", "neon", "--allow-concurrent-proc"],
                    runner=busy_runner,
                )
            self.assertEqual(rc2, 0)
            self.assertIn("| neon | PASS | 2/2 |", out.getvalue())

    def test_full_run_save_compare_and_regression_exit_codes(self):
        def make_runner(mv_k1_out: str, parity_rc: int = 0):
            def _run(cmd, **kwargs):
                if cmd[0] == "ps":
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if cmd[0] == "sysctl":
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="vm.swapusage: total = 2048.00M  used = 256.00M  free = 1792.00M\n", stderr=""
                    )
                if cmd[0] == "git":
                    return subprocess.CompletedProcess(cmd, 0, stdout="0162200\n", stderr="")
                exe = Path(cmd[0]).name
                env = kwargs.get("env") or {}
                if exe == "poly_mv_bench":
                    out = mv_k1_out if env.get("STRATA_METAL_IQ3S_K1") == "1" else SAMPLE_MV_BASELINE
                    return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
                if exe == "poly_qwen4_parity":
                    return subprocess.CompletedProcess(cmd, parity_rc, stdout="qwen4 parity\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")

            return _run

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "build-metal"
            _touch_fake_bins(bdir)
            base_json = Path(tmp) / "base.json"
            cur_json = Path(tmp) / "cur.json"

            # 1) Save clean baseline
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = ops.main(
                    ["--build-dir", str(bdir), "--checks", "all", "--save", str(base_json)],
                    runner=make_runner(SAMPLE_MV_IQ3S_K1),
                )
            self.assertEqual(rc, 0)
            saved = json.loads(base_json.read_text(encoding="utf-8"))
            self.assertTrue(saved["all_passed"])
            self.assertEqual(saved["schema_version"], ops.SCHEMA_VERSION)
            self.assertEqual(saved["checks"]["parity"]["passed"], 5)
            self.assertEqual(saved["checks"]["neon"]["passed"], 2)
            self.assertEqual(saved["checks"]["metal_k1"]["passed"], 1)
            self.assertIn("iq3_s|k1 512->2048 c=8", saved["mv_bench"]["rows"])

            # 2) Same numbers -> compare passes with --fail-on-regression (rc=0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_same = ops.main(
                    [
                        "--build-dir",
                        str(bdir),
                        "--checks",
                        "all",
                        "--compare",
                        str(base_json),
                        "--fail-on-regression",
                    ],
                    runner=make_runner(SAMPLE_MV_IQ3S_K1),
                )
            self.assertEqual(rc_same, 0)
            self.assertIn("SAME", buf.getvalue())

            # 3) Microbench regresses > 5% on iq3_s -> --fail-on-regression returns 2
            slow_mv = SAMPLE_MV_IQ3S_K1.replace(
                "iq3_s      k1 512->2048 c=8        520.0    130.0      6.80     27.20      OK",
                "iq3_s      k1 512->2048 c=8        520.0    160.0      6.80     22.10      OK",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_reg = ops.main(
                    [
                        "--build-dir",
                        str(bdir),
                        "--checks",
                        "all",
                        "--save",
                        str(cur_json),
                        "--compare",
                        str(base_json),
                        "--fail-on-regression",
                        "--regression-pct",
                        "5.0",
                    ],
                    runner=make_runner(slow_mv),
                )
            self.assertEqual(rc_reg, 2)
            self.assertIn("REGRESSED", buf.getvalue())
            cur = json.loads(cur_json.read_text(encoding="utf-8"))
            self.assertTrue(cur["comparison"]["has_regression"])

            # 4) Parity failure -> --fail-on-regression returns 2 (without it returns 1)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_fail_gate = ops.main(
                    ["--build-dir", str(bdir), "--checks", "parity", "--fail-on-regression"],
                    runner=make_runner(SAMPLE_MV_IQ3S_K1, parity_rc=1),
                )
            self.assertEqual(rc_fail_gate, 2)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_fail_plain = ops.main(
                    ["--build-dir", str(bdir), "--checks", "parity"],
                    runner=make_runner(SAMPLE_MV_IQ3S_K1, parity_rc=1),
                )
            self.assertEqual(rc_fail_plain, 1)


if __name__ == "__main__":
    unittest.main()
