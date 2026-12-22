#!/usr/bin/env python3
"""End-to-end Metal regression tests for Phase 1 5K prefill optimizations:
  1. --stage-fit and STRATA_METAL_STAGE_FIT=1 emit the --stage-fit log and match default bit-identically on
     multi-pack partial-cache prefill (160 tokens, --prompt-batch 32, STRATA_GPU_EXPERTS=1). Also checks
     --serve INFO stage_fit=0/1 and CLI/env precedence.
  2. Explicit --stage-mib N always overrides --stage-fit (and STRATA_METAL_STAGE_FIT=1).
  3. STRATA_METAL_ZERO_COPY_RES=1 with n_packs >= 4 (160 tokens, --prompt-batch 32) matches default
     bit-identically both with --no-draft and with draft enabled (exercising r_ = r0 before draft_rows()).
  4. STRATA_METAL_MM_INDEXED=1 with --prompt-batch 32 (exercising TM=16 poly_mm_idx) runs cleanly and matches
     default tokens/top-probs.
  5. Invalid STRATA_METAL_STAGE_FIT=maybe and STRATA_METAL_ZERO_COPY_RES=maybe fail fast at startup.
"""
from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print(f"usage: {sys.argv[0]} <strata-poly> <tiny-qwen35moe.gguf>", file=sys.stderr)
        return 2
    exe, qwen = sys.argv[1], sys.argv[2]

    base_env = dict(os.environ, STRATA_GPU_EXPERTS="1", STRATA_FREEZE_EXPERTS="1")
    # Ensure ambient shell env does not interfere with default assertions
    for k in (
        "STRATA_METAL_AUTOTUNE",
        "STRATA_METAL_STAGE_FIT",
        "STRATA_METAL_MOE_AGG",
        "STRATA_METAL_ZERO_COPY_RES",
        "STRATA_METAL_MM_INDEXED",
    ):
        base_env.pop(k, None)

    toks_160 = ",".join(str((i % 20) + 1) for i in range(160))

    def run_cli(
        extra: list[str],
        extra_env: dict[str, str] | None = None,
        with_draft: bool = False,
        expect_fail: bool = False,
    ) -> tuple[int, list[str], str, str]:
        env = dict(base_env)
        if extra_env:
            env.update(extra_env)
        cmd = [
            exe, "--model", qwen, "--tokens", toks_160, "--max-new", "4", "--max-context", "256",
            "--prompt-batch", "32", "--stage-ahead", "32", "--threads", "2", "--top-probs", "3",
        ]
        if with_draft:
            cmd += ["--window", "4"]
        else:
            cmd += ["--no-draft"]
        cmd += extra
        r = subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=60)
        if not expect_fail:
            assert r.returncode == 0, f"cmd={cmd}\nenv_delta={extra_env}\nstderr={r.stderr}"
        tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
        return r.returncode, tops, r.stdout.strip(), r.stderr

    # Baseline: default balanced Metal enables --stage-fit automatically; --no-stage-fit & AUTOTUNE=0 roll it back.
    _, t_off, o_off, err_off = run_cli(["--no-stage-fit", "--no-moe-agg"], {"STRATA_METAL_ZERO_COPY_RES": "0"})
    assert len(t_off) >= 4, (t_off, err_off)
    assert "--stage-fit: Metal stage buffer" not in err_off, err_off

    _, t_def, o_def, err_def = run_cli(["--no-moe-agg"], {"STRATA_METAL_ZERO_COPY_RES": "0"})
    assert "--stage-fit: Metal stage buffer" in err_def, err_def
    assert t_def == t_off and o_def == o_off, (t_def, t_off, o_def, o_off)

    # 1. Explicit --stage-fit and STRATA_METAL_STAGE_FIT=1 emit log and are bit-identical to baseline
    _, t_sfit, o_sfit, err_sfit = run_cli(["--stage-fit", "--no-moe-agg"], {"STRATA_METAL_ZERO_COPY_RES": "0"})
    assert "--stage-fit: Metal stage buffer" in err_sfit, err_sfit
    assert t_sfit == t_off and o_sfit == o_off, (t_sfit, t_off, o_sfit, o_off)

    _, t_sfit_env, o_sfit_env, err_sfit_env = run_cli(
        ["--no-moe-agg"], {"STRATA_METAL_STAGE_FIT": "1", "STRATA_METAL_ZERO_COPY_RES": "0"}
    )
    assert "--stage-fit: Metal stage buffer" in err_sfit_env, err_sfit_env
    assert t_sfit_env == t_off and o_sfit_env == o_off, (t_sfit_env, t_off, o_sfit_env, o_off)

    # --no-stage-fit, STRATA_METAL_STAGE_FIT=0, and STRATA_METAL_AUTOTUNE=0 disable --stage-fit cleanly
    _, t_nosfit, o_nosfit, err_nosfit = run_cli(
        ["--stage-fit", "--no-stage-fit", "--no-moe-agg"], {"STRATA_METAL_ZERO_COPY_RES": "0"}
    )
    assert "--stage-fit: Metal stage buffer" not in err_nosfit, err_nosfit
    assert t_nosfit == t_off and o_nosfit == o_off

    _, t_env0, o_env0, err_env0 = run_cli(
        ["--stage-fit", "--no-moe-agg"], {"STRATA_METAL_STAGE_FIT": "0", "STRATA_METAL_ZERO_COPY_RES": "0"}
    )
    assert "--stage-fit: Metal stage buffer" not in err_env0, err_env0
    assert t_env0 == t_off and o_env0 == o_off

    _, t_auto0, o_auto0, err_auto0 = run_cli([], {"STRATA_METAL_AUTOTUNE": "0"})
    assert "--stage-fit: Metal stage buffer" not in err_auto0, err_auto0
    assert t_auto0 == t_off and o_auto0 == o_off

    # --serve INFO exposes stage_fit=0/1 (reflecting effective Metal balanced + autotune + no --stage-mib state)
    for srv_flags, srv_env, want in (
        ([], {}, "stage_fit=1"),
        ([], {"STRATA_METAL_AUTOTUNE": "0"}, "stage_fit=0"),
        (["--no-stage-fit"], {}, "stage_fit=0"),
        (["--stage-fit"], {}, "stage_fit=1"),
        (["--stage-fit"], {"STRATA_METAL_AUTOTUNE": "0"}, "stage_fit=1"),
        ([], {"STRATA_METAL_STAGE_FIT": "1"}, "stage_fit=1"),
        (["--stage-fit"], {"STRATA_METAL_STAGE_FIT": "0"}, "stage_fit=0"),
        (["--stage-mib", "64"], {}, "stage_fit=0"),
        (["--stage-fit", "--stage-mib", "64"], {}, "stage_fit=0"),
        (["--metal-memory", "legacy", "--stage-fit"], {}, "stage_fit=0"),
    ):
        e = dict(base_env)
        e.update(srv_env)
        rs = subprocess.run(
            [exe, "--model", qwen, "--serve", "--max-context", "256", "--threads", "2", "--no-draft", *srv_flags],
            input="QUIT\n", text=True, capture_output=True, env=e, timeout=60,
        )
        assert rs.returncode == 0, rs.stderr
        info_lines = [l for l in rs.stdout.splitlines() if l.startswith("INFO ")]
        assert info_lines and want in info_lines[0], (srv_flags, srv_env, info_lines)

    # --metal-memory legacy --stage-fit keeps legacy upfront stage allocation and matches legacy default
    _, t_leg_def, o_leg_def, err_leg_def = run_cli(["--metal-memory", "legacy", "--no-moe-agg"])
    assert "--stage-fit: Metal stage buffer" not in err_leg_def, err_leg_def
    _, t_leg_sf, o_leg_sf, err_leg_sf = run_cli(["--metal-memory", "legacy", "--stage-fit", "--no-moe-agg"])
    assert "--stage-fit: Metal stage buffer" not in err_leg_sf, err_leg_sf
    assert t_leg_sf == t_leg_def and o_leg_sf == o_leg_def, (t_leg_sf, t_leg_def, o_leg_sf, o_leg_def)

    # 2. Explicit --stage-mib N always overrides --stage-fit (and STRATA_METAL_STAGE_FIT=1)
    _, t_smib, o_smib, err_smib = run_cli(
        ["--stage-fit", "--stage-mib", "64", "--no-moe-agg"], {"STRATA_METAL_ZERO_COPY_RES": "0"}
    )
    assert "--stage-fit: Metal stage buffer" not in err_smib, err_smib
    assert t_smib == t_off and o_smib == o_off, (t_smib, t_off, o_smib, o_off)

    _, t_smib_env, o_smib_env, err_smib_env = run_cli(
        ["--stage-mib", "64", "--no-moe-agg"], {"STRATA_METAL_STAGE_FIT": "1", "STRATA_METAL_ZERO_COPY_RES": "0"}
    )
    assert "--stage-fit: Metal stage buffer" not in err_smib_env, err_smib_env
    assert t_smib_env == t_off and o_smib_env == o_off

    # 3. STRATA_METAL_ZERO_COPY_RES (default ON with autotune; explicit 0 rolls back) with n_packs >= 4
    #    3a. --no-draft bit-identical parity
    _, t_zcr, o_zcr, _ = run_cli(["--no-moe-agg"], {"STRATA_METAL_ZERO_COPY_RES": "1"}, with_draft=False)
    assert t_zcr == t_off and o_zcr == o_off, (t_zcr, t_off, o_zcr, o_off)

    #    3b. draft enabled (exercises r_ = r0 restoration before draft_rows() in Engine::read())
    _, t_draft_off, o_draft_off, err_draft_off = run_cli(
        ["--no-stage-fit", "--no-moe-agg"], {"STRATA_METAL_ZERO_COPY_RES": "0"}, with_draft=True
    )
    assert len(t_draft_off) >= 4, (t_draft_off, err_draft_off)
    _, t_draft_zcr, o_draft_zcr, _ = run_cli(["--no-moe-agg"], {"STRATA_METAL_ZERO_COPY_RES": "1"}, with_draft=True)
    assert t_draft_zcr == t_draft_off and o_draft_zcr == o_draft_off, (
        t_draft_zcr, t_draft_off, o_draft_zcr, o_draft_off
    )

    #    3c. Combined --stage-fit + STRATA_METAL_ZERO_COPY_RES=1 + draft enabled
    _, t_comb, o_comb, err_comb = run_cli(
        ["--stage-fit", "--no-moe-agg"], {"STRATA_METAL_ZERO_COPY_RES": "1"}, with_draft=True
    )
    assert "--stage-fit: Metal stage buffer" in err_comb, err_comb
    assert t_comb == t_draft_off and o_comb == o_draft_off, (t_comb, t_draft_off, o_comb, o_draft_off)

    # 4. STRATA_METAL_MM_INDEXED=1 with --prompt-batch 32 --no-moe-agg (exercises TM=16 poly_mm_idx)
    _, t_idx, o_idx, _ = run_cli(["--no-moe-agg"], {"STRATA_METAL_MM_INDEXED": "1"}, with_draft=False)
    assert o_idx == o_off and t_idx == t_off, (o_idx, o_off, t_idx, t_off)

    # 5. Invalid STRATA_METAL_STAGE_FIT=maybe, STRATA_METAL_ZERO_COPY_RES=maybe, and STRATA_METAL_AUTOTUNE=maybe fail fast
    rc_bad_sf, _, _, err_bad_sf = run_cli([], {"STRATA_METAL_STAGE_FIT": "maybe"}, expect_fail=True)
    assert rc_bad_sf != 0 and "STRATA_METAL_STAGE_FIT" in err_bad_sf, (rc_bad_sf, err_bad_sf)

    rc_bad_zcr, _, _, err_bad_zcr = run_cli([], {"STRATA_METAL_ZERO_COPY_RES": "maybe"}, expect_fail=True)
    assert rc_bad_zcr != 0 and "STRATA_METAL_ZERO_COPY_RES" in err_bad_zcr, (rc_bad_zcr, err_bad_zcr)

    rc_bad_at, _, _, err_bad_at = run_cli([], {"STRATA_METAL_AUTOTUNE": "maybe"}, expect_fail=True)
    assert rc_bad_at != 0 and "STRATA_METAL_AUTOTUNE" in err_bad_at, (rc_bad_at, err_bad_at)

    print("prefill_phase1_e2e_test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
