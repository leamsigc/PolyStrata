#!/usr/bin/env python3
"""End-to-end Metal regression tests for Phase 2 (Track 2A + Track 2B):
Whole-Layer Token-Aggregated Streaming MoE (--moe-agg / STRATA_METAL_MOE_AGG=1) + contiguous FP16 gather_half
+ non-indexed poly_mm + concurrent GPU + CPU SME2 (STRATA_METAL_SME_LONG=1 / STRATA_POLY_SME_PREFILL):
  1. tiny-qwen35moe.gguf (4 experts, n_used=2, STRATA_GPU_EXPERTS=1, STRATA_FREEZE_EXPERTS=1):
     - Multi-pack & single-expert overflow stress (256 tokens, --prompt-batch 32 -> 8 packs, rr_cap=64,
       avg 128 rows/expert > rr_cap): --moe-agg and STRATA_METAL_MOE_AGG=1 match default greedy tokens and
       top-1 probs (max_abs_diff < 1e-4), BOTH with --no-draft AND with --window 4 draft enabled,
       and profiler confirms poly_gather_half_v8 + poly_moe_gather_add_v4 execute with NO poly_mm_idx_.
     - Combined --stage-fit --moe-agg AND --moe-agg --stage-ring 0 (non-ring fallback): both match default.
     - Mixed GPU + CPU SME2 (--stage-fit --moe-agg + STRATA_METAL_SME_LONG=1 STRATA_POLY_SME_MIN_ROWS=1),
       both FP16 BNNS (tol=5e-3) and STRATA_POLY_SME_FP32=1 (tol=1e-4), plus 100% CPU SME2
       (STRATA_POLY_SME_PREFILL=1 STRATA_POLY_SME_SHARE=1.0 STRATA_POLY_SME_MIN_ROWS=1 STRATA_POLY_SME_FP32=1, tol=1e-4).
     - Tiny tail pack (133 tokens, --prompt-batch 32 -> 4 packs of 32 + 1 pack of 5 < moe_stage_min_rows()):
       --moe-agg matches default greedy tokens and top-1 probs.
     - Checkpoint / prefix reuse in --serve mode (marks at turn_at=160 saved in Phase A, then resumed!)
       both GPU-only AND with STRATA_METAL_SME_LONG=1 + dynamic agg_h_cpu_ resize (224 -> 2200 -> RESUME 160).
     - --serve INFO moe_agg=0/1, --no-moe-agg, STRATA_METAL_MOE_AGG=0, and invalid STRATA_METAL_MOE_AGG=maybe
       fail-fast.
  2. tiny-lfm.gguf (no shared expert -> exercises Lfm2Moe::moe_shared zeroing agg_fo_):
     - 160 tokens, --prompt-batch 32, --moe-agg matches default greedy tokens and top-1 probs.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


def parse_top1(top_lines: list[str]) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for line in top_lines:
        parts = line.split()
        assert len(parts) >= 2 and parts[0] == "top", line
        tok_s, prob_s = parts[1].split(":", 1)
        out.append((int(tok_s), float(prob_s)))
    return out


def assert_top1_close(got_lines: list[str], ref_lines: list[str], label: str, tol: float = 1e-4) -> None:
    got = parse_top1(got_lines)
    ref = parse_top1(ref_lines)
    assert len(got) == len(ref) and len(got) > 0, (label, got_lines, ref_lines)
    max_diff = 0.0
    for i, ((gt, gp), (rt, rp)) in enumerate(zip(got, ref)):
        assert gt == rt, f"{label}: top-1 token mismatch at step {i}: got={gt} ({gp}) ref={rt} ({rp})"
        diff = abs(gp - rp)
        max_diff = max(max_diff, diff)
        assert diff < tol, f"{label}: top-1 prob diff {diff:.3e} >= {tol} at step {i}: got={gp} ref={rp}"


def main() -> int:
    if len(sys.argv) < 4:
        print(f"usage: {sys.argv[0]} <strata-poly> <tiny-qwen35moe.gguf> <tiny-lfm.gguf>", file=sys.stderr)
        return 2
    exe, qwen, lfm = sys.argv[1], sys.argv[2], sys.argv[3]

    base_env = dict(os.environ, STRATA_GPU_EXPERTS="1", STRATA_FREEZE_EXPERTS="1")
    for k in (
        "STRATA_METAL_AUTOTUNE",
        "STRATA_METAL_TEST_GPU_CORES",
        "STRATA_METAL_MOE_MPP",
        "STRATA_METAL_MOE_AGG",
        "STRATA_METAL_AGG_DEFER_GR",
        "STRATA_METAL_STAGE_FIT",
        "STRATA_METAL_ZERO_COPY_RES",
        "STRATA_METAL_MM_INDEXED",
        "STRATA_POLY_STAGE_RING",
        "STRATA_METAL_STAGE_RING",
        "STRATA_METAL_SME_LONG",
        "STRATA_POLY_SME_PREFILL",
        "STRATA_POLY_SME_SHARE",
        "STRATA_POLY_SME_MIN_ROWS",
        "STRATA_POLY_SME_FP32",
        "STRATA_METAL_MOE_DQ_MIN_ROWS",
        "STRATA_METAL_MOE_AGG_WINDOW",
        "STRATA_POLY_SME_DISK_CAP",
        "STRATA_POLY_SME_MAX_REQ",
        "STRATA_METAL_DQ_CACHE",
        "STRATA_METAL_DQ_CACHE_I8",
        "STRATA_METAL_DQ_CACHE_MIB",
    ):
        base_env.pop(k, None)

    moe_i8_env = os.environ.get("STRATA_METAL_MOE_I8", "").strip().lower() not in ("", "0", "off", "false", "no")

    def has_moe_gather(text: str) -> bool:
        return "poly_gather_half_v8" in text or (moe_i8_env and "poly_gather_i8_row" in text)

    def has_moe_gather_prof(prof_k: dict[str, int]) -> bool:
        return prof_k.get("poly_gather_half_v8", 0) > 0 or (moe_i8_env and prof_k.get("poly_gather_i8_row", 0) > 0)

    def has_moe_dq(text: str) -> bool:
        return "poly_dq_q8_0" in text or (
            moe_i8_env and ("poly_dq_i8_row_moe_q8_0" in text or "poly_dq_i8_k256_moe_q8_0" in text)
        )

    def has_moe_dq_prof(prof_k: dict[str, int]) -> bool:
        return prof_k.get("poly_dq_q8_0", 0) > 0 or (
            moe_i8_env and (prof_k.get("poly_dq_i8_row_moe_q8_0", 0) > 0 or prof_k.get("poly_dq_i8_k256_moe_q8_0", 0) > 0)
        )

    toks_256 = ",".join(str((i * 7 + 3) % 240 + 1) for i in range(256))
    toks_133 = ",".join(str((i * 5 + 1) % 240 + 1) for i in range(133))
    toks_160 = ",".join(str((i * 11 + 2) % 240 + 1) for i in range(160))

    def run_cli(
        model: str,
        tokens: str,
        extra: list[str],
        extra_env: dict[str, str] | None = None,
        with_draft: bool = False,
        max_ctx: int = 512,
        expect_fail: bool = False,
    ) -> tuple[int, list[str], str, str]:
        env = dict(base_env)
        if extra_env:
            env.update(extra_env)
        cmd = [
            exe, "--model", model, "--tokens", tokens, "--max-new", "4", "--max-context", str(max_ctx),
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

    # 1a. Multi-pack & single-expert overflow stress on tiny-qwen35moe (256 tokens, b=32 -> 8 packs, rr_cap=64)
    #     Baseline is explicit --no-moe-agg; default (autotune ON) enables moe_agg automatically.
    _, t_def, o_def, err_def = run_cli(qwen, toks_256, ["--no-moe-agg"], with_draft=False)
    assert len(t_def) >= 4, (t_def, err_def)

    _, t_auto_agg, o_auto_agg, err_auto_agg = run_cli(
        qwen, toks_256, [], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"}, with_draft=False
    )
    assert has_moe_gather(err_auto_agg), ("default Metal did not execute an FP16 or INT8 gather", err_auto_agg)
    assert "poly_moe_gather_add_v4" in err_auto_agg, ("default Metal did not execute poly_moe_gather_add_v4", err_auto_agg)
    assert "poly_mm_idx_" not in err_auto_agg, ("default Metal unexpectedly executed poly_mm_idx_", err_auto_agg)
    assert o_auto_agg == o_def, (o_auto_agg, o_def)
    assert_top1_close(t_auto_agg, t_def, "qwen_256_auto_nodraft")

    _, t_agg, o_agg, err_agg = run_cli(
        qwen, toks_256, ["--moe-agg"], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"}, with_draft=False
    )
    assert has_moe_gather(err_agg), ("--moe-agg did not execute an FP16 or INT8 gather", err_agg)
    assert "poly_moe_gather_add_v4" in err_agg, ("--moe-agg did not execute poly_moe_gather_add_v4", err_agg)
    assert "poly_mm_idx_" not in err_agg, ("--moe-agg unexpectedly executed poly_mm_idx_", err_agg)
    assert o_agg == o_def, (o_agg, o_def)
    assert_top1_close(t_agg, t_def, "qwen_256_cli_nodraft")

    # 2-pack (!host) path: 64 tokens -> read(63) with b=32 -> 2 packs in r0 halves without h_res_
    toks_64 = ",".join(str((i * 7 + 3) % 240 + 1) for i in range(64))
    _, t_64_def, o_64_def, _ = run_cli(qwen, toks_64, ["--no-moe-agg"], with_draft=False)
    _, t_64_agg, o_64_agg, err_64_agg = run_cli(
        qwen, toks_64, ["--moe-agg"], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"}, with_draft=False
    )
    assert has_moe_gather(err_64_agg), ("2-pack --moe-agg did not execute an FP16 or INT8 gather", err_64_agg)
    assert "poly_moe_gather_add_v4" in err_64_agg, ("2-pack --moe-agg did not execute poly_moe_gather_add_v4", err_64_agg)
    assert "poly_mm_idx_" not in err_64_agg, ("2-pack --moe-agg unexpectedly executed poly_mm_idx_", err_64_agg)
    assert o_64_agg == o_64_def, (o_64_agg, o_64_def)
    assert_top1_close(t_64_agg, t_64_def, "qwen_64_2pack_nohost")

    _, t_env, o_env, _ = run_cli(qwen, toks_256, [], {"STRATA_METAL_MOE_AGG": "1"}, with_draft=False)
    assert o_env == o_def, (o_env, o_def)
    assert_top1_close(t_env, t_def, "qwen_256_env_nodraft")

    # --no-moe-agg, STRATA_METAL_MOE_AGG=0, and STRATA_METAL_AUTOTUNE=0 stay bit-identical to --no-moe-agg baseline
    _, t_noagg, o_noagg, _ = run_cli(qwen, toks_256, ["--moe-agg", "--no-moe-agg"], with_draft=False)
    assert o_noagg == o_def and t_noagg == t_def, (o_noagg, o_def, t_noagg, t_def)

    _, t_env0, o_env0, _ = run_cli(qwen, toks_256, ["--moe-agg"], {"STRATA_METAL_MOE_AGG": "0"}, with_draft=False)
    assert o_env0 == o_def and t_env0 == t_def, (o_env0, o_def, t_env0, t_def)

    _, t_auto0, o_auto0, err_auto0 = run_cli(
        qwen, toks_256, [], {"STRATA_METAL_AUTOTUNE": "0", "STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"},
        with_draft=False,
    )
    assert "poly_moe_gather_add_v4" not in err_auto0, ("AUTOTUNE=0 unexpectedly ran moe_agg", err_auto0)
    assert o_auto0 == o_def, (o_auto0, o_def)
    assert_top1_close(t_auto0, t_def, "qwen_256_autotune0_nodraft")

    # Draft enabled (--window 4)
    _, t_ddef, o_ddef, err_ddef = run_cli(qwen, toks_256, ["--no-moe-agg"], with_draft=True)
    assert len(t_ddef) >= 4, (t_ddef, err_ddef)

    _, t_dagg, o_dagg, _ = run_cli(qwen, toks_256, ["--moe-agg"], with_draft=True)
    assert o_dagg == o_ddef, (o_dagg, o_ddef)
    assert_top1_close(t_dagg, t_ddef, "qwen_256_cli_draft")

    _, t_denv, o_denv, _ = run_cli(qwen, toks_256, [], {"STRATA_METAL_MOE_AGG": "1"}, with_draft=True)
    assert o_denv == o_ddef, (o_denv, o_ddef)
    assert_top1_close(t_denv, t_ddef, "qwen_256_env_draft")

    # 1b. Combined --stage-fit --moe-agg --stage-ring 1 AND --moe-agg --stage-ring 0 (non-ring fallback)
    _, t_sfit_agg, o_sfit_agg, err_sfit_agg = run_cli(
        qwen, toks_256, ["--stage-fit", "--moe-agg", "--stage-ring", "1"], with_draft=False
    )
    assert "--stage-fit: Metal stage buffer" in err_sfit_agg, err_sfit_agg
    assert o_sfit_agg == o_def, (o_sfit_agg, o_def)
    assert_top1_close(t_sfit_agg, t_def, "qwen_256_stage_fit_agg")

    _, t_noring, o_noring, _ = run_cli(qwen, toks_256, ["--moe-agg", "--stage-ring", "0"], with_draft=False)
    assert o_noring == o_def, (o_noring, o_def)
    assert_top1_close(t_noring, t_def, "qwen_256_agg_stage_ring_0")

    # 1b2. Concurrent GPU + CPU SME2 inside moe_rows_agg (--stage-fit --moe-agg --stage-ring 1, 256 tokens, b=32)
    _, t_sme_f16, o_sme_f16, err_sme_f16 = run_cli(
        qwen, toks_256, ["--stage-fit", "--moe-agg", "--stage-ring", "1"],
        {
            "STRATA_METAL_SME_LONG": "1",
            "STRATA_POLY_SME_MIN_ROWS": "1",
            "STRATA_METAL_PROF": "1",
            "STRATA_METAL_PROFILE": "1",
        },
        with_draft=False,
    )
    assert has_moe_gather(err_sme_f16), ("mixed SME2 did not execute GPU an FP16 or INT8 gather", err_sme_f16)
    assert "poly_mm_idx_" not in err_sme_f16, ("mixed SME2 unexpectedly executed poly_mm_idx_", err_sme_f16)
    assert o_sme_f16 == o_def, (o_sme_f16, o_def)
    assert_top1_close(t_sme_f16, t_def, "qwen_256_agg_sme_mixed_f16", tol=5e-3)

    _, t_sme_f32, o_sme_f32, _ = run_cli(
        qwen, toks_256, ["--stage-fit", "--moe-agg", "--stage-ring", "1"],
        {"STRATA_METAL_SME_LONG": "1", "STRATA_POLY_SME_MIN_ROWS": "1", "STRATA_POLY_SME_FP32": "1"},
        with_draft=False,
    )
    assert o_sme_f32 == o_def, (o_sme_f32, o_def)
    assert_top1_close(t_sme_f32, t_def, "qwen_256_agg_sme_mixed_f32", tol=1e-4)

    # 100% CPU SME2 (STRATA_POLY_SME_SHARE=1.0, STRATA_POLY_SME_MIN_ROWS=1, STRATA_POLY_SME_FP32=1)
    _, t_sme_all, o_sme_all, err_sme_all = run_cli(
        qwen, toks_256, ["--stage-fit", "--moe-agg", "--stage-ring", "1"],
        {
            "STRATA_POLY_SME_PREFILL": "1",
            "STRATA_POLY_SME_SHARE": "1.0",
            "STRATA_POLY_SME_MIN_ROWS": "1",
            "STRATA_POLY_SME_FP32": "1",
            "STRATA_METAL_PROF": "1",
            "STRATA_METAL_PROFILE": "1",
        },
        with_draft=False,
    )
    assert "poly_gather_half_v8" not in err_sme_all and "poly_gather_i8_row" not in err_sme_all, (
        "100% CPU SME2 should skip GPU MoE kernels", err_sme_all
    )
    assert "poly_moe_gather_add_v4" not in err_sme_all, ("100% CPU SME2 should skip GPU moe_gather_add", err_sme_all)
    assert o_sme_all == o_def, (o_sme_all, o_def)
    assert_top1_close(t_sme_all, t_def, "qwen_256_agg_sme_100pct_f32", tol=1e-4)

    # 1c. Tiny tail pack (133 tokens, b=32 -> 4 packs of 32 + 1 pack of 5 < moe_stage_min_rows())
    _, t_133_def, o_133_def, _ = run_cli(qwen, toks_133, ["--no-moe-agg"], with_draft=False)
    _, t_133_agg, o_133_agg, _ = run_cli(qwen, toks_133, ["--moe-agg"], with_draft=False)
    assert o_133_agg == o_133_def, (o_133_agg, o_133_def)
    assert_top1_close(t_133_agg, t_133_def, "qwen_133_tiny_tail")

    # 1d. Checkpoint / prefix reuse in --serve mode (marks at turn_at=160 saved in Phase A, then resumed!)
    prefix_160 = [(i * 9 + 5) % 240 + 1 for i in range(160)]
    suffix_a = [(i * 3 + 17) % 240 + 1 for i in range(64)]
    suffix_b = [(i * 13 + 29) % 240 + 1 for i in range(20)]
    prompt_a = ",".join(map(str, prefix_160 + suffix_a))
    prompt_b = ",".join(map(str, prefix_160 + suffix_b))

    def run_serve_prefix(extra: list[str]) -> tuple[str, list[str], list[str], list[str]]:
        cmd = [
            exe, "--model", qwen, "--serve", "--max-context", "512", "--prompt-batch", "32",
            "--stage-ahead", "32", "--threads", "2", "--no-draft",
            "--conversation-cache-mib", "64", "--conversation-cache-min-tokens", "1",
            "--conversation-cache-min-free-mib", "0", *extra,
        ]
        script = (
            f"GEN 4 temperature=0 turn_at=160 {prompt_a}\n"
            f"GEN 4 temperature=0 {prompt_b}\n"
            "QUIT\n"
        )
        r = subprocess.run(cmd, input=script, text=True, capture_output=True, env=base_env, timeout=60)
        assert r.returncode == 0, (cmd, r.stderr)
        lines = r.stdout.splitlines()
        info = [l for l in lines if l.startswith("INFO ")]
        assert info, lines
        resumes = [l for l in lines if l.startswith("RESUME ")]
        # Split generated tokens per request around DONE
        reqs: list[list[str]] = [[]]
        for l in lines:
            if l.startswith("T "):
                reqs[-1].append(l)
            elif l.startswith("DONE "):
                reqs.append([])
        assert len(reqs) >= 2 and len(reqs[0]) == 4 and len(reqs[1]) == 4, (reqs, lines)
        return info[0], resumes, reqs[0], reqs[1]

    info_off, res_off, g1_off, g2_off = run_serve_prefix(["--no-moe-agg"])
    info_def, res_def, g1_def, g2_def = run_serve_prefix([])
    info_agg, res_agg, g1_agg, g2_agg = run_serve_prefix(["--moe-agg"])
    assert "moe_agg=0" in info_off, info_off
    assert "moe_agg=1" in info_def, info_def
    assert "moe_agg=1" in info_agg, info_agg
    assert res_off == res_def == res_agg and "RESUME 160" in res_agg, (res_off, res_def, res_agg)
    assert g1_agg == g1_def == g1_off, (g1_agg, g1_def, g1_off)
    assert g2_agg == g2_def == g2_off, (g2_agg, g2_def, g2_off)

    # 1d2. --serve multi-request with STRATA_METAL_SME_LONG=1 exercising dynamic agg_h_cpu_ resize
    #      (224 -> 2200 -> 256 tokens, crossing 1024/2048 granularity boundaries AND crossing the 4-call
    #      sme_share_bandit_ warmup into post-warmup steady state) + turn_at=160 RESUME 160!
    prompt_big = ",".join(str((i * 17 + 11) % 240 + 1) for i in range(2200))
    prompt_c = ",".join(str((i * 19 + 7) % 240 + 1) for i in range(256))

    def run_serve_sme_resize(extra: list[str], extra_env: dict[str, str] | None = None):
        env = dict(base_env)
        if extra_env:
            env.update(extra_env)
        cmd = [
            exe, "--model", qwen, "--serve", "--trace-events", "--max-context", "4096",
            "--prompt-batch", "32", "--stage-ahead", "32", "--threads", "2", "--no-draft",
            "--conversation-cache-mib", "64", "--conversation-cache-min-tokens", "1",
            "--conversation-cache-min-free-mib", "0", *extra,
        ]
        script = (
            f"GEN 4 temperature=0 turn_at=160 {prompt_a}\n"
            f"GEN 4 temperature=0 {prompt_big}\n"
            f"GEN 4 temperature=0 {prompt_c}\n"
            f"GEN 4 temperature=0 {prompt_b}\n"
            "QUIT\n"
        )
        r = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env, timeout=120)
        assert r.returncode == 0, (cmd, extra_env, r.stderr)
        lines = r.stdout.splitlines()
        resumes = [l for l in lines if l.startswith("RESUME ")]
        reqs: list[list[str]] = [[]]
        for l in lines:
            if l.startswith("T "):
                reqs[-1].append(l)
            elif l.startswith("DONE "):
                reqs.append([])
        assert len(reqs) >= 4 and all(len(reqs[i]) == 4 for i in range(4)), (reqs, lines)
        traces = []
        for l in lines:
            if l.startswith("TTRACE "):
                traces.append(json.loads(l[7:]))
        return resumes, reqs[:4], traces

    res_rdef, greqs_def, _ = run_serve_sme_resize([])
    res_rsme, greqs_sme, traces_sme = run_serve_sme_resize(
        ["--stage-fit", "--moe-agg", "--stage-ring", "1"],
        {"STRATA_METAL_SME_LONG": "1", "STRATA_POLY_SME_MIN_ROWS": "1", "STRATA_POLY_SME_FP32": "1"},
    )
    assert res_rdef == res_rsme and "RESUME 160" in res_rsme, (res_rdef, res_rsme)
    assert greqs_sme == greqs_def, (greqs_sme, greqs_def)
    prefill_traces = [ev for ev in traces_sme if ev.get("kind") == "prefill_chunk"]
    # First 2 prefills (4 layers) run warmup (both arms sampled -> cpu_experts > 0); 3rd prefill (layers 5-6) runs
    # post-warmup steady state on whichever arm won. All 3 must maintain exact expert accounting.
    assert len(prefill_traces) >= 3 and all(ev.get("cpu_experts", 0) > 0 for ev in prefill_traces[:2]), prefill_traces
    # In --serve, prompt(N) runs read(N-1) via moe_rows_agg() + step(1) for the last token (<= 2 layers * 2 used = 4
    # GPU experts not counted in batch_cached/batch_staged). Verify CPU SME2 rows are NOT double-counted into batch_*.
    for ev in prefill_traces[:3]:
        batch_gpu = ev["batch_cached"] + ev["batch_staged"]
        assert ev["gpu_experts"] + ev["cpu_experts"] == ev["chunk_tokens"] * 4, ev
        assert 0 <= ev["gpu_experts"] - batch_gpu <= 4, ev

    # Also verify FP16 BNNS mode in --serve multi-request resize + post-warmup steady state + RESUME 160.
    res_rsme_f16, greqs_sme_f16, traces_sme_f16 = run_serve_sme_resize(
        ["--stage-fit", "--moe-agg", "--stage-ring", "1"],
        {"STRATA_METAL_SME_LONG": "1", "STRATA_POLY_SME_MIN_ROWS": "1"},
    )
    assert "RESUME 160" in res_rsme_f16, res_rsme_f16
    assert greqs_sme_f16[0] == greqs_def[0] and greqs_sme_f16[3] == greqs_def[3], (greqs_sme_f16, greqs_def)
    prefill_traces_f16 = [ev for ev in traces_sme_f16 if ev.get("kind") == "prefill_chunk"]
    assert len(prefill_traces_f16) >= 3 and all(ev.get("cpu_experts", 0) > 0 for ev in prefill_traces_f16[:2]), prefill_traces_f16
    for ev in prefill_traces_f16[:3]:
        batch_gpu = ev["batch_cached"] + ev["batch_staged"]
        assert ev["gpu_experts"] + ev["cpu_experts"] == ev["chunk_tokens"] * 4, ev
        assert 0 <= ev["gpu_experts"] - batch_gpu <= 4, ev

    # 100% CPU SME2 in --serve: batch_cached and batch_staged must BOTH be 0 (no CPU rows double-counted).
    res_rsme_100, greqs_sme_100, traces_sme_100 = run_serve_sme_resize(
        ["--stage-fit", "--moe-agg", "--stage-ring", "1"],
        {
            "STRATA_POLY_SME_PREFILL": "1",
            "STRATA_POLY_SME_SHARE": "1.0",
            "STRATA_POLY_SME_MIN_ROWS": "1",
            "STRATA_POLY_SME_FP32": "1",
        },
    )
    # On upstream tiny-qwen35moe, req[1] (2200-tok synthetic prompt_big) has a ~4e-8 top-1/top-2 margin at token 3,
    # so 100% CPU SME2 FP32 accumulation order (~7e-7 diff vs GPU) can tie-break token 3 differently; verify exact
    # parity on req[0], req[2], req[3] (RESUME 160), and req[1][:2].
    assert (
        "RESUME 160" in res_rsme_100
        and greqs_sme_100[0] == greqs_def[0]
        and greqs_sme_100[1][:2] == greqs_def[1][:2]
        and greqs_sme_100[2] == greqs_def[2]
        and greqs_sme_100[3] == greqs_def[3]
    ), (res_rsme_100, greqs_sme_100, greqs_def)
    prefill_traces_100 = [ev for ev in traces_sme_100 if ev.get("kind") == "prefill_chunk"]
    assert len(prefill_traces_100) >= 3, prefill_traces_100
    for ev in prefill_traces_100[:3]:
        assert ev["batch_cached"] == 0 and ev["batch_staged"] == 0, ev
        assert ev["cpu_experts"] >= (ev["chunk_tokens"] - 1) * 4, ev

    # 1e. --serve INFO moe_agg=0/1 CLI/env precedence + invalid STRATA_METAL_MOE_AGG=maybe fail-fast
    for srv_flags, srv_env, want in (
        ([], {}, "moe_agg=1"),
        ([], {"STRATA_METAL_AUTOTUNE": "0"}, "moe_agg=0"),
        (["--no-moe-agg"], {}, "moe_agg=0"),
        (["--moe-agg"], {}, "moe_agg=1"),
        (["--moe-agg"], {"STRATA_METAL_AUTOTUNE": "0"}, "moe_agg=1"),
        ([], {"STRATA_METAL_MOE_AGG": "1"}, "moe_agg=1"),
        (["--moe-agg", "--no-moe-agg"], {}, "moe_agg=0"),
        (["--moe-agg"], {"STRATA_METAL_MOE_AGG": "0"}, "moe_agg=0"),
        (["--no-metal-optimize"], {}, "moe_agg=0"),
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

    rc_bad, _, _, err_bad = run_cli(qwen, toks_133, [], {"STRATA_METAL_MOE_AGG": "maybe"}, expect_fail=True)
    assert rc_bad != 0 and "STRATA_METAL_MOE_AGG" in err_bad, (rc_bad, err_bad)

    # 1f. Expert dequantization and dense cache reuse on tiny-qwen35moe.
    #     - At --prompt-batch 64 (rr_cap=128, dense rows=64 < 128), poly_dq_ only triggers from moe_rows_agg!
    #       Also verify zero-fragmentation: poly_moe_gather_add_v4 dispatch count stays low (not split per expert).
    #     - At --prompt-batch 128 (4 packs of 128 rows), dense projections trigger poly_dq_q8_0, and
    #       STRATA_METAL_DQ_CACHE=1 strictly reduces poly_dq_q8_0 dispatch count vs DQ_CACHE=0.
    def kernel_calls(prof_stderr: str, prefix: str) -> int:
        total = 0
        for line in prof_stderr.splitlines():
            m = re.match(r"^\s*([A-Za-z0-9_]+)\s+\S+\s+(\d+)\s+", line)
            if m and m.group(1).startswith(prefix):
                total += int(m.group(2))
        return total

    toks_512 = ",".join(str((i * 7 + 3) % 240 + 1) for i in range(512))
    _, t_512_def, o_512_def, _ = run_cli(
        qwen, toks_512, ["--prompt-batch", "64", "--no-moe-agg"], with_draft=False, max_ctx=1024
    )
    _, t_512_agg0, o_512_agg0, err_512_agg0 = run_cli(
        qwen, toks_512, ["--prompt-batch", "64", "--moe-agg"],
        {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"},
        with_draft=False, max_ctx=1024,
    )
    if moe_i8_env:
        assert "poly_dq_q8_0" not in err_512_agg0, (
            "default --moe-agg (DQ_MIN_ROWS=0) unexpectedly ran FP16 poly_dq_q8_0", err_512_agg0
        )
    else:
        assert "poly_dq_" not in err_512_agg0, ("default --moe-agg (DQ_MIN_ROWS=0) unexpectedly ran poly_dq_", err_512_agg0)
    assert o_512_agg0 == o_512_def, (o_512_agg0, o_512_def)
    assert_top1_close(t_512_agg0, t_512_def, "qwen_512_agg_default")
    base_gather_add = kernel_calls(err_512_agg0, "poly_moe_gather_add_v4")
    assert base_gather_add > 0, err_512_agg0

    _, t_512_w3b, o_512_w3b, err_512_w3b = run_cli(
        qwen, toks_512, ["--prompt-batch", "64", "--moe-agg"],
        {
            "STRATA_METAL_MOE_DQ_MIN_ROWS": "128",
            "STRATA_METAL_DQ_CACHE": "1",
            "STRATA_METAL_PROF": "1",
            "STRATA_METAL_PROFILE": "1",
        },
        with_draft=False, max_ctx=1024,
    )
    assert has_moe_dq(err_512_w3b), ("STRATA_METAL_MOE_DQ_MIN_ROWS=128 did not execute Q8_0 dequantization", err_512_w3b)
    w3b_gather_add = kernel_calls(err_512_w3b, "poly_moe_gather_add_v4")
    assert w3b_gather_add <= base_gather_add + 8, (
        "STRATA_METAL_MOE_DQ_MIN_ROWS fragmented sub-batches",
        base_gather_add, w3b_gather_add, err_512_w3b,
    )
    assert o_512_w3b == o_512_def, (o_512_w3b, o_512_def)
    assert_top1_close(t_512_w3b, t_512_def, "qwen_512_wave3b_all_flags", tol=1e-4)

    # Dense DqCache hit verification across 4x128 packs (--prompt-batch 128 --moe-agg):
    # default (autotune ON) enables DQ_CACHE automatically; explicit DQ_CACHE=0 rolls it back.
    _, t_512_b128_nc, o_512_b128_nc, err_b128_nc = run_cli(
        qwen, toks_512, ["--prompt-batch", "128", "--moe-agg"],
        {"STRATA_METAL_DQ_CACHE": "0", "STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"},
        with_draft=False, max_ctx=1024,
    )
    _, t_512_b128_dc, o_512_b128_dc, err_b128_dc = run_cli(
        qwen, toks_512, ["--prompt-batch", "128", "--moe-agg"],
        {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"},
        with_draft=False, max_ctx=1024,
    )
    dq_nc = kernel_calls(err_b128_nc, "poly_dq_")
    dq_dc = kernel_calls(err_b128_dc, "poly_dq_")
    assert dq_nc > 0 and dq_dc > 0 and dq_dc < dq_nc, (
        "default DQ_CACHE (autotune ON) did not reduce dense poly_dq_ dispatches vs DQ_CACHE=0 across 4 packs",
        dq_nc, dq_dc, err_b128_nc, err_b128_dc,
    )
    assert o_512_b128_dc == o_512_b128_nc, (o_512_b128_dc, o_512_b128_nc)
    assert_top1_close(t_512_b128_dc, t_512_b128_nc, "qwen_512_b128_dq_cache", tol=1e-4)

    for env_k, bad_vals in (
        ("STRATA_METAL_MOE_DQ_MIN_ROWS", ("-1", "abc")),
        ("STRATA_METAL_MOE_AGG_WINDOW", ("0", "3072", "5000", "65536", "bogus")),
        ("STRATA_METAL_MOE_I8", ("bogus",)),
        ("STRATA_METAL_MOE_I8_MIN_ROWS", ("-1", "abc", " 128", "+128")),
        ("STRATA_METAL_MOE_I8_FORCE", ("maybe",)),
        ("STRATA_METAL_DQ_CACHE", ("maybe",)),
        ("STRATA_METAL_DQ_CACHE_I8", ("maybe",)),
        ("STRATA_METAL_DQ_CACHE_MIB", ("-1", "abc")),
    ):
        for bv in bad_vals:
            rc_b, _, _, err_b = run_cli(qwen, toks_133, [], {env_k: bv}, expect_fail=True)
            assert rc_b != 0 and env_k in err_b, (env_k, bv, rc_b, err_b)

    for valid_win in ("auto", "4096", "16384", "32768"):
        _, t_w, o_w, _ = run_cli(
            qwen, toks_256, ["--moe-agg"], {"STRATA_METAL_MOE_AGG_WINDOW": valid_win}, with_draft=False
        )
        assert o_w == o_def, (valid_win, o_w, o_def)
        assert_top1_close(t_w, t_def, f"qwen_256_agg_window_{valid_win}")

    # 2. tiny-lfm.gguf (no shared expert -> exercises Lfm2Moe::moe_shared zeroing agg_fo_)
    _, t_lfm_def, o_lfm_def, err_lfm_def = run_cli(lfm, toks_160, ["--no-moe-agg"], with_draft=False)
    assert len(t_lfm_def) >= 4, (t_lfm_def, err_lfm_def)
    _, t_lfm_agg, o_lfm_agg, err_lfm_agg = run_cli(
        lfm, toks_160, ["--moe-agg"], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"}, with_draft=False
    )
    assert has_moe_gather(err_lfm_agg), ("lfm --moe-agg did not execute an FP16 or INT8 gather", err_lfm_agg)
    assert "poly_moe_gather_add_v4" in err_lfm_agg, ("lfm --moe-agg did not execute poly_moe_gather_add_v4", err_lfm_agg)
    assert "poly_mm_idx_" not in err_lfm_agg, ("lfm --moe-agg unexpectedly executed poly_mm_idx_", err_lfm_agg)
    assert o_lfm_agg == o_lfm_def, (o_lfm_agg, o_lfm_def)
    assert_top1_close(t_lfm_agg, t_lfm_def, "lfm_160_agg")

    # 3. Synthetic four-layer Qwen4 with all experts cached.
    def write_tiny_qwen4exp(path: Path) -> None:
        def gstr(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        def pack_data(name: str, shape: tuple[int, ...], gtype: int, norm: bool = False) -> bytes:
            n = 1
            for d in shape:
                n *= d
            if norm:
                vals = [1.0] * n
            elif name.endswith("ssm_a"):
                vals = [-0.5 - 0.1 * i for i in range(n)]
            else:
                bias = float(sum(ord(c) for c in name) % 97) * 0.13
                vals = [0.04 * math.sin(float(i) * 0.079 + bias) for i in range(n)]
            if gtype == 0:
                return struct.pack(f"<{n}f", *vals)
            if gtype == 8:
                assert n % 32 == 0
                out = bytearray((n // 32) * 34)
                for b in range(n // 32):
                    blk = vals[b * 32:(b + 1) * 32]
                    amax = max(abs(v) for v in blk)
                    d = amax / 127.0
                    inv = (1.0 / d) if d > 0.0 else 0.0
                    off = b * 34
                    struct.pack_into("<e", out, off, d)
                    for j, v in enumerate(blk):
                        out[off + 2 + j] = max(-127, min(127, int(round(v * inv)))) & 0xFF
                return bytes(out)
            raise ValueError(gtype)

        arch = "qwen4exp"
        n_blocks = 5
        rec_list = [1, 0, 1, 0, 0]
        compress_ratios = [0, 4, 0, 4, 4]
        kvs = [
            ("general.architecture", 8, arch),
            (f"{arch}.block_count", 4, n_blocks),
            (f"{arch}.embedding_length", 4, 256),
            (f"{arch}.vocab_size", 4, 256),
            (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-5),
            (f"{arch}.expert_count", 4, 4),
            (f"{arch}.expert_used_count", 4, 2),
            (f"{arch}.expert_feed_forward_length", 4, 256),
            (f"{arch}.expert_shared_feed_forward_length", 4, 256),
            (f"{arch}.hyper_connection.count", 4, 4),
            (f"{arch}.hyper_connection.low_rank", 4, 256),
            (f"{arch}.attention.head_count", 4, 4),
            (f"{arch}.attention.head_count_kv", 4, 2),
            (f"{arch}.attention.key_length", 4, 64),
            (f"{arch}.attention.value_length", 4, 64),
            (f"{arch}.attention.indexer.head_count", 4, 2),
            (f"{arch}.attention.indexer.key_length", 4, 64),
            (f"{arch}.attention.indexer.top_k", 4, 16),
            (f"{arch}.ssm.state_size", 4, 64),
            (f"{arch}.ssm.group_count", 4, 2),
            (f"{arch}.ssm.time_step_rank", 4, 4),
            (f"{arch}.ssm.inner_size", 4, 256),
            (f"{arch}.ssm.conv_kernel", 4, 4),
            (f"{arch}.rope.freq_base", 6, 10000.0),
            (f"{arch}.attention.recurrent_layers", 9, (4, rec_list)),
            (f"{arch}.attention.compress_ratios", 9, (4, compress_ratios)),
            (f"{arch}.nextn_predict_layers", 4, 1),
        ]
        specs = [
            ("token_embd.weight", (256, 256), 8, False),
            ("output_hc_norm.weight", (1024,), 0, True),
            ("output_hc_down.weight", (1024, 256), 8, False),
            ("output_hc_up.weight", (256, 1024), 8, False),
            ("output.weight", (256, 256), 8, False),
        ]
        for il in range(n_blocks):
            p = f"blk.{il}."
            specs += [
                (p + "hc_attn_norm.weight", (1024,), 0, True),
                (p + "hc_attn_down_inject.weight", (1024, 260), 8, False),
                (p + "hc_attn_up.weight", (256, 1024), 8, False),
                (p + "hc_ffn_norm.weight", (1024,), 0, True),
                (p + "hc_ffn_down_inject.weight", (1024, 260), 8, False),
                (p + "hc_ffn_up.weight", (256, 1024), 8, False),
            ]
            if rec_list[il]:
                specs += [
                    (p + "attn_qkv_gate.weight", (256, 768), 8, False),
                    (p + "ssm_beta_alpha.weight", (256, 8), 8, False),
                    (p + "ssm_conv1d.weight", (4, 512), 0, False),
                    (p + "ssm_dt.bias", (4,), 0, False),
                    (p + "ssm_a", (4,), 0, False),
                    (p + "ssm_norm.weight", (64,), 0, True),
                    (p + "ssm_out.weight", (256, 256), 8, False),
                ]
            else:
                specs += [
                    (p + "attn_q.weight", (256, 512), 8, False),
                    (p + "attn_k.weight", (256, 128), 8, False),
                    (p + "attn_v.weight", (256, 128), 8, False),
                    (p + "attn_q_norm.weight", (64,), 0, True),
                    (p + "attn_k_norm.weight", (64,), 0, True),
                    (p + "attn_output.weight", (256, 256), 8, False),
                ]
                if il < 4:
                    specs += [
                        (p + "indexer.q_proj.weight", (256, 128), 8, False),
                        (p + "indexer.k_proj.weight", (256, 64), 8, False),
                        (p + "indexer.q_norm.weight", (64,), 0, True),
                        (p + "indexer.k_norm.weight", (64,), 0, True),
                    ]
            if il == 4:
                specs += [
                    (p + "nextn.eh_proj.weight", (512, 256), 8, False),
                    (p + "nextn.enorm.weight", (256,), 0, True),
                    (p + "nextn.hnorm.weight", (1024,), 0, True),
                    (p + "nextn.hc_head_norm.weight", (1024,), 0, True),
                    (p + "nextn.hc_head_down.weight", (1024, 256), 8, False),
                    (p + "nextn.hc_head_up.weight", (256, 1024), 8, False),
                ]
            specs += [
                # Q8_0 router weight explicitly exercises quantized router_scores on partial tail packs (< kStageRows).
                (p + "ffn_gate_inp.weight", (256, 4), 8, False),
                (p + "ffn_gate_shexp.weight", (256, 256), 8, False),
                (p + "ffn_up_shexp.weight", (256, 256), 8, False),
                (p + "ffn_down_shexp.weight", (256, 256), 8, False),
                (p + "ffn_gate_inp_shexp.weight", (256,), 0, False),
                (p + "ffn_gate_up_exps.weight", (256, 512, 4), 8, False),
                (p + "ffn_down_exps.weight", (256, 256, 4), 8, False),
            ]
        payloads, offsets, cur = [], [], 0
        for name, shape, gtype, is_norm in specs:
            data = pack_data(name, shape, gtype, is_norm)
            offsets.append(cur)
            payloads.append(data)
            cur = (cur + len(data) + 31) & ~31
        buf = bytearray()
        buf += b"GGUF"
        buf += struct.pack("<IQQ", 3, len(specs), len(kvs))
        for k, vtype, val in kvs:
            buf += gstr(k) + struct.pack("<I", vtype)
            if vtype == 4:
                buf += struct.pack("<I", val)
            elif vtype == 6:
                buf += struct.pack("<f", val)
            elif vtype == 8:
                buf += gstr(val)
            elif vtype == 9:
                et, items = val
                buf += struct.pack("<IQ", et, len(items))
                for x in items:
                    buf += struct.pack("<I", x)
        for (name, shape, gtype, _), off in zip(specs, offsets):
            buf += gstr(name) + struct.pack("<I", len(shape))
            for d in shape:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", gtype, off)
        buf += b"\x00" * ((-len(buf)) & 31)
        for data in payloads:
            buf += data + b"\x00" * ((-len(data)) & 31)
        path.write_bytes(buf)

    with tempfile.TemporaryDirectory(prefix="poly_q4_p3_") as td:
        q4_gguf = str(Path(td) / "tiny-qwen4exp.gguf")
        write_tiny_qwen4exp(Path(q4_gguf))

        # (3c) all_cached=1 (100% VRAM experts, default --stage-ahead 1024 > 512 tokens) + --moe-agg
        #      with the dense cache and the 128-row expert threshold.
        #      verifies both --metal-memory balanced (stage_ == nullptr) and --metal-memory legacy (stage_ != nullptr),
        #      draft enabled (--window 4), and --serve multi-turn checkpoint/RESUME parity against --no-moe-agg.
        all_cached_env = dict(base_env, STRATA_METAL_MOE_MPP="0")
        all_cached_env.pop("STRATA_GPU_EXPERTS", None)
        all_cached_env.pop("STRATA_FREEZE_EXPERTS", None)
        ac_opt_env = {
            "STRATA_METAL_DQ_CACHE": "1",
            "STRATA_METAL_MOE_DQ_MIN_ROWS": "128",
            "STRATA_METAL_PROF": "1",
            "STRATA_METAL_PROFILE": "1",
        }

        def run_ac_cli(model: str, extra: list[str], extra_env: dict[str, str] | None = None,
                       with_draft: bool = False, tokens: str = toks_512,
                       prof_label: str | None = None) -> tuple[list[str], str, dict[str, int]]:
            env = dict(all_cached_env)
            if extra_env:
                env.update(extra_env)
            prof_json = Path(td) / f"prof_cli_{prof_label}.json" if prof_label else None
            if prof_json is not None:
                env["STRATA_METAL_PROF"] = "1"
                env["STRATA_METAL_PROF_JSON"] = str(prof_json)
            cmd = [
                exe, "--model", model, "--tokens", tokens, "--max-new", "4", "--max-context", "1024",
                "--prompt-batch", "128", "--threads", "2", "--top-probs", "3",
                *(["--window", "4"] if with_draft else ["--no-draft"]),
                *extra,
            ]
            r = subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=60)
            assert r.returncode == 0, f"cmd={cmd}\nenv_delta={extra_env}\nstderr={r.stderr}"
            tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
            prof_k: dict[str, int] = {}
            if prof_json is not None:
                prof_data = json.loads(prof_json.read_text(encoding="utf-8"))
                prof_k = {k["name"]: int(k["dispatches"]) for k in prof_data.get("kernels", [])}
            return tops, r.stdout.strip(), prof_k

        t_ac_base, o_ac_base, prof_ac_base = run_ac_cli(
            q4_gguf, ["--metal-memory", "balanced", "--no-moe-agg"], prof_label="ac512_base"
        )
        assert prof_ac_base.get("poly_moe_gather_add_v4", 0) == 0, (
            "baseline --no-moe-agg unexpectedly executed poly_moe_gather_add_v4", prof_ac_base
        )

        for mem_mode in ("balanced", "legacy"):
            t_ac_agg, o_ac_agg, prof_ac_agg = run_ac_cli(
                q4_gguf, ["--metal-memory", mem_mode, "--moe-agg"], ac_opt_env, prof_label=f"ac512_{mem_mode}"
            )
            assert prof_ac_agg.get("poly_moe_gather_add_v4", 0) > 0, (
                f"all_cached=1 ({mem_mode}) --moe-agg did not execute poly_moe_gather_add_v4", prof_ac_agg
            )
            assert has_moe_gather_prof(prof_ac_agg), (
                f"all_cached=1 ({mem_mode}) --moe-agg did not execute an FP16 or INT8 gather", prof_ac_agg
            )
            assert o_ac_agg == o_ac_base, (mem_mode, o_ac_agg, o_ac_base)
            assert_top1_close(t_ac_agg, t_ac_base, f"qwen4_512_all_cached_{mem_mode}_agg", tol=2e-3)

        # Verify MoE-specific poly_dq_q8_0 under all_cached=1 at --prompt-batch 64 (dense rows=64 < 128 -> 0 dense dq)
        t_ac64_base, o_ac64_base, _ = run_ac_cli(
            q4_gguf, ["--metal-memory", "balanced", "--prompt-batch", "64", "--no-moe-agg"]
        )
        _, _, prof_ac64_dq0 = run_ac_cli(
            q4_gguf, ["--metal-memory", "balanced", "--prompt-batch", "64", "--moe-agg"],
            {**ac_opt_env, "STRATA_METAL_MOE_DQ_MIN_ROWS": "0"}, prof_label="ac512_b64_dq0",
        )
        t_ac64_dq128, o_ac64_dq128, prof_ac64_dq128 = run_ac_cli(
            q4_gguf, ["--metal-memory", "balanced", "--prompt-batch", "64", "--moe-agg"],
            ac_opt_env, prof_label="ac512_b64_dq128",
        )
        assert prof_ac64_dq0.get("poly_moe_gather_add_v4", 0) > 0, prof_ac64_dq0
        assert prof_ac64_dq0.get("poly_dq_q8_0", 0) == 0, (
            "all_cached=1 b=64 MOE_DQ_MIN_ROWS=0 unexpectedly ran poly_dq_q8_0", prof_ac64_dq0
        )
        assert prof_ac64_dq128.get("poly_moe_gather_add_v4", 0) > 0, prof_ac64_dq128
        assert has_moe_dq_prof(prof_ac64_dq128), (
            "all_cached=1 b=64 MOE_DQ_MIN_ROWS=128 did not trigger MoE Q8_0 dequantization", prof_ac64_dq128
        )
        assert o_ac64_dq128 == o_ac64_base, (o_ac64_dq128, o_ac64_base)
        assert_top1_close(t_ac64_dq128, t_ac64_base, "qwen4_512_b64_all_cached_moe_dq", tol=2e-3)

        # (a) all_cached=1 with n_packs == 2 (host == false) and tail pack < kStageRows: 144 tokens (read 143 = 128 + 15)
        toks_144 = ",".join(str((i * 7 + 3) % 240 + 1) for i in range(144))
        t_ac144_base, o_ac144_base, _ = run_ac_cli(
            q4_gguf, ["--metal-memory", "balanced", "--no-moe-agg"], tokens=toks_144
        )
        t_ac144_agg, o_ac144_agg, prof_144_k = run_ac_cli(
            q4_gguf, ["--metal-memory", "balanced", "--moe-agg"], ac_opt_env,
            tokens=toks_144, prof_label="ac144",
        )
        assert prof_144_k.get("poly_moe_gather_add_v4", 0) > 0, (
            "all_cached=1 2-pack tail<kStageRows did not execute poly_moe_gather_add_v4", prof_144_k
        )
        assert o_ac144_agg == o_ac144_base, (o_ac144_agg, o_ac144_base)
        assert_top1_close(t_ac144_agg, t_ac144_base, "qwen4_144_all_cached_2pack_tail", tol=2e-3)

        # (b) Partial-cache (!all_cached, STRATA_GPU_EXPERTS=1) with 512 tokens < default --stage-ahead 1024:
        #     --moe-agg must NOT bypass the all < opt_.stage_ahead early-return gate on partial-cache hosts.
        t_pc512_agg, o_pc512_agg, prof_pc512_k = run_ac_cli(
            q4_gguf, ["--metal-memory", "balanced", "--moe-agg"],
            {**ac_opt_env, "STRATA_GPU_EXPERTS": "1", "STRATA_FREEZE_EXPERTS": "1"},
            prof_label="pc512",
        )
        assert prof_pc512_k.get("poly_moe_gather_add_v4", 0) == 0, (
            "partial-cache (!all_cached) below default --stage-ahead 1024 unexpectedly ran moe_rows_agg",
            prof_pc512_k,
        )
        assert len(t_pc512_agg) >= 4 and o_pc512_agg, (t_pc512_agg, o_pc512_agg)

        # Draft-enabled (--window 4) all_cached=1 check on tiny-qwen35moe (b=32, 16 packs, default stage_ahead=1024)
        t_ac_dbase, o_ac_dbase, _ = run_ac_cli(
            qwen, ["--metal-memory", "balanced", "--prompt-batch", "32", "--no-moe-agg"], with_draft=True
        )
        t_ac_dagg, o_ac_dagg, prof_ac_dagg = run_ac_cli(
            qwen, ["--metal-memory", "balanced", "--prompt-batch", "32", "--moe-agg"], ac_opt_env,
            with_draft=True, prof_label="ac512_draft",
        )
        assert prof_ac_dagg.get("poly_moe_gather_add_v4", 0) > 0, (
            "all_cached=1 draft --moe-agg did not execute poly_moe_gather_add_v4", prof_ac_dagg
        )
        assert o_ac_dagg == o_ac_dbase, (o_ac_dagg, o_ac_dbase)
        assert_top1_close(t_ac_dagg, t_ac_dbase, "qwen35_512_all_cached_draft_agg", tol=1e-4)

        # --serve multi-turn checkpoint/resume with all_cached=1 (default --stage-ahead 1024, turn_at=256)
        ac_prefix_256 = [(i * 9 + 5) % 240 + 1 for i in range(256)]
        ac_prompt_a = ",".join(map(str, ac_prefix_256 + [(i * 3 + 17) % 240 + 1 for i in range(128)]))
        ac_prompt_b = ",".join(map(str, ac_prefix_256 + [(i * 13 + 29) % 240 + 1 for i in range(32)]))

        def run_q4_ac_serve(label: str, extra: list[str], extra_env: dict[str, str] | None = None):
            prof_json = Path(td) / f"prof_serve_{label}.json"
            env = dict(all_cached_env)
            if extra_env:
                env.update(extra_env)
            env["STRATA_METAL_PROF_JSON"] = str(prof_json)
            cmd = [
                exe, "--model", q4_gguf, "--serve", "--metal-memory", "balanced", "--max-context", "1024",
                "--prompt-batch", "128", "--threads", "2", "--no-draft",
                "--conversation-cache-mib", "64", "--conversation-cache-min-tokens", "1",
                "--conversation-cache-min-free-mib", "0", *extra,
            ]
            script = (
                f"GEN 4 temperature=0 turn_at=256 {ac_prompt_a}\n"
                f"GEN 4 temperature=0 {ac_prompt_b}\n"
                "QUIT\n"
            )
            r = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env, timeout=60)
            assert r.returncode == 0, (cmd, extra_env, r.stderr)
            lines = r.stdout.splitlines()
            info = [l for l in lines if l.startswith("INFO ")]
            assert info, lines
            resumes = [l for l in lines if l.startswith("RESUME ")]
            reqs: list[list[str]] = [[]]
            for l in lines:
                if l.startswith("T "):
                    reqs[-1].append(l)
                elif l.startswith("DONE "):
                    reqs.append([])
            assert len(reqs) >= 2 and len(reqs[0]) == 4 and len(reqs[1]) == 4, (reqs, lines)
            prof_data = json.loads(prof_json.read_text(encoding="utf-8"))
            prof_kernels = {k["name"]: int(k["dispatches"]) for k in prof_data.get("kernels", [])}
            return info[0], resumes, reqs[0], reqs[1], prof_kernels

        info_ac_base, res_ac_base, g1_ac_base, g2_ac_base, prof_srv_base = run_q4_ac_serve(
            "base", ["--no-moe-agg"], {"STRATA_METAL_PROF": "1", "STRATA_METAL_PROFILE": "1"}
        )
        info_ac_agg, res_ac_agg, g1_ac_agg, g2_ac_agg, prof_srv_agg = run_q4_ac_serve(
            "agg", ["--moe-agg"], ac_opt_env
        )
        for label, info_s, want_agg in (("base", info_ac_base, "moe_agg=0"), ("agg", info_ac_agg, "moe_agg=1")):
            assert "all_cached=1" in info_s, (label, info_s)
            assert want_agg in info_s, (label, want_agg, info_s)
            m_exp = re.search(r"\bexpert_slots=(\d+)\s+experts=(\d+)\b", info_s)
            assert m_exp and int(m_exp.group(2)) > 0 and int(m_exp.group(1)) == int(m_exp.group(2)), (label, info_s)
        assert prof_srv_base.get("poly_moe_gather_add_v4", 0) == 0, prof_srv_base
        assert prof_srv_agg.get("poly_moe_gather_add_v4", 0) > 0, (
            "all_cached=1 --serve --moe-agg did not execute poly_moe_gather_add_v4", prof_srv_agg
        )
        assert has_moe_gather_prof(prof_srv_agg), prof_srv_agg
        assert res_ac_base == res_ac_agg and "RESUME 256" in res_ac_agg, (res_ac_base, res_ac_agg)
        assert g1_ac_agg == g1_ac_base, (g1_ac_agg, g1_ac_base)
        assert g2_ac_agg == g2_ac_base, (g2_ac_agg, g2_ac_base)

        # (3d) E2E moe_dq_bandit_ verification: simulated 64-core GPU, MOE_MPP=0, all_cached=1, rr_cap=512
        #      (--prompt-batch 256 * n_used=2 = 512), 1536 tokens -> cached experts >= 512 rows.
        #      Verifies bandit warmup probes arm 1 (extra MoE poly_dq_q8_0 dispatches vs MOE_DQ_MIN_ROWS=0),
        #      matches top-1 logits/tokens, and runs stably past warmup in --serve across 2x4 layers.
        toks_1536 = ",".join(str((i * 7 + 3) % 240 + 1) for i in range(1536))
        toks_1536_b = ",".join(str((i * 11 + 5) % 240 + 1) for i in range(1536))

        def run_bandit_cli(label: str, extra_env: dict[str, str]):
            prof_json = Path(td) / f"prof_bandit_{label}.json"
            env = dict(all_cached_env)
            env.update({
                "STRATA_METAL_TEST_GPU_CORES": "64",
                "STRATA_METAL_MOE_MPP": "0",
                "STRATA_METAL_MOE_I8": "0",
                "STRATA_METAL_DENSE_I8": "0",
                "STRATA_METAL_PROF": "1",
                "STRATA_METAL_PROF_JSON": str(prof_json),
            })
            env.update(extra_env)
            cmd = [
                exe, "--model", q4_gguf, "--tokens", toks_1536, "--max-new", "4", "--max-context", "2048",
                "--metal-memory", "balanced", "--prompt-batch", "256", "--threads", "2", "--top-probs", "3",
                "--no-draft",
            ]
            r = subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=90)
            assert r.returncode == 0, f"cmd={cmd}\nenv_delta={extra_env}\nstderr={r.stderr}"
            tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
            prof_data = json.loads(prof_json.read_text(encoding="utf-8"))
            prof_k = {k["name"]: int(k["dispatches"]) for k in prof_data.get("kernels", [])}
            return tops, r.stdout.strip(), prof_k

        t_b_dq0, o_b_dq0, prof_b_dq0 = run_bandit_cli("dq0", {"STRATA_METAL_MOE_DQ_MIN_ROWS": "0"})
        t_b_auto, o_b_auto, prof_b_auto = run_bandit_cli("auto", {})
        assert prof_b_auto.get("poly_moe_gather_add_v4", 0) > 0, prof_b_auto
        assert prof_b_auto.get("poly_dq_q8_0", 0) > prof_b_dq0.get("poly_dq_q8_0", 0), (
            "moe_dq_bandit_ did not probe arm 1 (MoE poly_dq_q8_0) during 4-layer warmup",
            prof_b_dq0.get("poly_dq_q8_0", 0), prof_b_auto.get("poly_dq_q8_0", 0),
        )
        assert o_b_auto == o_b_dq0, (o_b_auto, o_b_dq0)
        assert_top1_close(t_b_auto, t_b_dq0, "qwen4_1536_moe_dq_bandit", tol=2e-3)

        # Post-warmup --serve check for moe_dq_bandit_ (2 distinct 1536-tok prompts = 8 layers: 4 warmup + 4 steady)
        def run_bandit_serve(extra_env: dict[str, str]):
            env = dict(all_cached_env)
            env.update({
                "STRATA_METAL_TEST_GPU_CORES": "64",
                "STRATA_METAL_MOE_MPP": "0",
                "STRATA_METAL_MOE_I8": "0",
                "STRATA_METAL_DENSE_I8": "0",
            })
            env.update(extra_env)
            cmd = [
                exe, "--model", q4_gguf, "--serve", "--metal-memory", "balanced", "--max-context", "2048",
                "--prompt-batch", "256", "--threads", "2", "--no-draft",
            ]
            script = (
                f"GEN 4 temperature=0 {toks_1536}\n"
                f"GEN 4 temperature=0 {toks_1536_b}\n"
                "QUIT\n"
            )
            r = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env, timeout=120)
            assert r.returncode == 0, (cmd, extra_env, r.stderr)
            reqs: list[list[str]] = [[]]
            for l in r.stdout.splitlines():
                if l.startswith("T "):
                    reqs[-1].append(l)
                elif l.startswith("DONE "):
                    reqs.append([])
            assert len(reqs) >= 2 and len(reqs[0]) == 4 and len(reqs[1]) == 4, (reqs, r.stdout)
            return reqs[:2]

        g_bs_dq0 = run_bandit_serve({"STRATA_METAL_MOE_DQ_MIN_ROWS": "0"})
        g_bs_auto = run_bandit_serve({})
        assert g_bs_auto == g_bs_dq0, (g_bs_auto, g_bs_dq0)

        # (3e) Window-outer moe_rows_agg + cross-layer Qwen4 GR write+norm deferral (STRATA_METAL_AGG_DEFER_GR):
        #      Bit-exact match vs STRATA_METAL_AGG_DEFER_GR=0 across single-window, multi-window (2 agg windows and
        #      agg + 1-pack tail window), and draft (--window 4), with q4_gr_write_kernel dispatches strictly reduced.
        t_dg0, o_dg0, prof_dg0 = run_ac_cli(
            q4_gguf, ["--metal-memory", "balanced", "--moe-agg"],
            {**ac_opt_env, "STRATA_METAL_AGG_DEFER_GR": "0"}, prof_label="ac512_dg0",
        )
        t_dg1, o_dg1, prof_dg1 = run_ac_cli(
            q4_gguf, ["--metal-memory", "balanced", "--moe-agg"],
            {**ac_opt_env, "STRATA_METAL_AGG_DEFER_GR": "1"}, prof_label="ac512_dg1",
        )
        assert o_dg1 == o_dg0 and t_dg1 == t_dg0, (o_dg1, o_dg0, t_dg1, t_dg0)
        gr_w0 = prof_dg0.get("q4_gr_write_kernel", 0)
        gr_w1 = prof_dg1.get("q4_gr_write_kernel", 0)
        assert gr_w0 > 0 and gr_w1 < gr_w0, (
            f"expected STRATA_METAL_AGG_DEFER_GR=1 to cut q4_gr_write_kernel dispatches: dg0={gr_w0} dg1={gr_w1}",
            prof_dg0, prof_dg1,
        )
        gr_fused_norm = (
            prof_dg1.get("q4_gr_norm_half_vec4_1_1", 0) + prof_dg1.get("q4_gr_norm_half_vec4_1_0", 0)
        )
        assert gr_fused_norm > 0, ("expected q4_gr_norm_half_vec4_1_* under AGG_DEFER_GR=1", prof_dg1)

        def run_mw_cli(model_path: str, n_toks: int, with_draft: bool, defer_gr: str, label: str,
                       extra_env: dict[str, str] | None = None, extra_args: list[str] | None = None,
                       prompt_batch: int = 512):
            toks = ",".join(str((i * 7 + 3) % 240 + 1) for i in range(n_toks))
            prof_json = Path(td) / f"prof_mw_{label}.json"
            env = dict(all_cached_env)
            env.update({
                "STRATA_METAL_MOE_AGG_WINDOW": "4096",
                "STRATA_METAL_AGG_DEFER_GR": defer_gr,
                "STRATA_METAL_PROF": "1",
                "STRATA_METAL_PROF_JSON": str(prof_json),
            })
            if extra_env:
                env.update(extra_env)
            cmd = [
                exe, "--model", model_path, "--tokens", toks, "--max-new", "4", "--max-context", "6144",
                "--metal-memory", "balanced", "--prompt-batch", str(prompt_batch), "--threads", "2", "--top-probs", "3",
                "--moe-agg",
                *(["--window", "4"] if with_draft else ["--no-draft"]),
                *(extra_args or []),
            ]
            r = subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=120)
            assert r.returncode == 0, f"cmd={cmd}\nstderr={r.stderr}"
            tops = [l for l in r.stderr.splitlines() if l.startswith("top ")]
            prof_data = json.loads(prof_json.read_text(encoding="utf-8"))
            prof_k = {k["name"]: int(k["dispatches"]) for k in prof_data.get("kernels", [])}
            return tops, r.stdout.strip(), prof_k

        # Qwen4 all_cached multi-window (5120 -> 2 agg windows 4096+1023; 4608 -> agg 4096 + 1-pack tail 511)
        t_mw0, o_mw0, p_mw0 = run_mw_cli(q4_gguf, 5120, False, "0", "q4_5120_dg0")
        t_mw1, o_mw1, p_mw1 = run_mw_cli(q4_gguf, 5120, False, "1", "q4_5120_dg1")
        assert o_mw1 == o_mw0 and t_mw1 == t_mw0, (o_mw1, o_mw0, t_mw1, t_mw0)
        assert p_mw1.get("q4_gr_write_kernel", 0) < p_mw0.get("q4_gr_write_kernel", 0), (p_mw0, p_mw1)
        t_mw_t0, o_mw_t0, _ = run_mw_cli(q4_gguf, 4608, False, "0", "q4_4608_dg0")
        t_mw_t1, o_mw_t1, _ = run_mw_cli(q4_gguf, 4608, False, "1", "q4_4608_dg1")
        assert o_mw_t1 == o_mw_t0 and t_mw_t1 == t_mw_t0, (o_mw_t1, o_mw_t0, t_mw_t1, t_mw_t0)

        # Short tail pack m=15 (< kStageRows):
        #  - 4112 tokens (read 4111 = 8*512 + 15): Window 0 agg 4096 + Window 1 1-pack non-agg tail m=15
        #  - 4624 tokens (read 4623 = 8*512 + 512 + 15): Window 1 2-pack agg with deferred short tail m=15
        t_st1_0, o_st1_0, _ = run_mw_cli(q4_gguf, 4112, False, "0", "q4_4112_dg0")
        t_st1_1, o_st1_1, _ = run_mw_cli(q4_gguf, 4112, False, "1", "q4_4112_dg1")
        assert o_st1_1 == o_st1_0 and t_st1_1 == t_st1_0, (o_st1_1, o_st1_0, t_st1_1, t_st1_0)
        t_st2_0, o_st2_0, p_st2_0 = run_mw_cli(q4_gguf, 4624, False, "0", "q4_4624_dg0")
        t_st2_1, o_st2_1, p_st2_1 = run_mw_cli(q4_gguf, 4624, False, "1", "q4_4624_dg1")
        assert o_st2_1 == o_st2_0 and t_st2_1 == t_st2_0, (o_st2_1, o_st2_0, t_st2_1, t_st2_0)
        assert p_st2_1.get("q4_gr_write_kernel", 0) < p_st2_0.get("q4_gr_write_kernel", 0), (p_st2_0, p_st2_1)

        # !all_cached() gating (STRATA_GPU_EXPERTS=1, STRATA_FREEZE_EXPERTS=1):
        #  - single-window (1024 tokens <= 4096): defers GR writes, bit-exact
        #  - multi-window (5120 tokens > 4096): stays layer-outer (q4_gr_write_kernel unchanged), bit-exact
        pc_env = {"STRATA_GPU_EXPERTS": "1", "STRATA_FREEZE_EXPERTS": "1"}
        t_pcs0, o_pcs0, p_pcs0 = run_mw_cli(
            q4_gguf, 1024, False, "0", "q4_pc1024_dg0", extra_env=pc_env, extra_args=["--stage-ahead", "32"],
            prompt_batch=256,
        )
        t_pcs1, o_pcs1, p_pcs1 = run_mw_cli(
            q4_gguf, 1024, False, "1", "q4_pc1024_dg1", extra_env=pc_env, extra_args=["--stage-ahead", "32"],
            prompt_batch=256,
        )
        assert o_pcs1 == o_pcs0 and t_pcs1 == t_pcs0, (o_pcs1, o_pcs0, t_pcs1, t_pcs0)
        assert p_pcs0.get("q4_gr_write_kernel", 0) > 0 and (
            p_pcs1.get("q4_gr_write_kernel", 0) < p_pcs0.get("q4_gr_write_kernel", 0)
        ), (p_pcs0, p_pcs1)

        t_pcm0, o_pcm0, p_pcm0 = run_mw_cli(
            q4_gguf, 5120, False, "0", "q4_pc5120_dg0", extra_env=pc_env, extra_args=["--stage-ahead", "32"],
        )
        t_pcm1, o_pcm1, p_pcm1 = run_mw_cli(
            q4_gguf, 5120, False, "1", "q4_pc5120_dg1", extra_env=pc_env, extra_args=["--stage-ahead", "32"],
        )
        assert o_pcm1 == o_pcm0 and t_pcm1 == t_pcm0, (o_pcm1, o_pcm0, t_pcm1, t_pcm0)
        assert p_pcm0.get("q4_gr_write_kernel", 0) > 0 and (
            p_pcm1.get("q4_gr_write_kernel", 0) == p_pcm0.get("q4_gr_write_kernel", 0)
        ), ("!all_cached multi-window unexpectedly entered window-outer deferral", p_pcm0, p_pcm1)

        # Multi-window --serve checkpoint in Window 0 (2048) and Window 1 (4608) + RESUME parity
        mw_base_toks = [str((i * 7 + 3) % 240 + 1) for i in range(5120)]
        mw_prompt_a = ",".join(mw_base_toks)
        mw_prompt_b = ",".join(mw_base_toks[:2048] + [str((i * 11 + 5) % 240 + 1) for i in range(64)])
        mw_prompt_c = ",".join(mw_base_toks[:4608] + [str((i * 13 + 7) % 240 + 1) for i in range(64)])

        def run_mw_serve(defer_gr: str):
            env = dict(all_cached_env)
            env.update({
                "STRATA_METAL_MOE_AGG_WINDOW": "4096",
                "STRATA_METAL_AGG_DEFER_GR": defer_gr,
            })
            cmd = [
                exe, "--model", q4_gguf, "--serve", "--metal-memory", "balanced", "--max-context", "6144",
                "--prompt-batch", "512", "--threads", "2", "--no-draft", "--moe-agg",
                "--conversation-cache-mib", "128", "--conversation-cache-min-tokens", "1",
                "--conversation-cache-min-free-mib", "0",
            ]
            script = (
                f"GEN 4 temperature=0 turn_at=2048 turn_at=4608 {mw_prompt_a}\n"
                f"GEN 4 temperature=0 {mw_prompt_b}\n"
                f"GEN 4 temperature=0 {mw_prompt_c}\n"
                "QUIT\n"
            )
            r = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env, timeout=180)
            assert r.returncode == 0, (defer_gr, r.stderr)
            lines = r.stdout.splitlines()
            resumes = [l for l in lines if l.startswith("RESUME ")]
            toks_out = [l for l in lines if l.startswith("T ")]
            return resumes, toks_out

        mw_res0, mw_tok0 = run_mw_serve("0")
        mw_res1, mw_tok1 = run_mw_serve("1")
        assert mw_res1 == mw_res0 and "RESUME 2048" in mw_res1 and "RESUME 4608" in mw_res1, (mw_res0, mw_res1)
        assert mw_tok1 == mw_tok0 and len(mw_tok1) == 12, (mw_tok0, mw_tok1)

        # Non-Qwen4 multi-window with draft enabled (--window 4) stays layer-outer & bit-exact
        t_mwd0, o_mwd0, _ = run_mw_cli(qwen, 5120, True, "0", "q35_5120_draft_dg0")
        t_mwd1, o_mwd1, _ = run_mw_cli(qwen, 5120, True, "1", "q35_5120_draft_dg1")
        assert o_mwd1 == o_mwd0 and t_mwd1 == t_mwd0, (o_mwd1, o_mwd0, t_mwd1, t_mwd0)

    print("prefill_phase2_e2e_test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
