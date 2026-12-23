"""Synthetic Metal Qwen4 E2E parity test for concurrent batch DFlash2, generic Metal 4-way mini-tree,
and uniform-QSA Metal KV CoW (Q8_0 & NVFP4 positive hit vs FP16 fail-closed):
Verifies concurrent batch DFlash2 (--serve --batch 4 --dflash2, STRATA_POLY_BATCH_DF2=1)
using multi-seq Copy-on-Commit RO-GDN/PLE + unified varlen step_windows()/keep_step()
+ lazy per-slot batched DFlash2Drafter produces bit-identical greedy tokens to
single-stream --window 1 --no-draft baseline across:
  1) 4 simultaneous shared-prefix BGEN requests (full 31-row windows 8,8,8,7)
  2) Staggered independent requests with varying lengths, max_new, mid-batch slot
     completion + new request admission, and 1 -> 4 -> 1 active transitions
  3) Adaptive cross-lane budget allocator ON (waterfill unset/0/1) vs OFF
  4) Prefill pause (M=1 engine.step() during seq0_busy) -> batch_df2 resume
  5) Default-OFF (unset) and explicit STRATA_POLY_BATCH_DF2=0 rollback
  6) 4-way shared-prefix BCO + batch DFlash2 warm taps + fused step(B=4) + toggles ON/OFF
  7) Solo GEN chained DFlash2 (STRATA_METAL_SOLO_DF2_CHAIN=1/0) + dcut min_slope parity
  8) Generic Metal 4-way Mini-Tree E2E (STRATA_POLY_BATCH_MINI_TREE=1, FP16, Q8_0 & NVFP4 KV)
  9) Uniform-QSA STRATA_METAL_KV_COW=1 positive hit (--kv q8_0 & --kv nvfp4 -> kv_cow_hit=1,
     including STRATA_METAL_BATCH_NVFP4=0 rollback) and fail-closed check (--kv fp16 -> kv_cow_hit=0)
"""
import json
import os
import queue
import random
import re
import struct
import subprocess
import sys
import tempfile
import threading


def f32_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def write_synth_dflash2(dst_dir: str) -> None:
    rng = random.Random(42)
    N = 512
    L = 1
    NH = 4
    NKV = 1
    HD = 128
    I = 512
    V = 256
    B = 8
    KS = 2
    GRP = 16
    RANK = 256
    TAPS = [0, 1, 2]
    TAP_N = len(TAPS) * N
    HQ = NH * HD
    KV = NKV * HD
    DYN_R = 2 * KS * (N // GRP)

    specs = [
        ("fc.weight", [N, TAP_N], 0.05, 0.0),
        ("hidden_norm.weight", [N], 0.1, 1.0),
        ("norm.weight", [N], 0.1, 1.0),
        ("candidate_selector.hidden_projection.weight", [RANK, N], 0.05, 0.0),
        ("candidate_selector.predecessor_codebook", [V, RANK], 0.1, 0.0),
        ("candidate_selector.successor_codebook", [V, RANK], 0.1, 0.0),
    ]
    for l in range(L):
        p = f"layers.{l}."
        specs.extend([
            (p + "input_layernorm.weight", [N], 0.1, 1.0),
            (p + "post_attention_layernorm.weight", [N], 0.1, 1.0),
            (p + "self_attn.q_norm.weight", [HD], 0.1, 1.0),
            (p + "self_attn.k_norm.weight", [HD], 0.1, 1.0),
            (p + "attention_conv.base_kernel", [2, 2, N], 0.05, 0.5),
            (p + "mlp_conv.base_kernel", [2, 2, N], 0.05, 0.5),
            (p + "attention_conv.kernel_projection.weight", [DYN_R, N], 0.05, 0.0),
            (p + "mlp_conv.kernel_projection.weight", [DYN_R, N], 0.05, 0.0),
            (p + "self_attn.q_proj.weight", [HQ, N], 0.05, 0.0),
            (p + "self_attn.k_proj.weight", [KV, N], 0.05, 0.0),
            (p + "self_attn.v_proj.weight", [KV, N], 0.05, 0.0),
            (p + "self_attn.o_proj.weight", [N, HQ], 0.05, 0.0),
            (p + "mlp.gate_proj.weight", [I, N], 0.05, 0.0),
            (p + "mlp.up_proj.weight", [I, N], 0.05, 0.0),
            (p + "mlp.down_proj.weight", [N, I], 0.05, 0.0),
        ])

    header = {}
    blobs = []
    off = 0
    for name, shape, scale, bias in specs:
        count = 1
        for d in shape:
            count *= d
        vals = [f32_to_bf16_u16(bias + rng.uniform(-scale, scale)) for _ in range(count)]
        raw = struct.pack(f"<{count}H", *vals)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)

    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with open(os.path.join(dst_dir, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)

    cfg = {
        "hidden_size": N,
        "vocab_size": V,
        "draft_vocab_size": V,
        "num_hidden_layers": L,
        "intermediate_size": I,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "is_causal": True,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "rope_theta": 10000000.0,
        "block_size": B,
        "dflash_config": {
            "block_size": B,
            "target_layer_ids": TAPS,
            "mask_token_id": V - 1,
            "conv_kernel_size": KS,
            "conv_group_size": GRP,
            "selector_rank": RANK,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }
    with open(os.path.join(dst_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def fmt(ids):
    return ",".join(str(t) for t in ids)


def clean_env(overrides):
    e = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("STRATA_POLY_TREE")
        and k not in (
            "STRATA_COALESCE_SHARED_PREFIX",
            "STRATA_POLY_BATCH_ADAPT_BUDGET",
            "STRATA_POLY_BATCH_BUDGET_WATERFILL",
            "STRATA_POLY_BATCH_DF2",
            "STRATA_POLY_BATCH_DF2_IN_PREFILL",
            "STRATA_POLY_BATCH_MINI_TREE",
            "STRATA_POLY_BATCH_MINI_TREE_M",
            "STRATA_POLY_BATCH_MINI_TREE_WIDTH",
            "STRATA_POLY_BCO_DF2_TAPS",
            "STRATA_POLY_BCO_FUSE_FIRST_STEP",
            "STRATA_POLY_PACK_HEAD_BATCH",
            "STRATA_POLY_PACK_QSA_PAR",
            "STRATA_POLY_HYBRID_DF2",
            "STRATA_POLY_DCUT_FORCE_MAX",
            "STRATA_POLY_DCUT_MIN_SLOPE",
            "STRATA_POLY_CHAIN_THRESH",
            "STRATA_POLY_CHAIN_CASCADE",
            "STRATA_POLY_FULL_GRAPH",
            "STRATA_METAL_DF2_FUSE_NEXT",
            "STRATA_METAL_COPY_SEQ_BATCH",
            "STRATA_METAL_SOLO_DF2_CHAIN",
            "STRATA_METAL_BATCH_NVFP4",
            "STRATA_METAL_KV_COW",
            "STRATA_TRACE_EVENTS",
        )
    }
    e["STRATA_FREEZE_EXPERTS"] = "1"
    e.update(overrides)
    return e


def run_single_baseline(
    exe: str,
    model: str,
    prompt_ids,
    max_new: int,
    max_ctx: int = 128,
    prompt_batch: int = 32,
    kv_flag: str = "--kv-whole",
    extra_args=(),
    env_overrides=None,
):
    # Match start_serve(--batch 4 --dflash2)'s card_rows() >= 31 * n_used so prompts of
    # length 17..31 hit the same moe_stage_min_rows() == 32 boundary while staying --no-draft --window 1.
    align_batch = ["--batch", "31"] if len(prompt_ids) < 32 else []
    cmd = [
        exe,
        "--model", model,
        "--tokens", fmt(prompt_ids),
        "--max-new", str(max_new),
        "--max-context", str(max_ctx),
        "--prompt-batch", str(prompt_batch),
        "--threads", "2",
        *([] if kv_flag == "--kv-grow" else ["--kv-whole"]),
        "--cpu-share", "0",
        "--no-draft",
        "--window", "1",
        *align_batch,
        *extra_args,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=clean_env(env_overrides or {}))
    assert r.returncode == 0, f"baseline failed rc={r.returncode}\nSTDERR:\n{r.stderr}"
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    assert lines, f"empty baseline stdout\nSTDERR:\n{r.stderr}"
    return [int(x) for x in lines[0].split(",")]


def start_serve(
    exe: str,
    model: str,
    df2_dir,
    env_overrides,
    *,
    batch: int = 4,
    max_ctx: int = 128,
    prompt_batch: int = 32,
    kv_flag: str = "--kv-whole",
    extra_args=(),
):
    cmd = [
        exe,
        "--model", model,
        "--serve",
        "--batch", str(batch),
        *(["--dflash2", df2_dir] if df2_dir else ["--no-draft"]),
        "--max-context", str(max_ctx),
        "--prompt-batch", str(prompt_batch),
        "--threads", "2",
        *([] if kv_flag == "--kv-grow" else ["--kv-whole"]),
        "--cpu-share", "0",
        "--conversation-cache-mib", "0",
        "--conversation-cache-min-free-mib", "0",
        *extra_args,
    ]
    log = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
        bufsize=1,
        env=clean_env(env_overrides),
    )
    q = queue.Queue()

    def reader():
        for line in proc.stdout:
            q.put(line.rstrip())
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    return proc, q, log


def read_until_ready(q, timeout=60):
    buf = []
    while True:
        line = q.get(timeout=timeout)
        assert line is not None, f"engine exited before READY; saw {buf}"
        assert not line.startswith("ERR"), f"unexpected ERR: {line}"
        assert not line.startswith("SERR"), f"unexpected SERR: {line}"
        buf.append(line)
        if line.startswith("READY "):
            return buf


def run_shared_prefix_batch(
    exe: str,
    model: str,
    df2_dir: str,
    prompts,
    max_new: int,
    env_overrides,
    expect_active: bool,
    kv_flag: str = "--kv-whole",
    extra_args=(),
    expect_mini_tree: bool = False,
):
    proc, q, log = start_serve(
        exe, model, df2_dir, env_overrides, kv_flag=kv_flag, extra_args=extra_args
    )
    try:
        read_until_ready(q)
        cmd_block = "".join(
            f"BGEN {slot} {max_new} temperature=0 {fmt(p)}\n" for slot, p in enumerate(prompts)
        )
        proc.stdin.write(cmd_block)
        proc.stdin.flush()

        pending_first = None
        toks = {i: [] for i in range(len(prompts))}
        done = set()
        bdones = []
        while len(done) < len(prompts):
            line = q.get(timeout=90)
            assert line is not None, f"engine ended early; done={done}"
            assert not line.startswith("ERR"), f"ERR: {line}"
            assert not line.startswith("SERR"), f"SERR: {line}"
            if line.startswith("T "):
                pending_first = int(line.split()[1])
            elif line.startswith("BADM "):
                parts = line.split()
                s = int(parts[1])
                act = int(parts[2])
                assert pending_first is not None, f"BADM without T: {line}"
                toks[s].append(pending_first)
                pending_first = None
                if act == 0:
                    done.add(s)
            elif line.startswith("BT "):
                parts = line.split()
                toks[int(parts[1])].append(int(parts[2]))
            elif line.startswith("BDONE "):
                done.add(int(line.split()[1]))
                bdones.append(line)

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0

        log.seek(0)
        stderr_txt = log.read()
        if expect_active:
            assert "batch ro-gdn/ple verify active" in stderr_txt.lower(), (
                f"Expected batch RO-GDN/PLE verify activation in stderr:\n{stderr_txt}"
            )
            assert all("drafts=" in b for b in bdones), f"Expected drafts= stats in BDONE lines: {bdones}"
        else:
            assert "batch ro-gdn/ple verify active" not in stderr_txt.lower(), (
                f"Expected rollback/default-OFF without batch RO-GDN/PLE:\n{stderr_txt}"
            )
        if expect_mini_tree:
            assert "batch mini-tree verify active" in stderr_txt.lower(), (
                f"Expected batch mini-tree verify activation in stderr:\n{stderr_txt}"
            )
        return [toks[i] for i in range(len(prompts))]
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def run_staggered_transitions(exe: str, model: str, df2_dir: str, reqs, env_overrides, kv_flag: str = "--kv-whole"):
    """Exercise 1 -> 4 -> 3 -> 4 (mid-batch slot reuse) -> 1 active transitions."""
    proc, q, log = start_serve(exe, model, df2_dir, env_overrides, kv_flag=kv_flag)
    try:
        read_until_ready(q)
        proc.stdin.write(f"BGEN 0 {reqs[0][2]} temperature=0 {fmt(reqs[0][1])}\n")
        proc.stdin.flush()

        pending_first = None
        active_req_in_slot = {}
        results = {}
        admitted_wave2 = False
        admitted_req4 = False

        def handle_line(line):
            nonlocal pending_first
            assert line is not None, f"engine ended early; results={list(results.keys())}"
            assert not line.startswith("ERR"), f"ERR: {line}"
            assert not line.startswith("SERR"), f"SERR: {line}"
            if line.startswith("T "):
                pending_first = int(line.split()[1])
            elif line.startswith("BADM "):
                parts = line.split()
                s = int(parts[1])
                act = int(parts[2])
                assert pending_first is not None, f"BADM without T: {line}"
                rname = active_req_in_slot[s]
                results[rname] = [pending_first]
                pending_first = None
                if act == 0:
                    del active_req_in_slot[s]
            elif line.startswith("BT "):
                parts = line.split()
                s = int(parts[1])
                results[active_req_in_slot[s]].append(int(parts[2]))
            elif line.startswith("BDONE "):
                s = int(line.split()[1])
                del active_req_in_slot[s]

        active_req_in_slot[0] = reqs[0][0]
        while len(results.get(reqs[0][0], [])) < 5 and 0 in active_req_in_slot:
            handle_line(q.get(timeout=60))

        assert 0 in active_req_in_slot, "req 0 should still be active for 1 -> 4 transition"
        for idx, slot in ((1, 1), (2, 2), (3, 3)):
            active_req_in_slot[slot] = reqs[idx][0]
        proc.stdin.write(
            "".join(
                f"BGEN {slot} {reqs[idx][2]} temperature=0 {fmt(reqs[idx][1])}\n"
                for idx, slot in ((1, 1), (2, 2), (3, 3))
            )
        )
        proc.stdin.flush()
        admitted_wave2 = True

        while len(results) < len(reqs) or active_req_in_slot:
            handle_line(q.get(timeout=90))
            if admitted_wave2 and not admitted_req4:
                for free_slot in (1, 2, 3):
                    if free_slot not in active_req_in_slot and reqs[free_slot][0] in results:
                        active_req_in_slot[free_slot] = reqs[4][0]
                        proc.stdin.write(
                            f"BGEN {free_slot} {reqs[4][2]} temperature=0 {fmt(reqs[4][1])}\n"
                        )
                        proc.stdin.flush()
                        admitted_req4 = True
                        break

        assert admitted_req4, "req 4 was never admitted onto a freed slot"

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0

        log.seek(0)
        stderr_txt = log.read()
        assert "batch ro-gdn/ple verify active" in stderr_txt.lower(), (
            f"Expected batch RO-GDN/PLE verify activation in staggered stderr:\n{stderr_txt}"
        )
        return results
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def run_prefill_pause_then_resume(exe: str, model: str, df2_dir: str, reqs, env_overrides, kv_flag: str = "--kv-whole"):
    """Exercise batch_df2 (2 active slots) -> seq0_busy long-prompt prefill pause -> batch_df2 resume."""
    proc, q, log = start_serve(exe, model, df2_dir, env_overrides, kv_flag=kv_flag)
    try:
        read_until_ready(q)
        active_req_in_slot = {0: reqs[0][0], 1: reqs[1][0]}
        results = {}
        pending_first = None

        def handle_line(line):
            nonlocal pending_first
            assert line is not None, f"engine ended early; results={list(results.keys())}"
            assert not line.startswith("ERR"), f"ERR: {line}"
            assert not line.startswith("SERR"), f"SERR: {line}"
            if line.startswith("T "):
                pending_first = int(line.split()[1])
            elif line.startswith("BADM "):
                parts = line.split()
                s = int(parts[1])
                act = int(parts[2])
                assert pending_first is not None, f"BADM without T: {line}"
                results[active_req_in_slot[s]] = [pending_first]
                pending_first = None
                if act == 0:
                    del active_req_in_slot[s]
            elif line.startswith("BT "):
                parts = line.split()
                s = int(parts[1])
                results[active_req_in_slot[s]].append(int(parts[2]))
            elif line.startswith("BDONE "):
                s = int(line.split()[1])
                del active_req_in_slot[s]

        proc.stdin.write(
            f"BGEN 0 {reqs[0][2]} temperature=0 {fmt(reqs[0][1])}\n"
            f"BGEN 1 {reqs[1][2]} temperature=0 {fmt(reqs[1][1])}\n"
        )
        proc.stdin.flush()
        while (len(results.get(reqs[0][0], [])) < 6 or len(results.get(reqs[1][0], [])) < 6):
            handle_line(q.get(timeout=60))
        assert 0 in active_req_in_slot and 1 in active_req_in_slot, (
            f"slots 0 & 1 should still be active before prefill pause; active={active_req_in_slot}"
        )

        active_req_in_slot[2] = reqs[2][0]
        proc.stdin.write(f"BGEN 2 {reqs[2][2]} temperature=0 {fmt(reqs[2][1])}\n")
        proc.stdin.flush()

        while len(results) < len(reqs) or active_req_in_slot:
            handle_line(q.get(timeout=90))

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0

        log.seek(0)
        stderr_txt = log.read()
        assert "batch ro-gdn/ple verify active" in stderr_txt.lower(), (
            f"Expected batch RO-GDN/PLE verify activation in prefill-pause stderr:\n{stderr_txt}"
        )
        return results
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def run_bco_df2_shared_prefix(
    exe: str,
    model: str,
    df2_dir: str,
    prefix,
    sufs,
    max_new: int,
    env_overrides,
    *,
    expect_warm_taps: bool,
    kv_flag: str = "--kv-whole",
):
    """Exercise 4-way shared-prefix BCO coalesced prefill + batch DFlash2 decode."""
    prompts = [prefix + s for s in sufs]
    prime = prefix + [((i * 19 + 5) % 240) + 1 for i in range(10)]
    env = {"STRATA_COALESCE_SHARED_PREFIX": "1"}
    env.update(env_overrides)
    proc, q, log = start_serve(
        exe,
        model,
        df2_dir,
        env,
        batch=4,
        max_ctx=512,
        prompt_batch=256,
        kv_flag=kv_flag,
        extra_args=(
            "--conversation-cache-mib", "64",
            "--shared-prefix-mib", "64",
            "--radix-prefix",
        ),
    )
    try:
        read_until_ready(q)
        proc.stdin.write(f"GEN 1 temperature=0 prefix_at={len(prefix)} {fmt(prime)}\n")
        proc.stdin.flush()
        while True:
            ln = q.get(timeout=60)
            assert ln is not None and not ln.startswith("ERR"), ln
            if ln.startswith("DONE "):
                break

        proc.stdin.write(
            f"BCO 1 {fmt(prompts[1])}\n"
            f"BCO 2 {fmt(prompts[2])}\n"
            f"BCO 3 {fmt(prompts[3])}\n"
            f"BGEN 0 {max_new} temperature=0 {fmt(prompts[0])}\n"
        )
        proc.stdin.flush()

        adm_tok = {}
        slot_bts = {i: [] for i in range(4)}
        bdone = {}
        bcoks = {}
        last_t = None
        while len(bcoks) < 3 or 0 not in adm_tok:
            ln = q.get(timeout=90)
            assert ln is not None and not ln.startswith("ERR") and not ln.startswith("SERR"), ln
            f = ln.split()
            if f[0] == "T":
                last_t = int(f[1])
            elif f[0] == "BCOK":
                assert 0 not in adm_tok, f"BCOK arrived after BADM 0: {ln}"
                bcoks[int(f[1])] = int(f[2])
            elif f[0] == "BADM":
                assert f[1] == "0" and f[2] == "1", ln
                assert bcoks == {1: len(prompts[1]), 2: len(prompts[2]), 3: len(prompts[3])}, bcoks
                assert last_t is not None, ln
                adm_tok[0] = last_t
                last_t = None
            elif f[0] == "BT":
                slot_bts[int(f[1])].append(int(f[2]))
            elif f[0] == "BDONE":
                bdone[int(f[1])] = ln

        for s in (1, 2, 3):
            proc.stdin.write(f"BGEN {s} {max_new} temperature=0 {fmt(prompts[s])}\n")
            proc.stdin.flush()
            while True:
                ln = q.get(timeout=90)
                assert ln is not None and not ln.startswith("ERR") and not ln.startswith("SERR"), ln
                f = ln.split()
                if f[0] == "T":
                    last_t = int(f[1])
                elif f[0] == "BADM":
                    assert int(f[1]) == s and f[2] == "1", ln
                    assert last_t is not None, ln
                    adm_tok[s] = last_t
                    last_t = None
                    break
                elif f[0] == "BT":
                    slot_bts[int(f[1])].append(int(f[2]))
                elif f[0] == "BDONE":
                    bdone[int(f[1])] = ln

        while len(bdone) < 4:
            ln = q.get(timeout=90)
            assert ln is not None and not ln.startswith("ERR") and not ln.startswith("SERR"), ln
            f = ln.split()
            if f[0] == "BT":
                slot_bts[int(f[1])].append(int(f[2]))
            elif f[0] == "BDONE":
                bdone[int(f[1])] = ln

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0

        log.seek(0)
        stderr_txt = log.read()
        assert "batch ro-gdn/ple verify active" in stderr_txt.lower(), (
            f"Expected batch RO-GDN/PLE verify active in BCO stderr:\n{stderr_txt}"
        )
        m = re.search(r"BCO DFlash2 warm taps uploaded \(([^)]+)\)", stderr_txt)
        if expect_warm_taps:
            assert m is not None, f"Expected BCO DFlash2 warm taps uploaded log in stderr:\n{stderr_txt}"
            warm = {}
            for item in m.group(1).split(","):
                k, _, v = item.partition("=")
                warm[k.strip()] = int(v.strip())
            lead_key = "seq1" if "seq1" in warm else "seq0"
            expected_warm = {
                lead_key: len(sufs[0]) - 1,
                "seq2": len(sufs[1]) - 1,
                "seq3": len(sufs[2]) - 1,
                "seq4": len(sufs[3]) - 1,
            }
            assert warm == expected_warm, f"Unexpected BCO warm tap counts: got={warm} want={expected_warm}"
            assert all(v > 0 for v in warm.values()), warm
        else:
            assert m is None, f"STRATA_POLY_BCO_DF2_TAPS=0 rollback must not upload BCO taps:\n{stderr_txt}"
        return [[adm_tok[i]] + slot_bts[i] for i in range(4)]
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def run_solo_gen_df2_chain(exe: str, model: str, df2_dir: str, prompt_ids, max_new: int, env_overrides, *, batch: int = 4, kv_flag: str = "--kv-whole"):
    """Exercise solo GEN on bound_==0 under --batch 4 (or --batch 0) with STRATA_METAL_SOLO_DF2_CHAIN=1/0."""
    proc, q, log = start_serve(
        exe,
        model,
        df2_dir,
        env_overrides,
        batch=batch,
        max_ctx=256,
        prompt_batch=64,
        kv_flag=kv_flag,
    )
    try:
        read_until_ready(q)
        proc.stdin.write(f"GEN {max_new} temperature=0 {fmt(prompt_ids)}\n")
        proc.stdin.flush()
        toks = []
        done_line = None
        while True:
            ln = q.get(timeout=90)
            assert ln is not None and not ln.startswith("ERR") and not ln.startswith("SERR"), ln
            if ln.startswith("T "):
                toks.append(int(ln.split()[1]))
            elif ln.startswith("DONE "):
                done_line = ln
                break
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
        assert done_line is not None and len(toks) == max_new, (len(toks), done_line)
        drafts_offered = int(done_line.split()[7])
        return toks, drafts_offered
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def run_kv_cow_uniform_qsa_case(
    exe: str,
    model: str,
    kv_fmt: str,
    cow_val: str,
    prefix,
    sufs,
    max_new: int,
    *,
    max_ctx: int = 512,
    extra_env=None,
):
    """Run primed shared-prefix + 4-way BCO on uniform-QSA Qwen4 with --kv-grow --metal-optimize --metal-memory balanced."""
    prompts = [prefix + s for s in sufs]
    # Suffix > 128 tokens past turn_at ensures linear_continue=false so BGEN 0 branches via branch_kv_cow(len(prefix)).
    prime = prefix + [((i * 19 + 5) % 240) + 1 for i in range(140)]
    env = {
        "STRATA_COALESCE_SHARED_PREFIX": "1",
        "STRATA_METAL_KV_COW": cow_val,
        "STRATA_TRACE_EVENTS": "1",
    }
    if extra_env:
        env.update(extra_env)
    proc, q, log = start_serve(
        exe,
        model,
        None,
        env,
        batch=4,
        max_ctx=max_ctx,
        prompt_batch=256,
        kv_flag="--kv-grow",
        extra_args=(
            "--kv", kv_fmt,
            "--metal-optimize",
            "--metal-memory", "balanced",
            "--conversation-cache-mib", "64",
            "--conversation-cache-min-tokens", "32",
            "--shared-prefix-mib", "64",
            "--radix-prefix",
        ),
    )
    try:
        read_until_ready(q)
        proc.stdin.write(f"GEN 1 temperature=0 turn_at={len(prefix)} {fmt(prime)}\n")
        proc.stdin.flush()
        while True:
            ln = q.get(timeout=60)
            assert ln is not None and not ln.startswith("ERR") and not ln.startswith("SERR"), ln
            if ln.startswith("DONE "):
                break

        proc.stdin.write(
            f"BCO 1 {fmt(prompts[1])}\n"
            f"BCO 2 {fmt(prompts[2])}\n"
            f"BCO 3 {fmt(prompts[3])}\n"
            f"BGEN 0 {max_new} temperature=0 {fmt(prompts[0])}\n"
        )
        proc.stdin.flush()

        ttraces = []
        adm_tok = {}
        slot_bts = {i: [] for i in range(4)}
        bdone = {}
        bcoks = {}
        last_t = None
        while len(bcoks) < 3 or 0 not in adm_tok:
            ln = q.get(timeout=90)
            assert ln is not None and not ln.startswith("ERR") and not ln.startswith("SERR"), ln
            if ln.startswith("TTRACE "):
                ttraces.append(json.loads(ln[len("TTRACE "):]))
                continue
            f = ln.split()
            if f[0] == "T":
                last_t = int(f[1])
            elif f[0] == "BCOK":
                bcoks[int(f[1])] = int(f[2])
            elif f[0] == "BADM":
                adm_tok[int(f[1])] = last_t
                last_t = None
            elif f[0] == "BT":
                slot_bts[int(f[1])].append(int(f[2]))
            elif f[0] == "BDONE":
                bdone[int(f[1])] = ln

        for s in (1, 2, 3):
            proc.stdin.write(f"BGEN {s} {max_new} temperature=0 {fmt(prompts[s])}\n")
            proc.stdin.flush()
            while True:
                ln = q.get(timeout=90)
                assert ln is not None and not ln.startswith("ERR") and not ln.startswith("SERR"), ln
                if ln.startswith("TTRACE "):
                    ttraces.append(json.loads(ln[len("TTRACE "):]))
                    continue
                f = ln.split()
                if f[0] == "T":
                    last_t = int(f[1])
                elif f[0] == "BADM":
                    adm_tok[int(f[1])] = last_t
                    last_t = None
                    break
                elif f[0] == "BT":
                    slot_bts[int(f[1])].append(int(f[2]))
                elif f[0] == "BDONE":
                    bdone[int(f[1])] = ln

        while len(bdone) < 4:
            ln = q.get(timeout=90)
            assert ln is not None and not ln.startswith("ERR") and not ln.startswith("SERR"), ln
            if ln.startswith("TTRACE "):
                ttraces.append(json.loads(ln[len("TTRACE "):]))
                continue
            f = ln.split()
            if f[0] == "BT":
                slot_bts[int(f[1])].append(int(f[2]))
            elif f[0] == "BDONE":
                bdone[int(f[1])] = ln

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
        return [[adm_tok[i]] + slot_bts[i] for i in range(4)], ttraces
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def run_compact_idx_park_restore_case(exe: str, model: str, conv_a, conv_b, conv_a_cont, max_new: int, kv_flag: str):
    """Regression for C1: STRATA_POLY_COMPACT_IDX_SAVE=1 STRATA_METAL_QSA_IDX_FP16=0 park -> overwrite
    GPU KV/idx_pool with unrelated conv_b -> restore conv_a at pos % idx_block == 0 -> bit-exact tokens."""
    proc, q, log = start_serve(
        exe,
        model,
        None,
        {
            "STRATA_POLY_COMPACT_IDX_SAVE": "1",
            "STRATA_METAL_QSA_IDX_FP16": "0",
            "STRATA_TRACE_EVENTS": "1",
        },
        batch=0,
        max_ctx=512,
        prompt_batch=256,
        kv_flag=kv_flag,
        extra_args=(
            "--conversation-cache-mib", "64",
            "--conversation-cache-min-tokens", "32",
            "--radix-prefix",
        ),
    )
    try:
        read_until_ready(q)

        def run_gen(cmd_line):
            proc.stdin.write(cmd_line + "\n")
            proc.stdin.flush()
            toks = []
            traces = []
            while True:
                ln = q.get(timeout=90)
                assert ln is not None and not ln.startswith("ERR") and not ln.startswith("SERR"), ln
                if ln.startswith("TTRACE "):
                    traces.append(json.loads(ln[len("TTRACE "):]))
                elif ln.startswith("T "):
                    toks.append(int(ln.split()[1]))
                elif ln.startswith("DONE "):
                    return toks, traces

        # 1) Prime conv_a (97 tokens -> prompt checkpoint at exact pos=96, multiple of idx_block=4)
        _, _ = run_gen(f"GEN 1 temperature=0 {fmt(conv_a)}")
        # 2) Run unrelated conv_b so conv_a is parked and GPU KV + idx_pool are completely overwritten
        _, _ = run_gen(f"GEN 4 temperature=0 {fmt(conv_b)}")
        # 3) Resume conv_a at exact pos=96 (pos % idx_block == 0) and generate max_new tokens
        got_toks, got_traces = run_gen(f"GEN {max_new} temperature=0 {fmt(conv_a_cont)}")

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
        return got_toks, got_traces
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def main() -> int:
    exe, model = sys.argv[1:3]
    extra_cli = sys.argv[3:]
    kv_flag = "--kv-grow" if "--kv-grow" in extra_cli else "--kv-whole"
    tree256_model = model
    if "--tree256" in extra_cli:
        idx = extra_cli.index("--tree256")
        assert idx + 1 < len(extra_cli), "--tree256 requires a model path"
        tree256_model = extra_cli[idx + 1]
    with tempfile.TemporaryDirectory(prefix="poly_batch_df2_e2e_") as df2_dir:
        write_synth_dflash2(df2_dir)

        # Scenario 1 & 3 & 5 & 8: 4 shared-prefix requests (prefix=16, max_new=24 crosses QSA dense_limit=19)
        prefix = [((i * 19 + 3) % 240) + 1 for i in range(16)]
        shared_prompts = [
            prefix + [11, 22, 33, 44],
            prefix + [55, 66, 77, 88, 99],
            prefix + [101, 102, 103],
            prefix + [150, 160, 170, 180, 190, 200],
        ]
        shared_base = [run_single_baseline(exe, model, p, 24, kv_flag=kv_flag) for p in shared_prompts]

        # 1) Concurrent batch DFlash2 ON (force full windows with DCUT_FORCE_MAX=1 so 8,8,8,7 = 31 rows execute)
        env_on = {"STRATA_POLY_BATCH_DF2": "1", "STRATA_POLY_DCUT_FORCE_MAX": "1"}
        got_shared = run_shared_prefix_batch(exe, model, df2_dir, shared_prompts, 24, env_on, expect_active=True, kv_flag=kv_flag)
        for i in range(4):
            assert got_shared[i] == shared_base[i], (
                f"Shared-prefix batch DF2 mismatch slot {i}:\n  got : {got_shared[i]}\n  base: {shared_base[i]}"
            )

        # 2) Staggered independent requests (varying prompt lengths, varying max_new, 1 -> 4 -> mid-batch reuse -> 1)
        staggered = [
            ("req0_long_solo_to_batch", [((i * 13 + 7) % 240) + 1 for i in range(8)], 30),
            ("req1_short_finishes_first", [((i * 23 + 7) % 240) + 1 for i in range(12)], 8),
            ("req2_mid_len", [((i * 31 + 13) % 240) + 1 for i in range(22)], 18),
            ("req3_longest_tail", [((i * 37 + 17) % 240) + 1 for i in range(15)], 36),
            ("req4_mid_batch_admit", [((i * 41 + 9) % 240) + 1 for i in range(10)], 16),
        ]
        stag_base = {name: run_single_baseline(exe, model, p, mn, kv_flag=kv_flag) for name, p, mn in staggered}
        got_stag = run_staggered_transitions(exe, model, df2_dir, staggered, env_on, kv_flag=kv_flag)
        for name, _, _ in staggered:
            assert got_stag[name] == stag_base[name], (
                f"Staggered batch DF2 mismatch [{name}]:\n  got : {got_stag[name]}\n  base: {stag_base[name]}"
            )

        # 3) Adaptive cross-lane budget allocator ON (waterfill unset/0/1) vs OFF (explicit 0 & default unset)
        for wf in (None, "0", "1"):
            env_adapt_on = {
                "STRATA_POLY_BATCH_DF2": "1",
                "STRATA_POLY_BATCH_ADAPT_BUDGET": "1",
            }
            if wf is not None:
                env_adapt_on["STRATA_POLY_BATCH_BUDGET_WATERFILL"] = wf
            got_adapt_on = run_shared_prefix_batch(exe, model, df2_dir, shared_prompts, 24, env_adapt_on, expect_active=True, kv_flag=kv_flag)
            for i in range(4):
                assert got_adapt_on[i] == shared_base[i], (
                    f"Adaptive budget ON (waterfill={wf}) mismatch slot {i}:\n  got : {got_adapt_on[i]}\n  base: {shared_base[i]}"
                )

        for label, env_adapt_off in (
            ("default_unset", {"STRATA_POLY_BATCH_DF2": "1"}),
            ("explicit_0", {"STRATA_POLY_BATCH_DF2": "1", "STRATA_POLY_BATCH_ADAPT_BUDGET": "0"}),
        ):
            got_adapt_off = run_shared_prefix_batch(exe, model, df2_dir, shared_prompts, 24, env_adapt_off, expect_active=True, kv_flag=kv_flag)
            for i in range(4):
                assert got_adapt_off[i] == shared_base[i], (
                    f"Adaptive budget OFF ({label}) mismatch slot {i}:\n  got : {got_adapt_off[i]}\n  base: {shared_base[i]}"
                )

        # 4) Staggered prefill pause (M=1 engine.step() during seq0_busy) -> batch_df2 resume parity
        pause_reqs = [
            ("pause_slot0", [((i * 11 + 5) % 240) + 1 for i in range(10)], 32),
            ("pause_slot1", [((i * 17 + 9) % 240) + 1 for i in range(12)], 32),
            ("pause_slot2_long_prefill", [((i * 29 + 3) % 240) + 1 for i in range(80)], 14),
        ]
        pause_base = {name: run_single_baseline(exe, model, p, mn, kv_flag=kv_flag) for name, p, mn in pause_reqs}
        got_pause = run_prefill_pause_then_resume(exe, model, df2_dir, pause_reqs, env_on, kv_flag=kv_flag)
        for name, _, _ in pause_reqs:
            assert got_pause[name] == pause_base[name], (
                f"Prefill-pause -> batch DF2 resume mismatch [{name}]:\n"
                f"  got : {got_pause[name]}\n  base: {pause_base[name]}"
            )
        env_in_pf = {**env_on, "STRATA_POLY_BATCH_DF2_IN_PREFILL": "1"}
        got_pause_rb = run_prefill_pause_then_resume(exe, model, df2_dir, pause_reqs, env_in_pf, kv_flag=kv_flag)
        for name, _, _ in pause_reqs:
            assert got_pause_rb[name] == pause_base[name], (
                f"STRATA_POLY_BATCH_DF2_IN_PREFILL=1 mismatch [{name}]:\n"
                f"  got : {got_pause_rb[name]}\n  base: {pause_base[name]}"
            )

        # 5) Default-OFF (unset) and explicit STRATA_POLY_BATCH_DF2=0 rollback on Metal
        for label, env_off in (("default_unset", {}), ("explicit_0", {"STRATA_POLY_BATCH_DF2": "0"})):
            got_off = run_shared_prefix_batch(exe, model, df2_dir, shared_prompts, 24, env_off, expect_active=False, kv_flag=kv_flag)
            for i in range(4):
                assert got_off[i] == shared_base[i], (
                    f"Rollback STRATA_POLY_BATCH_DF2 ({label}) mismatch slot {i}:\n  got : {got_off[i]}\n  base: {shared_base[i]}"
                )

        # 6) 4-way shared-prefix BCO + batch DFlash2 warm taps, fused step(B=4), parallel QSA pack, async copy_seq_batch
        bco_prefix = [((i * 37 + 11) % 240) + 1 for i in range(96)]
        bco_sufs = [
            [((i * 17 + 5 + s * 11) % 240) + 1 for i in range(36 + s * 2)]
            for s in range(4)
        ]
        bco_base = [
            run_single_baseline(exe, model, bco_prefix + suf, 20, max_ctx=512, prompt_batch=256, kv_flag=kv_flag)
            for suf in bco_sufs
        ]
        bco_cases = [
            ("default_taps_off", {"STRATA_POLY_BATCH_DF2": "1"}, False),
            (
                "all_on",
                {
                    "STRATA_POLY_BATCH_DF2": "1",
                    "STRATA_POLY_BCO_DF2_TAPS": "1",
                    "STRATA_POLY_BCO_FUSE_FIRST_STEP": "1",
                    "STRATA_POLY_PACK_HEAD_BATCH": "1",
                    "STRATA_POLY_PACK_QSA_PAR": "1",
                    "STRATA_METAL_COPY_SEQ_BATCH": "1",
                    "STRATA_POLY_DCUT_FORCE_MAX": "1",
                },
                True,
            ),
            ("bco_taps_off", {"STRATA_POLY_BATCH_DF2": "1", "STRATA_POLY_BCO_DF2_TAPS": "0"}, False),
            ("fuse_off", {"STRATA_POLY_BATCH_DF2": "1", "STRATA_POLY_BCO_DF2_TAPS": "1", "STRATA_POLY_BCO_FUSE_FIRST_STEP": "0"}, True),
            ("pack_qsa_par_off", {"STRATA_POLY_BATCH_DF2": "1", "STRATA_POLY_BCO_DF2_TAPS": "1", "STRATA_POLY_PACK_QSA_PAR": "0"}, True),
            ("copy_batch_off", {"STRATA_POLY_BATCH_DF2": "1", "STRATA_POLY_BCO_DF2_TAPS": "1", "STRATA_METAL_COPY_SEQ_BATCH": "0"}, True),
        ]
        for cname, cenv, want_warm in bco_cases:
            got_bco = run_bco_df2_shared_prefix(
                exe, model, df2_dir, bco_prefix, bco_sufs, 20, cenv, expect_warm_taps=want_warm, kv_flag=kv_flag
            )
            for i in range(4):
                assert got_bco[i] == bco_base[i], (
                    f"BCO+DF2 [{cname}] mismatch slot {i}:\n  got : {got_bco[i]}\n  base: {bco_base[i]}"
                )

        # 7) Solo GEN chained DFlash2 (STRATA_METAL_SOLO_DF2_CHAIN=1 vs =0) on --batch 4 & --batch 0
        solo_prompt = [((i * 29 + 11) % 240) + 1 for i in range(40)]
        solo_base = run_single_baseline(exe, model, solo_prompt, 32, max_ctx=256, prompt_batch=64, kv_flag=kv_flag)
        chain_offered = {}
        for chain_v in ("1", "0"):
            for bmode in (4, 0):
                env_chain = {
                    "STRATA_POLY_BATCH_DF2": "1",
                    "STRATA_METAL_SOLO_DF2_CHAIN": chain_v,
                    "STRATA_POLY_DCUT_FORCE_MAX": "1",
                    "STRATA_POLY_CHAIN_THRESH": "0.0",
                }
                got_chain, offered = run_solo_gen_df2_chain(
                    exe, model, df2_dir, solo_prompt, 32, env_chain, batch=bmode, kv_flag=kv_flag
                )
                assert got_chain == solo_base, (
                    f"Solo DF2 chain={chain_v} batch={bmode} mismatch:\n  got : {got_chain}\n  base: {solo_base}"
                )
                chain_offered[(chain_v, bmode)] = offered
        assert all(v > 0 for v in chain_offered.values()), f"Expected drafts offered > 0: {chain_offered}"
        for slope in ("0.05", "0.16"):
            env_slope = {
                "STRATA_POLY_BATCH_DF2": "1",
                "STRATA_METAL_SOLO_DF2_CHAIN": "1",
                "STRATA_POLY_DCUT_MIN_SLOPE": slope,
            }
            got_slope, _ = run_solo_gen_df2_chain(
                exe, model, df2_dir, solo_prompt, 32, env_slope, batch=4, kv_flag=kv_flag
            )
            assert got_slope == solo_base, (
                f"Solo DF2 dcut min_slope={slope} mismatch:\n  got : {got_slope}\n  base: {solo_base}"
            )

        # 8) Generic Metal 4-Way Mini-Tree E2E (STRATA_POLY_BATCH_DF2=1 + STRATA_POLY_BATCH_MINI_TREE=1)
        #    Exercises generic q4_gdn_decode_fused_ro_seqs_tree + q4_ple_conv_res_ro_seqs_tree +
        #    q4_attend_seqs_256_qsa_metal across dense -> sparse QSA boundary on FP16, Q8_0, and NVFP4 KV!
        for kv_fmt in ("fp16", "q8_0", "nvfp4"):
            mt_base = [
                run_single_baseline(exe, tree256_model, p, 24, kv_flag=kv_flag, extra_args=("--kv", kv_fmt))
                for p in shared_prompts
            ]
            env_mt = {
                "STRATA_POLY_BATCH_DF2": "1",
                "STRATA_POLY_BATCH_MINI_TREE": "1",
                "STRATA_POLY_BATCH_MINI_TREE_M": "5",
                "STRATA_POLY_BATCH_MINI_TREE_WIDTH": "2",
            }
            got_mt = run_shared_prefix_batch(
                exe,
                tree256_model,
                df2_dir,
                shared_prompts,
                24,
                env_mt,
                expect_active=True,
                kv_flag=kv_flag,
                extra_args=("--kv", kv_fmt),
                expect_mini_tree=True,
            )
            for i in range(4):
                assert got_mt[i] == mt_base[i], (
                    f"4-way Mini-Tree ({kv_fmt}) mismatch slot {i}:\n  got : {got_mt[i]}\n  base: {mt_base[i]}"
                )

        # 9) Uniform-QSA Metal KV CoW positive hit (--kv q8_0 & --kv nvfp4 -> kv_cow_hit=1)
        #    vs --kv fp16 fail-closed (kv_cow_hit=0), plus STRATA_METAL_BATCH_NVFP4=0 rollback parity
        for kv_fmt, expect_hit in (("q8_0", 1), ("nvfp4", 1), ("fp16", 0)):
            cow_base = [
                run_single_baseline(
                    exe, tree256_model, bco_prefix + suf, 12, max_ctx=512, prompt_batch=256,
                    kv_flag="--kv-grow", extra_args=("--kv", kv_fmt, "--metal-optimize", "--metal-memory", "balanced"),
                )
                for suf in bco_sufs
            ]
            got_cow1, tr1 = run_kv_cow_uniform_qsa_case(exe, tree256_model, kv_fmt, "1", bco_prefix, bco_sufs, 12)
            got_cow0, tr0 = run_kv_cow_uniform_qsa_case(exe, tree256_model, kv_fmt, "0", bco_prefix, bco_sufs, 12)
            for i in range(4):
                assert got_cow1[i] == got_cow0[i] == cow_base[i], (
                    f"Uniform-QSA KV CoW ({kv_fmt}) mismatch slot {i}:\n"
                    f"  cow1: {got_cow1[i]}\n  cow0: {got_cow0[i]}\n  base: {cow_base[i]}"
                )
            pins1 = [t for t in tr1 if t.get("kind") == "pin_restore"]
            pins0 = [t for t in tr0 if t.get("kind") == "pin_restore"]
            assert pins1 and pins0, f"Expected pin_restore TTRACE for {kv_fmt}: {tr1}"
            assert all(t.get("kv_cow_hit") == 0 for t in pins0), f"KV_COW=0 must never hit: {pins0}"
            if expect_hit:
                assert any(t.get("kv_cow_hit") == 1 for t in pins1), (
                    f"Expected kv_cow_hit=1 for --kv {kv_fmt} with STRATA_METAL_KV_COW=1, got {pins1}"
                )
            else:
                assert all(t.get("kv_cow_hit") == 0 for t in pins1), (
                    f"--kv {kv_fmt} MUST fail closed (kv_cow_hit=0), got {pins1}"
                )
            if kv_fmt == "nvfp4":
                got_rb, tr_rb = run_kv_cow_uniform_qsa_case(
                    exe, tree256_model, kv_fmt, "1", bco_prefix, bco_sufs, 12,
                    extra_env={"STRATA_METAL_BATCH_NVFP4": "0"},
                )
                for i in range(4):
                    assert got_rb[i] == cow_base[i], (
                        f"NVFP4 KV CoW STRATA_METAL_BATCH_NVFP4=0 rollback mismatch slot {i}:\n"
                        f"  got : {got_rb[i]}\n  base: {cow_base[i]}"
                    )
                pins_rb = [t for t in tr_rb if t.get("kind") == "pin_restore"]
                assert any(t.get("kv_cow_hit") == 1 for t in pins_rb), (
                    f"Expected kv_cow_hit=1 under STRATA_METAL_BATCH_NVFP4=0 rollback, got {pins_rb}"
                )

        # 10) Regression C1: STRATA_POLY_COMPACT_IDX_SAVE=1 STRATA_METAL_QSA_IDX_FP16=0 park -> overwrite
        #     GPU KV/idx_pool -> restore at exact pos=96 (pos % idx_block == 0) must restore tail block b_last!
        c1_a = [((i * 29 + 7) % 240) + 1 for i in range(97)]
        c1_b = [((i * 43 + 13) % 240) + 1 for i in range(120)]
        c1_a_cont = c1_a[:96] + [((i * 17 + 3) % 240) + 1 for i in range(12)]
        c1_base = run_single_baseline(
            exe, tree256_model, c1_a_cont, 16, max_ctx=512, prompt_batch=256,
            kv_flag=kv_flag, env_overrides={"STRATA_METAL_QSA_IDX_FP16": "0"},
        )
        c1_got, c1_traces = run_compact_idx_park_restore_case(
            exe, tree256_model, c1_a, c1_b, c1_a_cont, 16, kv_flag
        )
        assert any(t.get("kind") == "pin_restore" and t.get("reused") == 96 for t in c1_traces), (
            f"C1 compact idx restore must resume from parked pos=96: {c1_traces}"
        )
        assert c1_got == c1_base, (
            f"C1 STRATA_POLY_COMPACT_IDX_SAVE=1 park/restore mismatch at pos%idx_block==0:\n"
            f"  got : {c1_got}\n  base: {c1_base}"
        )

        # 11) Regression C2: STRATA_POLY_PACK_HEAD_BATCH=1 STRATA_POLY_PACK_QSA_PAR=1 with max_blocks>=64
        #     and rows>=32 (hits 2-stage qsa_mpp_k_store()) under BOTH STRATA_METAL_QSA_IDX_FP16=0 and KV_COW=1!
        c2_prefix = [((i * 31 + 17) % 240) + 1 for i in range(256)]   # 64 QSA blocks of idx_block=4
        c2_sufs = [
            [((i * 17 + 9 + s * 13) % 240) + 1 for i in range(36 + s * 2)]
            for s in range(4)
        ]
        for label, cow_v, idx16_v in (("fp32_idx_mpp", "0", "0"), ("cow_2seg_mpp", "1", "1")):
            c2_env = {
                "STRATA_POLY_PACK_HEAD_BATCH": "1",
                "STRATA_POLY_PACK_QSA_PAR": "1",
                "STRATA_METAL_QSA_IDX_FP16": idx16_v,
            }
            c2_base = [
                run_single_baseline(
                    exe, tree256_model, c2_prefix + suf, 10, max_ctx=512, prompt_batch=256,
                    kv_flag="--kv-grow",
                    extra_args=("--kv", "q8_0", "--metal-optimize", "--metal-memory", "balanced"),
                    env_overrides={"STRATA_METAL_QSA_IDX_FP16": idx16_v},
                )
                for suf in c2_sufs
            ]
            c2_got, c2_tr = run_kv_cow_uniform_qsa_case(
                exe, tree256_model, "q8_0", cow_v, c2_prefix, c2_sufs, 10, max_ctx=512, extra_env=c2_env
            )
            for i in range(4):
                assert c2_got[i] == c2_base[i], (
                    f"C2 PACK_QSA_PAR ({label}) mismatch slot {i}:\n  got : {c2_got[i]}\n  base: {c2_base[i]}"
                )
            if cow_v == "1":
                assert any(t.get("kind") == "pin_restore" and t.get("kv_cow_hit") == 1 for t in c2_tr), (
                    f"C2 cow_2seg_mpp expected kv_cow_hit=1: {c2_tr}"
                )

    print(
        f"batch_df2_e2e_test ({kv_flag}): ALL PASSED (4x shared-prefix, staggered 1->4->reuse->1, "
        "prefill-pause M=1 -> batch_df2 resume, adaptive budget waterfill ON/OFF, BCO warm taps + "
        "fused step(B=4) + PACK_QSA_PAR + COPY_SEQ_BATCH ON/OFF, SOLO_DF2_CHAIN ON/OFF, "
        "4-way generic Metal Mini-Tree FP16/Q8_0/NVFP4, uniform-QSA KV CoW Q8_0/NVFP4 hit & FP16 fail-closed, "
        "COMPACT_IDX_SAVE park/restore at pos%idx_block==0, PACK_QSA_PAR MPP FP32/CoW parity, "
        "and default-OFF / BATCH_DF2=0 rollback)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
