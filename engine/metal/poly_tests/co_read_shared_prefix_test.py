"""End-to-end Metal GPU test for shared-prefix BCO coalescing & Metal KV CoW safety:
- Engine::CoRead::start_pos > 0 + main.cpp shared-prefix BCO fork + BCOK/reused accounting
- Opt-in toggles (STRATA_COALESCE_SHARED_PREFIX, STRATA_POLY_BCO_FUSE_FIRST_STEP,
  STRATA_POLY_PACK_HEAD_BATCH, STRATA_POLY_PACK_QSA_PAR, STRATA_METAL_COPY_SEQ_BATCH,
  STRATA_POLY_RADIX_TAIL_MARK, STRATA_POLY_PREFIX_ZERO_COPY)
- Mid-read cancel safety
- Default-OFF & explicit =0 rollback checks
- --kv nvfp4 + STRATA_METAL_KV_COW=1 active CoW parity check (including dense & MTP draft layers)
- --kv fp16 + STRATA_METAL_KV_COW=1 fail-closed parity check
"""
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading

exe, model = sys.argv[1:3]
extra = sys.argv[3:] or ["--no-draft"]

# Synthetic token sequences within tiny-qwen4exp vocab_size=256 (avoiding 0).
# Total prompt len = 200; 4x full prompts = 800 > max_context(512) >= max_read(),
# while 4x uncached suffixes (4 * 40 = 160) easily fit in ONE Engine::read() pass!
PREFIX = [((i * 37 + 11) % 240) + 1 for i in range(160)]
ACK = [((i * 19 + 5) % 240) + 1 for i in range(12)]
SUFS = [
    [((i * 13 + 3 + s * 7) % 240) + 1 for i in range(38 + s * 2)]
    for s in range(4)
]
PROMPTS = [PREFIX + suf for suf in SUFS]
PRIME = PREFIX + ACK
INDEP = [((i * 29 + 9) % 240) + 1 for i in range(44)]
MAX_NEW = 12

PR1_CLEAN_KEYS = (
    "STRATA_COALESCE_SHARED_PREFIX",
    "STRATA_POLY_BCO_FUSE_FIRST_STEP",
    "STRATA_POLY_PACK_HEAD_BATCH",
    "STRATA_POLY_PACK_QSA_PAR",
    "STRATA_METAL_COPY_SEQ_BATCH",
    "STRATA_POLY_RADIX_TAIL_MARK",
    "STRATA_POLY_PREFIX_ZERO_COPY",
    "STRATA_METAL_BATCH_NVFP4",
    "STRATA_METAL_KV_COW",
    "STRATA_TRACE_EVENTS",
)


def fmt(ids):
    return ",".join(str(t) for t in ids)


def start_proc(extra_env=None, batch=4, max_ctx=512, prompt_batch=32, cli_override=None):
    env = {k: v for k, v in os.environ.items() if k not in PR1_CLEAN_KEYS}
    env["STRATA_FREEZE_EXPERTS"] = "1"
    if extra_env:
        env.update(extra_env)
    args_src = list(extra) if cli_override is None else list(cli_override)
    use_kv_grow = "--kv-grow" in args_src
    engine_extra = [a for a in args_src if a not in ("--kv-grow", "--kv-whole")]
    cmd = [
        exe, "--model", model, "--serve",
        "--max-context", str(max_ctx),
        "--prompt-batch", str(prompt_batch),
        "--threads", "2",
        "--batch", str(batch),
        *([] if use_kv_grow else ["--kv-whole"]),
        "--cpu-share", "0",
        "--conversation-cache-mib", "64",
        "--conversation-cache-min-free-mib", "0",
        "--shared-prefix-mib", "64",
        "--radix-prefix",
        *engine_extra,
    ]
    log = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
        text=True, bufsize=1, env=env,
    )
    lines = queue.Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    return proc, lines, log


def parse_info(info_line):
    out = {}
    for kv in info_line.split()[1:]:
        k, _, v = kv.partition("=")
        out[k] = int(v) if v.lstrip("-").isdigit() else v
    return out


def read_until(lines, pred, timeout=60):
    buf = []
    while True:
        line = lines.get(timeout=timeout)
        assert line is not None, f"engine ended early; saw {buf}"
        assert not line.startswith("ERR"), f"unexpected ERR: {line}; saw {buf}"
        assert not line.startswith("SERR"), f"unexpected SERR: {line}; saw {buf}"
        buf.append(line)
        if pred(line):
            return buf


def solo_tokens(prompt_ids, max_new=MAX_NEW, prompt_batch=32, cli_override=None):
    proc, lines, log = start_proc(batch=0, prompt_batch=prompt_batch, cli_override=cli_override)
    try:
        read_until(lines, lambda l: l.startswith("READY "))
        proc.stdin.write(f"GEN {max_new} temperature=0 {fmt(prompt_ids)}\n")
        proc.stdin.flush()
        out = read_until(lines, lambda l: l.startswith("DONE "))
        toks = [int(l.split()[1]) for l in out if l.startswith("T ")]
        assert len(toks) == max_new, (len(toks), out)
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
        return toks
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def prime_prefix(proc, lines):
    proc.stdin.write(f"GEN 1 temperature=0 prefix_at={len(PREFIX)} {fmt(PRIME)}\n")
    proc.stdin.flush()
    read_until(lines, lambda l: l.startswith("DONE "))


def test_shared_prefix_bco_4way(expected, prompt_batch=32, extra_env=None):
    env = {"STRATA_COALESCE_SHARED_PREFIX": "1"}
    if extra_env:
        env.update(extra_env)
    proc, lines, log = start_proc(extra_env=env, batch=4, prompt_batch=prompt_batch)
    try:
        ready = read_until(lines, lambda l: l.startswith("READY "))
        info = parse_info([l for l in ready if l.startswith("INFO ")][0])
        assert info.get("co_read") == 1, f"expected co_read=1 in INFO: {info}"
        assert info.get("radix_prefix") == 1, info
        assert info.get("shared_prefix_mib") == 64, info

        prime_prefix(proc, lines)

        # Send 3 BCO followers + lead BGEN 0 together; 4x200=800 > max_read(512), so all 3 followers
        # ONLY fit if shared-prefix fork (start_pos=160) runs!
        proc.stdin.write(
            f"BCO 1 {fmt(PROMPTS[1])}\n"
            f"BCO 2 {fmt(PROMPTS[2])}\n"
            f"BCO 3 {fmt(PROMPTS[3])}\n"
            f"BGEN 0 {MAX_NEW} temperature=0 {fmt(PROMPTS[0])}\n"
        )
        proc.stdin.flush()

        adm_tok = {}
        slot_bts = {0: [], 1: [], 2: [], 3: []}
        bdone = {}
        bcoks = {}
        lead_resume = None
        last_t = None
        while len(bcoks) < 3 or 0 not in adm_tok:
            line = lines.get(timeout=60)
            assert line is not None, f"ended before 3 BCOKs + BADM 0; got bcoks={bcoks}, adm={adm_tok}"
            assert not line.startswith("ERR"), line
            f = line.split()
            if f[0] == "RESUME":
                lead_resume = int(f[1])
            elif f[0] == "T":
                last_t = int(f[1])
            elif f[0] == "BADM":
                assert f[1] == "0" and f[2] == "1", line
                assert bcoks == {1: len(PROMPTS[1]), 2: len(PROMPTS[2]), 3: len(PROMPTS[3])}, (
                    f"all 3 BCOKs must arrive BEFORE BADM 0; got {bcoks}"
                )
                adm_tok[0] = last_t
                last_t = None
            elif f[0] == "BCOK":
                assert 0 not in adm_tok, f"BCOK arrived AFTER BADM 0: {line}"
                bcoks[int(f[1])] = int(f[2])
            elif f[0] == "BT":
                slot_bts[int(f[1])].append(int(f[2]))
            elif f[0] == "BDONE":
                bdone[int(f[1])] = f

        assert lead_resume == len(PREFIX), f"lead should resume at {len(PREFIX)}, got {lead_resume}"
        assert bcoks == {1: len(PROMPTS[1]), 2: len(PROMPTS[2]), 3: len(PROMPTS[3])}, bcoks

        # Now send follower BGENs 1..3 (ahead fast path) and verify accurate reused/read reporting + parity.
        follower_resumes = {}
        follower_dones = {}
        for s in (1, 2, 3):
            proc.stdin.write(f"BGEN {s} {MAX_NEW} temperature=0 {fmt(PROMPTS[s])}\n")
            proc.stdin.flush()
            cur_res = None
            cur_done = None
            while True:
                line = lines.get(timeout=60)
                assert line is not None, f"ended during BGEN {s}"
                assert not line.startswith("ERR"), line
                f = line.split()
                if f[0] == "RESUME":
                    cur_res = int(f[1])
                elif f[0] == "T":
                    last_t = int(f[1])
                elif f[0] == "DONE":
                    cur_done = f
                elif f[0] == "BADM":
                    assert int(f[1]) == s and f[2] == "1", line
                    adm_tok[s] = last_t
                    last_t = None
                    break
                elif f[0] == "BT":
                    slot_bts[int(f[1])].append(int(f[2]))
                elif f[0] == "BDONE":
                    bdone[int(f[1])] = f
            follower_resumes[s] = cur_res
            follower_dones[s] = cur_done

        while len(bdone) < 4:
            line = lines.get(timeout=60)
            assert line is not None, f"ended waiting for BDONE; got {bdone}"
            assert not line.startswith("ERR"), line
            f = line.split()
            if f[0] == "BT":
                slot_bts[int(f[1])].append(int(f[2]))
            elif f[0] == "BDONE":
                bdone[int(f[1])] = f

        for s in (1, 2, 3):
            assert follower_resumes[s] == len(PREFIX), (
                f"slot {s} must report reused={len(PREFIX)} (not 0 or full len), got {follower_resumes[s]}"
            )
            assert int(follower_dones[s][8]) == len(PREFIX), follower_dones[s]
            assert int(follower_dones[s][14]) == len(SUFS[s]), (
                f"slot {s} prompt_read expected {len(SUFS[s])}, got {follower_dones[s][14]}"
            )

        for s in range(4):
            got = [adm_tok[s]] + slot_bts[s]
            assert got == expected[s], (
                f"slot {s} greedy parity mismatch:\n  got ={got}\n  want={expected[s]}"
            )

        # Also test mixed shared-prefix + independent BCO in one pass!
        prime_prefix(proc, lines)
        proc.stdin.write(
            f"BCO 1 {fmt(PROMPTS[1])}\n"
            f"BCO 2 {fmt(INDEP)}\n"
            f"BGEN 0 {MAX_NEW} temperature=0 {fmt(PROMPTS[0])}\n"
        )
        proc.stdin.flush()
        mixed_bcoks = {}
        adm_mix = {}
        bts_mix = {0: [], 1: [], 2: []}
        bd_mix = {}
        while len(mixed_bcoks) < 2 or 0 not in adm_mix:
            line = lines.get(timeout=60)
            assert line is not None and not line.startswith("ERR"), line
            f = line.split()
            if f[0] == "T":
                last_t = int(f[1])
            elif f[0] == "BADM":
                assert mixed_bcoks == {1: len(PROMPTS[1]), 2: len(INDEP)}, (
                    f"both mixed BCOKs must arrive BEFORE BADM 0; got {mixed_bcoks}"
                )
                adm_mix[int(f[1])] = last_t
                last_t = None
            elif f[0] == "BCOK":
                assert 0 not in adm_mix, f"mixed BCOK arrived AFTER BADM 0: {line}"
                mixed_bcoks[int(f[1])] = int(f[2])
            elif f[0] == "BT":
                bts_mix[int(f[1])].append(int(f[2]))
            elif f[0] == "BDONE":
                bd_mix[int(f[1])] = f
        assert mixed_bcoks == {1: len(PROMPTS[1]), 2: len(INDEP)}, mixed_bcoks
        mix_resumes = {}
        for s, pr in ((1, PROMPTS[1]), (2, INDEP)):
            proc.stdin.write(f"BGEN {s} {MAX_NEW} temperature=0 {fmt(pr)}\n")
            proc.stdin.flush()
            while True:
                line = lines.get(timeout=60)
                assert line is not None and not line.startswith("ERR"), line
                f = line.split()
                if f[0] == "RESUME":
                    mix_resumes[s] = int(f[1])
                elif f[0] == "T":
                    last_t = int(f[1])
                elif f[0] == "BADM":
                    adm_mix[s] = last_t
                    last_t = None
                    break
                elif f[0] == "BT":
                    bts_mix[int(f[1])].append(int(f[2]))
                elif f[0] == "BDONE":
                    bd_mix[int(f[1])] = f
        while len(bd_mix) < 3:
            line = lines.get(timeout=60)
            assert line is not None and not line.startswith("ERR"), line
            f = line.split()
            if f[0] == "BT":
                bts_mix[int(f[1])].append(int(f[2]))
            elif f[0] == "BDONE":
                bd_mix[int(f[1])] = f
        assert mix_resumes[1] == len(PREFIX), mix_resumes
        assert mix_resumes[2] == len(INDEP), mix_resumes
        assert [adm_mix[0]] + bts_mix[0] == expected[0]
        assert [adm_mix[1]] + bts_mix[1] == expected[1]
        assert [adm_mix[2]] + bts_mix[2] == expected["indep"]

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def test_mid_read_cancel_cleans_co_slots(expected):
    proc, lines, log = start_proc(extra_env={"STRATA_COALESCE_SHARED_PREFIX": "1"}, batch=4)
    try:
        read_until(lines, lambda l: l.startswith("READY "))
        prime_prefix(proc, lines)

        proc.stdin.write(
            f"BCO 1 {fmt(PROMPTS[1])}\n"
            f"BCO 2 {fmt(PROMPTS[2])}\n"
            f"BGEN 0 {MAX_NEW} temperature=0 {fmt(PROMPTS[0])}\n"
            f"STOP\n"
        )
        proc.stdin.flush()
        adm = read_until(lines, lambda l: l.startswith("BADM 0 "))
        if adm[-1] == "BADM 0 1":
            proc.stdin.write("BSTOP 0\n")
            proc.stdin.flush()
            read_until(lines, lambda l: l.startswith("BDONE 0 "))

        proc.stdin.write(f"BGEN 1 {MAX_NEW} temperature=0 {fmt(PROMPTS[1])}\n")
        proc.stdin.flush()
        buf1 = read_until(lines, lambda l: l.startswith("BADM 1 "))
        first1 = [int(l.split()[1]) for l in buf1 if l.startswith("T ")]
        assert len(first1) == 1, buf1
        bts1 = [int(l.split()[2]) for l in buf1 if l.startswith("BT 1 ")]
        if buf1[-1] == "BADM 1 1":
            rest1 = read_until(lines, lambda l: l.startswith("BDONE 1 "))
            bts1 += [int(l.split()[2]) for l in rest1 if l.startswith("BT 1 ")]
        got1 = first1 + bts1
        assert got1 == expected[1], f"post-cancel slot 1 mismatch: got={got1} want={expected[1]}"

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def test_rollback_env_disables_shared_prefix_fork(expected, extra_env):
    """Verify both default-OFF (unset) and explicit STRATA_COALESCE_SHARED_PREFIX=0 keep legacy BCO behavior."""
    proc, lines, log = start_proc(extra_env=extra_env, batch=4)
    try:
        read_until(lines, lambda l: l.startswith("READY "))
        prime_prefix(proc, lines)

        # Legacy BCO uses full prompt len=200 (200+199=399 <= 512, 399+201=600 > 512), so slots 2 & 3 do NOT
        # get BCOK and slot 1 runs start_pos=0 (RESUME == len(PROMPTS[1])).
        proc.stdin.write(
            f"BCO 1 {fmt(PROMPTS[1])}\n"
            f"BCO 2 {fmt(PROMPTS[2])}\n"
            f"BCO 3 {fmt(PROMPTS[3])}\n"
            f"BGEN 0 {MAX_NEW} temperature=0 {fmt(PROMPTS[0])}\n"
        )
        proc.stdin.flush()
        adm0 = read_until(lines, lambda l: l.startswith("BADM 0 "))
        first0 = [int(l.split()[1]) for l in adm0 if l.startswith("T ")]
        bts0 = [int(l.split()[2]) for l in adm0 if l.startswith("BT 0 ")]
        bcoks0 = [int(l.split()[1]) for l in adm0 if l.startswith("BCOK ")]
        assert bcoks0 == [1], f"expected only slot 1 BCOK before BADM 0 under rollback/default-OFF, got {bcoks0}"
        proc.stdin.write(f"BGEN 1 {MAX_NEW} temperature=0 {fmt(PROMPTS[1])}\n")
        proc.stdin.flush()
        adm1 = read_until(lines, lambda l: l.startswith("BADM 1 "))
        bcoks = [int(l.split()[1]) for l in adm0 + adm1 if l.startswith("BCOK ")]
        assert 2 not in bcoks and 3 not in bcoks, f"rollback must not fork slots 2/3 past max_read: {bcoks}"
        res1 = [int(l.split()[1]) for l in adm1 if l.startswith("RESUME ")]
        assert res1 == [len(PROMPTS[1])], f"rollback slot 1 must use legacy start_pos=0 BCO RESUME: {res1}"
        first1 = [int(l.split()[1]) for l in adm1 if l.startswith("T ")]
        bts0 += [int(l.split()[2]) for l in adm1 if l.startswith("BT 0 ")]
        bts1 = [int(l.split()[2]) for l in adm1 if l.startswith("BT 1 ")]
        bd = {}
        for l in adm0 + adm1:
            if l.startswith("BDONE "):
                bd[int(l.split()[1])] = l
        while len(bd) < 2:
            line = lines.get(timeout=60)
            assert line is not None and not line.startswith("ERR"), line
            f = line.split()
            if f[0] == "BT":
                (bts0 if int(f[1]) == 0 else bts1).append(int(f[2]))
            elif f[0] == "BDONE":
                bd[int(f[1])] = line
        assert first0 + bts0 == expected[0]
        assert first1 + bts1 == expected[1]

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def test_bco_fuse_lead_max_new_1(expected):
    """Edge case: fused BCO step(B=4) when leader requests max_new=1 (BADM 0 0)."""
    proc, lines, log = start_proc(
        extra_env={
            "STRATA_COALESCE_SHARED_PREFIX": "1",
            "STRATA_POLY_BCO_FUSE_FIRST_STEP": "1",
        },
        batch=4,
        prompt_batch=256,
    )
    try:
        read_until(lines, lambda l: l.startswith("READY "))
        prime_prefix(proc, lines)

        proc.stdin.write(
            f"BCO 1 {fmt(PROMPTS[1])}\n"
            f"BCO 2 {fmt(PROMPTS[2])}\n"
            f"BCO 3 {fmt(PROMPTS[3])}\n"
            f"BGEN 0 1 temperature=0 {fmt(PROMPTS[0])}\n"
        )
        proc.stdin.flush()

        bcoks = {}
        lead_first = None
        badm0_act = None
        last_t = None
        while badm0_act is None:
            line = lines.get(timeout=60)
            assert line is not None and not line.startswith("ERR"), line
            f = line.split()
            if f[0] == "T":
                last_t = int(f[1])
            elif f[0] == "BCOK":
                bcoks[int(f[1])] = int(f[2])
            elif f[0] == "BADM" and f[1] == "0":
                assert bcoks == {1: len(PROMPTS[1]), 2: len(PROMPTS[2]), 3: len(PROMPTS[3])}, bcoks
                lead_first = last_t
                badm0_act = int(f[2])
                last_t = None
        assert badm0_act == 0, f"max_new=1 leader must emit BADM 0 0, got BADM 0 {badm0_act}"
        assert lead_first == expected[0][0], (lead_first, expected[0][0])

        adm_tok = {}
        slot_bts = {1: [], 2: [], 3: []}
        bdone = {}
        for s in (1, 2, 3):
            proc.stdin.write(f"BGEN {s} {MAX_NEW} temperature=0 {fmt(PROMPTS[s])}\n")
            proc.stdin.flush()
            while True:
                line = lines.get(timeout=60)
                assert line is not None and not line.startswith("ERR"), line
                f = line.split()
                if f[0] == "T":
                    last_t = int(f[1])
                elif f[0] == "BADM":
                    assert int(f[1]) == s and f[2] == "1", line
                    adm_tok[s] = last_t
                    last_t = None
                    break
                elif f[0] == "BT":
                    slot_bts[int(f[1])].append(int(f[2]))
                elif f[0] == "BDONE":
                    bdone[int(f[1])] = f
        while len(bdone) < 3:
            line = lines.get(timeout=60)
            assert line is not None and not line.startswith("ERR"), line
            f = line.split()
            if f[0] == "BT":
                slot_bts[int(f[1])].append(int(f[2]))
            elif f[0] == "BDONE":
                bdone[int(f[1])] = f
        for s in (1, 2, 3):
            got = [adm_tok[s]] + slot_bts[s]
            assert got == expected[s], f"max_new=1 follower {s} mismatch: got={got} want={expected[s]}"

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


def test_nvfp4_kv_cow_and_fp16_fail_closed():
    """Verify --kv nvfp4 + STRATA_METAL_KV_COW=1 actively hits (kv_cow_hit=1) across QSA + dense/MTP layers
    with bit-exact parity vs =0 and solo, while --kv fp16 fails closed (kv_cow_hit=0)."""
    # Use a suffix > 128 tokens past prefix_at + --conversation-cache-min-tokens 32 so branch_kv_cow(len(PREFIX))
    # actually runs on the 512-ctx synthetic model (default park_min is 1024).
    cow_prime = PREFIX + [((i * 19 + 5) % 240) + 1 for i in range(140)]

    def run_kv_fmt(kv_fmt, cow_val):
        cli = list(extra) + [
            "--kv", kv_fmt, "--kv-grow", "--metal-optimize", "--metal-memory", "balanced",
            "--conversation-cache-min-tokens", "32",
        ]
        proc, lines, log = start_proc(
            extra_env={
                "STRATA_COALESCE_SHARED_PREFIX": "1",
                "STRATA_METAL_KV_COW": cow_val,
                "STRATA_TRACE_EVENTS": "1",
            },
            batch=4,
            prompt_batch=256,
            cli_override=cli,
        )
        try:
            read_until(lines, lambda l: l.startswith("READY "))
            proc.stdin.write(f"GEN 1 temperature=0 prefix_at={len(PREFIX)} {fmt(cow_prime)}\n")
            proc.stdin.flush()
            read_until(lines, lambda l: l.startswith("DONE "))
            proc.stdin.write(
                f"BCO 1 {fmt(PROMPTS[1])}\n"
                f"BCO 2 {fmt(PROMPTS[2])}\n"
                f"BCO 3 {fmt(PROMPTS[3])}\n"
                f"BGEN 0 {MAX_NEW} temperature=0 {fmt(PROMPTS[0])}\n"
            )
            proc.stdin.flush()

            ttraces = []
            adm_tok = {}
            slot_bts = {0: [], 1: [], 2: [], 3: []}
            bdone = {}
            bcoks = {}
            last_t = None
            while len(bcoks) < 3 or 0 not in adm_tok:
                line = lines.get(timeout=60)
                assert line is not None and not line.startswith("ERR") and not line.startswith("SERR"), line
                if line.startswith("TTRACE "):
                    ttraces.append(json.loads(line[len("TTRACE "):]))
                    continue
                f = line.split()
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
                    bdone[int(f[1])] = f

            for s in (1, 2, 3):
                proc.stdin.write(f"BGEN {s} {MAX_NEW} temperature=0 {fmt(PROMPTS[s])}\n")
                proc.stdin.flush()
                while True:
                    line = lines.get(timeout=60)
                    assert line is not None and not line.startswith("ERR") and not line.startswith("SERR"), line
                    if line.startswith("TTRACE "):
                        ttraces.append(json.loads(line[len("TTRACE "):]))
                        continue
                    f = line.split()
                    if f[0] == "T":
                        last_t = int(f[1])
                    elif f[0] == "BADM":
                        adm_tok[int(f[1])] = last_t
                        last_t = None
                        break
                    elif f[0] == "BT":
                        slot_bts[int(f[1])].append(int(f[2]))
                    elif f[0] == "BDONE":
                        bdone[int(f[1])] = f

            while len(bdone) < 4:
                line = lines.get(timeout=60)
                assert line is not None and not line.startswith("ERR") and not line.startswith("SERR"), line
                if line.startswith("TTRACE "):
                    ttraces.append(json.loads(line[len("TTRACE "):]))
                    continue
                f = line.split()
                if f[0] == "BT":
                    slot_bts[int(f[1])].append(int(f[2]))
                elif f[0] == "BDONE":
                    bdone[int(f[1])] = f

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            assert proc.wait(timeout=30) == 0
            return {s: [adm_tok[s]] + slot_bts[s] for s in range(4)}, ttraces
        except Exception:
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.close()

    nvfp4_cli = list(extra) + ["--kv", "nvfp4", "--kv-grow", "--metal-optimize", "--metal-memory", "balanced"]
    solo_nv = {s: solo_tokens(PROMPTS[s], prompt_batch=256, cli_override=nvfp4_cli) for s in range(4)}
    got_on, traces_on = run_kv_fmt("nvfp4", "1")
    got_off, traces_off = run_kv_fmt("nvfp4", "0")
    for s in range(4):
        assert got_on[s] == got_off[s] == solo_nv[s], (
            f"--kv nvfp4 KV_COW=1 mismatch slot {s}:\n  cow1={got_on[s]}\n  cow0={got_off[s]}\n  solo={solo_nv[s]}"
        )
    pin_traces_on = [t for t in traces_on if t.get("kind") == "pin_restore"]
    pin_traces_off = [t for t in traces_off if t.get("kind") == "pin_restore"]
    assert pin_traces_on and pin_traces_off, f"expected pin_restore TTRACE under --kv nvfp4, got {traces_on}"
    assert any(t.get("kv_cow_hit") == 1 for t in pin_traces_on), (
        f"--kv nvfp4 + STRATA_METAL_KV_COW=1 expected kv_cow_hit=1, got {pin_traces_on}"
    )
    assert all(t.get("kv_cow_hit") == 0 for t in pin_traces_off), (
        f"--kv nvfp4 + STRATA_METAL_KV_COW=0 must never hit, got {pin_traces_off}"
    )

    fp16_on, fp16_tr_on = run_kv_fmt("fp16", "1")
    fp16_off, _ = run_kv_fmt("fp16", "0")
    for s in range(4):
        assert fp16_on[s] == fp16_off[s], (
            f"--kv fp16 KV_COW=1 mismatch slot {s}:\n  cow1={fp16_on[s]}\n  cow0={fp16_off[s]}"
        )
    fp16_pins = [t for t in fp16_tr_on if t.get("kind") == "pin_restore"]
    assert fp16_pins, f"expected pin_restore TTRACE under --kv fp16, got {fp16_tr_on}"
    assert all(t.get("kv_cow_hit") == 0 for t in fp16_pins), (
        f"--kv fp16 MUST fail closed (kv_cow_hit=0), got {fp16_pins}"
    )


def test_nvfp4_shared_prefix_ge256_kv_cow():
    """Regression for #958: real --serve traffic with prefix_at >= auto_prefix_min (256) and
    --shared-prefix-mib 64 must capture a Metal 2-segment KV CoW slab non-destructively on Turn 1
    (keeping Turn 1 multi-token decode exact and cur().rows empty), hit kv_cow_hit=1 specifically
    on Turn 2 BGEN 0, and restore cleanly via from_pinned() on Turn 3 after Turn 1 eviction."""
    pfx_256 = [((i * 37 + 11) % 240) + 1 for i in range(256)]
    prime_256 = pfx_256 + [((i * 19 + 5) % 240) + 1 for i in range(140)]
    sufs_256 = [[((i * 13 + 3 + s * 7) % 240) + 1 for i in range(38 + s * 2)] for s in range(4)]
    prompts_256 = [pfx_256 + suf for suf in sufs_256]
    prime_max_new = 8
    evict_prompts = [
        [((i * 23 + 7 + k * 11) % 240) + 1 for i in range(44)]
        for k in range(3)
    ]

    def run_case(cow_val):
        cli = list(extra) + [
            "--kv", "nvfp4", "--kv-grow", "--metal-optimize", "--metal-memory", "balanced",
            "--conversation-cache-min-tokens", "32",
            "--conversation-cache-slots", "2",
        ]
        proc, lines, log = start_proc(
            extra_env={
                "STRATA_COALESCE_SHARED_PREFIX": "1",
                "STRATA_METAL_KV_COW": cow_val,
                "STRATA_TRACE_EVENTS": "1",
            },
            batch=4,
            prompt_batch=256,
            cli_override=cli,
        )
        try:
            read_until(lines, lambda l: l.startswith("READY "))
            proc.stdin.write(f"GEN {prime_max_new} temperature=0 prefix_at={len(pfx_256)} {fmt(prime_256)}\n")
            proc.stdin.flush()
            prime_out = read_until(lines, lambda l: l.startswith("DONE "))
            prime_toks = [int(l.split()[1]) for l in prime_out if l.startswith("T ")]
            assert len(prime_toks) == prime_max_new, (len(prime_toks), prime_out)

            proc.stdin.write(
                f"BCO 1 {fmt(prompts_256[1])}\n"
                f"BCO 2 {fmt(prompts_256[2])}\n"
                f"BCO 3 {fmt(prompts_256[3])}\n"
                f"BGEN 0 {MAX_NEW} temperature=0 {fmt(prompts_256[0])}\n"
            )
            proc.stdin.flush()

            bgen0_traces = []
            ttraces = []
            adm_tok = {}
            slot_bts = {0: [], 1: [], 2: [], 3: []}
            bdone = {}
            bcoks = {}
            last_t = None
            while len(bcoks) < 3 or 0 not in adm_tok:
                line = lines.get(timeout=60)
                assert line is not None and not line.startswith("ERR") and not line.startswith("SERR"), line
                if line.startswith("TTRACE "):
                    tr = json.loads(line[len("TTRACE "):])
                    bgen0_traces.append(tr)
                    ttraces.append(tr)
                    continue
                f = line.split()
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
                    bdone[int(f[1])] = f

            for s in (1, 2, 3):
                proc.stdin.write(f"BGEN {s} {MAX_NEW} temperature=0 {fmt(prompts_256[s])}\n")
                proc.stdin.flush()
                while True:
                    line = lines.get(timeout=60)
                    assert line is not None and not line.startswith("ERR") and not line.startswith("SERR"), line
                    if line.startswith("TTRACE "):
                        ttraces.append(json.loads(line[len("TTRACE "):]))
                        continue
                    f = line.split()
                    if f[0] == "T":
                        last_t = int(f[1])
                    elif f[0] == "BADM":
                        adm_tok[int(f[1])] = last_t
                        last_t = None
                        break
                    elif f[0] == "BT":
                        slot_bts[int(f[1])].append(int(f[2]))
                    elif f[0] == "BDONE":
                        bdone[int(f[1])] = f

            while len(bdone) < 4:
                line = lines.get(timeout=60)
                assert line is not None and not line.startswith("ERR") and not line.startswith("SERR"), line
                if line.startswith("TTRACE "):
                    ttraces.append(json.loads(line[len("TTRACE "):]))
                    continue
                f = line.split()
                if f[0] == "BT":
                    slot_bts[int(f[1])].append(int(f[2]))
                elif f[0] == "BDONE":
                    bdone[int(f[1])] = f

            # Turn 3: evict Turn 1/2 parked slots (--conversation-cache-slots 2) so auto_prefixes_ is the
            # sole remaining holder, then confirm from_pinned() restores prompts_256[0] cleanly at 256.
            for ep in evict_prompts:
                proc.stdin.write(f"GEN 1 temperature=0 {fmt(ep)}\n")
                proc.stdin.flush()
                read_until(lines, lambda l: l.startswith("DONE "))
            proc.stdin.write(f"GEN {MAX_NEW} temperature=0 {fmt(prompts_256[0])}\n")
            proc.stdin.flush()
            turn3_out = read_until(lines, lambda l: l.startswith("DONE "))
            turn3_resume = [int(l.split()[1]) for l in turn3_out if l.startswith("RESUME ")]
            turn3_toks = [int(l.split()[1]) for l in turn3_out if l.startswith("T ")]
            assert turn3_resume == [len(pfx_256)], (turn3_resume, turn3_out)

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            assert proc.wait(timeout=30) == 0
            return prime_toks, {s: [adm_tok[s]] + slot_bts[s] for s in range(4)}, turn3_toks, bgen0_traces, ttraces
        except Exception:
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.close()

    nvfp4_cli = list(extra) + ["--kv", "nvfp4", "--kv-grow", "--metal-optimize", "--metal-memory", "balanced"]
    solo_nv = {s: solo_tokens(prompts_256[s], prompt_batch=256, cli_override=nvfp4_cli) for s in range(4)}
    prime_on, got_on, t3_on, bgen0_on, traces_on = run_case("1")
    prime_off, got_off, t3_off, bgen0_off, traces_off = run_case("0")
    assert prime_on == prime_off, f"Turn 1 keep-live mismatch: cow1={prime_on} cow0={prime_off}"
    for s in range(4):
        assert got_on[s] == got_off[s] == solo_nv[s], (
            f"--kv nvfp4 prefix_at=256 mismatch slot {s}:\n  cow1={got_on[s]}\n  cow0={got_off[s]}\n  solo={solo_nv[s]}"
        )
    assert t3_on == t3_off == solo_nv[0], (
        f"--kv nvfp4 Turn 3 evicted from_pinned mismatch:\n  cow1={t3_on}\n  cow0={t3_off}\n  solo={solo_nv[0]}"
    )
    bgen0_pins_on = [t for t in bgen0_on if t.get("kind") == "pin_restore"]
    pin_off = [t for t in traces_off if t.get("kind") == "pin_restore"]
    assert bgen0_pins_on and pin_off, f"expected pin_restore TTRACE under prefix_at=256, got {traces_on}"
    assert any(t.get("kv_cow_hit") == 1 for t in bgen0_pins_on), (
        f"--kv nvfp4 prefix_at=256 BGEN 0 expected kv_cow_hit=1, got {bgen0_pins_on}"
    )
    assert all(t.get("kv_cow_hit") == 0 for t in pin_off), (
        f"--kv nvfp4 prefix_at=256 + STRATA_METAL_KV_COW=0 must never hit, got {pin_off}"
    )


expected = {s: solo_tokens(PROMPTS[s]) for s in range(4)}
expected["indep"] = solo_tokens(INDEP)

test_shared_prefix_bco_4way(expected)
# Single-pack multi-call BCO (4 suffixes = 160 tokens <= prompt_batch=256 -> pk.n=4 in 1 pack)
# with all opt-in PR 1 prefill/cache toggles enabled:
expected_256 = {s: solo_tokens(PROMPTS[s], prompt_batch=256) for s in range(4)}
expected_256["indep"] = solo_tokens(INDEP, prompt_batch=256)
test_shared_prefix_bco_4way(
    expected_256,
    prompt_batch=256,
    extra_env={
        "STRATA_POLY_BCO_FUSE_FIRST_STEP": "1",
        "STRATA_POLY_PACK_HEAD_BATCH": "1",
        "STRATA_POLY_PACK_QSA_PAR": "1",
        "STRATA_METAL_COPY_SEQ_BATCH": "1",
        "STRATA_POLY_RADIX_TAIL_MARK": "1",
        "STRATA_POLY_PREFIX_ZERO_COPY": "1",
    },
)
# Explicit rollback checks (=0) for each opt-in toggle:
test_shared_prefix_bco_4way(expected_256, prompt_batch=256, extra_env={"STRATA_POLY_BCO_FUSE_FIRST_STEP": "0"})
test_shared_prefix_bco_4way(expected_256, prompt_batch=256, extra_env={"STRATA_POLY_PACK_QSA_PAR": "0"})
test_shared_prefix_bco_4way(expected, prompt_batch=32, extra_env={"STRATA_METAL_COPY_SEQ_BATCH": "0"})
test_bco_fuse_lead_max_new_1(expected_256)
test_mid_read_cancel_cleans_co_slots(expected)
# Default-OFF (unset) and explicit =0 rollback checks for STRATA_COALESCE_SHARED_PREFIX:
test_rollback_env_disables_shared_prefix_fork(expected, extra_env={})
test_rollback_env_disables_shared_prefix_fork(expected, extra_env={"STRATA_COALESCE_SHARED_PREFIX": "0"})
# Mandatory --kv nvfp4 active CoW + --kv fp16 fail-closed check:
test_nvfp4_kv_cow_and_fp16_fail_closed()
test_nvfp4_shared_prefix_ge256_kv_cow()

print(
    f"co_read_shared_prefix_test ({' '.join(extra)}): 4-way start_pos>0 parity (multi-pack + single-pack), "
    "opt-in toggles & rollbacks, max_new=1 edge, mixed BCO, cancel cleanup, default-OFF check, "
    "--kv nvfp4 active KV CoW, and --kv fp16 KV CoW fail-closed passed"
)
