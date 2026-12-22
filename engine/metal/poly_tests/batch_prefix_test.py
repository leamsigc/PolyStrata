"""End-to-end Metal test for opt-in --batch shallow shared-prefix KV + recurrent state reuse
and strict byte-identical default behavior when --shared-prefix-mib 0.
"""
import os
import queue
import subprocess
import sys
import tempfile
import threading

exe, model = sys.argv[1:3]
extra = sys.argv[3:] or ["--no-draft"]

# Deterministic synthetic token sequences within vocab_size=256 (avoiding 0).
SYS = [((i * 37 + 11) % 250) + 1 for i in range(260)]
SUF_A = [((i * 13 + 3) % 250) + 1 for i in range(20)]
SUF_B = [((i * 17 + 7) % 250) + 1 for i in range(24)]
NOISE = [((i * 29 + 5) % 250) + 1 for i in range(40)]

PROMPT_A = SYS + SUF_A
PROMPT_B = SYS + SUF_B


def fmt(ids):
    return ",".join(str(t) for t in ids)


def start_proc(shared_prefix_mib):
    env = os.environ.copy()
    env["STRATA_FREEZE_EXPERTS"] = "1"
    cmd = [
        exe, "--model", model, "--serve",
        "--max-context", "512",
        "--prompt-batch", "32",
        "--threads", "2",
        "--batch", "2",
        "--kv-whole",
        "--cpu-share", "0",
        "--conversation-cache-mib", "0",
        "--conversation-cache-min-free-mib", "0",
        *extra,
    ]
    if shared_prefix_mib is not None:
        cmd += ["--shared-prefix-mib", str(shared_prefix_mib)]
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


def baseline_tokens(prompt_ids, max_new):
    proc, lines, log = start_proc(None)  # default: --shared-prefix-mib omitted (= 0)
    try:
        ready = read_until(lines, lambda l: l.startswith("READY "))
        info_lines = [l for l in ready if l.startswith("INFO ")]
        assert info_lines, ready
        info = parse_info(info_lines[0])
        assert info.get("shared_prefix_mib") == 0, info
        assert info.get("prefix_at") == 0, info

        proc.stdin.write(f"BGEN 0 {max_new} temperature=0 {fmt(prompt_ids)}\n")
        proc.stdin.flush()
        adm = read_until(lines, lambda l: l.startswith("BADM 0 "))
        first = [int(l.split()[1]) for l in adm if l.startswith("T ")]
        assert len(first) == 1, adm
        toks = list(first)
        if adm[-1] == "BADM 0 1":
            rest = read_until(lines, lambda l: l.startswith("BDONE 0 "))
            toks += [int(l.split()[2]) for l in rest if l.startswith("BT 0 ")]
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


def run_concurrent_batch(shared_prefix_mib, want_resume_b):
    proc, lines, log = start_proc(shared_prefix_mib)
    try:
        ready = read_until(lines, lambda l: l.startswith("READY "))
        info = parse_info([l for l in ready if l.startswith("INFO ")][0])
        expected_mib = shared_prefix_mib or 0
        assert info.get("shared_prefix_mib") == expected_mib, info
        assert info.get("prefix_at") == (1 if expected_mib > 0 else 0), info

        # Queue Request A (stays active in slot 0), unrelated short request on slot 1 (wipes Sequence 0),
        # and Request B on slot 1 sharing SYS (reuses 260 tokens iff shared_prefix_mib > 0).
        proc.stdin.write(
            f"BGEN 0 48 temperature=0 prefix_at=260 {fmt(PROMPT_A)}\n"
            f"BGEN 1 1 temperature=0 {fmt(NOISE)}\n"
            f"BGEN 1 12 temperature=0 prefix_at=260 {fmt(PROMPT_B)}\n"
        )
        proc.stdin.flush()

        slot_toks = {0: [], 1: []}
        bdone = {}
        badms = []
        current_bgen_idx = -1
        bgen_resumes = []
        bgen_first = []
        slot0_done_before_b_admit = None

        while len(bdone) < 2:
            line = lines.get(timeout=60)
            assert line is not None, f"engine ended early; bdone={bdone}"
            assert not line.startswith("ERR"), line
            assert not line.startswith("SERR"), line
            if line.startswith("RESUME "):
                current_bgen_idx += 1
                bgen_resumes.append(int(line.split()[1]))
            elif line.startswith("T "):
                bgen_first.append((current_bgen_idx, int(line.split()[1])))
            elif line.startswith("BADM "):
                parts = line.split()
                badms.append((int(parts[1]), int(parts[2])))
                if len(badms) == 3:
                    slot0_done_before_b_admit = 0 in bdone
            elif line.startswith("BT "):
                parts = line.split()
                slot_toks[int(parts[1])].append(int(parts[2]))
            elif line.startswith("BDONE "):
                parts = line.split()
                bdone[int(parts[1])] = line

        assert bgen_resumes == [0, 0, want_resume_b], f"expected [0, 0, {want_resume_b}], got {bgen_resumes}"
        assert badms == [(0, 1), (1, 0), (1, 1)], f"unexpected BADM sequence: {badms}"
        assert slot0_done_before_b_admit is False, "slot 0 must still be actively generating when Request B admits"

        toks_a = [bgen_first[0][1]] + slot_toks[0]
        toks_b = [bgen_first[2][1]] + slot_toks[1]

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 0

        log.seek(0)
        diag = log.read()
        if expected_mib > 0:
            assert "shared prefix cache: captured 260 tokens" in diag, diag
            assert "restored 260 tokens (shared prefix)" in diag, diag
        else:
            assert "shared prefix cache:" not in diag, diag
        return toks_a, toks_b
    except Exception:
        log.seek(0)
        print(log.read(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()


# 0. Verify CLI rejects invalid --shared-prefix-mib values cleanly
for bad in ("-1", "abc"):
    rc = subprocess.run(
        [exe, "--model", model, "--serve", "--shared-prefix-mib", bad],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert rc.returncode == 2, (bad, rc.returncode, rc.stderr)

# 1. Exact uncached baselines (default --shared-prefix-mib 0)
base_a = baseline_tokens(PROMPT_A, 48)
base_b = baseline_tokens(PROMPT_B, 12)
assert len(base_a) >= 2 and len(base_b) >= 2

# 2. Default --shared-prefix-mib 0: INFO prefix_at=0, no auto-prefix capture even if prefix_at=260 sent, bit-identical tokens
off_a, off_b = run_concurrent_batch(None, want_resume_b=0)
assert off_a == base_a, f"Default (off) Request A tokens mismatch: {off_a} != {base_a}"
assert off_b == base_b, f"Default (off) Request B tokens mismatch: {off_b} != {base_b}"

# 3. Opt-in --shared-prefix-mib 64: RESUME 260 during active batch, bit-identical greedy tokens
on_a, on_b = run_concurrent_batch(64, want_resume_b=260)
assert on_a == base_a, f"Shared-prefix Request A tokens mismatch: {on_a} != {base_a}"
assert on_b == base_b, f"Shared-prefix Request B tokens mismatch: {on_b} != {base_b}"

print("batch_prefix_test: default-off parity + opt-in shared-prefix RESUME 260 during active batch passed")
