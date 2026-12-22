"""A served --batch engine: a BSTOP that comes while its slot's BGEN is being admitted stops that request, a late
BSTOP for a request that already ended does not stop the next request admitted into the same slot, and
--trace-events adds the batch steps' decode_window TTRACE lines (none without it)."""
import os
import queue
import subprocess
import sys
import tempfile
import threading

exe, model = sys.argv[1:3]
extra = sys.argv[3:] or ["--no-draft"]
LONG = [((i * 37 + 11) % 250) + 1 for i in range(300)]   # read in pieces of 32: the BSTOP lands mid-admission
SHORT = [((i * 13 + 3) % 250) + 1 for i in range(12)]


def fmt(ids):
    return ",".join(str(t) for t in ids)


def session(commands, n_end, *flags):
    """Writes `commands` at once, waits for `n_end` requests to end (BDONE, or BADM <slot> 0), then QUIT."""
    env = dict(os.environ, STRATA_FREEZE_EXPERTS="1")
    cmd = [exe, "--model", model, "--serve", "--max-context", "512", "--prompt-batch", "32", "--threads", "2",
           "--batch", "2", "--conversation-cache-mib", "0", "--conversation-cache-min-free-mib", "0", *extra, *flags]
    log = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1,
                            env=env)
    lines = queue.Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    out = []
    try:
        proc.stdin.write(commands)
        proc.stdin.flush()
        ended = 0
        while ended < n_end:
            line = lines.get(timeout=90)
            log.seek(0)
            assert line is not None, f"engine ended early; saw {out}\n{log.read()}"
            assert not line.startswith("ERR"), f"unexpected {line}; saw {out}"
            out.append(line)
            if line.startswith("BDONE ") or (line.startswith("BADM ") and line.split()[2] == "0"):
                ended += 1
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=60) == 0, f"rc={proc.returncode}"
        while (line := lines.get(timeout=30)) is not None:
            out.append(line)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()
    return [l for l in out if not l.startswith(("SESSION ", "PP ", "RESUME "))]


def without_trace(out):
    return [l for l in out if not l.startswith("TTRACE ")]


def ends(out):
    """(slot, produced, finish) of each BDONE, and (slot, 1, 'admitted-only') for a BADM <slot> 0."""
    res = []
    for l in out:
        p = l.split()
        if p[0] == "BDONE":
            res.append((int(p[1]), int(p[2]), p[3]))
        elif p[0] == "BADM" and p[2] == "0":
            res.append((int(p[1]), 1, "admitted-only"))
    return res


# 1) A BSTOP right behind its BGEN reaches the engine while the long prompt is read: the request stops
#    (cancel) long before its 64 tokens.
out = session(f"BGEN 0 64 temperature=0 {fmt(LONG)}\nBSTOP 0\n", 1)
(slot, produced, fin), = ends(out)
assert slot == 0 and fin in ("cancel", "admitted-only") and produced < 64, out

# 2) A request that ends in its admission (max_new 1), then a late BSTOP for it, then the next request in that slot
#    while slot 1 reads a long prompt: the next request runs to its length.
out = session(f"BGEN 0 1 temperature=0 {fmt(SHORT)}\nBSTOP 0\nBSTOP 7\nBSTOP -1\n"
              f"BGEN 1 4 temperature=0 {fmt(LONG)}\nBGEN 0 16 temperature=0 {fmt(SHORT)}\n", 3)
got = ends(out)
assert got[0] == (0, 1, "admitted-only"), out
assert (0, 16, "length") in got[1:], f"a stale BSTOP stopped the next request in its slot: {out}"
assert (1, 4, "length") in got[1:], out

# 3) The same without anything in between: BGEN, its request ends, late BSTOP, next BGEN in the slot.
out = session(f"BGEN 0 1 temperature=0 {fmt(SHORT)}\nBSTOP 0\nBGEN 0 16 temperature=0 {fmt(SHORT)}\n", 2)
assert ends(out) == [(0, 1, "admitted-only"), (0, 16, "length")], out
# 4) --trace-events: the batch steps' tokens show in decode_window lines marked "batch":true, and the answers are
#    the ones without it; without the flag there is no TTRACE line at all.
import json
cmds = f"BGEN 0 24 temperature=0 {fmt(SHORT)}\nBGEN 1 24 temperature=0 {fmt(SHORT[::-1])}\n"
plain = session(cmds, 2)
traced = session(cmds, 2, "--trace-events")
assert not any(l.startswith("TTRACE ") for l in plain), plain


def per_slot(out):
    """Each slot's tokens: the T line its BADM follows, then its BT lines (their interleaving depends on timing)."""
    toks, pending = {}, []
    for l in out:
        p = l.split()
        if p[0] == "T":
            pending.append(int(p[1]))
        elif p[0] == "BADM":
            toks[int(p[1])] = [pending.pop(0)]
        elif p[0] == "BT":
            toks[int(p[1])].append(int(p[2]))
    return toks


assert per_slot(without_trace(traced)) == per_slot(plain), (traced, plain)
wins = [json.loads(l[7:]) for l in traced if l.startswith("TTRACE ")]
batch = [w for w in wins if w.get("kind") == "decode_window" and w.get("batch") is True]
assert batch, traced
assert sum(w["tokens"] for w in batch) == sum(1 for l in traced if l.startswith("BT ")), (batch, traced)
assert all(w["steps"] >= 1 and 1 <= w["active_slots"] <= 2 for w in batch), batch
print("batch_bstop_test: ALL PASSED")
