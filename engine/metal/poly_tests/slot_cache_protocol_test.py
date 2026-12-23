"""Verify INFO slot_cache advertising and batch-to-solo slot handoff with synthetic weights."""
import queue
import subprocess
import sys
import tempfile
import threading

exe, model = sys.argv[1:3]
raw_extra = sys.argv[3:]
allow_no_draft = "--allow-no-draft" in raw_extra
extra = [x for x in raw_extra if x != "--allow-no-draft"] or ["--window", "4"]
expect_draft = not allow_no_draft and "--no-draft" not in extra


def parse_info(lines):
    info_lines = [line for line in lines if line.startswith("INFO ")]
    assert len(info_lines) == 1, lines
    info = {}
    for kv in info_lines[0].split()[1:]:
        k, sep, v = kv.partition("=")
        assert sep == "=", kv
        info[k] = int(v) if v.lstrip("-").isdigit() else v
    return info


class EngineSession:
    def __init__(self, args, max_context=256, prompt_batch=32):
        self.log = tempfile.TemporaryFile(mode="w+")
        self.proc = subprocess.Popen(
            [exe, "--model", model, "--serve", "--max-context", str(max_context),
             "--prompt-batch", str(prompt_batch), "--threads", "2", *args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1,
        )
        self.lines = queue.Queue()

        def reader():
            for line in self.proc.stdout:
                self.lines.put(line.rstrip())
            self.lines.put(None)

        threading.Thread(target=reader, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:
                self.log.seek(0)
                print(self.log.read(), file=sys.stderr)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            self.log.close()

    def send(self, text):
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def next_line(self):
        line = self.lines.get(timeout=30)
        assert line is not None, "engine ended unexpectedly"
        assert not line.startswith("ERR"), line
        return line

    def until(self, prefix):
        out = []
        while True:
            line = self.next_line()
            out.append(line)
            if line.startswith(prefix):
                return out

    def quit(self):
        self.send("QUIT")
        assert self.proc.wait(timeout=30) == 0


def run_solo(sess, prompt_ids, max_new):
    sess.send(f"GEN {max_new} temperature=0 " + ",".join(map(str, prompt_ids)))
    out = sess.until("DONE ")
    tokens = [int(line.split()[1]) for line in out if line.startswith("T ")]
    resumes = [int(line.split()[1]) for line in out if line.startswith("RESUME ")]
    done = out[-1].split()
    assert len(done) >= 15, done
    assert len(resumes) == 1, out
    return tokens, resumes[0], done


def run_batch_slot_to_end(sess, slot, prompt_ids, max_new):
    """Run a single batch slot to completion (dirtying its KV/rings up to len(prompt)+max_new-1)."""
    sess.send(f"BGEN {slot} {max_new} temperature=0 " + ",".join(map(str, prompt_ids)))
    admitted = None
    bt_tokens = []
    pending_first = None
    while True:
        line = sess.next_line()
        fields = line.split()
        if fields[0] == "T":
            pending_first = int(fields[1])
        elif fields[0] == "BADM":
            assert int(fields[1]) == slot and fields[2] == "1", line
            assert pending_first is not None, line
            admitted = pending_first
            pending_first = None
        elif fields[0] == "BT":
            assert int(fields[1]) == slot, line
            bt_tokens.append(int(fields[2]))
        elif fields[0] == "BDONE":
            assert int(fields[1]) == slot and fields[3] == "length", line
            tokens = [admitted] + bt_tokens
            assert int(fields[2]) == len(tokens) == max_new, (fields, tokens)
            return tokens


def run_batch_handoff(sess, target_slot, other_slot, prompt_ids, other_prompt_ids, solo_tokens,
                      min_bt_before_bstop=6, other_max_new=8):
    max_new = len(solo_tokens)
    sess.send(
        f"BGEN {target_slot} {max_new} temperature=0 " + ",".join(map(str, prompt_ids)) + "\n"
        f"BGEN {other_slot} {other_max_new} temperature=0 " + ",".join(map(str, other_prompt_ids))
    )
    admitted = {}
    bt_tokens = {target_slot: [], other_slot: []}
    bdone = {}
    pending_first = None
    bstop_sent = False
    while len(bdone) < 2:
        line = sess.next_line()
        fields = line.split()
        if fields[0] == "T":
            pending_first = int(fields[1])
        elif fields[0] == "BADM":
            slot = int(fields[1])
            assert fields[2] == "1", line
            assert pending_first is not None, line
            admitted[slot] = pending_first
            pending_first = None
        elif fields[0] == "BT":
            slot = int(fields[1])
            bt_tokens[slot].append(int(fields[2]))
            if not bstop_sent and slot == target_slot and len(bt_tokens[target_slot]) >= min_bt_before_bstop:
                sess.send(f"BSTOP {target_slot}")
                bstop_sent = True
        elif fields[0] == "BDONE":
            bdone[int(fields[1])] = fields

    assert bstop_sent, bt_tokens
    assert target_slot in admitted and other_slot in admitted, admitted
    assert len(bt_tokens[target_slot]) >= min_bt_before_bstop, bt_tokens
    assert len(bt_tokens[other_slot]) == other_max_new - 1, bt_tokens
    assert bdone[target_slot][3] == "cancel", bdone[target_slot]
    assert bdone[other_slot][3] == "length", bdone[other_slot]

    tokens_so_far = [admitted[target_slot]] + bt_tokens[target_slot]
    assert int(bdone[target_slot][2]) == len(tokens_so_far), (bdone[target_slot], tokens_so_far)
    assert int(bdone[other_slot][2]) == other_max_new, bdone[other_slot]
    remaining = max_new - len(tokens_so_far)
    assert remaining >= 20, (tokens_so_far, max_new)

    resumed_prompt = list(prompt_ids) + tokens_so_far
    resumed_tokens, resume_at, done = run_solo(sess, resumed_prompt, remaining)

    expected_resume = len(resumed_prompt) - 1
    assert resume_at == expected_resume, (resume_at, expected_resume, done)
    assert int(done[1]) == remaining, done
    assert int(done[2]) == len(resumed_prompt), done
    assert done[5] == "length", done
    assert int(done[8]) == expected_resume, done
    assert int(done[14]) == 1, done
    if expect_draft:
        assert int(done[7]) > 0, done
    assert tokens_so_far + resumed_tokens == solo_tokens, (tokens_so_far, resumed_tokens, solo_tokens)
    return tokens_so_far


prompt_a = list(range(1, 49))
prompt_b = list(range(20, 60))
long_dirty_prompt = list(range(5, 65))
short_clean_prompt = list(range(30, 62))
other_prompt = list(range(90, 106))

# (a) Without --batch and with explicit --batch 0: batch_slots=0, slot_cache=0.
for batch_args in ([], ["--batch", "0"]):
    with EngineSession([*batch_args, *extra]) as sess:
        info = parse_info(sess.until("READY "))
        assert info.get("batch_slots") == 0, (batch_args, info)
        assert info.get("slot_cache") == 0, (batch_args, info)
        sess.quit()

# (b)-(d) With --batch 2: INFO slot_cache=1, multi-step batch->solo handoff (>= 6 BT tokens),
# non-zero slot handoff, and dirty slot reuse (longer conv followed by shorter conv + >= 6 steps).
with EngineSession([
    "--batch", "2",
    "--conversation-cache-mib", "16",
    "--conversation-cache-min-tokens", "1",
    "--conversation-cache-min-free-mib", "0",
    *extra,
]) as sess:
    info = parse_info(sess.until("READY "))
    assert info.get("batch_slots") == 2, info
    assert info.get("slot_cache") == 1, info

    solo_a, _, done_a = run_solo(sess, prompt_a, 80)
    assert len(solo_a) == 80, solo_a
    if expect_draft:
        assert int(done_a[7]) > 0, done_a

    # Multi-step batch decode (>= 6 BT tokens crossing Glm5Next kpool=4) before BSTOP 0 -> solo resume.
    tokens_so_far_a = run_batch_handoff(
        sess, 0, 1, prompt_a, other_prompt, solo_a, min_bt_before_bstop=6, other_max_new=8
    )

    # Finding #2 regression: checkpoint saved right after from_slot() (via kept.before() -> save_state()) must
    # survive parking, slot overwrite, and parked-checkpoint reload via load_state() with exact greedy parity.
    handoff_pos_a = len(prompt_a) + len(tokens_so_far_a) - 1
    run_solo(sess, list(range(150, 182)), 4)  # parks prompt_a + solo_a[:-1] (with checkpoint at handoff_pos_a)
    run_batch_slot_to_end(sess, 0, other_prompt, 4)  # overwrites slot 0 so only the parked checkpoint remains
    reloaded_prompt_a = list(prompt_a) + tokens_so_far_a
    reloaded_rem_a = len(solo_a) - len(tokens_so_far_a)
    reloaded_a, reloaded_resume_a, reloaded_done_a = run_solo(sess, reloaded_prompt_a, reloaded_rem_a)
    assert reloaded_resume_a == handoff_pos_a, (reloaded_resume_a, handoff_pos_a, reloaded_done_a)
    assert int(reloaded_done_a[8]) == handoff_pos_a, reloaded_done_a
    assert int(reloaded_done_a[14]) == 1, reloaded_done_a
    if expect_draft:
        assert int(reloaded_done_a[7]) > 0, reloaded_done_a
    assert tokens_so_far_a + reloaded_a == solo_a, (tokens_so_far_a, reloaded_a, solo_a)

    # Reuse slot 0 for the peer and verify multi-step handoff from slot 1 (non-zero slot).
    solo_b, _, done_b = run_solo(sess, prompt_b, 80)
    assert len(solo_b) == 80, solo_b
    if expect_draft:
        assert int(done_b[7]) > 0, done_b

    run_batch_handoff(sess, 1, 0, prompt_b, other_prompt, solo_b, min_bt_before_bstop=6, other_max_new=8)

    # Dirty slot reuse: run a longer conversation (60 + 12) in slot 0, then a shorter one (32) for >= 6
    # batch steps in slot 0, BSTOP 0, and resume solo (guards against stale draft KV / ring corruption).
    solo_short, _, done_short = run_solo(sess, short_clean_prompt, 80)
    assert len(solo_short) == 80, solo_short
    if expect_draft:
        assert int(done_short[7]) > 0, done_short

    run_batch_slot_to_end(sess, 0, long_dirty_prompt, 12)
    run_batch_handoff(sess, 0, 1, short_clean_prompt, other_prompt, solo_short,
                      min_bt_before_bstop=6, other_max_new=8)
    sess.quit()

# (e) With --prompt-cache 0 --batch 2: slot_cache=1, RESUME, and P2-4 branch reuse after seq 0 grows past slot 0.
with EngineSession(["--batch", "2", "--prompt-cache", "0", *extra]) as sess:
    info = parse_info(sess.until("READY "))
    assert info.get("batch_slots") == 2, info
    assert info.get("slot_cache") == 1, info

    tokens_so_far = run_batch_handoff(sess, 0, 1, prompt_a, other_prompt, solo_a,
                                      min_bt_before_bstop=6, other_max_new=8)

    # Seq 0 now holds prompt_a + solo_a[:-1] (with 0 checkpoints), while slot 0 holds prompt_a + tokens_so_far[:-1].
    # A branching prompt matching slot 0's held prefix + 1 different token must reuse slot 0 via best_reach().
    slot0_held = list(prompt_a) + tokens_so_far[:-1]
    alt_tok = (tokens_so_far[-1] + 1) % 256
    branch_prompt = slot0_held + [alt_tok]
    branch_tokens, branch_resume, branch_done = run_solo(sess, branch_prompt, 4)
    assert len(branch_tokens) == 4, branch_tokens
    assert branch_resume == len(slot0_held), (branch_resume, len(slot0_held), branch_done)
    assert int(branch_done[8]) == len(slot0_held), branch_done
    assert int(branch_done[14]) == 1, branch_done
    sess.quit()

# (f) P2-3 + Finding #2 rewind regression:
#   1) chunked prefill (> kPiece * prompt_batch = 8 * 16 = 128) pipelined with BSTOP <admit> must cancel;
#   2) mid-prefill STOP right after from_slot() (rewinding via kept.rewind() -> load_state()) must leave
#      subsequent solo generation clean and bit-exact.
chunked_prompt = [(i % 200) + 1 for i in range(144)]
with EngineSession(["--batch", "2", *extra], max_context=256, prompt_batch=16) as sess:
    info = parse_info(sess.until("READY "))
    assert info.get("batch_slots") == 2, info
    assert info.get("slot_cache") == 1, info

    sess.send(
        "BGEN 0 20 temperature=0 " + ",".join(map(str, chunked_prompt)) + "\n"
        "BSTOP 0"
    )
    admitted = False
    bdone_fields = None
    while bdone_fields is None:
        line = sess.next_line()
        fields = line.split()
        if fields[0] == "BADM":
            assert fields[1] == "0" and fields[2] == "1", line
            admitted = True
        elif fields[0] == "BDONE":
            assert fields[1] == "0", line
            bdone_fields = fields
    assert admitted
    assert bdone_fields[3] == "cancel", bdone_fields
    assert int(bdone_fields[2]) < 20, bdone_fields

    # Multi-step batch decode on slot 0 -> BSTOP 0 -> cancelled solo GEN (STOP right after from_slot()) ->
    # clean solo GEN from handoff position must produce exact greedy parity (compare at same prompt_batch=16).
    solo_a_pb16, _, _ = run_solo(sess, prompt_a, 80)
    assert len(solo_a_pb16) == 80, solo_a_pb16
    sess.send(
        "BGEN 0 80 temperature=0 " + ",".join(map(str, prompt_a)) + "\n"
        "BGEN 1 8 temperature=0 " + ",".join(map(str, other_prompt))
    )
    adm = {}
    bts = {0: [], 1: []}
    bd = {}
    pf = None
    stopped0 = False
    while len(bd) < 2:
        line = sess.next_line()
        f = line.split()
        if f[0] == "T":
            pf = int(f[1])
        elif f[0] == "BADM":
            adm[int(f[1])] = pf
            pf = None
        elif f[0] == "BT":
            s = int(f[1])
            bts[s].append(int(f[2]))
            if not stopped0 and s == 0 and len(bts[0]) >= 6:
                sess.send("BSTOP 0")
                stopped0 = True
        elif f[0] == "BDONE":
            bd[int(f[1])] = f
    assert stopped0 and bd[0][3] == "cancel", bd
    toks0 = [adm[0]] + bts[0]
    handoff_pos0 = len(prompt_a) + len(toks0) - 1
    # Issue a long solo prefill from the handoff prefix immediately followed by STOP.
    cancel_prompt = list(prompt_a) + toks0 + [(i % 200) + 1 for i in range(64)]
    sess.send(
        f"GEN 8 temperature=0 turn_at={handoff_pos0} " + ",".join(map(str, cancel_prompt)) + "\n"
        "STOP"
    )
    cancel_out = sess.until("DONE ")
    assert cancel_out[-1].split()[5] == "cancel", cancel_out[-1]

    # Follow with a normal solo GEN from the handoff prefix and verify exact parity + RESUME.
    resumed_prompt0 = list(prompt_a) + toks0
    rem0 = len(solo_a_pb16) - len(toks0)
    rec_tokens0, rec_resume0, rec_done0 = run_solo(sess, resumed_prompt0, rem0)
    assert rec_resume0 == handoff_pos0, (rec_resume0, handoff_pos0, rec_done0)
    assert int(rec_done0[14]) == 1, rec_done0
    assert toks0 + rec_tokens0 == solo_a_pb16, (toks0, rec_tokens0, solo_a_pb16)
    sess.quit()

# (g) Finding #1 regression: BCO + --batch-mtp must advance draft_pos_ on the BCO slot so ahead BGEN
# activates cleanly, drafts under --batch-mtp, and hands off to solo GEN with exact greedy parity.
with EngineSession(["--batch", "2", "--batch-mtp", *extra]) as sess:
    info = parse_info(sess.until("READY "))
    assert info.get("batch_slots") == 2, info
    assert info.get("slot_cache") == 1, info
    if info.get("co_read") == 1:
        sess.send(
            "BCO 1 " + ",".join(map(str, prompt_b)) + "\n"
            "BGEN 0 80 temperature=0 " + ",".join(map(str, prompt_a))
        )
        adm = {}
        bts = {0: [], 1: []}
        bd = {}
        pf = None
        bcok_n = None
        while bcok_n is None or 0 not in adm:
            line = sess.next_line()
            f = line.split()
            if f[0] == "T":
                pf = int(f[1])
            elif f[0] == "BADM":
                assert f[1] == "0" and f[2] == "1", line
                assert bcok_n is not None, f"expected BCOK before BADM 0, saw {line}"
                adm[0] = pf
                pf = None
            elif f[0] == "BT":
                bts[int(f[1])].append(int(f[2]))
            elif f[0] == "BCOK":
                assert f[1] == "1", line
                bcok_n = int(f[2])
        assert bcok_n == len(prompt_b), (bcok_n, len(prompt_b))

        # Admit slot 1 via the ahead BCO path and decode both slots concurrently under --batch-mtp.
        sess.send("BGEN 1 80 temperature=0 " + ",".join(map(str, prompt_b)))
        bstop_sent = False
        bgen1_resume = None
        while len(bd) < 2:
            line = sess.next_line()
            f = line.split()
            if f[0] == "RESUME":
                bgen1_resume = int(f[1])
            elif f[0] == "T":
                pf = int(f[1])
            elif f[0] == "BADM":
                assert f[1] == "1" and f[2] == "1", line
                adm[1] = pf
                pf = None
            elif f[0] == "BT":
                s = int(f[1])
                bts[s].append(int(f[2]))
                if not bstop_sent and s == 1 and len(bts[1]) >= 6:
                    sess.send("BSTOP 0\nBSTOP 1")
                    bstop_sent = True
            elif f[0] == "BDONE":
                bd[int(f[1])] = f
        assert bgen1_resume == len(prompt_b), (bgen1_resume, len(prompt_b))
        assert bstop_sent and bd[0][3] == "cancel" and bd[1][3] == "cancel", bd
        toks_a = [adm[0]] + bts[0]
        toks_b = [adm[1]] + bts[1]
        assert toks_a == solo_a[:len(toks_a)], (toks_a, solo_a[:len(toks_a)])

        resumed_prompt_b = list(prompt_b) + toks_b
        rem_b = len(solo_b) - len(toks_b)
        resumed_b, resume_b, done_b_res = run_solo(sess, resumed_prompt_b, rem_b)
        expected_resume_b = len(resumed_prompt_b) - 1
        assert resume_b == expected_resume_b, (resume_b, expected_resume_b, done_b_res)
        assert int(done_b_res[8]) == expected_resume_b, done_b_res
        assert int(done_b_res[14]) == 1, done_b_res
        if expect_draft:
            assert int(done_b_res[7]) > 0, done_b_res
        assert toks_b + resumed_b == solo_b, (toks_b, resumed_b, solo_b)
    sess.quit()

print(
    "slot_cache protocol: INFO advertising (default/--batch 0/--batch 2), multi-step batch->solo handoff, "
    "parked checkpoint reload, dirty slot reuse, prompt-cache=0 branch reuse, chunked-prefill BSTOP/rewind, "
    "BCO + --batch-mtp"
)
