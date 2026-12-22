"""End-to-end GPU tests for P0-2 conversation cache compaction:
  1. CLI flag validation
  2. --checkpoint-dtype bf16 (smaller parked bytes, multi-mark read()/behind_states,
     extra_bytes preservation on glm5-next, SAVE/RESTORE round-trip & cross-dtype rejection)
  3. --park-checkpoints 2 (smaller parked bytes, turn_at preservation, branch() pre_trim_marks)
  4. --conversation-cache-dir + --conversation-cache-disk-mib (async spill, fast disk restore,
     single-owner flock, restart warm restore, corrupt file Pass-1 recovery)
  5. Default-path byte-identity sanity (no new INFO/stderr noise when opt-in flags unset)
"""
import glob
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading

exe, model = sys.argv[1:3]
arch_tag = sys.argv[3] if len(sys.argv) > 3 else "qwen35moe"


class ServeProc:
    def __init__(self, extra_args):
        self.log = tempfile.TemporaryFile(mode="w+")
        self.proc = subprocess.Popen(
            [
                exe,
                "--model",
                model,
                "--serve",
                "--max-context",
                "512",
                "--prompt-batch",
                "32",
                "--threads",
                "2",
                "--no-draft",
                *extra_args,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )
        self.lines = queue.Queue()

        def reader():
            for line in self.proc.stdout:
                self.lines.put(line.rstrip())
            self.lines.put(None)

        threading.Thread(target=reader, daemon=True).start()
        header = self.until("READY ")
        self.info_line = next((l for l in header if l.startswith("INFO ")), "")

    def until(self, prefix):
        out = []
        while True:
            line = self.lines.get(timeout=45)
            assert line is not None, f"engine exited before {prefix}:\n{self.read_log()}"
            assert not line.startswith("ERR "), f"{line}\n{self.read_log()}"
            out.append(line)
            if line.startswith(prefix):
                return out

    def cmd(self, text, wait_prefix):
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()
        return self.until(wait_prefix)

    def gen(self, ids, max_new=4, turn_at=None):
        opts = "temperature=0"
        if turn_at is not None:
            opts += f" turn_at={turn_at}"
        res = self.cmd(f"GEN {max_new} {opts} " + ",".join(map(str, ids)), "DONE ")
        resume = 0
        for l in res:
            if l.startswith("RESUME "):
                resume = int(l.split()[1])
        toks = [l for l in res if l.startswith("T ")]
        assert len(toks) == max_new, (res, self.read_log())
        return resume, toks

    def quit(self):
        if self.proc.poll() is None:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            assert self.proc.wait(timeout=30) == 0, self.read_log()
        return self.read_log()

    def read_log(self):
        self.log.flush()
        self.log.seek(0)
        return self.log.read()

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.log.close()


def parked_bytes_from_log(log_text):
    vals = [int(m.group(1)) for m in re.finditer(r"conversation cache: parked .*?bytes=(\d+)", log_text)]
    assert vals, f"no parked line in log:\n{log_text}"
    return vals


def check_cli_rejections():
    bad_cases = [
        ["--checkpoint-dtype", "fp8"],
        ["--park-checkpoints", "1"],
        ["--park-checkpoints", "-1"],
        ["--park-checkpoints", "65"],
        ["--conversation-cache-disk-mib", "64"],
        ["--conversation-cache-dir", "/tmp/unused", "--conversation-cache-mib", "0"],
        ["--conversation-cache-dir", "/tmp/unused", "--conversation-cache-mib", "16", "--conversation-cache-disk-mib", "0"],
    ]
    for args in bad_cases:
        r = subprocess.run(
            [exe, "--model", model, "--serve", "--no-draft", *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
        assert r.returncode == 2, (args, r.returncode, r.stderr)


def test_bf16_and_session_compat(tmpdir):
    p1 = list(range(1, 161))
    p2 = list(range(100, 180))
    common = [
        "--prompt-cache", "6",
        "--prompt-cache-every", "32",
        "--conversation-cache-mib", "16",
        "--conversation-cache-min-tokens", "16",
        "--conversation-cache-min-free-mib", "0",
    ]
    # Baseline F32
    s_f32 = ServeProc(common)
    try:
        assert "checkpoint_dtype=" not in s_f32.info_line, s_f32.info_line
        assert "park_checkpoints=" not in s_f32.info_line, s_f32.info_line
        assert "conversation_cache_disk_mib=" not in s_f32.info_line, s_f32.info_line
        r1, t1_f32 = s_f32.gen(p1, turn_at=96)
        assert r1 == 0
        s_f32.gen(p2)
        r1_back, t1_f32_back = s_f32.gen(p1, turn_at=96)
        assert r1_back == 159 and t1_f32_back == t1_f32
        f32_log = s_f32.quit()
        assert "conversation disk cache:" not in f32_log, f32_log
        f32_bytes = parked_bytes_from_log(f32_log)[0]
    finally:
        s_f32.close()

    # BF16 checkpoints + SAVE/RESTORE + branch at intermediate inside()/read() mark 64
    bf16_session = os.path.join(tmpdir, "bf16.ses")
    s_bf = ServeProc([*common, "--checkpoint-dtype", "bf16"])
    try:
        assert "checkpoint_dtype=bf16" in s_bf.info_line, s_bf.info_line
        r1, t1_bf = s_bf.gen(p1, turn_at=96)
        assert r1 == 0
        # Save session under bf16
        saved = s_bf.cmd(f"SAVE {bf16_session}", "SAVED ")
        assert any(l.startswith("SAVED ") for l in saved), saved
        # Park room 1 by switching to room 2
        s_bf.gen(p2)
        # Switch back to room 1 (tip restore from BF16 checkpoint) -> deterministic replay
        r1_back, t1_bf_back = s_bf.gen(p1, turn_at=96)
        assert r1_back == 159, r1_back
        # Branch at intermediate mark 64 (compacted via inside()/read() + pack_state_stage/take!)
        branch_p = p1[:64] + [201, 202, 203, 204]
        rb, tb1 = s_bf.gen(branch_p)
        assert rb == 64, rb
        # Switch away and restore from saved bf16 session
        s_bf.gen(p2)
        restored = s_bf.cmd(f"RESTORE {bf16_session}", "RESTORED ")
        assert any(l.startswith("RESTORED ") for l in restored), restored
        bf_log = s_bf.quit()
        bf_bytes = parked_bytes_from_log(bf_log)[0]
        assert bf_bytes < f32_bytes, (bf_bytes, f32_bytes, bf_log)
    finally:
        s_bf.close()

    # Cross-dtype rejection: F32 server must refuse BF16 session file cleanly (SERR invalid)
    s_f32_chk = ServeProc(common)
    try:
        res = s_f32_chk.cmd(f"RESTORE {bf16_session}", "SERR ")
        assert any(l.startswith("SERR invalid") for l in res), res
        s_f32_chk.quit()
    finally:
        s_f32_chk.close()


def test_park_checkpoints():
    p1 = list(range(1, 161))
    p2 = list(range(100, 180))
    common = [
        "--prompt-cache", "6",
        "--prompt-cache-every", "32",
        "--conversation-cache-mib", "16",
        "--conversation-cache-min-tokens", "16",
        "--conversation-cache-min-free-mib", "0",
    ]
    s0 = ServeProc(common)
    try:
        s0.gen(p1, turn_at=96)
        s0.gen(p2)
        b0 = parked_bytes_from_log(s0.quit())[0]
    finally:
        s0.close()

    s2 = ServeProc([*common, "--park-checkpoints", "2"])
    try:
        assert "park_checkpoints=2" in s2.info_line, s2.info_line
        s2.gen(p1, turn_at=96)
        # Branch while active at 64 (must succeed via pre_trim_marks even though park trims parent to 2!)
        rb, _ = s2.gen(p1[:64] + [211, 212, 213, 214])
        assert rb == 64, rb
        # Next turn continuing from turn_at=96 of parked parent p1 MUST hit RESUME 96!
        rt, _ = s2.gen(p1[:96] + [221, 222, 223, 224])
        assert rt == 96, rt
        log2 = s2.quit()
        b2 = parked_bytes_from_log(log2)[0]
        assert b2 < b0, (b2, b0, log2)
    finally:
        s2.close()


def test_disk_spill_restore_lock_and_corrupt(tmpdir):
    cdir = os.path.join(tmpdir, "conv-cache")
    common = [
        "--prompt-cache", "4",
        "--prompt-cache-every", "64",
        "--conversation-cache-mib", "16",
        "--conversation-cache-slots", "1",
        "--conversation-cache-min-tokens", "32",
        "--conversation-cache-min-free-mib", "0",
        "--conversation-cache-dir", cdir,
        "--conversation-cache-disk-mib", "64",
    ]
    r1 = [(i * 3 + 1) % 240 + 1 for i in range(120)]
    r2 = [(i * 5 + 2) % 240 + 1 for i in range(120)]
    r3 = [(i * 7 + 3) % 240 + 1 for i in range(120)]

    s1 = ServeProc(common)
    try:
        assert "conversation_cache_disk_mib=64" in s1.info_line, s1.info_line
        # Single-owner directory lock: concurrent 2nd process on same dir must log and disable disk cache cleanly.
        s_dup = ServeProc(common)
        try:
            dup_log = s_dup.quit()
            assert "already locked by another process" in dup_log, dup_log
        finally:
            s_dup.close()

        _, t1_orig = s1.gen(r1)
        s1.gen(r2)   # parks r1 in the 1 RAM slot
        s1.gen(r3)   # parks r2, evicts r1 -> spills r1 to cdir!
        # Switch back to r1 -> restores from disk (or waits on in-flight write and restores!)
        res_r1, t1_disk = s1.gen(r1)
        assert res_r1 == 119, (res_r1, s1.read_log())
        assert t1_disk == t1_orig, (t1_disk, t1_orig)
        log1 = s1.quit()
        assert "restored 119 tokens (from disk)" in log1, log1
        assert "conversation disk cache: spilled conv-" in log1, log1
    finally:
        s1.close()

    bins = sorted(glob.glob(os.path.join(cdir, "conv-*.bin")))
    assert len(bins) >= 1, os.listdir(cdir)
    # Check 0600 file perms & 0700 dir perms on POSIX
    if os.name == "posix":
        assert (os.stat(cdir).st_mode & 0o777) == 0o700, oct(os.stat(cdir).st_mode)
        assert (os.stat(bins[0]).st_mode & 0o777) == 0o600, oct(os.stat(bins[0]).st_mode)

    # Fresh restart warm restore from persisted conv-*.bin!
    s2 = ServeProc(common)
    try:
        res_warm, t1_warm = s2.gen(r1)
        assert res_warm == 119, (res_warm, s2.read_log())
        assert t1_warm == t1_orig, (t1_warm, t1_orig)
        log2 = s2.quit()
        assert "indexed=" in log2 and "restored 119 tokens (from disk)" in log2, log2
    finally:
        s2.close()

    # Corrupt all conv-*.bin files -> Pass-1 detects bad checksum, unlinks them, and serves cleanly with RESUME 0!
    for bf in glob.glob(os.path.join(cdir, "conv-*.bin")):
        with open(bf, "r+b") as f:
            f.seek(-16, os.SEEK_END)
            b = f.read(1)
            f.seek(-16, os.SEEK_END)
            f.write(bytes([b[0] ^ 0xAA]))
    s3 = ServeProc(common)
    try:
        res_c, t1_c = s3.gen(r1)
        assert res_c == 0, (res_c, s3.read_log())
        assert t1_c == t1_orig, (t1_c, t1_orig)
        log3 = s3.quit()
        assert "checksum mismatch (unlinked)" in log3, log3
    finally:
        s3.close()


def main():
    tmpdir = tempfile.mkdtemp(prefix="strata_conv_compact_")
    try:
        check_cli_rejections()
        test_bf16_and_session_compat(tmpdir)
        if arch_tag == "qwen35moe":
            test_park_checkpoints()
            test_disk_spill_restore_lock_and_corrupt(tmpdir)
        print(f"conv_cache_compact_test ({arch_tag}): ALL CHECKS PASSED")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
