"""--draft-vocab-file on the tiny qwen4exp model's MTP head (Metal reads the curated rows of output.weight in place):
the answer is the same with and without it, alone and with --batch-mtp, the variable works like the flag, it is
ignored without a draft block, and a bad file or a conflicting option stops the load with a message."""
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

exe, model = sys.argv[1:3]
CURATED = "MTP curated draft vocab"
TOKENS = "1,2,3,4,5,6,7,8,9,10,11"


def run(*flags, env=None, error=None):
    e = {k: v for k, v in os.environ.items() if k != "STRATA_QWEN4_DRAFT_VOCAB_FILE"}
    e.update(env or {})
    r = subprocess.run([exe, "--model", model, "--tokens", TOKENS, "--max-new", "16", "--max-context", "128",
                        "--prompt-batch", "32", "--threads", "2", *flags],
                       capture_output=True, text=True, timeout=120, env=e)
    if error is not None:
        assert r.returncode != 0 and error in r.stderr, f"{flags}: expected '{error}'\n{r.stderr}"
        return None, r.stderr
    assert r.returncode == 0, f"rc={r.returncode} {flags} {env}\n{r.stderr}"
    lines = r.stdout.strip().splitlines()
    return (lines[0] if lines else ""), r.stderr


def write(path, ids, raw=None):
    path.write_bytes(raw if raw is not None else struct.pack(f"<{len(ids)}i", *ids))
    return str(path)


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    base, err = run("--no-draft")
    assert CURATED not in err
    answer = [int(t) for t in base.split(",")]
    perm = list(range(256))
    perm = perm[::-1][:128] + perm[:128]          # every token, not in vocabulary order
    files = {
        "all": write(td / "all.bin", list(range(256))),
        "perm": write(td / "perm.bin", perm),
        "covers": write(td / "covers.bin", sorted(set(answer)) + [t for t in range(200, 256) if t not in answer]),
        "misses": write(td / "misses.bin", [t for t in range(256) if t not in answer]),
    }
    for window in ("2", "4"):
        ref, err = run("--window", window)
        assert ref == base and CURATED not in err, f"window {window}: {ref} != {base}"
        for name, path in files.items():
            out, err = run("--window", window, "--draft-vocab-file", path)
            assert CURATED in err, f"{name}: the curated head is not on\n{err}"
            assert out == base, f"window {window} {name}: tokens differ: {out} != {base}"
    # the variable, as the flag
    out, err = run("--window", "2", env={"STRATA_QWEN4_DRAFT_VOCAB_FILE": files["covers"]})
    assert out == base and CURATED in err, err
    # every batched sequence gives its answer alone with the curated head on its MTP guesses
    for name in ("all", "covers"):
        _, err = run("--window", "2", "--batch", "2", "--check-batch", "2", "--batch-mtp",
                     "--draft-vocab-file", files[name])
        assert CURATED in err and "of 16 tokens as on its own" in err, f"batch {name}\n{err}"
    # without a draft block the file is read and checked, and not used
    out, err = run("--no-draft", "--draft-vocab-file", files["covers"])
    assert out == base and CURATED not in err, err
    out, err = run("--window", "1", "--draft-vocab-file", files["covers"])
    assert out == base and CURATED not in err, err
    # bad files and conflicting options
    run("--window", "2", "--draft-vocab-file", str(td / "none.bin"), error="cannot open")
    run("--window", "2", "--draft-vocab-file", write(td / "odd.bin", [], raw=b"\x01\x00\x00"), error="multiple of 4")
    run("--window", "2", "--draft-vocab-file", write(td / "range.bin", [1, 256]), error="out-of-range")
    run("--window", "2", "--draft-vocab-file", write(td / "dup.bin", [5, 6, 5]), error="duplicate")
    run("--window", "2", "--draft-vocab-file", files["all"], "--draft-vocab", "64", error="--draft-vocab")
print("draft_vocab_test: ok")
