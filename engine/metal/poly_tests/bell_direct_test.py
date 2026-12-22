"""Direct-chunked Metal Doorbell on a tiny model with half its experts in VRAM and --defer-rank 0: calls that are not
recorded whole (--no-graphs, BasinKV, or warmup tokens) ring the doorbell in chunks by default (unless
STRATA_METAL_BELL_DIRECT=0) and give the exact tokens of the recorded pass and of the host path (STRATA_METAL_BELL=0),
for any chunk size, alone, in a --batch, and with BasinKV; it stays off when STRATA_METAL_BELL_DIRECT=0 or without
--defer-rank."""
import os
import subprocess
import sys

exe, model = sys.argv[1:3]
extra = sys.argv[3:]
NOTE = "metal doorbell direct chunking active"
PARTIAL = {"STRATA_GPU_EXPERTS": "4", "STRATA_FREEZE_EXPERTS": "1"}


def run(*flags, env=None):
    e = {k: v for k, v in os.environ.items()
         if k not in ("STRATA_METAL_BELL_DIRECT", "STRATA_METAL_BELL", "STRATA_METAL_BELL_CHUNK")}
    e.update(PARTIAL)
    e.update(env or {})
    r = subprocess.run([exe, "--model", model, "--tokens", "1,2,3,4,5,6,7,8,9,10,11", "--max-new", "16",
                        "--max-context", "128", "--prompt-batch", "32", "--threads", "2", *extra, *flags],
                       capture_output=True, text=True, timeout=120, env=e)
    assert r.returncode == 0, f"rc={r.returncode} {flags} {env}\n{r.stderr}"
    lines = r.stdout.strip().splitlines()
    return (lines[0] if lines else ""), r.stderr


DEFER = ("--defer-rank", "0")
recorded, err = run(*DEFER, env={"STRATA_METAL_BELL_DIRECT": "0"})
assert NOTE not in err, err
host, _ = run(*DEFER, env={"STRATA_METAL_BELL": "0"})
assert recorded == host, f"recorded {recorded} != host {host}"
# kill switch: STRATA_METAL_BELL_DIRECT=0 stays off and matches host reference
off_out, err = run("--no-graphs", *DEFER, env={"STRATA_METAL_BELL_DIRECT": "0"})
assert NOTE not in err and off_out == recorded, (off_out, recorded, err)
# default ON (unset) and explicit "1" both run direct chunked doorbell across all chunk sizes
for base_env in ({}, {"STRATA_METAL_BELL_DIRECT": "1"}):
    for chunk in (None, "1", "3", "0"):
        env = dict(base_env)
        if chunk is not None:
            env["STRATA_METAL_BELL_CHUNK"] = chunk
        out, err = run("--no-graphs", *DEFER, env=env)
        assert NOTE in err, f"env={env}: the direct path did not run\n{err}"
        assert out == recorded, f"env={env}: {out} != {recorded}"
# a batch's steps: every sequence gives its answer alone (default ON without env var)
_, err = run("--no-graphs", *DEFER, "--batch", "2", "--check-batch", "2", "--check-stagger")
assert NOTE in err and err.count(" tokens as on its own") == 2, err
# not without --defer-rank
_, err = run("--no-graphs", env={"STRATA_METAL_BELL_DIRECT": "1"})
assert NOTE not in err, err
# BasinKV UVA: direct chunked doorbell runs by default and matches host / kill-switch output
bkv = ("--basinkv", "--basinkv-resident", "256")
bkv_host, _ = run("--no-graphs", *DEFER, *bkv, env={"STRATA_METAL_BELL": "0"})
bkv_off, err_off = run("--no-graphs", *DEFER, *bkv, env={"STRATA_METAL_BELL_DIRECT": "0"})
assert NOTE not in err_off and bkv_off == bkv_host, (bkv_off, bkv_host, err_off)
bkv_on, err_on = run("--no-graphs", *DEFER, *bkv)
assert NOTE in err_on and bkv_on == bkv_host, (bkv_on, bkv_host, err_on)
print("bell_direct_test: ok")
