"""--ple-direct / --ple-mmap / STRATA_PLE_DIRECT on the tiny qwen4exp model: the default maps the PLE table as
before, every mode gives the same tokens, a flag overrides the variable, and auto picks by host RAM."""
import os
import subprocess
import sys

exe, model = sys.argv[1:3]
DIRECT = "PLE table read through the direct row reader"


def run(*flags, env=None):
    e = {k: v for k, v in os.environ.items() if k != "STRATA_PLE_DIRECT"}
    e.update(env or {})
    r = subprocess.run([exe, "--model", model, "--tokens", "1,2,3,4,5,6,7,8,9,10,11", "--max-new", "8",
                        "--max-context", "128", "--prompt-batch", "32", "--threads", "2", "--no-draft", *flags],
                       capture_output=True, text=True, timeout=120, env=e)
    assert r.returncode == 0, f"rc={r.returncode} {flags} {env}\n{r.stderr}"
    return r.stdout.strip().splitlines()[0], r.stderr


base, err = run()
assert DIRECT not in err and "STRATA_PLE_DIRECT" not in err, err
cases = [
    ((("--ple-mmap",), None), False),
    ((("--ple-direct",), None), True),
    (((), {"STRATA_PLE_DIRECT": "1"}), True),
    (((), {"STRATA_PLE_DIRECT": "0"}), False),
    ((("--ple-mmap",), {"STRATA_PLE_DIRECT": "1"}), False),
    ((("--ple-direct",), {"STRATA_PLE_DIRECT": "0"}), True),
    ((("--ple-direct", "--ple-mmap"), None), False),
    (((), {"STRATA_PLE_DIRECT": "bogus"}), False),
]
for (flags, env), direct in cases:
    out, err = run(*flags, env=env)
    assert (DIRECT in err) == direct, f"{flags} {env}: direct={DIRECT in err}\n{err}"
    assert out == base, f"{flags} {env}: tokens differ: {out} != {base}"
# auto: this tiny table plus 8 GiB fits in any test host's RAM, so the table is mapped
out, err = run(env={"STRATA_PLE_DIRECT": "auto"})
assert "STRATA_PLE_DIRECT=auto: mapped" in err and DIRECT not in err, err
assert out == base
print("ple_mode_test: ALL PASSED")
