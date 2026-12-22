"""Generate (or explicitly run) a portable adaptation of the measured CLI command."""
import argparse
import gzip
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True, type=pathlib.Path)
    p.add_argument("--model", required=True, type=pathlib.Path)
    p.add_argument("--draft", required=True, type=pathlib.Path)
    p.add_argument("--length", required=True, type=int, choices=[8192, 32768, 131072, 261888])
    p.add_argument("--ple-direct", action="store_true")
    p.add_argument("--run", action="store_true", help="explicitly run; default only prints command")
    a = p.parse_args()
    c = json.loads((ROOT / "configuration.json").read_text())
    out = {8192: 384, 32768: 192, 131072: 128, 261888: 128}[a.length]
    for k in ("engine", "model", "draft"):
        setattr(a, k, getattr(a, k).resolve())
    with tempfile.TemporaryDirectory(prefix="poly-benchmark-") as work:
        work = pathlib.Path(work)
        profile = work / "experts.txt"
        tokens = work / "tokens.txt"
        shutil.copyfile(ROOT / "prompts/profile-input.txt", profile)
        with gzip.open(ROOT / f"prompts/heldout-{a.length}.txt.gz", "rb") as src, tokens.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        replace = {"<MODEL_GGUF>": str(a.model), "<MTP_GGUF>": str(a.draft), "<PROFILE_COPY>": str(profile)}
        args = [replace.get(v, v) for v in c["args"] if a.ple_direct or v != "--ple-direct"]
        cmd = ["systemd-run", "--user", "--scope", "--quiet"]
        for k, v in c["cli_scope"].items():
            cmd += ["-p", f"{k}={v}"]
        cmd += [str(a.engine), *args, "--tokens", "@" + str(tokens), "--max-new", str(out),
                "--temperature", "0.7", "--top-p", "0.95", "--top-k", "40", "--min-p", "0", "--seed", "42"]
        env = dict(os.environ, **c["env"])
        print(" ".join(shlex.quote(v) for v in cmd), flush=True)
        if not a.run:
            print("Dry run: temporary inputs are removed on exit; rerun with --run to execute.")
            return
        for n in ("strata-poly", "llama-server", "codex", "ollama"):
            if subprocess.run(["pgrep", "-x", n], stdout=subprocess.DEVNULL).returncode == 0:
                raise SystemExit(f"Another inference workload is active: {n}")
        available = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable:")))
        if available < 16 * 1024**2:
            raise SystemExit("Available RAM below the original 16 GiB startup guard")
        for f in (a.engine, a.model, a.draft):
            if not f.is_file():
                raise SystemExit(f"Missing file: {f}")
        subprocess.run(cmd, env=env, cwd=a.engine.parent, check=True)

if __name__ == "__main__":
    main()
