"""Build the optional _fast_stream CPython extension in terminal/serve/.

Falls back gracefully when a C compiler or Python headers are unavailable so pure-Python
streaming remains unaffected.

    python terminal/serve/build_fast_stream.py [--force] [--best-effort] [--quiet]
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

SERVE_DIR = Path(__file__).resolve().parent
SRC_PATH = SERVE_DIR / "_fast_stream.c"
if str(SERVE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR.parent))
from strata_control.childenv import windows_no_window_kwargs  # noqa: E402


def extension_path() -> Path:
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return SERVE_DIR / f"_fast_stream{suffix}"


def _find_compiler() -> str | None:
    env_cc = os.environ.get("CC", "").strip()
    if env_cc:
        found = shutil.which(env_cc.split()[0])
        if found:
            return found
    for name in ("cc", "clang", "gcc"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _python_includes() -> list[str]:
    paths = sysconfig.get_paths()
    inc_dirs: list[str] = []
    for key in ("include", "platinclude"):
        p = paths.get(key)
        if p and p not in inc_dirs and (Path(p) / "Python.h").is_file():
            inc_dirs.append(p)
    return inc_dirs


def build_fast_stream(*, force: bool = False, quiet: bool = False) -> tuple[bool, str]:
    """Compile _fast_stream.c into terminal/serve/_fast_stream<EXT_SUFFIX>.

    Returns (ok, message). Never raises on missing compiler/headers or build error.
    """
    if not SRC_PATH.is_file():
        return False, f"missing source: {SRC_PATH}"
    out = extension_path()
    if not force and out.is_file():
        try:
            if out.stat().st_mtime >= SRC_PATH.stat().st_mtime:
                return True, f"up to date: {out}"
        except OSError:
            pass
    if os.name == "nt" or sys.platform == "win32":
        return False, "automatic cc build skipped on Windows (pure-Python fallback active)"
    cc = _find_compiler()
    if not cc:
        return False, "no C compiler (cc/clang/gcc) found (pure-Python fallback active)"
    inc_dirs = _python_includes()
    if not inc_dirs:
        return False, "Python.h not found for active interpreter (pure-Python fallback active)"

    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    cmd = [cc, "-O3", "-shared", "-fPIC", *[f"-I{d}" for d in inc_dirs]]
    if sys.platform == "darwin":
        cmd += ["-undefined", "dynamic_lookup"]
    cmd += [str(SRC_PATH), "-o", str(tmp)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, **windows_no_window_kwargs())
        if proc.returncode != 0 or not tmp.is_file():
            err = (proc.stderr or proc.stdout or "").strip()
            return False, f"compile failed ({cc}): {err[:300]}"
        os.replace(tmp, out)
        if not quiet:
            print(f"[strata] built _fast_stream extension: {out.name}", flush=True)
        return True, f"built: {out}"
    except OSError as e:
        return False, f"compile error: {e}"
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build optional terminal/serve/_fast_stream C extension.")
    ap.add_argument("--force", action="store_true", help="rebuild even if extension is up to date")
    ap.add_argument("--best-effort", action="store_true", help="exit 0 even if compiler/headers are unavailable")
    ap.add_argument("--quiet", action="store_true", help="suppress status messages")
    args = ap.parse_args(argv)
    ok, msg = build_fast_stream(force=args.force, quiet=args.quiet)
    if not ok and not args.quiet:
        print(f"[strata] _fast_stream: {msg}", file=sys.stderr, flush=True)
    return 0 if (ok or args.best_effort) else 1


if __name__ == "__main__":
    raise SystemExit(main())
