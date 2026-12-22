"""Build, verify, and package ready-made PolyStrata (`strata-poly` + `strata-vision`) release archives.

Supports Windows x64 CUDA 13 (.zip), Linux x64 CUDA 13 (.tar.gz), and macOS arm64 Metal (.tar.gz)
matching `terminal/setup.py`'s `get_poly_prebuilt()` / `poly_asset()` naming and `BUILD.json` contract:

  - Safe fingerprint-checked incremental builds (reuses build dirs only when compiler versions,
    CUDA archs, CMake definitions, platform, and launcher match; wipes cleanly on drift or `--clean`).
  - Zero-diff binary reuse (`--reuse-engine-from` / `--reuse-vision-from`) verified strictly against
    `setup.source_hash(setup.ENGINE_SOURCES)` / `VISION_SOURCES`, platform, backend, and toolkit.
  - Persistent `ccache`/`sccache` compiler-launcher support (`--compiler-launcher`), with opt-in
    MSVC `/Z7` embedded debug info (`STRATA_POLY_MSVC_Z7=ON`) so Windows `.cpp` objects hit cache.
  - Linux CUDA 13.0 Python wheel constraint checks against `tools/packaging/constraints-cuda13.0.txt`
    (prevents `nvidia-nvvm>=13.1` / `ptxas Unsupported .version 9.5` drift).
  - Windows `cublas64_13.dll` auto-discovery for smoke tests (prevents `0xC0000135`).
  - Dynamic macOS `.metal` shader discovery from `engine/metal/src/poly/*.metal`.
  - Machine-readable G0 attestation sidecars (`polystrata.g0-attestation/v1`) and source-archive
    SHA-256 / `SHA256SUMS.txt` helpers.

Run from `terminal/` on a clean checkout of the release commit:

    .venv/bin/python tools/make_poly_release.py OUT_DIR [--tag v0.2.20-poly.17]
    .venv\\Scripts\\python.exe tools\\make_poly_release.py OUT_DIR [--clean | --reuse-build]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable, Mapping, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
REPO_ROOT = ROOT.parent
PACKAGING_DIR = REPO_ROOT / "tools" / "packaging"
CUDA13_0_CONSTRAINTS = PACKAGING_DIR / "constraints-cuda13.0.txt"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import binary_deps  # noqa: E402
import poly_build_cache as pbc  # noqa: E402
import setup  # noqa: E402

ARCHS = [75, 80, 86, 89, 120]   # RTX 20, A100/A-series, RTX 30, RTX 40, RTX 50
BUILD_FINGERPRINT_SCHEMA = "polystrata.build-fingerprint/v1"
BUILD_FINGERPRINT_FILE = ".polystrata-build-fingerprint.json"
G0_ATTESTATION_SCHEMA = "polystrata.g0-attestation/v1"
SOURCE_ARCHIVE_SHA256_SCHEMA = "polystrata.source-archive-sha256/v1"
MACOS_MIN_OS = "15.0"
WINDOWS_STATUS_DLL_NOT_FOUND = (0xC0000135, -1073741515)
HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")
REQUIRED_QUANT_HEADER_GUARD = "#ifndef GGML_COMMON_DECL"


class ReuseMismatchError(ValueError):
    """Raised when a `--reuse-*-from` candidate fails strict fail-closed compatibility checks."""


# ---------------------------------------------------------------------------
# Platform and asset helpers
# ---------------------------------------------------------------------------

def detect_target_platform() -> tuple[str, str]:
    """Return `(platform_key, backend)` for the current host."""
    if setup.WIN:
        return "win32-x64", "cuda"
    if sys.platform.startswith("linux") and not setup.is_arm64():
        return "linux-x64", "cuda"
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "darwin-arm64", "metal"
    sys.exit(
        f"unsupported release host platform: sys.platform={sys.platform!r}, machine={platform.machine()!r} "
        "(expected win32-x64, linux-x64, or darwin-arm64)"
    )


def normalize_platform(value: str) -> str:
    """Normalize BUILD.json / CLI platform names into canonical attestation platform keys."""
    raw = str(value).strip().lower()
    mapping = {
        "win32-x64": "win32-x64",
        "windows-x64": "win32-x64",
        "windows-x86_64": "win32-x64",
        "linux-x64": "linux-x64",
        "linux-x86_64": "linux-x64",
        "darwin-arm64": "darwin-arm64",
        "macos-arm64": "darwin-arm64",
    }
    if raw not in mapping:
        raise ValueError(f"unsupported platform name: {value!r}")
    return mapping[raw]


def build_json_platform(platform_key: str) -> str:
    """Map canonical platform key to `BUILD.json`'s `platform` field."""
    key = normalize_platform(platform_key)
    return {"win32-x64": "windows-x64", "linux-x64": "linux-x64", "darwin-arm64": "macos-arm64"}[key]


def executable_names(platform_key: str) -> tuple[str, str]:
    """Return `(poly_exe_name, vision_exe_name)` for `platform_key`."""
    if normalize_platform(platform_key) == "win32-x64":
        return "strata-poly.exe", "strata-vision.exe"
    return "strata-poly", "strata-vision"


def poly_release_asset_name(platform_key: str, combined_src: str | None = None) -> str:
    """Return the release archive filename expected by `setup.py` for `platform_key`."""
    key = normalize_platform(platform_key)
    src = combined_src or setup.source_hash(setup.ENGINE_SOURCES + setup.VISION_SOURCES)
    if key == "win32-x64":
        return f"strata-poly-windows-x64-{src}.zip"
    if key == "linux-x64":
        return f"strata-poly-linux-x64-cuda13-{src}.tar.gz"
    return f"strata-poly-macos-arm64-{src}.tar.gz"


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of `path`."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    """Return current UTC time formatted as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`)."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _arch_sort_key(token: str) -> tuple[int, str]:
    m = re.search(r"(\d+)(a?)$", token)
    return (int(m.group(1)), m.group(2)) if m else (0, token)


def _norm_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def _parse_version_tuple(version: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", version.split("+", 1)[0])]
    return tuple(nums) if nums else (0,)


def _version_in_bounds(version: str, lo: tuple[int, ...], hi: tuple[int, ...]) -> bool:
    v = _parse_version_tuple(version)
    width = max(len(v), len(lo), len(hi))
    vp = v + (0,) * (width - len(v))
    lop = lo + (0,) * (width - len(lo))
    hip = hi + (0,) * (width - len(hi))
    return lop <= vp < hip


# ---------------------------------------------------------------------------
# Linux CUDA 13.0 wheel/toolchain pinning check
# ---------------------------------------------------------------------------

def parse_cuda_wheel_constraints(path: Path = CUDA13_0_CONSTRAINTS) -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Parse `<pkg>>=<lo>,<<hi>` bounds from `constraints-cuda13.0.txt`."""
    bounds: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z0-9_.-]+)\s*>=\s*([0-9.]+)\s*,\s*<\s*([0-9.]+)", line)
        if not m:
            raise ValueError(f"unsupported constraint syntax in {path}: {line!r}")
        bounds[_norm_pkg_name(m.group(1))] = (_parse_version_tuple(m.group(2)), _parse_version_tuple(m.group(3)))
    return bounds


def _scan_site_packages_metadata(site_packages: Iterable[Path]) -> dict[str, str]:
    found: dict[str, str] = {}
    for sp in site_packages:
        sp_path = Path(sp)
        if not sp_path.is_dir():
            continue
        for meta_file in sorted(sp_path.glob("*.dist-info/METADATA")):
            try:
                text = meta_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            name = version = ""
            for line in text.splitlines():
                if not line:
                    break
                if line.startswith("Name:"):
                    name = _norm_pkg_name(line.split(":", 1)[1])
                elif line.startswith("Version:"):
                    version = line.split(":", 1)[1].strip()
            if name and version:
                found[name] = version
    return found


def check_cuda13_toolchain_wheels(
    nvcc_path: str | Path | None = None,
    *,
    constraints_path: Path = CUDA13_0_CONSTRAINTS,
    installed_versions: Mapping[str, str] | None = None,
    site_packages: Iterable[Path] | None = None,
) -> list[str]:
    """Verify installed NVIDIA CUDA Python wheels satisfy CUDA 13.0 bounds (`>=13.0,<13.1`).

    Prevents `uv` / `pip` from pairing `nvidia-nvvm==13.5.*` (emitting PTX ISA 9.5) with
    `nvcc 13.0` (`ptxas fatal : Unsupported .version 9.5`). Returns a list of error strings.
    """
    bounds = parse_cuda_wheel_constraints(constraints_path)
    versions: dict[str, str] = {}
    if installed_versions is not None:
        for k, v in installed_versions.items():
            versions[_norm_pkg_name(k)] = str(v).strip()
    else:
        for dist in importlib.metadata.distributions():
            name = dist.metadata.get("Name")
            if name and dist.version:
                versions[_norm_pkg_name(name)] = dist.version.strip()
        sp_dirs: list[Path] = list(site_packages or [])
        if nvcc_path:
            p = Path(nvcc_path).resolve()
            for parent in p.parents:
                if parent.name == "site-packages":
                    sp_dirs.append(parent)
                    break
        versions.update(_scan_site_packages_metadata(sp_dirs))

    errors: list[str] = []
    for pkg, (lo, hi) in sorted(bounds.items()):
        ver = versions.get(pkg)
        if not ver:
            continue
        if not _version_in_bounds(ver, lo, hi):
            lo_s = ".".join(map(str, lo))
            hi_s = ".".join(map(str, hi))
            errors.append(
                f"{pkg}=={ver} is outside CUDA 13.0 constraint >={lo_s},<{hi_s} "
                f"(mismatched CUDA wheels such as nvidia-nvvm>=13.1 break nvcc 13.0 ptxas with "
                f"'Unsupported .version 9.5'); reinstall with '-c {constraints_path}'"
            )
    return errors


# ---------------------------------------------------------------------------
# Windows cublas64_13.dll auto-discovery for smoke tests
# ---------------------------------------------------------------------------

def dir_contains_dll(directory: Path, dll_name: str) -> bool:
    """Return True if `directory` contains `dll_name` (case-insensitive)."""
    d = Path(directory)
    if not d.is_dir():
        return False
    if (d / dll_name).is_file():
        return True
    target = dll_name.lower()
    try:
        return any(entry.name.lower() == target and entry.is_file() for entry in d.iterdir())
    except OSError:
        return False


def _candidate_cuda_bin_dirs(root: Path) -> list[Path]:
    dirs: list[Path] = []
    bin_dir = root / "bin"
    for cand in (bin_dir / "x64", bin_dir):
        dirs.append(cand)
    if bin_dir.is_dir():
        try:
            for sub in sorted(bin_dir.iterdir()):
                if sub.is_dir() and sub not in dirs:
                    dirs.append(sub)
        except OSError:
            pass
    return dirs


def discover_windows_cuda13_dll_dirs(
    nvcc: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    site_packages: Iterable[Path] | None = None,
    extra_roots: Iterable[Path] | None = None,
) -> list[Path]:
    """Probe CUDA 13 runtime DLL directories on Windows for `cublas64_13.dll` and siblings.

    Directories containing `cublas64_13.dll` are placed first, followed by sibling runtime
    directories containing `cublasLt64_13.dll` or `cudart64_13.dll`.
    """
    env_map = os.environ if env is None else env
    candidates: list[Path] = []

    if nvcc:
        nvcc_p = Path(nvcc)
        candidates.extend([nvcc_p.parent / "x64", nvcc_p.parent])
        candidates.extend(_candidate_cuda_bin_dirs(nvcc_p.parent.parent))

    for var in ("CUDA_PATH_V13_0", "CUDA_PATH"):
        val = env_map.get(var)
        if val:
            candidates.extend(_candidate_cuda_bin_dirs(Path(val)))

    if extra_roots is not None:
        roots = [Path(r) for r in extra_roots]
    else:
        roots = [Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0")]
    for root in roots:
        candidates.extend(_candidate_cuda_bin_dirs(root))

    sp_list = list(site_packages) if site_packages is not None else [
        Path(p) for p in sys.path if p.endswith("site-packages")
    ]
    for sp in sp_list:
        nv = Path(sp) / "nvidia"
        if not nv.is_dir():
            continue
        for rel in (
            Path("cu13") / "bin" / "x86_64",
            Path("cu13") / "bin",
            Path("cublas") / "bin",
            Path("cuda_runtime") / "bin",
        ):
            candidates.append(nv / rel)
        for dll in ("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"):
            try:
                for hit in sorted(nv.rglob(dll)):
                    if hit.is_file():
                        candidates.append(hit.parent)
            except OSError:
                pass

    if site_packages is None:
        try:
            for d in setup.cuda_lib_dirs(13):
                candidates.append(Path(d))
        except Exception:
            pass

    path_val = ""
    for k, v in env_map.items():
        if k.upper() == "PATH":
            path_val = v
            break
    if path_val:
        for entry in path_val.split(os.pathsep):
            if entry.strip():
                candidates.append(Path(entry.strip()))

    cublas_dirs: list[Path] = []
    sibling_dirs: list[Path] = []
    seen: set[str] = set()
    for cand in candidates:
        key = os.path.normcase(os.path.normpath(str(cand)))
        if key in seen or not cand.is_dir():
            continue
        if dir_contains_dll(cand, "cublas64_13.dll"):
            seen.add(key)
            cublas_dirs.append(cand)
        elif dir_contains_dll(cand, "cudart64_13.dll") or dir_contains_dll(cand, "cublasLt64_13.dll"):
            seen.add(key)
            sibling_dirs.append(cand)
    return cublas_dirs + sibling_dirs


def build_windows_smoke_env(
    nvcc: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    site_packages: Iterable[Path] | None = None,
    extra_roots: Iterable[Path] | None = None,
) -> tuple[dict[str, str], list[Path], bool]:
    """Return `(updated_env, discovered_dll_dirs, has_cublas64_13)` with CUDA 13 DLL dirs prepended to `PATH`."""
    base_env = dict(os.environ if env is None else env)
    dll_dirs = discover_windows_cuda13_dll_dirs(
        nvcc, env=base_env, site_packages=site_packages, extra_roots=extra_roots
    )
    has_cublas = any(dir_contains_dll(d, "cublas64_13.dll") for d in dll_dirs)

    existing_path_parts: list[str] = []
    for k in list(base_env):
        if k.upper() == "PATH":
            val = base_env.pop(k)
            if val:
                existing_path_parts.extend(p for p in val.split(os.pathsep) if p)

    merged: list[str] = []
    seen: set[str] = set()
    for p in [str(d) for d in dll_dirs] + existing_path_parts:
        nk = os.path.normcase(os.path.normpath(p))
        if nk not in seen:
            seen.add(nk)
            merged.append(p)
    base_env["PATH"] = os.pathsep.join(merged)
    return base_env, dll_dirs, has_cublas


def run_smoke_tests(
    poly_exe: Path,
    vision_exe: Path | None,
    *,
    platform_key: str,
    env: Mapping[str, str] | None = None,
    nvcc: str | Path | None = None,
    site_packages: Iterable[Path] | None = None,
    extra_roots: Iterable[Path] | None = None,
) -> bool:
    """Run non-GPU smoke tests (`strata-poly --help` and optional `strata-vision --version`)."""
    key = normalize_platform(platform_key)
    run_env = dict(os.environ if env is None else env)
    dll_dirs: list[Path] = []
    if key == "win32-x64":
        run_env, dll_dirs, has_cublas = build_windows_smoke_env(
            nvcc, env=run_env, site_packages=site_packages, extra_roots=extra_roots
        )
        if not has_cublas:
            sys.exit(
                "cublas64_13.dll could not be found in CUDA_PATH_V13_0, CUDA_PATH, standard "
                "CUDA v13.0 bin folders, or venv nvidia/ packages; refusing to run Windows smoke test "
                "(would fail with 0xC0000135 STATUS_DLL_NOT_FOUND). Install CUDA 13.0 toolkit or "
                "nvidia-cublas==13.0.2.14 / nvidia-cuda-runtime==13.0.96."
            )
    elif key == "linux-x64":
        lib_dirs: list[str] = []
        if nvcc:
            lib64 = Path(nvcc).resolve().parent.parent / "lib64"
            if lib64.is_dir():
                lib_dirs.append(str(lib64))
        for cand in ("/usr/local/cuda-13.0/lib64", "/usr/local/cuda/lib64"):
            if Path(cand).is_dir() and cand not in lib_dirs:
                lib_dirs.append(cand)
        for d in setup.cuda_lib_dirs(13):
            if d not in lib_dirs:
                lib_dirs.append(d)
        prev = run_env.get("LD_LIBRARY_PATH", "")
        if prev:
            lib_dirs.append(prev)
        if lib_dirs:
            run_env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs)

    chk = subprocess.run([str(poly_exe), "--help"], capture_output=True, text=True, env=run_env)
    if chk.returncode not in (0, 2):
        hint = ""
        if key == "win32-x64" and chk.returncode in WINDOWS_STATUS_DLL_NOT_FOUND:
            hint = (
                f"\nWindows exit 0xC0000135 (STATUS_DLL_NOT_FOUND): verify cublas64_13.dll / "
                f"cudart64_13.dll are accessible (searched dirs: {[str(d) for d in dll_dirs]})."
            )
        sys.exit(f"{poly_exe} --help failed (exit {chk.returncode}):\n{chk.stderr}{hint}")

    if vision_exe is not None:
        vchk = subprocess.run([str(vision_exe), "--version"], capture_output=True, text=True, env=run_env)
        if vchk.returncode != 0:
            hint = ""
            if key == "win32-x64" and vchk.returncode in WINDOWS_STATUS_DLL_NOT_FOUND:
                hint = (
                    f"\nWindows exit 0xC0000135 (STATUS_DLL_NOT_FOUND): verify CUDA 13.0 DLLs "
                    f"(searched dirs: {[str(d) for d in dll_dirs]})."
                )
            sys.exit(f"{vision_exe} --version failed (exit {vchk.returncode}):\n{vchk.stderr}{hint}")
    return True


# ---------------------------------------------------------------------------
# Compiler launcher (ccache / sccache) and MSVC /Z7 support
# ---------------------------------------------------------------------------

def _classify_launcher(path_or_name: str) -> str:
    stem = Path(path_or_name).stem.lower()
    if stem == "ccache":
        return "ccache"
    if stem == "sccache":
        return "sccache"
    return "custom"


def resolve_compiler_launcher(
    spec: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which=shutil.which,
) -> tuple[str | None, str]:
    """Resolve compiler launcher (`auto`, `none`, `ccache`, `sccache`, or explicit path).

    In `auto` mode, `ccache` is preferred over `sccache` because `ccache` caches both C/C++
    and CUDA `.cu` objects, whereas `sccache` fails on PolyStrata's `nvcc` fatbinary steps (#6172).
    """
    env_map = os.environ if env is None else env
    raw = spec if spec is not None else env_map.get("STRATA_POLY_COMPILER_LAUNCHER", "auto")
    token = (raw or "").strip()
    if not token or token.lower() in ("none", "off", "0", "false"):
        return None, "none"
    if token.lower() == "auto":
        for name in ("ccache", "sccache"):
            hit = which(name)
            if hit:
                return str(hit), name
        return None, "none"
    p = Path(token)
    if p.is_file():
        return str(p), _classify_launcher(str(p))
    hit = which(token)
    if hit:
        return str(hit), _classify_launcher(str(hit))
    sys.exit(f"requested --compiler-launcher {token!r} was not found on PATH or as an existing file")


def compiler_launcher_cmake_defs(
    launcher_path: str | None,
    launcher_kind: str,
    *,
    enable_cuda: bool = True,
    is_windows: bool = False,
    msvc_z7: bool | None = None,
    is_engine: bool = True,
) -> list[str]:
    """Return CMake `-D` flags for compiler caching and opt-in MSVC `/Z7` embedded debug info."""
    defs: list[str] = []
    if launcher_path:
        norm = launcher_path.replace("\\", "/") if is_windows else launcher_path
        defs.append(f"-DCMAKE_C_COMPILER_LAUNCHER={norm}")
        defs.append(f"-DCMAKE_CXX_COMPILER_LAUNCHER={norm}")
        if enable_cuda and launcher_kind != "sccache":
            # sccache fails on PolyStrata's multi-arch nvcc fatbinary step (#6172), so only attach
            # CUDA_COMPILER_LAUNCHER when using ccache or a custom CUDA-capable launcher.
            defs.append(f"-DCMAKE_CUDA_COMPILER_LAUNCHER={norm}")

    use_z7 = msvc_z7 if msvc_z7 is not None else (is_windows and is_engine and launcher_path is not None)
    if is_windows and is_engine and use_z7:
        defs.append("-DSTRATA_POLY_MSVC_Z7=ON")
    return defs


def engine_speedup_cmake_defs(
    *,
    minimal_upstream: bool = True,
    nvcc_threads: int = 0,
    gpu_job_pool: int = 0,
) -> list[str]:
    """Return explicit CMake `-D` cache overrides for strata-poly build speedups (minimal upstream lib and GPU parallelism)."""
    return [
        f"-DSTRATA_POLY_MINIMAL_UPSTREAM={'ON' if minimal_upstream else 'OFF'}",
        f"-DSTRATA_POLY_NVCC_THREADS={max(0, int(nvcc_threads))}",
        f"-DSTRATA_POLY_GPU_JOB_POOL={max(0, int(gpu_job_pool))}",
    ]


# ---------------------------------------------------------------------------
# Deterministic build fingerprinting & safe incremental build directories
# ---------------------------------------------------------------------------

def compute_build_fingerprint(
    *,
    target: str,
    platform_key: str,
    backend: str,
    compiler_versions: Mapping[str, str],
    cuda_archs: Sequence[int],
    cmake_defs: Sequence[str],
    launcher: str | None,
    launcher_kind: str,
) -> dict:
    """Build a deterministic JSON-serializable fingerprint of all ABI-relevant build inputs."""
    payload = {
        "schema": BUILD_FINGERPRINT_SCHEMA,
        "target": target,
        "platform": normalize_platform(platform_key),
        "backend": backend,
        "compiler_versions": {str(k): str(v) for k, v in sorted(compiler_versions.items())},
        "cuda_archs": [int(a) for a in cuda_archs],
        "cmake_defs": [str(d) for d in cmake_defs],
        "launcher": str(launcher or ""),
        "launcher_kind": str(launcher_kind),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**payload, "digest": hashlib.sha256(canonical).hexdigest()}


def read_build_fingerprint(bdir: Path) -> dict | None:
    """Read an existing build fingerprint from `bdir`, or None if missing/corrupt."""
    fp_path = Path(bdir) / BUILD_FINGERPRINT_FILE
    if not fp_path.is_file():
        return None
    try:
        data = json.loads(fp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_build_fingerprint(bdir: Path, fingerprint: dict) -> Path:
    """Write `fingerprint` atomically inside `bdir`."""
    bdir = Path(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    fp_path = bdir / BUILD_FINGERPRINT_FILE
    tmp_path = bdir / f"{BUILD_FINGERPRINT_FILE}.tmp"
    tmp_path.write_text(json.dumps(fingerprint, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, fp_path)
    return fp_path


def prepare_poly_build_dir(
    poly: Path,
    reuse_build: bool = False,
    *,
    fingerprint: dict | None = None,
    clean: bool = False,
) -> bool:
    """Prepare a build directory safely (fail-closed).

    Returns True when an existing build directory is reused, False when freshly wiped/created.
      - `clean=True`: unconditionally wipes `poly` (clearing any stale fingerprint).
      - `reuse_build=True`: keeps `poly` unconditionally (legacy local iteration mode).
      - `fingerprint` provided: reuses `poly` only if `.polystrata-build-fingerprint.json` matches
        byte-for-byte; otherwise wipes cleanly to prevent stale-object ABI drift.
      - `fingerprint is None` and `reuse_build=False`: wipes `poly` cleanly (default legacy contract).

    On any clean create/wipe (False return), callers must write the fingerprint via
    `write_build_fingerprint()` only after `cmake_build()` succeeds so an interrupted build
    cannot be mistakenly reused on the next invocation.
    """
    poly = Path(poly)
    if clean:
        if poly.exists():
            shutil.rmtree(poly)
        poly.mkdir(parents=True, exist_ok=True)
        return False

    if reuse_build:
        poly.mkdir(parents=True, exist_ok=True)
        return True

    if fingerprint is not None:
        if poly.is_dir() and read_build_fingerprint(poly) == fingerprint:
            return True
        if poly.exists():
            shutil.rmtree(poly)
        poly.mkdir(parents=True, exist_ok=True)
        return False

    if poly.exists():
        shutil.rmtree(poly)
    poly.mkdir(parents=True, exist_ok=True)
    return False


# ---------------------------------------------------------------------------
# Zero-diff binary reuse (--reuse-engine-from / --reuse-vision-from)
# ---------------------------------------------------------------------------

def _safe_extract_archive(archive: Path, dst: Path) -> Path:
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    root = dst.resolve()
    name_low = archive.name.lower()
    if name_low.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                rel = Path(info.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ReuseMismatchError(f"unsafe zip member path: {info.filename}")
                target = (dst / rel).resolve()
                if target != root and not target.is_relative_to(root):
                    raise ReuseMismatchError(f"zip member escapes target directory: {info.filename}")
            zf.extractall(dst)
        return dst
    if name_low.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                rel = Path(member.name)
                if rel.is_absolute() or ".." in rel.parts or member.issym() or member.islnk():
                    raise ReuseMismatchError(f"unsafe tar member: {member.name}")
                target = (dst / rel).resolve()
                if target != root and not target.is_relative_to(root):
                    raise ReuseMismatchError(f"tar member escapes target directory: {member.name}")
            if hasattr(tarfile, "data_filter"):
                tf.extractall(dst, filter="data")
            else:
                tf.extractall(dst)
        return dst
    raise ReuseMismatchError(f"unsupported reuse archive format: {archive}")


def _check_binary_format(path: Path, platform_key: str) -> None:
    try:
        head = path.read_bytes()[:4]
    except OSError as exc:
        raise ReuseMismatchError(f"could not read candidate binary {path}: {exc}") from exc
    if not head:
        raise ReuseMismatchError(f"candidate binary is empty: {path}")
    key = normalize_platform(platform_key)
    if key == "win32-x64" and head[:2] != b"MZ":
        raise ReuseMismatchError(f"candidate binary {path.name} is not a Windows PE executable")
    if key == "linux-x64" and head != b"\x7fELF":
        raise ReuseMismatchError(f"candidate binary {path.name} is not a Linux ELF executable")
    if key == "darwin-arm64" and head not in (
        b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
    ):
        raise ReuseMismatchError(f"candidate binary {path.name} is not a macOS Mach-O executable")


def verify_reuse_candidate(
    candidate_dir: Path,
    *,
    component: str,
    expected_hash: str,
    platform_key: str,
    backend: str,
    required_archs: Sequence[int] = ARCHS,
    expected_toolkit: int | None = 13,
    expected_cuda_mm: str | None = "13.0",
    expected_metal_hash: str | None = None,
    check_binary_magic: bool = True,
) -> dict:
    """Strictly validate a prebuilt candidate directory for zero-diff reuse (fail-closed)."""
    if component not in ("engine", "vision"):
        raise ValueError(f"unknown component: {component!r}")
    key = normalize_platform(platform_key)
    cand = Path(candidate_dir)
    if not cand.is_dir():
        raise ReuseMismatchError(f"reuse directory not found: {cand}")
    bjson = cand / "BUILD.json"
    if not bjson.is_file():
        raise ReuseMismatchError(f"candidate is missing BUILD.json: {cand}")
    try:
        meta = json.loads(bjson.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReuseMismatchError(f"candidate BUILD.json is unreadable or invalid JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise ReuseMismatchError("candidate BUILD.json must be a JSON object")

    # 1. Source hash match (strictly fail-closed across both legacy and explicit field names)
    if component == "engine":
        primary_key, explicit_key = "src", "engine_source_hash"
    else:
        primary_key, explicit_key = "vision_src", "vision_source_hash"
        if meta.get("vision") != "gpu":
            raise ReuseMismatchError(f"candidate BUILD.json vision={meta.get('vision')!r} (expected 'gpu')")

    h_primary = meta.get(primary_key)
    h_explicit = meta.get(explicit_key)
    if h_primary is None and h_explicit is None:
        raise ReuseMismatchError(f"candidate BUILD.json missing both '{primary_key}' and '{explicit_key}'")
    if h_primary is not None and h_explicit is not None and h_primary != h_explicit:
        raise ReuseMismatchError(f"candidate BUILD.json disagrees between {primary_key}={h_primary!r} and {explicit_key}={h_explicit!r}")
    actual_hash = h_explicit if h_explicit is not None else h_primary
    if not isinstance(actual_hash, str) or actual_hash != expected_hash:
        raise ReuseMismatchError(
            f"{component} source hash mismatch: candidate {actual_hash!r} != current {expected_hash!r}"
        )

    if component == "engine" and key == "darwin-arm64" and expected_metal_hash:
        cand_metal = meta.get("metal_src")
        if not isinstance(cand_metal, str) or cand_metal != expected_metal_hash:
            raise ReuseMismatchError(
                f"macOS metal source hash mismatch: candidate {cand_metal!r} != current {expected_metal_hash!r}"
            )

    # 2. Platform compatibility
    cand_platform = meta.get("platform")
    if cand_platform is not None:
        try:
            norm_cand_platform = normalize_platform(str(cand_platform))
        except ValueError as exc:
            raise ReuseMismatchError(str(exc)) from exc
        if norm_cand_platform != key:
            raise ReuseMismatchError(f"platform mismatch: candidate {cand_platform!r} != target {key!r}")
    elif key != "win32-x64":
        raise ReuseMismatchError(f"candidate BUILD.json missing 'platform' for non-Windows target {key}")

    # 3. Backend / toolkit / architecture compatibility
    cand_backend = meta.get("backend")
    if backend == "cuda":
        if cand_backend is not None and str(cand_backend).lower() != "cuda":
            raise ReuseMismatchError(f"backend mismatch: candidate {cand_backend!r} != 'cuda'")
        if meta.get("archs") == "metal":
            raise ReuseMismatchError("backend mismatch: candidate archs='metal' for cuda target")
        if expected_toolkit is not None:
            tk = meta.get("toolkit", 13 if str(meta.get("cuda", "")).startswith("13.") else None)
            if isinstance(tk, bool) or tk != expected_toolkit:
                raise ReuseMismatchError(f"toolkit mismatch: candidate {tk!r} != {expected_toolkit!r}")
        if expected_cuda_mm is not None:
            cuda_str = str(meta.get("cuda") or "")
            if not cuda_str.startswith(expected_cuda_mm):
                raise ReuseMismatchError(f"CUDA version mismatch: candidate {cuda_str!r} does not match {expected_cuda_mm!r}")
        archs = meta.get("archs")
        if not isinstance(archs, list) or not all(isinstance(a, int) and not isinstance(a, bool) for a in archs):
            raise ReuseMismatchError(f"candidate BUILD.json archs must be a list of ints, got {archs!r}")
        missing_archs = sorted(set(int(a) for a in required_archs) - set(archs))
        if missing_archs:
            raise ReuseMismatchError(f"candidate BUILD.json archs missing required targets: {missing_archs}")
    elif backend == "metal":
        if cand_backend is not None and str(cand_backend).lower() != "metal":
            raise ReuseMismatchError(f"backend mismatch: candidate {cand_backend!r} != 'metal'")
        if meta.get("archs") != "metal":
            raise ReuseMismatchError(f"backend mismatch: expected archs='metal', got {meta.get('archs')!r}")
    else:
        raise ReuseMismatchError(f"unsupported backend: {backend!r}")

    # 4. Binary file presence and executable magic bytes
    poly_name, vision_name = executable_names(key)
    bin_name = poly_name if component == "engine" else vision_name
    bin_path = cand / bin_name
    if not bin_path.is_file():
        raise ReuseMismatchError(f"candidate missing binary {bin_name}: {cand}")
    if check_binary_magic:
        _check_binary_format(bin_path, key)

    return {"binary": bin_path, "meta": meta}


def resolve_reuse_candidate(
    source: Path,
    work_dir: Path,
    *,
    component: str,
    expected_hash: str,
    platform_key: str,
    backend: str,
    required_archs: Sequence[int] = ARCHS,
    expected_toolkit: int | None = 13,
    expected_cuda_mm: str | None = "13.0",
    expected_metal_hash: str | None = None,
    check_binary_magic: bool = True,
) -> dict:
    """Resolve a reuse candidate from either a directory or a `.zip`/`.tar.gz` archive."""
    src = Path(source)
    if not src.exists():
        raise ReuseMismatchError(f"reuse source does not exist: {src}")
    cand_dir = src if src.is_dir() else _safe_extract_archive(src, work_dir)
    return verify_reuse_candidate(
        cand_dir,
        component=component,
        expected_hash=expected_hash,
        platform_key=platform_key,
        backend=backend,
        required_archs=required_archs,
        expected_toolkit=expected_toolkit,
        expected_cuda_mm=expected_cuda_mm,
        expected_metal_hash=expected_metal_hash,
        check_binary_magic=check_binary_magic,
    )


# ---------------------------------------------------------------------------
# Dynamic macOS .metal shader discovery & staging
# ---------------------------------------------------------------------------

def discover_metal_poly_shaders(engine_dir: Path | None = None) -> list[Path]:
    """Dynamically list all `strata-poly` `.metal` shader sources under `engine/metal/src/poly/`."""
    eng = Path(engine_dir) if engine_dir is not None else setup.engine_src()
    poly_metal_dir = eng / "metal" / "src" / "poly"
    if not poly_metal_dir.is_dir():
        sys.exit(f"missing Metal shader directory: {poly_metal_dir}")
    shaders = sorted(poly_metal_dir.glob("*.metal"), key=lambda p: p.name)
    if not shaders:
        sys.exit(f"no .metal shader files found in {poly_metal_dir}")
    return shaders


def stage_metal_poly_runtime_files(stage_dir: Path, engine_dir: Path | None = None) -> list[str]:
    """Stage all dynamically discovered `.metal` shaders and `strata-quant-common.h` into `stage_dir/metal/`."""
    eng = Path(engine_dir) if engine_dir is not None else setup.engine_src()
    shaders = discover_metal_poly_shaders(eng)
    quant_hdr = eng / "include" / "strata" / "quant" / "strata-quant-common.h"
    if not quant_hdr.is_file():
        sys.exit(f"missing Metal quant header: {quant_hdr}")
    hdr_text = quant_hdr.read_text(encoding="utf-8", errors="replace")
    if REQUIRED_QUANT_HEADER_GUARD not in hdr_text:
        sys.exit(f"{quant_hdr} does not contain expanded quant header text ({REQUIRED_QUANT_HEADER_GUARD})")

    metal_dst = Path(stage_dir) / "metal"
    if metal_dst.exists():
        shutil.rmtree(metal_dst)
    metal_dst.mkdir(parents=True, exist_ok=True)
    for shader in shaders:
        shutil.copy2(shader, metal_dst / shader.name)
    shutil.copy2(quant_hdr, metal_dst / "strata-quant-common.h")

    expected_names = [p.name for p in shaders]
    staged_names = sorted(p.name for p in metal_dst.glob("*.metal"))
    if staged_names != expected_names:
        sys.exit(f"staged .metal shaders mismatch: expected {expected_names}, got {staged_names}")
    return staged_names


# ---------------------------------------------------------------------------
# BUILD.json construction and G0 attestation inspection / emission
# ---------------------------------------------------------------------------

def build_release_metadata(
    *,
    platform_key: str,
    version: str,
    engine_src: str,
    vision_src: str,
    commit: str,
    tag: str = "",
    cuda_mm: str = "13.0",
    toolkit: int | None = 13,
    archs: Sequence[int] | str = ARCHS,
    msvc_toolset: str | None = None,
    cuda_version: str | None = None,
    metal_shaders: Sequence[str] | None = None,
    metal_src: str | None = None,
) -> dict:
    """Build `BUILD.json` metadata consistent with `terminal/setup.py` across all 3 platforms."""
    key = normalize_platform(platform_key)
    meta: dict = {
        "source": "release",
        "version": version,
        "archs": "metal" if key == "darwin-arm64" else [int(a) for a in archs],
        "src": engine_src,
        "engine_source_hash": engine_src,
        "vision": "gpu",
        "vision_src": vision_src,
        "vision_source_hash": vision_src,
        "platform": build_json_platform(key),
        "commit": commit,
    }
    if tag:
        meta["polystrata"] = tag

    if key in ("win32-x64", "linux-x64"):
        meta["cuda"] = cuda_mm
        meta["toolkit"] = int(toolkit if toolkit is not None else int(cuda_mm.split(".", 1)[0]))
        if key == "win32-x64":
            if msvc_toolset:
                meta["msvc_toolset"] = msvc_toolset
            if cuda_version:
                meta["cuda_version"] = cuda_version
    else:
        shader_list = sorted(metal_shaders or [])
        meta["min_macos"] = MACOS_MIN_OS
        if metal_src:
            meta["metal_src"] = metal_src
        meta["metal_shaders"] = shader_list
        meta["shader_count"] = len(shader_list)
        meta["runtime_files"] = (
            f"metal/: the {len(shader_list)} Metal kernel sources and strata-quant-common.h, "
            "which strata-poly compiles when it starts; strata-vision's kernels are in the program"
        )
    return meta


def inspect_cuobjdump_arches(
    binaries: Sequence[Path],
    *,
    cuobjdump: str | None = None,
) -> tuple[list[str], list[str]]:
    """Inspect embedded SM (`sm_*`) and PTX (`compute_*`) architectures via `cuobjdump`."""
    tool = cuobjdump if cuobjdump is not None else shutil.which("cuobjdump")
    if not tool:
        return [], []
    sm_arches: set[str] = set()
    ptx_arches: set[str] = set()
    for bin_path in binaries:
        if not Path(bin_path).is_file():
            continue
        r_elf = subprocess.run([tool, "--list-elf", str(bin_path)], capture_output=True, text=True, check=False)
        if r_elf.returncode == 0:
            sm_arches.update(re.findall(r"sm_\d+a?", r_elf.stdout))
        r_ptx = subprocess.run([tool, "--list-ptx", str(bin_path)], capture_output=True, text=True, check=False)
        if r_ptx.returncode == 0:
            ptx_arches.update(re.findall(r"compute_\d+a?", r_ptx.stdout))
    return sorted(sm_arches, key=_arch_sort_key), sorted(ptx_arches, key=_arch_sort_key)


def inspect_linux_elf(
    stage_dir: Path,
    binaries: Sequence[Path],
    *,
    readelf: str | None = None,
    cuobjdump: str | None = None,
) -> dict:
    """Populate the `linux_elf` block of `polystrata.g0-attestation/v1`."""
    readelf_bin = readelf if readelf is not None else shutil.which("readelf")
    glibc_vers: list[str] = []
    glibcxx_vers: list[str] = []
    needed: set[str] = set()

    for bin_path in binaries:
        bp = Path(bin_path)
        if not bp.is_file():
            continue
        if readelf_bin:
            rv = subprocess.run([readelf_bin, "-V", str(bp)], capture_output=True, text=True, check=False)
            if rv.returncode == 0:
                glibc_vers.extend(re.findall(r"GLIBC_([0-9]+\.[0-9]+(?:\.[0-9]+)?)", rv.stdout))
                glibcxx_vers.extend(re.findall(r"GLIBCXX_([0-9]+\.[0-9]+(?:\.[0-9]+)?)", rv.stdout))
            rd = subprocess.run([readelf_bin, "-d", str(bp)], capture_output=True, text=True, check=False)
            if rd.returncode == 0:
                needed.update(re.findall(r"\(NEEDED\).*Shared library:\s*\[([^\]]+)\]", rd.stdout))
        else:
            try:
                needed.update(binary_deps.elf_needed(bp))
            except (OSError, ValueError):
                pass

    sm_arches, ptx_arches = inspect_cuobjdump_arches(binaries, cuobjdump=cuobjdump)
    bundled_libs = sorted(
        p.name for p in Path(stage_dir).rglob("*")
        if p.is_file() and (p.name.endswith(".so") or ".so." in p.name)
    )
    max_glibc = max(glibc_vers, key=_parse_version_tuple) if glibc_vers else "0.0"
    max_glibcxx = max(glibcxx_vers, key=_parse_version_tuple) if glibcxx_vers else "0.0"
    return {
        "max_glibc": max_glibc,
        "max_glibcxx": max_glibcxx,
        "cuobjdump_sm_arches": sm_arches,
        "cuobjdump_ptx_arches": ptx_arches,
        "needed_libs": sorted(needed),
        "bundled_libs": bundled_libs,
        "binaries": sorted(Path(b).name for b in binaries),
    }


def inspect_windows_pe(
    binaries: Sequence[Path],
    *,
    cuda_mm: str,
    msvc_version: str,
    smoke_ok: bool,
    dumpbin: str | None = None,
    cuobjdump: str | None = None,
) -> dict:
    """Populate the `windows_pe` block of `polystrata.g0-attestation/v1`."""
    dumpbin_bin = dumpbin if dumpbin is not None else shutil.which("dumpbin")
    deps: set[str] = set()
    for bin_path in binaries:
        bp = Path(bin_path)
        if not bp.is_file():
            continue
        parsed_dumpbin = False
        if dumpbin_bin:
            rd = subprocess.run([dumpbin_bin, "/dependents", str(bp)], capture_output=True, text=True, check=False)
            if rd.returncode == 0:
                for line in rd.stdout.splitlines():
                    tok = line.strip()
                    if re.fullmatch(r"[A-Za-z0-9_.+-]+\.dll", tok, re.IGNORECASE):
                        deps.add(tok)
                parsed_dumpbin = True
        if not parsed_dumpbin:
            try:
                deps.update(binary_deps.pe_imports(bp))
            except (OSError, ValueError):
                pass

    sm_arches, ptx_arches = inspect_cuobjdump_arches(binaries, cuobjdump=cuobjdump)
    return {
        "toolkit": f"cuda-{cuda_mm}",
        "msvc_version": msvc_version,
        "cuobjdump_sm_arches": sm_arches,
        "cuobjdump_ptx_arches": ptx_arches,
        "dependents": sorted(deps, key=str.lower),
        "smoke_ok": bool(smoke_ok),
    }


def inspect_macos_metal(
    binaries: Sequence[Path],
    metal_shaders: Sequence[str],
    *,
    otool: str | None = None,
) -> dict:
    """Populate the `macos_metal` block of `polystrata.g0-attestation/v1`."""
    otool_bin = otool if otool is not None else shutil.which("otool")
    non_apple: set[str] = set()
    min_os_versions: list[tuple[int, int]] = []

    for bin_path in binaries:
        bp = Path(bin_path)
        if not bp.is_file():
            continue
        dylibs: list[str] = []
        if otool_bin:
            ro = subprocess.run([otool_bin, "-L", str(bp)], capture_output=True, text=True, check=False)
            if ro.returncode == 0:
                for line in ro.stdout.splitlines()[1:]:
                    tok = line.strip().split(" ", 1)[0]
                    if tok:
                        dylibs.append(tok)
        else:
            try:
                dylibs = binary_deps.macho_dylibs(bp)
            except (OSError, ValueError):
                dylibs = []
        for lib in dylibs:
            if not lib.startswith(binary_deps.MAC_OS_PREFIXES):
                non_apple.add(lib)
        try:
            minos = binary_deps.macho_min_os(bp)
            if minos is not None:
                min_os_versions.append(minos)
        except (OSError, ValueError):
            pass

    if min_os_versions:
        hi = max(min_os_versions)
        min_os_str = f"{hi[0]}.{hi[1]}"
    else:
        min_os_str = MACOS_MIN_OS
    shader_list = sorted(metal_shaders)
    return {
        "min_os": min_os_str,
        "metal_shaders": shader_list,
        "shader_count": len(shader_list),
        "non_apple_dylibs": sorted(non_apple),
    }


def build_g0_attestation(
    *,
    tag: str,
    commit: str,
    archive_path: Path,
    platform_key: str,
    backend: str,
    build_json: dict,
    platform_info: dict,
    generated_at: str | None = None,
) -> dict:
    """Construct a `polystrata.g0-attestation/v1` document with only the matching platform block."""
    key = normalize_platform(platform_key)
    block_key = {"linux-x64": "linux_elf", "win32-x64": "windows_pe", "darwin-arm64": "macos_metal"}[key]
    arc = Path(archive_path)
    doc = {
        "schema": G0_ATTESTATION_SCHEMA,
        "tag": tag,
        "commit": commit,
        "generated_at": generated_at or utc_now_iso(),
        "asset": {
            "name": arc.name,
            "sha256": sha256_file(arc),
            "size_bytes": arc.stat().st_size,
            "platform": key,
            "backend": backend,
        },
        "build_json": dict(build_json),
        block_key: dict(platform_info),
    }
    return doc


def validate_g0_attestation(doc: dict) -> list[str]:
    """Validate a `polystrata.g0-attestation/v1` document and return a list of schema errors."""
    errors: list[str] = []
    if doc.get("schema") != G0_ATTESTATION_SCHEMA:
        errors.append(f"schema must be {G0_ATTESTATION_SCHEMA!r}, got {doc.get('schema')!r}")
    if not isinstance(doc.get("tag"), str) or not doc["tag"].strip():
        errors.append("missing/empty tag")
    if not isinstance(doc.get("commit"), str) or not HEX40_RE.fullmatch(doc["commit"]):
        errors.append(f"commit must be a 40-hex SHA, got {doc.get('commit')!r}")
    if not isinstance(doc.get("generated_at"), str) or not ISO_UTC_RE.fullmatch(doc["generated_at"]):
        errors.append(f"generated_at must be ISO-8601 UTC, got {doc.get('generated_at')!r}")

    asset = doc.get("asset")
    if not isinstance(asset, dict):
        errors.append("asset must be an object")
        return errors
    if not isinstance(asset.get("name"), str) or not asset["name"]:
        errors.append("asset.name must be a non-empty string")
    if not isinstance(asset.get("sha256"), str) or not HEX64_RE.fullmatch(asset["sha256"]):
        errors.append(f"asset.sha256 must be 64-hex, got {asset.get('sha256')!r}")
    size = asset.get("size_bytes")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        errors.append(f"asset.size_bytes must be a non-negative int, got {size!r}")
    plat = asset.get("platform")
    backend = asset.get("backend")
    expected_blocks = {"linux-x64": "linux_elf", "win32-x64": "windows_pe", "darwin-arm64": "macos_metal"}
    if plat not in expected_blocks:
        errors.append(f"asset.platform must be one of {sorted(expected_blocks)}, got {plat!r}")
    if backend not in ("cuda", "metal"):
        errors.append(f"asset.backend must be 'cuda' or 'metal', got {backend!r}")
    if not isinstance(doc.get("build_json"), dict):
        errors.append("build_json must be an object")

    if plat in expected_blocks:
        want_block = expected_blocks[plat]
        for bname in expected_blocks.values():
            if bname == want_block:
                if not isinstance(doc.get(bname), dict):
                    errors.append(f"missing required platform block '{bname}'")
            elif bname in doc:
                errors.append(f"unexpected foreign platform block '{bname}' for platform {plat!r}")

        blk = doc.get(want_block)
        if isinstance(blk, dict):
            if want_block == "linux_elf":
                for k in ("max_glibc", "max_glibcxx"):
                    if not isinstance(blk.get(k), str):
                        errors.append(f"linux_elf.{k} must be a string")
                for k in ("cuobjdump_sm_arches", "cuobjdump_ptx_arches", "needed_libs", "bundled_libs", "binaries"):
                    if not isinstance(blk.get(k), list):
                        errors.append(f"linux_elf.{k} must be a list")
            elif want_block == "windows_pe":
                for k in ("toolkit", "msvc_version"):
                    if not isinstance(blk.get(k), str):
                        errors.append(f"windows_pe.{k} must be a string")
                for k in ("cuobjdump_sm_arches", "cuobjdump_ptx_arches", "dependents"):
                    if not isinstance(blk.get(k), list):
                        errors.append(f"windows_pe.{k} must be a list")
                if not isinstance(blk.get("smoke_ok"), bool):
                    errors.append("windows_pe.smoke_ok must be a bool")
            elif want_block == "macos_metal":
                if not isinstance(blk.get("min_os"), str):
                    errors.append("macos_metal.min_os must be a string")
                shaders = blk.get("metal_shaders")
                count = blk.get("shader_count")
                if not isinstance(shaders, list):
                    errors.append("macos_metal.metal_shaders must be a list")
                if not isinstance(count, int) or isinstance(count, bool):
                    errors.append("macos_metal.shader_count must be an int")
                elif isinstance(shaders, list) and count != len(shaders):
                    errors.append(f"macos_metal.shader_count ({count}) != len(metal_shaders) ({len(shaders)})")
                if not isinstance(blk.get("non_apple_dylibs"), list):
                    errors.append("macos_metal.non_apple_dylibs must be a list")
    return errors


def write_g0_attestation(attestation: dict, out_path: Path) -> Path:
    errors = validate_g0_attestation(attestation)
    if errors:
        raise ValueError("invalid G0 attestation:\n  - " + "\n  - ".join(errors))
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(attestation, indent=2) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Source-archive SHA-256 and SHA256SUMS.txt helpers
# ---------------------------------------------------------------------------

def emit_source_archive_sha256(
    archive_path: Path,
    out_json: Path,
    *,
    tag: str,
    commit: str,
    generated_at: str | None = None,
) -> dict:
    """Hash a release source tarball and write `source-archive.sha256.json`."""
    arc = Path(archive_path)
    if not arc.is_file():
        sys.exit(f"source archive not found: {arc}")
    doc = {
        "schema": SOURCE_ARCHIVE_SHA256_SCHEMA,
        "tag": tag,
        "commit": commit,
        "generated_at": generated_at or utc_now_iso(),
        "archive": {
            "name": arc.name,
            "sha256": sha256_file(arc),
            "size_bytes": arc.stat().st_size,
        },
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def write_sha256sums(paths: Sequence[Path], out_path: Path) -> Path:
    """Write standard `sha256sum` lines (`<sha256>  <filename>`) for every existing file in `paths`."""
    lines = []
    for p in paths:
        fp = Path(p)
        if fp.is_file():
            lines.append(f"{sha256_file(fp)}  {fp.name}")
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_p


# ---------------------------------------------------------------------------
# Git / compiler probing helpers
# ---------------------------------------------------------------------------

def _git_head_commit(repo_root: Path = REPO_ROOT) -> str:
    r = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    sha = r.stdout.strip()
    if r.returncode != 0 or not HEX40_RE.fullmatch(sha):
        sys.exit("could not determine git HEAD commit SHA; pass --commit <40-hex>")
    return sha


def _git_exact_tag(repo_root: Path = REPO_ROOT) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo_root), "describe", "--tags", "--exact-match"],
        capture_output=True, text=True, check=False,
    )
    return r.stdout.strip() if r.returncode == 0 else ""


def _probe_nvcc_version(nvcc: str) -> str:
    r = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=False)
    m = re.search(r"\bV(\d+\.\d+\.\d+)", r.stdout)
    return m.group(1) if m else r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "unknown"


def _probe_msvc_version(vcvars: Path | None) -> str:
    env_ver = os.environ.get("VCToolsVersion", "").strip()
    if env_ver:
        parts = env_ver.split(".")
        return ".".join(parts[:2]) if len(parts) >= 2 else env_ver
    if vcvars is not None:
        toolset = setup.vcvars_toolset(vcvars)
        m = re.search(r"(\d+\.\d+)", toolset)
        if m:
            return m.group(1)
        tools_root = Path(vcvars).parents[2] / "Tools" / "MSVC"
        if tools_root.is_dir():
            vers = sorted(p.name for p in tools_root.iterdir() if p.is_dir())
            if vers:
                parts = vers[-1].split(".")
                return ".".join(parts[:2]) if len(parts) >= 2 else vers[-1]
    return "unknown"


def _probe_cmd_first_line(cmd: Sequence[str]) -> str:
    try:
        r = subprocess.run(list(cmd), capture_output=True, text=True, check=False)
        text = (r.stdout or r.stderr or "").strip()
        return text.splitlines()[0].strip() if text else "unknown"
    except OSError:
        return "unknown"


def _check_clean_sources(platform_key: str) -> None:
    source_parts = [*setup.ENGINE_SOURCES, *setup.VISION_SOURCES]
    if normalize_platform(platform_key) == "darwin-arm64":
        source_parts.append("metal")
    parts = [str((ROOT if p.startswith("tools/") else setup.engine_src()) / p) for p in source_parts]
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--ignored", "--", *parts],
        capture_output=True, text=True, check=True,
    ).stdout
    if dirty.strip():
        sys.exit("the engine sources are not those of a commit:\n" + dirty)


def _pack_archive(stage_dir: Path, archive_path: Path, platform_key: str) -> None:
    key = normalize_platform(platform_key)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.unlink(missing_ok=True)
    files = sorted(p for p in stage_dir.rglob("*") if p.is_file())
    if key == "win32-x64":
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in files:
                zf.write(p, p.relative_to(stage_dir).as_posix())
    else:
        with tarfile.open(archive_path, "w:gz") as tf:
            for p in files:
                tf.add(p, arcname=p.relative_to(stage_dir).as_posix())


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", nargs="?", type=Path, help="output directory for build folders and release archive")
    ap.add_argument("--clean", action="store_true",
                    help="force a fresh wipe of build directories even if build fingerprints match")
    ap.add_argument("--incremental", action="store_true",
                    help="reuse existing build directories when the deterministic build fingerprint matches (default)")
    ap.add_argument("--reuse-build", action="store_true",
                    help="keep existing build directories unconditionally (local iteration override)")
    ap.add_argument("--compiler-launcher", default=None,
                    help="compiler cache launcher: auto (default: ccache, then sccache), none, or path")
    ap.add_argument("--msvc-z7", dest="msvc_z7", action="store_true", default=None,
                    help="enable opt-in -DSTRATA_POLY_MSVC_Z7=ON on Windows MSVC Release builds")
    ap.add_argument("--no-msvc-z7", dest="msvc_z7", action="store_false",
                    help="disable -DSTRATA_POLY_MSVC_Z7=ON even when a compiler launcher is active")
    ap.add_argument("--minimal-upstream", action=argparse.BooleanOptionalAction, default=True,
                    help="build strata-poly against minimal upstream kernels (default: on)")
    ap.add_argument("--jobs", type=int, default=None,
                    help="Ninja parallel build jobs -j (default: logical CPU count)")
    ap.add_argument("--nvcc-threads", type=int, default=None,
                    help="nvcc --threads=N for multi-arch CUDA targets; 0 disables (default: auto)")
    ap.add_argument("--gpu-job-pool", type=int, default=None,
                    help="Ninja compile job pool size for heavy GPU targets; 0 disables (default: auto)")
    ap.add_argument("--reuse-engine-from", type=Path, default=None,
                    help="previous release archive or stage dir to reuse strata-poly from if hashes/platform match")
    ap.add_argument("--reuse-vision-from", type=Path, default=None,
                    help="previous release archive or stage dir to reuse strata-vision from (defaults to --reuse-engine-from)")
    ap.add_argument("--reuse-strict", action="store_true",
                    help="exit non-zero if a requested --reuse-*-from candidate fails strict verification")
    ap.add_argument("--tag", default="", help="release tag recorded in BUILD.json and G0 attestation")
    ap.add_argument("--commit", default="", help="40-hex commit SHA recorded in BUILD.json and G0 attestation")
    ap.add_argument("--msvc-version", default="", help="explicit MSVC toolset version (e.g. 14.44) for Windows metadata")
    ap.add_argument("--metal-cpp-dir", type=Path, default=None, help="path to metal-cpp headers (macOS Metal builds)")
    ap.add_argument("--emit-attestation", dest="emit_attestation", action="store_true", default=True,
                    help="emit sibling <archive>.g0-attestation.json sidecar (default)")
    ap.add_argument("--no-emit-attestation", dest="emit_attestation", action="store_false",
                    help="skip writing the G0 attestation sidecar")
    ap.add_argument("--attestation-out", type=Path, default=None,
                    help="custom output path for polystrata.g0-attestation/v1 JSON")
    ap.add_argument("--source-archive", type=Path, default=None,
                    help="optional release source tarball to hash into source-archive.sha256.json / SHA256SUMS.txt")
    ap.add_argument("--emit-source-archive-sha256", type=Path, default=None,
                    help="write polystrata.source-archive-sha256/v1 JSON for --source-archive")
    ap.add_argument("--emit-sha256sums", type=Path, default=None,
                    help="write SHA256SUMS.txt covering generated archive, attestation, and optional --source-archive")
    ap.add_argument("--source-archive-only", action="store_true",
                    help="only emit source-archive.sha256.json / SHA256SUMS.txt without building binaries")
    ap.add_argument("--skip-clean-check", action="store_true",
                    help="skip git clean working-tree check (for testing / pre-tagged checkouts)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.clean and args.reuse_build:
        ap.error("--clean and --reuse-build are mutually exclusive")

    commit = args.commit.strip() or _git_head_commit()
    tag = args.tag.strip() or _git_exact_tag() or f"v{setup.source_version()}"

    if args.source_archive_only:
        if args.source_archive is None:
            ap.error("--source-archive-only requires --source-archive")
        out_json = args.emit_source_archive_sha256 or (args.source_archive.parent / "source-archive.sha256.json")
        emit_source_archive_sha256(args.source_archive, out_json, tag=tag, commit=commit)
        if args.emit_sha256sums:
            write_sha256sums([args.source_archive, out_json], args.emit_sha256sums)
        print(f"wrote {out_json}")
        return 0

    if args.out_dir is None:
        ap.error("out_dir is required unless --source-archive-only is set")

    platform_key, backend = detect_target_platform()
    build_jobs, nvcc_threads, gpu_job_pool = pbc.resolve_build_parallelism(
        os.cpu_count(),
        backend=backend,
        arch_count=len(ARCHS) if backend == "cuda" else 0,
        jobs=args.jobs,
        gpu_threads=args.nvcc_threads,
        gpu_job_pool=args.gpu_job_pool,
    )
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_clean_check:
        _check_clean_sources(platform_key)

    engine_src = setup.source_hash(setup.ENGINE_SOURCES)
    vision_src = setup.source_hash(setup.VISION_SOURCES)
    combined_src = setup.source_hash(setup.ENGINE_SOURCES + setup.VISION_SOURCES)
    metal_src = setup.source_hash(("metal",)) if platform_key == "darwin-arm64" else None

    launcher_path, launcher_kind = resolve_compiler_launcher(args.compiler_launcher)
    if launcher_path:
        print(f"Compiler launcher: {launcher_kind} ({launcher_path})")
        if launcher_kind == "sccache" and backend == "cuda":
            print("  note: skipping CMAKE_CUDA_COMPILER_LAUNCHER for sccache (nvcc fatbinary incompatibility #6172)")

    nvcc: str | None = None
    cuda_v: tuple[int, int] | None = None
    cuda_mm = "13.0"
    cuda_full = ""
    vcvars: Path | None = None
    msvc_version = args.msvc_version.strip()

    # Attempt strict zero-diff binary reuse before requiring compilers
    poly_name, vision_name = executable_names(platform_key)
    reused_poly: Path | None = None
    reused_poly_meta: dict | None = None
    reused_vision: Path | None = None
    reuse_tmp = Path(tempfile.mkdtemp(prefix="poly-reuse-"))
    try:
        if args.reuse_engine_from is not None:
            try:
                hit = resolve_reuse_candidate(
                    args.reuse_engine_from,
                    reuse_tmp / "engine",
                    component="engine",
                    expected_hash=engine_src,
                    platform_key=platform_key,
                    backend=backend,
                    required_archs=ARCHS if backend == "cuda" else (),
                    expected_toolkit=13 if backend == "cuda" else None,
                    expected_cuda_mm=cuda_mm if backend == "cuda" else None,
                    expected_metal_hash=metal_src,
                )
                reused_poly = hit["binary"]
                reused_poly_meta = hit["meta"]
                print(f"Reusing verified {poly_name} from {args.reuse_engine_from} (engine_source_hash={engine_src})")
            except ReuseMismatchError as exc:
                if args.reuse_strict:
                    sys.exit(f"strict reuse failed for {poly_name}: {exc}")
                print(f"Cannot reuse {poly_name} ({exc}); compiling from source.")

        vision_reuse_src = args.reuse_vision_from or args.reuse_engine_from
        if vision_reuse_src is not None:
            try:
                hit = resolve_reuse_candidate(
                    vision_reuse_src,
                    reuse_tmp / "vision",
                    component="vision",
                    expected_hash=vision_src,
                    platform_key=platform_key,
                    backend=backend,
                    required_archs=ARCHS if backend == "cuda" else (),
                    expected_toolkit=13 if backend == "cuda" else None,
                    expected_cuda_mm=cuda_mm if backend == "cuda" else None,
                )
                reused_vision = hit["binary"]
                print(f"Reusing verified {vision_name} from {vision_reuse_src} (vision_source_hash={vision_src})")
            except ReuseMismatchError as exc:
                if args.reuse_strict:
                    sys.exit(f"strict reuse failed for {vision_name}: {exc}")
                print(f"Cannot reuse {vision_name} ({exc}); compiling from source.")

        need_compile = reused_poly is None or reused_vision is None
        if backend == "cuda":
            nvcc, cuda_v = setup.find_nvcc()
            if need_compile:
                if platform_key == "linux-x64":
                    wheel_errors = check_cuda13_toolchain_wheels(nvcc)
                    if wheel_errors:
                        sys.exit("CUDA 13.0 Python wheel constraint check failed:\n  - " + "\n  - ".join(wheel_errors))
                if cuda_v != (13, 0):
                    sys.exit(f"CUDA 13.0's nvcc is needed (pip's libraries are 13.0); found {cuda_v}")
                assert nvcc is not None
                cuda_mm = f"{cuda_v[0]}.{cuda_v[1]}"
                cuda_full = _probe_nvcc_version(nvcc)
                if platform_key == "win32-x64":
                    vcvars = setup.find_vcvars(cuda_v)
                    if not msvc_version:
                        msvc_version = _probe_msvc_version(vcvars)
            else:
                if nvcc and cuda_v == (13, 0):
                    cuda_mm = f"{cuda_v[0]}.{cuda_v[1]}"
                    cuda_full = _probe_nvcc_version(nvcc)
                elif reused_poly_meta:
                    cuda_mm = str(reused_poly_meta.get("cuda") or "13.0")
                    cuda_full = str(reused_poly_meta.get("cuda_version") or "")
                if platform_key == "win32-x64" and not msvc_version and reused_poly_meta:
                    msvc_version = str(reused_poly_meta.get("msvc_toolset") or "")

        poly_dir, vis_dir = out / "build-poly", out / "build-vision"
        compiler_versions: dict[str, str] = {}
        if backend == "cuda":
            compiler_versions["nvcc"] = cuda_full
            if platform_key == "win32-x64":
                compiler_versions["msvc"] = msvc_version
            else:
                cxx = os.environ.get("CXX", "").strip() or "c++"
                compiler_versions["cxx"] = _probe_cmd_first_line([cxx, "--version"])
        else:
            compiler_versions["clang"] = _probe_cmd_first_line(["clang++", "--version"])

        if reused_poly is None:
            if backend == "cuda":
                assert nvcc is not None
                common_cuda_defs = [
                    "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(f"{a}-real" for a in ARCHS),
                    f"-DCMAKE_CUDA_COMPILER={nvcc}",
                    *setup.toolkit_root_defs(nvcc),
                    "-DSTRATA_PORTABLE=ON",
                ]
                host_defs = [] if platform_key == "win32-x64" else setup.host_compiler_defs(cuda=True)
                poly_defs = [
                    "-DSTRATA_ENABLE_CUDA=ON",
                    "-DSTRATA_BUILD_TESTS=OFF",
                    *setup.ggml_defs(setup.llama_override()),
                    *common_cuda_defs,
                    *host_defs,
                    *compiler_launcher_cmake_defs(
                        launcher_path,
                        launcher_kind,
                        enable_cuda=True,
                        is_windows=(platform_key == "win32-x64"),
                        msvc_z7=args.msvc_z7,
                        is_engine=True,
                    ),
                    *engine_speedup_cmake_defs(
                        minimal_upstream=args.minimal_upstream,
                        nvcc_threads=nvcc_threads,
                        gpu_job_pool=gpu_job_pool,
                    ),
                ]
                poly_fp = compute_build_fingerprint(
                    target="strata-poly",
                    platform_key=platform_key,
                    backend=backend,
                    compiler_versions=compiler_versions,
                    cuda_archs=ARCHS,
                    cmake_defs=poly_defs,
                    launcher=launcher_path,
                    launcher_kind=launcher_kind,
                )
                reused_dir = prepare_poly_build_dir(
                    poly_dir, reuse_build=args.reuse_build, fingerprint=poly_fp, clean=args.clean
                )
                print(f"build-poly: {'reusing incremental build dir' if reused_dir else 'clean configure/build'} (fp={poly_fp['digest'][:12]})")
                setup.cmake_build(
                    setup.engine_src(), poly_dir, "strata-poly", poly_defs, vcvars, poly_dir / "build.bat",
                    jobs=build_jobs,
                )
                write_build_fingerprint(poly_dir, poly_fp)
            else:
                mcpp = args.metal_cpp_dir or Path(os.environ.get("METAL_CPP_DIR", ""))
                if not mcpp or not (mcpp / "Metal" / "Metal.hpp").is_file():
                    sys.exit("macOS Metal build requires --metal-cpp-dir or METAL_CPP_DIR pointing to metal-cpp")
                poly_defs = [
                    f"-DMETAL_CPP_DIR={mcpp}",
                    "-DSTRATA_METAL_POLY=ON",
                    *compiler_launcher_cmake_defs(
                        launcher_path, launcher_kind, enable_cuda=False, is_windows=False, is_engine=True
                    ),
                ]
                poly_fp = compute_build_fingerprint(
                    target="strata-poly",
                    platform_key=platform_key,
                    backend=backend,
                    compiler_versions=compiler_versions,
                    cuda_archs=[],
                    cmake_defs=poly_defs,
                    launcher=launcher_path,
                    launcher_kind=launcher_kind,
                )
                reused_dir = prepare_poly_build_dir(
                    poly_dir, reuse_build=args.reuse_build, fingerprint=poly_fp, clean=args.clean
                )
                print(f"build-poly: {'reusing incremental build dir' if reused_dir else 'clean configure/build'} (fp={poly_fp['digest'][:12]})")
                setup.cmake_build(
                    setup.engine_src() / "metal", poly_dir, "strata-poly", poly_defs, None, "",
                    jobs=build_jobs,
                )
                write_build_fingerprint(poly_dir, poly_fp)
            built_poly = poly_dir / poly_name
        else:
            built_poly = reused_poly

        if reused_vision is None:
            if backend == "cuda":
                assert nvcc is not None
                common_cuda_defs = [
                    "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(f"{a}-real" for a in ARCHS),
                    f"-DCMAKE_CUDA_COMPILER={nvcc}",
                    *setup.toolkit_root_defs(nvcc),
                    "-DSTRATA_PORTABLE=ON",
                ]
                host_defs = [] if platform_key == "win32-x64" else setup.host_compiler_defs(cuda=True)
                vis_defs = [
                    "-DSTRATA_VISION_CUDA=ON",
                    *common_cuda_defs,
                    *host_defs,
                    *compiler_launcher_cmake_defs(
                        launcher_path,
                        launcher_kind,
                        enable_cuda=True,
                        is_windows=(platform_key == "win32-x64"),
                        msvc_z7=False,
                        is_engine=False,
                    ),
                ]
            else:
                vis_defs = [
                    "-DSTRATA_PORTABLE=ON",
                    "-DSTRATA_VISION_METAL=ON",
                    "-DSTRATA_VISION_CUDA=OFF",
                    *compiler_launcher_cmake_defs(
                        launcher_path, launcher_kind, enable_cuda=False, is_windows=False, is_engine=False
                    ),
                ]
            vis_fp = compute_build_fingerprint(
                target="strata-vision",
                platform_key=platform_key,
                backend=backend,
                compiler_versions=compiler_versions,
                cuda_archs=ARCHS if backend == "cuda" else [],
                cmake_defs=vis_defs,
                launcher=launcher_path,
                launcher_kind=launcher_kind,
            )
            reused_vdir = prepare_poly_build_dir(
                vis_dir, reuse_build=args.reuse_build, fingerprint=vis_fp, clean=args.clean
            )
            print(f"build-vision: {'reusing incremental build dir' if reused_vdir else 'clean configure/build'} (fp={vis_fp['digest'][:12]})")
            setup.cmake_build(
                ROOT / "tools" / "vision", vis_dir, "strata-vision", vis_defs, vcvars, vis_dir / "build.bat",
                jobs=build_jobs,
            )
            write_build_fingerprint(vis_dir, vis_fp)
            built_vision = vis_dir / "bin" / vision_name
        else:
            built_vision = reused_vision

        # Stage binaries and platform runtime files
        stage = out / f"stage-{platform_key}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        staged_poly = stage / poly_name
        staged_vision = stage / vision_name
        shutil.copy2(built_poly, staged_poly)
        shutil.copy2(built_vision, staged_vision)

        if platform_key == "linux-x64":
            strip_bin = shutil.which("strip")
            to_strip = [
                str(p) for p, reused in ((staged_poly, reused_poly), (staged_vision, reused_vision))
                if reused is None
            ]
            if strip_bin and to_strip:
                subprocess.run([strip_bin, "--strip-unneeded", *to_strip], check=True)
            staged_poly.chmod(0o755)
            staged_vision.chmod(0o755)

        metal_shaders: list[str] = []
        if platform_key == "darwin-arm64":
            metal_shaders = stage_metal_poly_runtime_files(stage)
            lic = REPO_ROOT / "LICENSE"
            if lic.is_file():
                shutil.copy2(lic, stage / "LICENSE")
            bad_min_os = binary_deps.too_new_for_mac(stage)
            if bad_min_os:
                sys.exit(f"macOS deployment target check failed: {bad_min_os}")
            bad_deps = binary_deps.uncovered(stage)
            if bad_deps:
                sys.exit(f"macOS binary dependency closure check failed: {bad_deps}")

        prof = ROOT / "data" / "profiles" / "qwen4exp-40x256.prof"
        if prof.is_file() and platform_key in ("win32-x64", "linux-x64"):
            (stage / "profiles").mkdir(exist_ok=True)
            shutil.copy2(prof, stage / "profiles" / prof.name)

        smoke_ok = run_smoke_tests(staged_poly, staged_vision, platform_key=platform_key, nvcc=nvcc)

        meta = build_release_metadata(
            platform_key=platform_key,
            version=setup.source_version(),
            engine_src=engine_src,
            vision_src=vision_src,
            commit=commit,
            tag=tag,
            cuda_mm=cuda_mm,
            toolkit=13 if backend == "cuda" else None,
            archs=ARCHS if backend == "cuda" else "metal",
            msvc_toolset=msvc_version or None,
            cuda_version=cuda_full or None,
            metal_shaders=metal_shaders,
            metal_src=metal_src,
        )
        (stage / "BUILD.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

        asset_name = poly_release_asset_name(platform_key, combined_src)
        archive_path = out / asset_name
        _pack_archive(stage, archive_path, platform_key)

        produced: list[Path] = [archive_path]
        if args.emit_attestation:
            cuobjdump_bin = shutil.which("cuobjdump")
            if not cuobjdump_bin and nvcc:
                cand_cuobj = Path(nvcc).parent / ("cuobjdump.exe" if platform_key == "win32-x64" else "cuobjdump")
                if cand_cuobj.is_file():
                    cuobjdump_bin = str(cand_cuobj)
            if platform_key == "linux-x64":
                pinfo = inspect_linux_elf(stage, [staged_poly, staged_vision], cuobjdump=cuobjdump_bin)
            elif platform_key == "win32-x64":
                pinfo = inspect_windows_pe(
                    [staged_poly, staged_vision],
                    cuda_mm=cuda_mm,
                    msvc_version=msvc_version or "unknown",
                    smoke_ok=smoke_ok,
                    cuobjdump=cuobjdump_bin,
                )
            else:
                pinfo = inspect_macos_metal([staged_poly, staged_vision], metal_shaders)
            att_doc = build_g0_attestation(
                tag=tag,
                commit=commit,
                archive_path=archive_path,
                platform_key=platform_key,
                backend=backend,
                build_json=meta,
                platform_info=pinfo,
            )
            att_path = args.attestation_out or archive_path.with_name(archive_path.name + ".g0-attestation.json")
            write_g0_attestation(att_doc, att_path)
            produced.append(att_path)
            print(f"G0 attestation: {att_path}")

        if args.source_archive is not None:
            sa_out = args.emit_source_archive_sha256 or (out / "source-archive.sha256.json")
            emit_source_archive_sha256(args.source_archive, sa_out, tag=tag, commit=commit)
            produced.extend([args.source_archive, sa_out])
            print(f"Source archive SHA-256: {sa_out}")

        if args.emit_sha256sums is not None:
            write_sha256sums(produced, args.emit_sha256sums)
            print(f"SHA256SUMS: {args.emit_sha256sums}")

        print(f"{archive_path}\n  {archive_path.stat().st_size:,} bytes, sha256 {sha256_file(archive_path)}")
        return 0
    finally:
        shutil.rmtree(reuse_tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
