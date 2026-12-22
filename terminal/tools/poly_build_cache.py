"""Shared build-cache, parallelism, launcher, and binary-reuse helpers for PolyStrata release scripts.

Standard-library only so release packaging scripts and offline unit tests run cleanly without extra dependencies.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, Mapping, Sequence

FINGERPRINT_FILE = ".polystrata-build-fingerprint.json"
FINGERPRINT_SCHEMA_VERSION = 1

_MACHO_MAGICS = frozenset({
    b"\xfe\xed\xfa\xce",  # MH_MAGIC (32-bit BE)
    b"\xce\xfa\xed\xfe",  # MH_CIGAM (32-bit LE)
    b"\xfe\xed\xfa\xcf",  # MH_MAGIC_64 (64-bit BE)
    b"\xcf\xfa\xed\xfe",  # MH_CIGAM_64 (64-bit LE)
    b"\xca\xfe\xba\xbe",  # FAT_MAGIC (universal 32-bit BE)
    b"\xbe\xba\xfe\xca",  # FAT_CIGAM (universal 32-bit LE)
    b"\xca\xfe\xba\xbf",  # FAT_MAGIC_64 (universal 64-bit BE)
    b"\xbf\xba\xfe\xca",  # FAT_CIGAM_64 (universal 64-bit LE)
})

_DRIVE_RE = re.compile(r"^[A-Za-z]:")


_WIN_EXEC_EXTS = (".exe", ".cmd", ".bat", ".com")


def launcher_basename(path_or_name: str) -> str:
    """Return the lowercased launcher executable stem without a trailing Windows executable/shim extension."""
    name = path_or_name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for ext in _WIN_EXEC_EXTS:
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    return name


def is_sccache_launcher(launcher: str | None) -> bool:
    """True when `launcher` points to sccache (including .exe/.cmd/.bat/.com shims and symlinks)."""
    if not launcher:
        return False
    if launcher_basename(launcher) == "sccache":
        return True
    if os.path.lexists(launcher):
        try:
            resolved = os.path.realpath(launcher)
        except OSError:
            return False
        return launcher_basename(resolved) == "sccache"
    return False


def _launcher_cmake_defs(exe_path: str, *, backend: str) -> list[str]:
    defs = [
        f"-DCMAKE_C_COMPILER_LAUNCHER={exe_path}",
        f"-DCMAKE_CXX_COMPILER_LAUNCHER={exe_path}",
    ]
    be = backend.strip().lower()
    if be == "cuda":
        # #6172: sccache breaks nvcc fatbinary steps on PolyStrata CUDA sources; never wrap CUDA compiles with sccache.
        if not is_sccache_launcher(exe_path):
            defs.append(f"-DCMAKE_CUDA_COMPILER_LAUNCHER={exe_path}")
    elif be == "hip":
        defs.append(f"-DCMAKE_HIP_COMPILER_LAUNCHER={exe_path}")
    return defs


def resolve_compiler_launcher(
    mode: str | None,
    *,
    backend: str,
    which: Callable[[str], str | None] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, list[str]]:
    """Resolve compiler launcher executable and CMake -DCMAKE_*_COMPILER_LAUNCHER definitions.

    Precedence: explicit `mode` > `env['STRATA_POLY_COMPILER_LAUNCHER']` > 'auto'.
    Accepted values: 'auto', 'none', 'ccache', 'sccache', or an explicit executable path.
    """
    be = backend.strip().lower()
    if be not in ("cuda", "hip", "cpu"):
        raise SystemExit(f"unsupported backend for compiler launcher: {backend!r}")

    which_fn = shutil.which if which is None else which
    env_map = os.environ if env is None else env
    raw = mode.strip() if mode is not None else ""
    if not raw:
        raw = str(env_map.get("STRATA_POLY_COMPILER_LAUNCHER", "")).strip()
    if not raw:
        raw = "auto"

    low = raw.lower()
    if low == "none":
        return None, []
    if low == "auto":
        cc = which_fn("ccache")
        if cc:
            return cc, _launcher_cmake_defs(cc, backend=be)
        if be != "cuda":
            sc = which_fn("sccache")
            if sc:
                return sc, _launcher_cmake_defs(sc, backend=be)
        return None, []
    if low in ("ccache", "sccache"):
        found = which_fn(low)
        if not found:
            raise SystemExit(f"compiler launcher '{raw}' was requested but not found on PATH")
        return found, _launcher_cmake_defs(found, backend=be)

    # Explicit path (must look like a path and resolve to an existing file or executable via `which`).
    looks_like_path = ("/" in raw) or ("\\" in raw) or bool(_DRIVE_RE.match(raw))
    if looks_like_path:
        cand = Path(raw)
        if cand.is_file():
            resolved = str(cand)
            return resolved, _launcher_cmake_defs(resolved, backend=be)
        found = which_fn(raw)
        if found:
            return found, _launcher_cmake_defs(found, backend=be)
        raise SystemExit(f"explicit compiler launcher path does not exist: '{raw}'")

    raise SystemExit(
        f"unknown compiler launcher '{raw}' (expected 'auto', 'none', 'ccache', 'sccache', or an executable path)"
    )


def _validate_int_arg(name: str, value: int | None, *, minimum: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SystemExit(f"{name} must be an integer >= {minimum}, got {value!r}")
    if value < minimum:
        raise SystemExit(f"{name} must be >= {minimum}, got {value}")
    return value


def resolve_build_parallelism(
    cpu_count: int | None,
    *,
    backend: str,
    arch_count: int,
    jobs: int | None = None,
    gpu_threads: int | None = None,
    gpu_job_pool: int | None = None,
) -> tuple[int, int, int]:
    """Compute (jobs, gpu_threads, gpu_job_pool) with fail-closed validation on invalid values."""
    be = backend.strip().lower()
    if be not in ("cuda", "hip", "metal", "cpu"):
        raise SystemExit(f"unsupported backend for build parallelism: {backend!r}")
    _validate_int_arg("cpu_count", cpu_count, minimum=0)
    _validate_int_arg("arch_count", arch_count, minimum=0)
    eff_jobs_override = _validate_int_arg("jobs", jobs, minimum=1)
    eff_gpu_threads_override = _validate_int_arg("gpu_threads", gpu_threads, minimum=0)
    eff_gpu_pool_override = _validate_int_arg("gpu_job_pool", gpu_job_pool, minimum=0)

    eff_jobs = eff_jobs_override if eff_jobs_override is not None else max(2, int(cpu_count or 4))
    if eff_gpu_threads_override is not None:
        eff_gpu_threads = eff_gpu_threads_override
    elif arch_count <= 1:
        eff_gpu_threads = 0
    else:
        eff_gpu_threads = min(4, arch_count, eff_jobs)

    if eff_gpu_pool_override is not None:
        eff_gpu_pool = eff_gpu_pool_override
    elif eff_gpu_threads <= 0:
        eff_gpu_pool = 0
    else:
        eff_gpu_pool = max(1, eff_jobs // eff_gpu_threads)

    return eff_jobs, eff_gpu_threads, eff_gpu_pool


def build_fingerprint(
    *,
    target: str,
    platform_name: str,
    backend: str,
    archs: Sequence[int | str],
    compiler_id: str,
    cmake_defs: Sequence[str],
    launcher: str | None,
    msvc_z7: bool,
) -> dict:
    """Build a canonical JSON-serializable build configuration fingerprint."""
    return {
        "schema_version": FINGERPRINT_SCHEMA_VERSION,
        "target": str(target),
        "platform": str(platform_name).lower(),
        "backend": str(backend).lower(),
        "archs": [str(a) for a in archs],
        "compiler_id": str(compiler_id),
        "cmake_defs": sorted(str(d) for d in cmake_defs),
        "launcher": str(launcher) if launcher else None,
        "msvc_z7": bool(msvc_z7),
    }


def _atomic_write_bytes(dest: Path, data: bytes, *, executable: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=dest.name + ".", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if executable and os.name == "posix":
            os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def mark_build_fingerprint(bdir: Path, fingerprint: dict, status: str) -> Path:
    """Atomically write `bdir / FINGERPRINT_FILE` with lifecycle `status` ('configuring'|'built')."""
    if status not in ("configuring", "built"):
        raise ValueError(f"invalid fingerprint status: {status!r}")
    payload = {k: v for k, v in fingerprint.items() if k != "status"}
    payload["status"] = status
    fp_path = Path(bdir) / FINGERPRINT_FILE
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(fp_path, data)
    return fp_path


def _reset_build_dir(bdir: Path, fingerprint: dict) -> None:
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    mark_build_fingerprint(bdir, fingerprint, "configuring")


def prepare_fingerprinted_build_dir(
    bdir: Path,
    fingerprint: dict,
    *,
    clean: bool = False,
    reuse_build: bool = False,
) -> tuple[bool, str]:
    """Prepare `bdir` for CMake/Ninja, reusing it only when `reuse_build=True` and the fingerprint strictly matches.

    Returns `(reused, reason)`. When not reused, wipes/creates `bdir` and writes status='configuring' atomically;
    callers should call `mark_build_fingerprint(bdir, fingerprint, 'built')` after the build succeeds.
    """
    bdir = Path(bdir)
    if clean or not reuse_build:
        _reset_build_dir(bdir, fingerprint)
        return False, "clean requested" if clean else "clean build"

    if not bdir.exists():
        _reset_build_dir(bdir, fingerprint)
        return False, "new build directory"

    fp_path = bdir / FINGERPRINT_FILE
    if not fp_path.is_file():
        _reset_build_dir(bdir, fingerprint)
        return False, "missing build fingerprint"

    try:
        existing = json.loads(fp_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        _reset_build_dir(bdir, fingerprint)
        return False, "corrupt build fingerprint JSON"

    if not isinstance(existing, dict):
        _reset_build_dir(bdir, fingerprint)
        return False, "corrupt build fingerprint JSON"

    status = existing.get("status")
    if status != "built":
        _reset_build_dir(bdir, fingerprint)
        return False, f"previous build did not complete (status={status!r})"

    existing_cfg = {k: v for k, v in existing.items() if k != "status"}
    want_cfg = {k: v for k, v in fingerprint.items() if k != "status"}
    drifted = [k for k in sorted(set(existing_cfg) | set(want_cfg)) if existing_cfg.get(k) != want_cfg.get(k)]
    if drifted:
        _reset_build_dir(bdir, fingerprint)
        return False, f"fingerprint drifted ({', '.join(drifted)})"

    if not ((bdir / "build.ninja").is_file() and (bdir / "CMakeCache.txt").is_file()):
        _reset_build_dir(bdir, fingerprint)
        return False, "missing build.ninja or CMakeCache.txt"

    # Downgrade status to 'configuring' before returning so a mid-reconfigure crash fails closed on the next run.
    mark_build_fingerprint(bdir, fingerprint, "configuring")
    return True, "fingerprint matched"


def detect_binary_format(data: bytes) -> str | None:
    """Identify executable container format from magic bytes ('pe', 'elf', 'macho', or None)."""
    if len(data) < 4:
        return None
    if data[:2] == b"MZ":
        return "pe"
    if data[:4] == b"\x7fELF":
        return "elf"
    if data[:4] in _MACHO_MAGICS:
        return "macho"
    return None


def _expected_binary_format(platform_name: str) -> str | None:
    low = platform_name.strip().lower()
    if low.startswith(("windows", "win")):
        return "pe"
    if low.startswith("linux"):
        return "elf"
    if low.startswith(("macos", "darwin")):
        return "macho"
    return None


def _normalize_archive_member(name: str) -> str | None:
    """Validate and normalize an archive member path, returning None on traversal/absolute paths."""
    if not name or "\x00" in name:
        return None
    if name.startswith(("/", "\\")) or _DRIVE_RE.match(name):
        return None
    raw_parts = name.replace("\\", "/").split("/")
    parts: list[str] = []
    for part in raw_parts:
        if part in ("", "."):
            continue
        if part == "..":
            return None
        parts.append(part)
    if not parts:
        return None
    return "/".join(parts)


def _read_from_directory(source: Path, binary_name: str) -> tuple[bytes | None, bytes | None, str | None]:
    root = source.resolve()
    norm_bin = _normalize_archive_member(binary_name)
    if norm_bin is None:
        return None, None, f"unsafe binary name: {binary_name!r}"

    def _safe_read(rel: str) -> tuple[bytes | None, str | None]:
        cur = source
        for part in rel.split("/"):
            cur = cur / part
            if cur.is_symlink():
                return None, f"refusing symlink in reuse directory: {rel}"
        if not cur.is_file():
            return None, f"missing {rel} in {source}"
        try:
            resolved = cur.resolve()
            resolved.relative_to(root)
        except ValueError:
            return None, f"path escapes reuse directory: {rel}"
        try:
            return resolved.read_bytes(), None
        except OSError as exc:
            return None, f"failed to read {rel}: {exc}"

    meta_bytes, err = _safe_read("BUILD.json")
    if err:
        return None, None, err
    bin_bytes, err = _safe_read(norm_bin)
    if err:
        return None, None, err
    return meta_bytes, bin_bytes, None


def _read_from_zip(source: Path, binary_name: str) -> tuple[bytes | None, bytes | None, str | None]:
    norm_bin = _normalize_archive_member(binary_name)
    if norm_bin is None:
        return None, None, f"unsafe binary name: {binary_name!r}"
    try:
        with zipfile.ZipFile(source, "r") as zf:
            members: dict[str, zipfile.ZipInfo] = {}
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    return None, None, f"refusing symlink member in zip: {info.filename}"
                if info.is_dir():
                    if _normalize_archive_member(info.filename.rstrip("/\\")) is None and info.filename not in ("./", "."):
                        return None, None, f"refusing unsafe directory path in zip: {info.filename}"
                    continue
                norm = _normalize_archive_member(info.filename)
                if norm is None:
                    return None, None, f"refusing unsafe path in zip: {info.filename}"
                if norm in members:
                    return None, None, f"refusing duplicate member path in zip: {norm}"
                members[norm] = info
            if "BUILD.json" not in members:
                return None, None, f"missing BUILD.json in {source.name}"
            if norm_bin not in members:
                return None, None, f"missing {norm_bin} in {source.name}"
            return zf.read(members["BUILD.json"]), zf.read(members[norm_bin]), None
    except (zipfile.BadZipFile, OSError) as exc:
        return None, None, f"invalid zip archive {source.name}: {exc}"


def _read_from_tar(source: Path, binary_name: str) -> tuple[bytes | None, bytes | None, str | None]:
    norm_bin = _normalize_archive_member(binary_name)
    if norm_bin is None:
        return None, None, f"unsafe binary name: {binary_name!r}"
    try:
        with tarfile.open(source, "r:*") as tf:
            members: dict[str, tarfile.TarInfo] = {}
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    return None, None, f"refusing symlink/hardlink member in tar: {member.name}"
                if member.isdev() or member.isfifo():
                    return None, None, f"refusing special device member in tar: {member.name}"
                if member.isdir():
                    if member.name not in (".", "./") and _normalize_archive_member(member.name.rstrip("/\\")) is None:
                        return None, None, f"refusing unsafe directory path in tar: {member.name}"
                    continue
                norm = _normalize_archive_member(member.name)
                if norm is None:
                    return None, None, f"refusing unsafe path in tar: {member.name}"
                if not member.isfile():
                    return None, None, f"refusing non-regular member in tar: {member.name}"
                if norm in members:
                    return None, None, f"refusing duplicate member path in tar: {norm}"
                members[norm] = member
            if "BUILD.json" not in members:
                return None, None, f"missing BUILD.json in {source.name}"
            if norm_bin not in members:
                return None, None, f"missing {norm_bin} in {source.name}"
            meta_f = tf.extractfile(members["BUILD.json"])
            bin_f = tf.extractfile(members[norm_bin])
            if meta_f is None or bin_f is None:
                return None, None, f"failed to extract members from {source.name}"
            return meta_f.read(), bin_f.read(), None
    except (tarfile.TarError, OSError) as exc:
        return None, None, f"invalid tar archive {source.name}: {exc}"


def _norm_arch(a: int | str) -> str:
    return str(a).strip().lower()


def _parse_arch_set(raw: object) -> set[str] | None:
    """Parse an archs/vision_archs value (non-empty list or ';'/' ,'-separated string); None if empty or invalid."""
    if isinstance(raw, list):
        if not raw:
            return None
        out: set[str] = set()
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, str)):
                return None
            norm = _norm_arch(item)
            if not norm:
                return None
            out.add(norm)
        return out or None
    if isinstance(raw, str):
        parts = [_norm_arch(p) for p in re.split(r"[;,]+", raw) if p.strip()]
        return set(parts) if parts else None
    return None


def try_reuse_binary(
    source: Path,
    *,
    kind: str,
    binary_name: str,
    expected_src: str,
    expected_platform: str,
    expected_backend: str,
    expected_archs: Sequence[int | str],
    expected_toolkit: str | None = None,
    expected_family: str | None = None,
    expected_portable: bool = True,
    dest: Path,
    strict: bool = False,
) -> tuple[bool, str]:
    """Fail-closed reuse of a prebuilt engine or vision binary from a zip, tar.gz, or unpacked directory."""
    source = Path(source)
    dest = Path(dest)

    def _fail(reason: str) -> tuple[bool, str]:
        if strict:
            raise SystemExit(f"strict binary reuse failed ({source}): {reason}")
        return False, reason

    if kind not in ("engine", "vision"):
        return _fail(f"invalid reuse kind {kind!r}")
    want_fmt = _expected_binary_format(expected_platform)
    if want_fmt is None:
        return _fail(f"unsupported expected platform {expected_platform!r}")
    if not source.exists():
        return _fail("source path does not exist")

    if source.is_dir():
        meta_bytes, bin_bytes, err = _read_from_directory(source, binary_name)
    elif source.is_file():
        low_name = source.name.lower()
        if low_name.endswith(".zip"):
            meta_bytes, bin_bytes, err = _read_from_zip(source, binary_name)
        elif low_name.endswith((".tar.gz", ".tgz", ".tar")):
            meta_bytes, bin_bytes, err = _read_from_tar(source, binary_name)
        else:
            return _fail(f"unsupported reuse archive format: {source.name}")
    else:
        return _fail(f"reuse source is neither a file nor directory: {source}")

    if err is not None or meta_bytes is None or bin_bytes is None:
        return _fail(err or "failed to read reuse source")

    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        return _fail(f"invalid BUILD.json: {exc}")
    if not isinstance(meta, dict):
        return _fail("invalid BUILD.json: expected JSON object")

    # 1. Source hash match
    src_key = "src" if kind == "engine" else "vision_src"
    got_src = meta.get(src_key)
    if got_src != expected_src:
        return _fail(f"{src_key} mismatch: got {got_src!r}, expected {expected_src!r}")

    # 2. Platform metadata check (when present)
    got_platform = meta.get("platform")
    if got_platform is not None and str(got_platform).strip().lower() != expected_platform.strip().lower():
        return _fail(f"platform mismatch: got {got_platform!r}, expected {expected_platform!r}")

    # 3. Portability check (fail-closed)
    if "portable" in meta:
        got_portable = meta["portable"]
        if not isinstance(got_portable, bool) or got_portable != bool(expected_portable):
            return _fail(f"portable mismatch: got {got_portable!r}, expected {bool(expected_portable)!r}")
    elif expected_portable:
        got_source = str(meta.get("source", "")).strip().lower()
        if got_source not in ("release", "release-hip", "prebuilt"):
            return _fail(
                f"portable release required: BUILD.json omits 'portable' and source is {meta.get('source')!r}"
            )

    # 4. Vision mode & architecture superset check
    be = expected_backend.strip().lower()
    if kind == "vision" and be in ("cuda", "hip"):
        got_vision = str(meta.get("vision", "")).strip().lower()
        if got_vision != "gpu":
            return _fail(f"vision mode mismatch: got {meta.get('vision')!r}, expected 'gpu'")

    if kind == "vision" and "vision_archs" in meta:
        arch_key = "vision_archs"
        raw_archs = meta["vision_archs"]
    else:
        arch_key = "archs"
        raw_archs = meta.get("archs")
    got_archs = _parse_arch_set(raw_archs)
    if not got_archs:
        return _fail(f"missing or invalid {arch_key} in BUILD.json")
    want_archs = {_norm_arch(a) for a in expected_archs}
    missing_archs = sorted(want_archs - got_archs)
    if missing_archs:
        return _fail(f"{arch_key} mismatch: missing {', '.join(missing_archs)}")

    # 5. Backend / family / toolkit checks
    if be == "hip":
        got_be = str(meta.get("backend", "")).strip().lower()
        if got_be != "hip":
            return _fail(f"backend mismatch: got {meta.get('backend')!r}, expected 'hip'")
        if expected_family is not None:
            got_fam = str(meta.get("family", "")).strip().lower()
            if got_fam != expected_family.strip().lower():
                return _fail(f"family mismatch: got {meta.get('family')!r}, expected {expected_family!r}")
        if expected_toolkit is not None:
            got_rocm = str(meta.get("rocm", "")).strip()
            if got_rocm != str(expected_toolkit).strip():
                return _fail(f"ROCm version mismatch: got {meta.get('rocm')!r}, expected {expected_toolkit!r}")
    elif be == "cuda":
        if "backend" in meta and str(meta.get("backend", "")).strip().lower() != "cuda":
            return _fail(f"backend mismatch: got {meta.get('backend')!r}, expected 'cuda'")
        if expected_toolkit is not None:
            want_tk = str(expected_toolkit).strip()
            got_cuda = str(meta.get("cuda", "")).strip()
            if not got_cuda or not (got_cuda == want_tk or got_cuda.startswith(want_tk + ".")):
                return _fail(f"CUDA version mismatch: got {meta.get('cuda')!r}, expected {want_tk!r}")
    else:
        if "backend" in meta and str(meta.get("backend", "")).strip().lower() != be:
            return _fail(f"backend mismatch: got {meta.get('backend')!r}, expected {be!r}")

    # 6. Binary payload & container magic verification
    if not bin_bytes:
        return _fail(f"{binary_name} is empty")
    got_fmt = detect_binary_format(bin_bytes)
    if got_fmt != want_fmt:
        return _fail(f"binary format mismatch for {binary_name}: got {got_fmt!r}, expected {want_fmt!r}")

    _atomic_write_bytes(dest, bin_bytes, executable=True)
    return True, f"reused {kind} binary {binary_name} from {source}"
