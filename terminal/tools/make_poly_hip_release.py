"""Build and package ready-made Windows AMD HIP strata-poly zips, split by GPU family.

Each family archive stays well under GitHub's 2 GiB per-asset limit and carries the name
setup.py's get_poly_prebuilt_hip() looks up:

    strata-poly-windows-x64-hip-<family>-<src>.zip

where <src> is setup.source_hash(setup.ENGINE_SOURCES).  Run from terminal\\ on a clean
checkout of the release commit:

    python tools\\make_poly_hip_release.py OUT_DIR
    python tools\\make_poly_hip_release.py OUT_DIR --rocm-venv ..\\.rocm-win --families rdna4,rdna3

Build folders stay in OUT_DIR and are reused when their build fingerprint strictly matches;
pass --clean to force a clean compile, or --reuse-engine-from to reuse verified zero-diff binaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Sequence

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
REPO_ROOT = ROOT.parent
HIP_DIR = TOOLS_DIR / "hip"
for _p in (str(ROOT), str(TOOLS_DIR), str(HIP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import poly_build_cache as pbc  # noqa: E402
import setup  # noqa: E402
import package_windows as hip_pkg  # noqa: E402
from dll_closure import dll_closure  # noqa: E402
from strata_control import hipblaslt_tuning as ht  # noqa: E402

TWO_GIB = 2 * 1024**3


def _long_path(p: Path) -> Path:
    if os.name != "nt":
        return p
    s = os.path.normpath(os.path.abspath(str(p)))
    if s.startswith("\\\\?\\"):
        return Path(s)
    if s.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + s[2:])
    return Path("\\\\?\\" + s)


def resolve_crt_dir(vcvars: Path | None) -> Path:
    """Locate the MSVC x64 CRT redist directory, querying vcvars64.bat if VCToolsRedistDir is unset."""
    cdir = hip_pkg.crt_dir()
    if cdir is not None:
        return cdir
    if vcvars is not None:
        r = subprocess.run(
            ["cmd", "/V:ON", "/c", f'call "{vcvars}"{setup.vcvars_toolset(vcvars)} >nul && echo !VCToolsRedistDir!'],
            capture_output=True, text=True, check=False,
        )
        base = r.stdout.strip().splitlines()[-1].strip() if r.stdout.strip() else ""
        if base and base not in ("%VCToolsRedistDir%", "!VCToolsRedistDir!"):
            hits = sorted(Path(base, "x64").glob("Microsoft.VC*.CRT"))
            if hits:
                return hits[-1]
    sys.exit("VCToolsRedistDir could not be resolved: install Visual Studio C++ Build Tools (vcvars64.bat)")


def ensure_rocm_root(venv: Path, archs: list[str], rocm_ver: str) -> tuple[Path, str]:
    """Locate (or populate) AMD TheRock ROCm wheels in `venv` covering `archs`; returns (rocm_root, version)."""
    py = venv / "Scripts" / "python.exe"
    if not py.exists():
        print(f"Creating ROCm venv in {venv} ...")
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    rocm_sdk = [str(py), "-m", "rocm_sdk"]
    root: Path | None = None
    probe = subprocess.run(rocm_sdk + ["path", "--root"], capture_output=True, text=True, check=False)
    if probe.returncode == 0 and probe.stdout.strip():
        root = Path(probe.stdout.strip())
    have_ver = setup.rocm_win_version(venv)
    missing_kpack = [] if root is None else [
        a for a in archs if not (root / ".kpack" / f"blas_lib_{a}.kpack").exists()
    ]
    need_install = (
        root is None
        or not (root / "lib" / "llvm" / "bin" / "clang++.exe").exists()
        or bool(missing_kpack)
        or (have_ver is not None and have_ver != rocm_ver)
    )
    if need_install:
        extras = "libraries,devel" + "".join(f",device-{a}" for a in archs)
        print(f"Installing ROCm {rocm_ver} [{extras}] into {venv} ...")
        subprocess.run(
            [str(py), "-m", "pip", "install", "--disable-pip-version-check",
             "--index-url", setup.ROCM_WIN_INDEX, f"rocm[{extras}]=={rocm_ver}"],
            check=True,
        )
        subprocess.run(rocm_sdk + ["init"], check=True)
        got = subprocess.run(rocm_sdk + ["path", "--root"], capture_output=True, text=True, check=True).stdout.strip()
        root = Path(got)
        have_ver = setup.rocm_win_version(venv) or rocm_ver
    if root is None or not (root / "lib" / "llvm" / "bin" / "clang++.exe").exists():
        sys.exit(f"ROCm compiler missing under {root}")
    return root, have_ver or rocm_ver


def check_engine_sources_clean() -> None:
    parts = [str(setup.engine_src() / p) for p in setup.ENGINE_SOURCES]
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--ignored", "--", *parts],
        capture_output=True, text=True, check=True,
    ).stdout
    if dirty.strip():
        sys.exit("the engine sources are not those of a commit:\n" + dirty)


def parse_families(spec: str | None) -> list[str]:
    if not spec:
        return list(setup.POLY_HIP_FAMILIES)
    fams = [x.strip().lower() for x in re.split(r"[;, ]+", spec) if x.strip()]
    bad = [f for f in fams if f not in setup.POLY_HIP_FAMILIES]
    if bad:
        sys.exit(f"unknown family {', '.join(bad)}; valid: {', '.join(setup.POLY_HIP_FAMILIES)}")
    return list(dict.fromkeys(fams))


def validate_zip_level(level: int) -> int:
    if isinstance(level, bool) or not isinstance(level, int) or not (1 <= level <= 9):
        sys.exit(f"--zip-level must be an integer between 1 and 9 (got {level!r})")
    return level


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path, help="directory for build folders and output family zips")
    ap.add_argument("--rocm-venv", type=Path, default=None, help="path to TheRock ROCm Python venv (default: .rocm-win)")
    ap.add_argument("--families", default=None, help="comma-separated subset of families (default: all 5)")
    ap.add_argument("--rocm-version", default=None, help=f"ROCm wheel version (default: venv version or {setup.ROCM_WIN_VERSION})")
    ap.add_argument("--clean", action="store_true", help="wipe family build folders before compiling")
    ap.add_argument("--minimal-upstream", action=argparse.BooleanOptionalAction, default=True,
                    help="build strata-poly against minimal upstream kernels (default: on)")
    ap.add_argument("--jobs", type=int, default=None, help="Ninja parallel build jobs (-j); defaults to logical CPU count")
    ap.add_argument("--hip-parallel-jobs", type=int, default=None,
                    help="clang++ -parallel-jobs=N for multi-arch HIP targets (0 disables; default: auto)")
    ap.add_argument("--gpu-job-pool", type=int, default=None,
                    help="Ninja compile job pool size for heavy GPU targets (0 disables; default: auto)")
    ap.add_argument("--compiler-launcher", default=None,
                    help="compiler cache launcher: auto|none|ccache|sccache|<path> (default: env or auto)")
    ap.add_argument("--reuse-engine-from", type=Path, default=None,
                    help="zip/tar.gz/dir from a prior release to reuse matching family strata-poly.exe")
    ap.add_argument("--reuse-strict", action="store_true",
                    help="fail instead of falling back to compiling when --reuse-engine-from does not match")
    ap.add_argument("--zip-level", type=int, default=9,
                    help="DEFLATE compression level 1..9 for output family zips (default: 9)")
    return ap.parse_args(argv)


def default_rocm_venv() -> Path:
    for cand in (REPO_ROOT / setup.ROCM_WIN_VENV, ROOT / setup.ROCM_WIN_VENV):
        if (cand / "Scripts" / "python.exe").exists():
            return cand
    return REPO_ROOT / setup.ROCM_WIN_VENV


def build_family_cmake_defs(
    archs: Sequence[str],
    rocm_root: Path,
    *,
    minimal_upstream: bool = True,
    hip_parallel_jobs: int = 0,
    gpu_job_pool: int = 0,
    launcher_defs: Sequence[str] = (),
    ggml_defs: Sequence[str] | None = None,
) -> list[str]:
    rocm = str(rocm_root).replace("\\", "/")
    bitcode = f"{rocm}/lib/llvm/amdgcn/bitcode"
    extra_ggml = list(setup.ggml_defs(setup.llama_override())) if ggml_defs is None else list(ggml_defs)
    defs = [
        "-DSTRATA_ENABLE_HIP=ON",
        "-DSTRATA_ENABLE_CUDA=OFF",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_PORTABLE=ON",
        "-DCMAKE_HIP_ARCHITECTURES=" + ";".join(archs),
        f"-DCMAKE_C_COMPILER={rocm}/lib/llvm/bin/clang.exe",
        f"-DCMAKE_CXX_COMPILER={rocm}/lib/llvm/bin/clang++.exe",
        f"-DCMAKE_HIP_COMPILER={rocm}/lib/llvm/bin/clang++.exe",
        f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm}",
        f"-DCMAKE_PREFIX_PATH={rocm}",
        f'-DCMAKE_HIP_FLAGS=--rocm-path="{rocm}" --rocm-device-lib-path="{bitcode}"',
        *extra_ggml,
    ]
    defs.extend([
        f"-DSTRATA_POLY_MINIMAL_UPSTREAM={'ON' if minimal_upstream else 'OFF'}",
        f"-DSTRATA_POLY_HIP_PARALLEL_JOBS={max(0, int(hip_parallel_jobs))}",
        f"-DSTRATA_POLY_GPU_JOB_POOL={max(0, int(gpu_job_pool))}",
    ])
    defs.extend(launcher_defs)
    return defs


def resolve_hip_reuse_source(source: Path, fam: str, src: str) -> Path | None:
    """Locate the matching HIP release archive or unpacked folder for `fam` inside `source`."""
    source = Path(source)
    if source.is_file():
        return source
    if not source.is_dir():
        return None
    if (source / "BUILD.json").is_file():
        return source
    exact = source / f"strata-poly-windows-x64-hip-{fam}-{src}.zip"
    if exact.is_file():
        return exact
    for pat in (
        f"*-hip-{fam}-{src}.zip",
        f"*-hip-{fam}-{src}.tar.gz",
        f"*-hip-{fam}-{src}.tgz",
    ):
        hits = sorted(p for p in source.glob(pat) if p.is_file())
        if hits:
            return hits[-1]
    for sub in (source / f"stage-poly-hip-{fam}", source / fam):
        if sub.is_dir() and (sub / "BUILD.json").is_file():
            return sub
    for pat in (
        f"*-hip-{fam}-*.zip",
        f"*-hip-{fam}-*.tar.gz",
        f"*-hip-{fam}-*.tgz",
    ):
        hits = sorted(p for p in source.glob(pat) if p.is_file())
        if hits:
            return hits[-1]
    return None


def build_family(
    fam: str,
    archs: list[str],
    out: Path,
    rocm_root: Path,
    vcvars: Path,
    *,
    rocm_ver: str = "",
    clean: bool = False,
    minimal_upstream: bool = True,
    jobs: int | None = None,
    hip_parallel_jobs: int = 0,
    gpu_job_pool: int = 0,
    launcher: str | None = None,
    launcher_defs: Sequence[str] = (),
) -> Path:
    os.environ.update({"HIP_PLATFORM": "amd", "HIP_PATH": str(rocm_root), "ROCM_PATH": str(rocm_root)})
    os.environ["PATH"] = os.pathsep.join([
        str(rocm_root / "bin"),
        str(rocm_root / "lib" / "llvm" / "bin"),
        os.environ.get("PATH", ""),
    ])
    bdir = out / f"build-poly-hip-{fam}"
    defs = build_family_cmake_defs(
        archs,
        rocm_root,
        minimal_upstream=minimal_upstream,
        hip_parallel_jobs=hip_parallel_jobs,
        gpu_job_pool=gpu_job_pool,
        launcher_defs=launcher_defs,
    )
    fp = pbc.build_fingerprint(
        target=f"strata-poly-hip-{fam}",
        platform_name="windows-x64",
        backend="hip",
        archs=archs,
        compiler_id=f"rocm-{rocm_ver}:{rocm_root}|vcvars:{vcvars}",
        cmake_defs=defs,
        launcher=launcher,
        msvc_z7=False,
    )
    reused_dir, dir_reason = pbc.prepare_fingerprinted_build_dir(bdir, fp, clean=clean, reuse_build=not clean)
    print(f"  [{fam}] build dir {'reusing' if reused_dir else 'fresh'}: {dir_reason}")
    setup.cmake_build(setup.engine_src(), bdir, "strata-poly", defs, vcvars, bdir / "build.bat", jobs=jobs)
    pbc.mark_build_fingerprint(bdir, fp, "built")
    exe = bdir / setup.POLY_EXE
    if not exe.is_file():
        sys.exit(f"missing built binary {exe}")
    return exe


def package_family(
    fam: str,
    archs: list[str],
    exe: Path,
    rocm_root: Path,
    rocm_ver: str,
    cdir: Path,
    src: str,
    out: Path,
    *,
    zip_level: int = 9,
) -> Path:
    zip_level = validate_zip_level(zip_level)
    rbin = rocm_root / "bin"
    objdump = rocm_root / "lib" / "llvm" / "bin" / "llvm-objdump.exe"
    stage = out / f"stage-poly-hip-{fam}"
    shutil.rmtree(_long_path(stage), ignore_errors=True)
    (stage / "rocm" / "bin").mkdir(parents=True)

    shutil.copy2(exe, stage / setup.POLY_EXE)

    # ROCm DLL closure imported by strata-poly.exe (direct + delay-imported) + amd_comgr.dll
    rocm_dlls = {p.name.lower(): p for p in rbin.glob("*.dll")}
    need: list[str] = []
    todo: list[Path] = [stage / setup.POLY_EXE] + [rbin / d for d in hip_pkg.DYNAMIC if (rbin / d).is_file()]
    crt: set[str] = set()
    while todo:
        f = todo.pop()
        for name in hip_pkg.imports(objdump, f):
            low = name.lower()
            if low in hip_pkg.CRT:
                crt.add(low)
            elif low in rocm_dlls and low not in need:
                need.append(low)
                todo.append(rocm_dlls[low])
    for d in hip_pkg.DYNAMIC:
        if d in rocm_dlls and d not in need:
            need.append(d)
    for d in sorted(need):
        shutil.copy2(rocm_dlls[d], stage / "rocm" / "bin" / rocm_dlls[d].name)
    for d in sorted(crt):
        if (cdir / d).is_file():
            shutil.copy2(cdir / d, stage / "rocm" / "bin" / d)
            shutil.copy2(cdir / d, stage / d)

    # Place amdhip64_*.dll, amd_comgr*.dll, and their PE closure beside strata-poly.exe (ahead of System32)
    roots = sorted(
        f.name for pat in ("amdhip64_*.dll", "amd_comgr*.dll") for f in (stage / "rocm" / "bin").glob(pat)
    )
    for name in dll_closure(stage / "rocm" / "bin", roots):
        shutil.copy2(stage / "rocm" / "bin" / name, stage / name)

    # rocBLAS & hipBLASLt kernel libraries filtered to this family's archs
    lib = stage / "rocm" / "bin" / "rocblas" / "library"
    lib.mkdir(parents=True)
    for f in (rbin / "rocblas" / "library").iterdir():
        m = re.search(r"gfx[0-9a-f]+", f.name)
        if m is None or m.group() in archs:
            if f.is_dir():
                shutil.copytree(_long_path(f), _long_path(lib / f.name))
            else:
                shutil.copy2(_long_path(f), _long_path(lib / f.name))

    lt_src = rbin / "hipblaslt" / "library"
    if lt_src.is_dir():
        lt_dst = stage / "rocm" / "bin" / "hipblaslt" / "library"
        for f in lt_src.iterdir():
            if f.is_dir():
                if f.name in archs:
                    shutil.copytree(_long_path(f), _long_path(lt_dst / f.name))
            else:
                m = re.search(r"gfx[0-9a-f]+", f.name)
                if m is None or m.group() in archs:
                    lt_dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(_long_path(f), _long_path(lt_dst / f.name))

    # rocBLAS device code (.kpack) for this family's archs
    kp = stage / "rocm" / ".kpack"
    kp.mkdir()
    kpack_src = rocm_root / ".kpack"
    for arch in archs:
        for k in hip_pkg.KPACKS:
            f = kpack_src / f"{k}_{arch}.kpack"
            if not f.exists():
                sys.exit(f"missing {f}: install the rocm-sdk-device-{arch} wheel and run rocm-sdk init")
            shutil.copy2(f, kp / f.name)

    # Licenses and NOTICE
    lic = stage / "rocm" / "licenses"
    lic.mkdir()
    for comp in hip_pkg.LICENSES:
        for f in (rocm_root / "share" / "doc" / comp).glob("LICENSE*"):
            shutil.copy2(f, lic / f"{comp}-{f.name}")
    shipped = sorted(p.name for p in (stage / "rocm" / "bin").glob("*.dll"))
    (lic / "NOTICE.txt").write_text(
        hip_pkg.NOTICE.format(rocm=rocm_ver, dlls="\n".join("  " + d for d in shipped)),
        encoding="utf-8",
    )

    # hipBLASLt version & tuning tables
    hlv = setup.hipblaslt_version([str(rbin)])
    meta = {
        "source": "release-hip",
        "backend": "hip",
        "platform": "windows-x64",
        "family": fam,
        "version": setup.source_version(),
        "archs": list(archs),
        "rocm": rocm_ver,
        "hipblaslt_version": hlv,
        "vision": "none",
        "lib_dirs": ["rocm/bin"],
        "src": src,
        "portable": True,
    }
    (stage / "BUILD.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    tables = ht.stage_tables(stage, archs, hlv, ROOT / "tools" / "hip") if hlv else []
    print(f"  [{fam}] hipBLASLt tuning tables: {', '.join(tables) or 'none'}")
    prof = ROOT / "data" / "profiles" / "qwen4exp-40x256.prof"
    if prof.is_file():
        (stage / "profiles").mkdir(exist_ok=True)
        shutil.copy2(prof, stage / "profiles" / "qwen4exp-40x256.prof")

    asset = f"strata-poly-windows-x64-hip-{fam}-{src}.zip"
    z = out / asset
    z.unlink(missing_ok=True)
    stage_lp = _long_path(stage)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=zip_level) as f:
        for p in sorted(stage_lp.rglob("*")):
            if p.is_file():
                f.write(p, p.relative_to(stage_lp).as_posix())

    size_b = z.stat().st_size
    sha = hashlib.sha256()
    with z.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
    print(f"{z}\n  {size_b:,} bytes ({size_b / 2**20:.1f} MiB), sha256 {sha.hexdigest()}")
    if size_b >= TWO_GIB:
        print(f"WARNING: {z.name} exceeds GitHub's 2 GiB per-asset limit!", file=sys.stderr)
    return z


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if not setup.WIN:
        sys.exit("make_poly_hip_release.py builds Windows AMD HIP packages and must run on Windows")
    zip_level = validate_zip_level(a.zip_level)
    families = parse_families(a.families)
    family_parallelism = {
        fam: pbc.resolve_build_parallelism(
            os.cpu_count(),
            backend="hip",
            arch_count=len(setup.POLY_HIP_FAMILIES[fam]),
            jobs=a.jobs,
            gpu_threads=a.hip_parallel_jobs,
            gpu_job_pool=a.gpu_job_pool,
        )
        for fam in families
    }

    check_engine_sources_clean()
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    launcher, launcher_defs = pbc.resolve_compiler_launcher(a.compiler_launcher, backend="hip")
    if launcher:
        print(f"Compiler launcher: {launcher}")

    venv = (a.rocm_venv.resolve() if a.rocm_venv else default_rocm_venv())
    rocm_ver = a.rocm_version or setup.rocm_win_version(venv) or setup.ROCM_WIN_VERSION
    all_archs = list(dict.fromkeys(arch for fam in families for arch in setup.POLY_HIP_FAMILIES[fam]))

    vcvars = setup.find_vcvars()
    if vcvars is None:
        sys.exit("Visual Studio C++ Build Tools (vcvars64.bat) were not found")
    cdir = resolve_crt_dir(vcvars)
    rocm_root, rocm_ver = ensure_rocm_root(venv, all_archs, rocm_ver)
    src = setup.source_hash(setup.ENGINE_SOURCES)
    print(f"Building Windows HIP strata-poly release: src={src}, rocm={rocm_ver}, families={', '.join(families)}")

    built: list[Path] = []
    for fam in families:
        archs = list(setup.POLY_HIP_FAMILIES[fam])
        print(f"\n=== [{fam}] {', '.join(archs)} ===")
        jobs, hip_parallel_jobs, gpu_job_pool = family_parallelism[fam]
        exe: Path | None = None
        if a.reuse_engine_from is not None:
            cand = resolve_hip_reuse_source(a.reuse_engine_from, fam, src)
            if cand is None:
                msg = f"no HIP artifact found for family '{fam}' under {a.reuse_engine_from}"
                if a.reuse_strict:
                    sys.exit(f"strict binary reuse failed: {msg}")
                print(f"  [{fam}] engine reuse MISS: {msg}")
            else:
                reuse_dest = out / f"reused-poly-hip-{fam}" / setup.POLY_EXE
                reused, reason = pbc.try_reuse_binary(
                    cand,
                    kind="engine",
                    binary_name=setup.POLY_EXE,
                    expected_src=src,
                    expected_platform="windows-x64",
                    expected_backend="hip",
                    expected_archs=archs,
                    expected_toolkit=rocm_ver,
                    expected_family=fam,
                    expected_portable=True,
                    dest=reuse_dest,
                    strict=a.reuse_strict,
                )
                print(f"  [{fam}] engine reuse {'OK' if reused else 'MISS'}: {reason}")
                if reused:
                    exe = reuse_dest
        if exe is None:
            exe = build_family(
                fam,
                archs,
                out,
                rocm_root,
                vcvars,
                rocm_ver=rocm_ver,
                clean=a.clean,
                minimal_upstream=a.minimal_upstream,
                jobs=jobs,
                hip_parallel_jobs=hip_parallel_jobs,
                gpu_job_pool=gpu_job_pool,
                launcher=launcher,
                launcher_defs=launcher_defs,
            )
        built.append(package_family(fam, archs, exe, rocm_root, rocm_ver, cdir, src, out, zip_level=zip_level))

    print(f"\nPackaged {len(built)} Windows HIP family zip(s) in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
