"""Unit tests for terminal/tools/make_poly_release.py and Linux CUDA 13.0 wheel constraints.

Runs offline without a GPU, C++ compiler, or network:
    python -m unittest tools.test_make_poly_release -v
    python -m pytest terminal/tools/test_make_poly_release.py -v
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
TOOLS_DIR = ROOT / "tools"
for p in (str(ROOT), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import make_poly_release as mpr  # noqa: E402
import setup  # noqa: E402

COMMIT_40 = "a" * 40
SRC_ENGINE = "0123456789abcdef"
SRC_VISION = "fedcba9876543210"
SRC_METAL = "1122334455667788"


def _write_win_candidate(folder: Path, meta: dict, *, poly_bytes: bytes = b"MZ\x90\x00poly",
                         vision_bytes: bytes = b"MZ\x90\x00vis") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "strata-poly.exe").write_bytes(poly_bytes)
    (folder / "strata-vision.exe").write_bytes(vision_bytes)
    (folder / "BUILD.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return folder


def _write_linux_tarball(archive: Path, meta: dict, *, poly_bytes: bytes = b"\x7fELFpoly",
                         vision_bytes: bytes = b"\x7fELFvis", extra: dict[str, bytes] | None = None) -> Path:
    with tarfile.open(archive, "w:gz") as tf:
        items = {
            "strata-poly": (poly_bytes, 0o755),
            "strata-vision": (vision_bytes, 0o755),
            "BUILD.json": (json.dumps(meta).encode("utf-8"), 0o644),
        }
        for k, v in (extra or {}).items():
            items[k] = (v, 0o644)
        for name, (data, mode) in items.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            tf.addfile(info, io.BytesIO(data))
    return archive


class Cuda13WheelPinningTests(unittest.TestCase):
    def test_constraints_file_pins_cuda_13_0_upper_bounds(self):
        self.assertTrue(mpr.CUDA13_0_CONSTRAINTS.is_file())
        bounds = mpr.parse_cuda_wheel_constraints(mpr.CUDA13_0_CONSTRAINTS)
        for pkg in ("nvidia-nvvm", "nvidia-cuda-nvcc", "nvidia-cuda-crt", "nvidia-cuda-runtime", "nvidia-cublas"):
            self.assertIn(pkg, bounds)
            self.assertEqual(bounds[pkg], ((13, 0), (13, 1)))

    def test_setup_cuda_wheels_satisfy_constraints(self):
        installed = {}
        for spec in setup.CUDA_WHEELS:
            name, ver = spec.split("==", 1)
            installed[name] = ver
        self.assertEqual(mpr.check_cuda13_toolchain_wheels(installed_versions=installed), [])

    def test_rejects_nvidia_nvvm_13_5_drift(self):
        errs = mpr.check_cuda13_toolchain_wheels(
            installed_versions={
                "nvidia-cuda-nvcc": "13.0.88",
                "nvidia-nvvm": "13.5.79",
                "nvidia-cuda-runtime": "13.0.96",
                "nvidia-cublas": "13.0.2.14",
            }
        )
        self.assertEqual(len(errs), 1)
        self.assertIn("nvidia-nvvm==13.5.79", errs[0])
        self.assertIn("Unsupported .version 9.5", errs[0])
        self.assertIn("constraints-cuda13.0.txt", errs[0])

    def test_scans_venv_site_packages_containing_nvcc(self):
        with tempfile.TemporaryDirectory() as d:
            sp = Path(d) / ".venv" / "lib" / "python3.12" / "site-packages"
            nvcc = sp / "nvidia" / "cuda_nvcc" / "bin" / "nvcc"
            nvcc.parent.mkdir(parents=True)
            nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
            dist = sp / "nvidia_nvvm-13.5.79.dist-info"
            dist.mkdir(parents=True)
            (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: nvidia-nvvm\nVersion: 13.5.79\n", encoding="utf-8")
            with mock.patch("importlib.metadata.distributions", return_value=[]):
                errs = mpr.check_cuda13_toolchain_wheels(nvcc)
            self.assertEqual(len(errs), 1)
            self.assertIn("nvidia-nvvm==13.5.79", errs[0])


class WindowsCublasDiscoveryTests(unittest.TestCase):
    def test_discovers_cublas_from_cuda_path_and_venv_and_prepends_path(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cuda13 = root / "cuda13" / "bin" / "x64"
            cuda13.mkdir(parents=True)
            (cuda13 / "cublas64_13.dll").write_bytes(b"dll")

            sp = root / "venv" / "Lib" / "site-packages"
            venv_cublas = sp / "nvidia" / "cublas" / "bin"
            venv_rt = sp / "nvidia" / "cuda_runtime" / "bin"
            venv_cublas.mkdir(parents=True)
            venv_rt.mkdir(parents=True)
            (venv_cublas / "cublas64_13.dll").write_bytes(b"dll")
            (venv_rt / "cudart64_13.dll").write_bytes(b"dll")

            env_in = {"CUDA_PATH_V13_0": str(root / "cuda13"), "Path": str(root / "existing")}
            env_out, dirs, has_cublas = mpr.build_windows_smoke_env(
                env=env_in, site_packages=[sp], extra_roots=[]
            )
            self.assertTrue(has_cublas)
            self.assertEqual(dirs[0], cuda13)
            self.assertIn(venv_cublas, dirs)
            self.assertIn(venv_rt, dirs)
            self.assertNotIn("Path", env_out)
            path_parts = env_out["PATH"].split(os.pathsep)
            self.assertEqual(path_parts[0], str(cuda13))
            self.assertIn(str(root / "existing"), path_parts)

    def test_smoke_test_fails_fast_when_cublas64_13_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            poly = root / "strata-poly.exe"
            poly.write_bytes(b"MZ")
            with self.assertRaises(SystemExit) as cm:
                mpr.run_smoke_tests(
                    poly, None, platform_key="win32-x64", env={"PATH": str(root)}, site_packages=[], extra_roots=[]
                )
            self.assertIn("cublas64_13.dll", str(cm.exception))
            self.assertIn("0xC0000135", str(cm.exception))

    def test_smoke_test_passes_with_discovered_cublas_and_reports_0xc0000135(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dll_dir = root / "cuda" / "bin" / "x64"
            dll_dir.mkdir(parents=True)
            (dll_dir / "cublas64_13.dll").write_bytes(b"dll")
            poly = root / "strata-poly.exe"
            vis = root / "strata-vision.exe"
            poly.write_bytes(b"MZ")
            vis.write_bytes(b"MZ")

            seen_envs = []

            def fake_ok(cmd, **kw):
                seen_envs.append(kw["env"]["PATH"])
                return subprocess.CompletedProcess(cmd, 2 if "--help" in cmd else 0, "", "")

            with mock.patch("subprocess.run", side_effect=fake_ok):
                ok = mpr.run_smoke_tests(
                    poly, vis, platform_key="win32-x64",
                    env={"CUDA_PATH": str(root / "cuda"), "PATH": ""},
                    site_packages=[], extra_roots=[],
                )
            self.assertTrue(ok)
            self.assertTrue(seen_envs[0].startswith(str(dll_dir)))

            def fake_missing_dll(cmd, **kw):
                return subprocess.CompletedProcess(cmd, 0xC0000135, "", "")

            with mock.patch("subprocess.run", side_effect=fake_missing_dll):
                with self.assertRaises(SystemExit) as cm:
                    mpr.run_smoke_tests(
                        poly, vis, platform_key="win32-x64",
                        env={"CUDA_PATH": str(root / "cuda"), "PATH": ""},
                        site_packages=[], extra_roots=[],
                    )
            self.assertIn("0xC0000135", str(cm.exception))


class CompilerLauncherAndMsvcZ7Tests(unittest.TestCase):
    def test_auto_prefers_ccache_then_sccache_then_none(self):
        self.assertEqual(
            mpr.resolve_compiler_launcher("auto", which=lambda n: f"/usr/bin/{n}"),
            ("/usr/bin/ccache", "ccache"),
        )
        self.assertEqual(
            mpr.resolve_compiler_launcher("auto", which=lambda n: "/usr/bin/sccache" if n == "sccache" else None),
            ("/usr/bin/sccache", "sccache"),
        )
        self.assertEqual(mpr.resolve_compiler_launcher("auto", which=lambda n: None), (None, "none"))
        self.assertEqual(mpr.resolve_compiler_launcher("none", which=lambda n: f"/usr/bin/{n}"), (None, "none"))

    def test_cmake_defs_ccache_vs_sccache_and_msvc_z7(self):
        ccache_win = mpr.compiler_launcher_cmake_defs(
            r"C:\tools\ccache.exe", "ccache", enable_cuda=True, is_windows=True, msvc_z7=None, is_engine=True
        )
        self.assertIn("-DCMAKE_C_COMPILER_LAUNCHER=C:/tools/ccache.exe", ccache_win)
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=C:/tools/ccache.exe", ccache_win)
        self.assertIn("-DCMAKE_CUDA_COMPILER_LAUNCHER=C:/tools/ccache.exe", ccache_win)
        self.assertIn("-DSTRATA_POLY_MSVC_Z7=ON", ccache_win)

        # sccache must NOT attach CMAKE_CUDA_COMPILER_LAUNCHER (#6172), while still enabling /Z7 for C++ on Windows
        sccache_win = mpr.compiler_launcher_cmake_defs(
            r"C:\tools\sccache.exe", "sccache", enable_cuda=True, is_windows=True, msvc_z7=None, is_engine=True
        )
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=C:/tools/sccache.exe", sccache_win)
        self.assertFalse(any("CMAKE_CUDA_COMPILER_LAUNCHER" in d for d in sccache_win))
        self.assertIn("-DSTRATA_POLY_MSVC_Z7=ON", sccache_win)

        # Explicit opt-out disables STRATA_POLY_MSVC_Z7; vision target never gets it; Linux never gets it
        no_z7 = mpr.compiler_launcher_cmake_defs(
            r"C:\tools\ccache.exe", "ccache", enable_cuda=True, is_windows=True, msvc_z7=False, is_engine=True
        )
        self.assertNotIn("-DSTRATA_POLY_MSVC_Z7=ON", no_z7)
        vis_win = mpr.compiler_launcher_cmake_defs(
            r"C:\tools\ccache.exe", "ccache", enable_cuda=True, is_windows=True, msvc_z7=None, is_engine=False
        )
        self.assertNotIn("-DSTRATA_POLY_MSVC_Z7=ON", vis_win)
        ccache_lin = mpr.compiler_launcher_cmake_defs(
            "/usr/bin/ccache", "ccache", enable_cuda=True, is_windows=False, msvc_z7=None, is_engine=True
        )
        self.assertNotIn("-DSTRATA_POLY_MSVC_Z7=ON", ccache_lin)

    def test_strata_poly_cmake_defines_opt_in_z7_without_touching_upstream_default(self):
        poly_cmake = (REPO_ROOT / "engine" / "cmake" / "strata_poly.cmake").read_text(encoding="utf-8")
        self.assertIn("option(STRATA_POLY_MSVC_Z7", poly_cmake)
        self.assertIn("OFF)", poly_cmake)
        root_cmake = (REPO_ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)", root_cmake)


class FingerprintIncrementalBuildTests(unittest.TestCase):
    def _fp(self, *, nvcc="13.0.88", archs=(75, 80, 86, 89, 120), launcher="ccache"):
        return mpr.compute_build_fingerprint(
            target="strata-poly",
            platform_key="linux-x64",
            backend="cuda",
            compiler_versions={"nvcc": nvcc, "cxx": "g++-12"},
            cuda_archs=archs,
            cmake_defs=["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_PORTABLE=ON"],
            launcher=f"/usr/bin/{launcher}" if launcher else None,
            launcher_kind=launcher or "none",
        )

    def test_fingerprint_hit_reuses_and_drift_or_corrupt_or_clean_wipes(self):
        with tempfile.TemporaryDirectory() as d:
            bdir = Path(d) / "build-poly"
            fp1 = self._fp()

            # Initial build: no fingerprint yet -> clean create without writing fingerprint
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp1))
            self.assertIsNone(mpr.read_build_fingerprint(bdir))
            obj = bdir / "engine.cpp.o"
            obj.write_bytes(b"partial")

            # Interrupted clean build (no fingerprint committed yet) -> fail-closed wipe
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp1))
            self.assertFalse(obj.exists())
            self.assertIsNone(mpr.read_build_fingerprint(bdir))

            # Commit fingerprint only after cmake_build succeeds
            obj.write_bytes(b"compiled")
            mpr.write_build_fingerprint(bdir, fp1)

            # Matching fingerprint -> safe incremental reuse preserves object file
            self.assertTrue(mpr.prepare_poly_build_dir(bdir, fingerprint=fp1))
            self.assertTrue(obj.is_file())

            # Compiler drift -> fail-safe wipe and clear stale fingerprint
            fp2 = self._fp(nvcc="13.0.99")
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp2))
            self.assertFalse(obj.exists())
            self.assertIsNone(mpr.read_build_fingerprint(bdir))

            # Corrupt fingerprint file -> fail-safe wipe
            obj.write_bytes(b"compiled")
            (bdir / mpr.BUILD_FINGERPRINT_FILE).write_text("{corrupt", encoding="utf-8")
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp2))
            self.assertFalse(obj.exists())
            self.assertIsNone(mpr.read_build_fingerprint(bdir))

            # --clean forces wipe even on matching fingerprint and clears stale fingerprint
            obj.write_bytes(b"compiled")
            mpr.write_build_fingerprint(bdir, fp2)
            self.assertFalse(mpr.prepare_poly_build_dir(bdir, fingerprint=fp2, clean=True))
            self.assertFalse(obj.exists())
            self.assertIsNone(mpr.read_build_fingerprint(bdir))


class ZeroDiffBinaryReuseTests(unittest.TestCase):
    def test_reuses_from_matching_directory_zip_and_tarball(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            win_meta = mpr.build_release_metadata(
                platform_key="win32-x64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
                cuda_mm="13.0", toolkit=13, msvc_toolset="14.44", cuda_version="13.0.88",
            )
            cand_dir = _write_win_candidate(root / "win-dir", win_meta)
            hit = mpr.resolve_reuse_candidate(
                cand_dir, root / "work1", component="engine", expected_hash=SRC_ENGINE,
                platform_key="win32-x64", backend="cuda",
            )
            self.assertEqual(hit["binary"].name, "strata-poly.exe")

            # Zip reuse
            win_zip = root / "prev-win.zip"
            with zipfile.ZipFile(win_zip, "w") as zf:
                for name in ("strata-poly.exe", "strata-vision.exe", "BUILD.json"):
                    zf.write(cand_dir / name, name)
            vhit = mpr.resolve_reuse_candidate(
                win_zip, root / "work2", component="vision", expected_hash=SRC_VISION,
                platform_key="win32-x64", backend="cuda",
            )
            self.assertEqual(vhit["binary"].name, "strata-vision.exe")

            # Linux tarball reuse
            lin_meta = mpr.build_release_metadata(
                platform_key="linux-x64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
            )
            lin_tar = _write_linux_tarball(root / "prev-linux.tar.gz", lin_meta)
            lhit = mpr.resolve_reuse_candidate(
                lin_tar, root / "work3", component="engine", expected_hash=SRC_ENGINE,
                platform_key="linux-x64", backend="cuda",
            )
            self.assertEqual(lhit["binary"].name, "strata-poly")

    def test_fail_closed_on_mismatches_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base_meta = mpr.build_release_metadata(
                platform_key="linux-x64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
            )
            cases = [
                ("engine hash mismatch", {**base_meta, "src": "0000000000000000", "engine_source_hash": "0000000000000000"}),
                ("src vs engine_source_hash disagreement", {**base_meta, "engine_source_hash": "0000000000000000"}),
                ("platform mismatch", {**base_meta, "platform": "windows-x64"}),
                ("backend mismatch", {**base_meta, "backend": "hip"}),
                ("toolkit mismatch", {**base_meta, "toolkit": 12}),
                ("cuda mismatch", {**base_meta, "cuda": "12.9"}),
                ("missing sm_120 arch", {**base_meta, "archs": [75, 80, 86, 89]}),
            ]
            for label, bad_meta in cases:
                with self.subTest(label):
                    arc = _write_linux_tarball(root / f"{label.replace(' ', '_')}.tar.gz", bad_meta)
                    with self.assertRaises(mpr.ReuseMismatchError):
                        mpr.resolve_reuse_candidate(
                            arc, root / f"w-{label.replace(' ', '_')}", component="engine",
                            expected_hash=SRC_ENGINE, platform_key="linux-x64", backend="cuda",
                        )

            # Wrong binary magic (Windows MZ inside Linux tarball)
            bad_magic = _write_linux_tarball(root / "bad_magic.tar.gz", base_meta, poly_bytes=b"MZnotelf")
            with self.assertRaises(mpr.ReuseMismatchError):
                mpr.resolve_reuse_candidate(
                    bad_magic, root / "w-magic", component="engine",
                    expected_hash=SRC_ENGINE, platform_key="linux-x64", backend="cuda",
                )

            # Zip path traversal rejected
            evil_zip = root / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../escape.txt", "bad")
            with self.assertRaises(mpr.ReuseMismatchError):
                mpr.resolve_reuse_candidate(
                    evil_zip, root / "w-evil", component="engine",
                    expected_hash=SRC_ENGINE, platform_key="win32-x64", backend="cuda",
                )

            # macOS missing or mismatched metal_src rejected
            mac_dir = root / "mac-cand"
            mac_dir.mkdir()
            (mac_dir / "strata-poly").write_bytes(b"\xcf\xfa\xed\xfemacho")
            mac_meta = mpr.build_release_metadata(
                platform_key="darwin-arm64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
                metal_shaders=["a.metal"], metal_src="deadbeefdeadbeef",
            )
            (mac_dir / "BUILD.json").write_text(json.dumps(mac_meta), encoding="utf-8")
            with self.assertRaises(mpr.ReuseMismatchError):
                mpr.resolve_reuse_candidate(
                    mac_dir, root / "w-mac", component="engine",
                    expected_hash=SRC_ENGINE, platform_key="darwin-arm64", backend="metal",
                    required_archs=(), expected_toolkit=None, expected_cuda_mm=None,
                    expected_metal_hash=SRC_METAL,
                )

    def test_main_reuses_verified_binaries_and_skips_cmake_build(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "out"
            prev_meta = mpr.build_release_metadata(
                platform_key="linux-x64", version="0.1.66", engine_src=SRC_ENGINE,
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.16",
            )
            prev_tar = _write_linux_tarball(root / "prev.tar.gz", prev_meta)
            src_tar = root / "source.tar.gz"
            src_tar.write_bytes(b"fake source archive payload")
            sums_path = out / "SHA256SUMS.txt"

            def fake_hash(parts):
                if tuple(parts) == setup.ENGINE_SOURCES:
                    return SRC_ENGINE
                if tuple(parts) == setup.VISION_SOURCES:
                    return SRC_VISION
                return "aabbccddeeff0011"

            with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                    mock.patch.object(setup, "source_hash", side_effect=fake_hash), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "find_nvcc", return_value=(None, None)), \
                    mock.patch.object(setup, "cmake_build", side_effect=AssertionError("must not compile")), \
                    mock.patch.object(mpr, "run_smoke_tests", return_value=True), \
                    mock.patch.object(mpr, "inspect_linux_elf", return_value={
                        "max_glibc": "2.34",
                        "max_glibcxx": "3.4.30",
                        "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                        "cuobjdump_ptx_arches": [],
                        "needed_libs": ["libc.so.6", "libcublas.so.13"],
                        "bundled_libs": [],
                        "binaries": ["strata-poly", "strata-vision"],
                    }):
                rc = mpr.main([
                    str(out),
                    "--skip-clean-check",
                    "--tag", "v0.2.20-poly.17",
                    "--commit", COMMIT_40,
                    "--reuse-engine-from", str(prev_tar),
                    "--reuse-strict",
                    "--source-archive", str(src_tar),
                    "--emit-sha256sums", str(sums_path),
                ])
            self.assertEqual(rc, 0)
            arc = out / "strata-poly-linux-x64-cuda13-aabbccddeeff0011.tar.gz"
            att = out / (arc.name + ".g0-attestation.json")
            self.assertTrue(arc.is_file())
            self.assertTrue(att.is_file())
            self.assertTrue((out / "source-archive.sha256.json").is_file())
            self.assertTrue(sums_path.is_file())
            att_doc = json.loads(att.read_text(encoding="utf-8"))
            self.assertEqual(mpr.validate_g0_attestation(att_doc), [])
            self.assertIn("linux_elf", att_doc)
            self.assertNotIn("windows_pe", att_doc)
            self.assertNotIn("macos_metal", att_doc)

    def test_main_strict_reuse_fails_closed_and_partial_reuse_rebuilds_only_changed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out_strict = root / "out-strict"
            prev_meta = mpr.build_release_metadata(
                platform_key="linux-x64", version="0.1.66", engine_src="1111111111111111",
                vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.16",
            )
            prev_tar = _write_linux_tarball(root / "prev-changed-engine.tar.gz", prev_meta)

            def fake_hash(parts):
                if tuple(parts) == setup.ENGINE_SOURCES:
                    return SRC_ENGINE
                if tuple(parts) == setup.VISION_SOURCES:
                    return SRC_VISION
                return "aabbccddeeff0011"

            # Strict reuse aborts before compiling when engine hash changed
            with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                    mock.patch.object(setup, "source_hash", side_effect=fake_hash), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "cmake_build", side_effect=AssertionError("must not compile")):
                with self.assertRaises(SystemExit) as cm:
                    mpr.main([
                        str(out_strict),
                        "--skip-clean-check",
                        "--tag", "v0.2.20-poly.17",
                        "--commit", COMMIT_40,
                        "--reuse-engine-from", str(prev_tar),
                        "--reuse-strict",
                    ])
            self.assertIn("strict reuse failed", str(cm.exception))

            # Non-strict reuse rebuilds ONLY strata-poly while reusing unchanged strata-vision
            out_partial = root / "out-partial"
            built_targets: list[str] = []

            def fake_cmake(src, bdir, target, defs, vcvars, bat, *, jobs=None):
                built_targets.append(target)
                Path(bdir).mkdir(parents=True, exist_ok=True)
                (Path(bdir) / "strata-poly").write_bytes(b"\x7fELFnewpoly")

            orig_which = shutil.which
            with mock.patch.object(mpr, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                    mock.patch.object(setup, "source_hash", side_effect=fake_hash), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "find_nvcc", return_value=("/usr/local/cuda-13.0/bin/nvcc", (13, 0))), \
                    mock.patch.object(mpr, "check_cuda13_toolchain_wheels", return_value=[]), \
                    mock.patch.object(mpr, "_probe_nvcc_version", return_value="13.0.88"), \
                    mock.patch.object(mpr, "_probe_cmd_first_line", return_value="g++-12"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    mock.patch.object(shutil, "which", side_effect=lambda name: None if name == "strip" else orig_which(name)), \
                    mock.patch.object(mpr, "run_smoke_tests", return_value=True), \
                    mock.patch.object(mpr, "inspect_linux_elf", return_value={
                        "max_glibc": "2.34",
                        "max_glibcxx": "3.4.30",
                        "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                        "cuobjdump_ptx_arches": [],
                        "needed_libs": ["libc.so.6"],
                        "bundled_libs": [],
                        "binaries": ["strata-poly", "strata-vision"],
                    }):
                rc = mpr.main([
                    str(out_partial),
                    "--skip-clean-check",
                    "--compiler-launcher", "none",
                    "--tag", "v0.2.20-poly.17",
                    "--commit", COMMIT_40,
                    "--reuse-engine-from", str(prev_tar),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(built_targets, ["strata-poly"])


class WindowsMetadataAndMacShadersTests(unittest.TestCase):
    def test_windows_build_json_populates_toolkit_consistent_with_setup(self):
        meta = mpr.build_release_metadata(
            platform_key="win32-x64",
            version="0.1.66",
            engine_src=SRC_ENGINE,
            vision_src=SRC_VISION,
            commit=COMMIT_40,
            tag="v0.2.20-poly.17",
            cuda_mm="13.0",
            toolkit=13,
            msvc_toolset="14.44",
            cuda_version="13.0.88",
        )
        self.assertEqual(meta["toolkit"], 13)
        self.assertIs(type(meta["toolkit"]), int)
        self.assertEqual(meta["cuda"], "13.0")
        self.assertEqual(meta["platform"], "windows-x64")
        self.assertEqual(meta["src"], SRC_ENGINE)
        self.assertEqual(meta["engine_source_hash"], SRC_ENGINE)
        self.assertEqual(meta["vision_src"], SRC_VISION)
        self.assertEqual(meta["vision_source_hash"], SRC_VISION)
        self.assertEqual(meta["archs"], mpr.ARCHS)

    def test_dynamic_metal_shader_discovery_matches_source_tree(self):
        real_dir = REPO_ROOT / "engine" / "metal" / "src" / "poly"
        expected = sorted(p.name for p in real_dir.glob("*.metal"))
        discovered = [p.name for p in mpr.discover_metal_poly_shaders(REPO_ROOT / "engine")]
        self.assertEqual(discovered, expected)
        self.assertGreater(len(discovered), 12)

        with tempfile.TemporaryDirectory() as d:
            fake_eng = Path(d) / "engine"
            poly_dir = fake_eng / "metal" / "src" / "poly"
            hdr_dir = fake_eng / "include" / "strata" / "quant"
            poly_dir.mkdir(parents=True)
            hdr_dir.mkdir(parents=True)
            for name in ("alpha.metal", "beta.metal", "gamma.metal"):
                (poly_dir / name).write_text("// shader\n", encoding="utf-8")
            (hdr_dir / "strata-quant-common.h").write_text("#ifndef GGML_COMMON_DECL\n#endif\n", encoding="utf-8")

            stage = Path(d) / "stage"
            staged = mpr.stage_metal_poly_runtime_files(stage, fake_eng)
            self.assertEqual(staged, ["alpha.metal", "beta.metal", "gamma.metal"])
            self.assertTrue((stage / "metal" / "strata-quant-common.h").is_file())

            # Adding another .metal shader is picked up automatically with no hardcoded count
            (poly_dir / "delta.metal").write_text("// shader\n", encoding="utf-8")
            staged2 = mpr.stage_metal_poly_runtime_files(stage, fake_eng)
            self.assertEqual(staged2, ["alpha.metal", "beta.metal", "delta.metal", "gamma.metal"])

            # Unexpanded quant header is rejected
            (hdr_dir / "strata-quant-common.h").write_text('#include "forwarder.h"\n', encoding="utf-8")
            with self.assertRaises(SystemExit):
                mpr.stage_metal_poly_runtime_files(stage, fake_eng)


class G0AttestationAndSourceArchiveTests(unittest.TestCase):
    def test_attestation_schema_for_all_three_platforms_and_rejects_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for plat, backend, block_name, pinfo in (
                ("linux-x64", "cuda", "linux_elf", {
                    "max_glibc": "2.34",
                    "max_glibcxx": "3.4.30",
                    "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                    "cuobjdump_ptx_arches": [],
                    "needed_libs": ["libc.so.6", "libcublas.so.13"],
                    "bundled_libs": [],
                    "binaries": ["strata-poly", "strata-vision"],
                }),
                ("win32-x64", "cuda", "windows_pe", {
                    "toolkit": "cuda-13.0",
                    "msvc_version": "14.44",
                    "cuobjdump_sm_arches": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
                    "cuobjdump_ptx_arches": [],
                    "dependents": ["KERNEL32.dll", "cublas64_13.dll"],
                    "smoke_ok": True,
                }),
                ("darwin-arm64", "metal", "macos_metal", {
                    "min_os": "15.0",
                    "metal_shaders": ["a.metal", "b.metal"],
                    "shader_count": 2,
                    "non_apple_dylibs": [],
                }),
            ):
                arc = root / mpr.poly_release_asset_name(plat, SRC_ENGINE)
                arc.write_bytes(b"archive-bytes-" + plat.encode())
                meta = mpr.build_release_metadata(
                    platform_key=plat, version="0.1.66", engine_src=SRC_ENGINE,
                    vision_src=SRC_VISION, commit=COMMIT_40, tag="v0.2.20-poly.17",
                    metal_shaders=["a.metal", "b.metal"] if plat == "darwin-arm64" else None,
                )
                att = mpr.build_g0_attestation(
                    tag="v0.2.20-poly.17", commit=COMMIT_40, archive_path=arc,
                    platform_key=plat, backend=backend, build_json=meta, platform_info=pinfo,
                )
                self.assertEqual(mpr.validate_g0_attestation(att), [], plat)
                self.assertEqual(att["schema"], "polystrata.g0-attestation/v1")
                self.assertEqual(att["asset"]["sha256"], hashlib.sha256(arc.read_bytes()).hexdigest())
                self.assertIn(block_name, att)
                for other in {"linux_elf", "windows_pe", "macos_metal"} - {block_name}:
                    self.assertNotIn(other, att)

                # Adding a foreign block fails validation
                bad = dict(att, **{"windows_pe" if block_name != "windows_pe" else "linux_elf": {}})
                self.assertTrue(mpr.validate_g0_attestation(bad))

            # Mismatched shader_count fails validation
            bad_mac = mpr.build_g0_attestation(
                tag="v0.2.20-poly.17", commit=COMMIT_40,
                archive_path=root / mpr.poly_release_asset_name("darwin-arm64", SRC_ENGINE),
                platform_key="darwin-arm64", backend="metal", build_json={},
                platform_info={"min_os": "15.0", "metal_shaders": ["a.metal"], "shader_count": 12, "non_apple_dylibs": []},
            )
            self.assertTrue(any("shader_count" in e for e in mpr.validate_g0_attestation(bad_mac)))

    def test_source_archive_only_cli_emits_json_and_sha256sums(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tarball = root / "v0.2.20-poly.17.tar.gz"
            tarball.write_bytes(b"deterministic source tarball")
            out_json = root / "source-archive.sha256.json"
            sums = root / "SHA256SUMS.txt"
            rc = mpr.main([
                "--source-archive-only",
                "--tag", "v0.2.20-poly.17",
                "--commit", COMMIT_40,
                "--source-archive", str(tarball),
                "--emit-source-archive-sha256", str(out_json),
                "--emit-sha256sums", str(sums),
            ])
            self.assertEqual(rc, 0)
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], "polystrata.source-archive-sha256/v1")
            self.assertEqual(doc["tag"], "v0.2.20-poly.17")
            self.assertEqual(doc["commit"], COMMIT_40)
            self.assertEqual(doc["archive"]["name"], tarball.name)
            self.assertEqual(doc["archive"]["sha256"], hashlib.sha256(tarball.read_bytes()).hexdigest())
            self.assertEqual(doc["archive"]["size_bytes"], tarball.stat().st_size)
            sums_text = sums.read_text(encoding="utf-8")
            self.assertIn(f"{doc['archive']['sha256']}  {tarball.name}", sums_text)
            self.assertIn("source-archive.sha256.json", sums_text)


if __name__ == "__main__":
    unittest.main()
