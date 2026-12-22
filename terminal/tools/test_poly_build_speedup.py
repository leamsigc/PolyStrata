"""Offline unit and static-invariant tests for the PolyStrata build & packaging speedup bundle
(poly_build_cache.py, make_poly_release.py, make_poly_hip_release.py, setup.cmake_build, and
engine/cmake/strata_poly.cmake).

Runs without a GPU, CUDA/ROCm toolkit, or network:

    python3 -m unittest -v terminal/tools/test_poly_build_speedup.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import stat
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
TERMINAL_ROOT = TOOLS_DIR.parent
REPO_ROOT = TERMINAL_ROOT.parent
for _p in (str(TERMINAL_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_poly_hip_release  # noqa: E402
import make_poly_release  # noqa: E402
import poly_build_cache as pbc  # noqa: E402
import setup  # noqa: E402

PE_BYTES = b"MZ\x90\x00" + b"\x00" * 60
ELF_BYTES = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
MACHO_BYTES = b"\xcf\xfa\xed\xfe" + b"\x00" * 60


def _make_zip(path: Path, files: dict[str, bytes], *, symlinks: dict[str, str] | None = None) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
        for name, target in (symlinks or {}).items():
            zi = zipfile.ZipInfo(name)
            zi.create_system = 3
            zi.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(zi, target.encode("utf-8"))
    return path


def _make_tar_gz(
    path: Path,
    files: dict[str, bytes],
    *,
    symlinks: dict[str, str] | None = None,
    hardlinks: dict[str, str] | None = None,
) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = 0o755
            tf.addfile(ti, io.BytesIO(data))
        for name, target in (symlinks or {}).items():
            ti = tarfile.TarInfo(name)
            ti.type = tarfile.SYMTYPE
            ti.linkname = target
            tf.addfile(ti)
        for name, target in (hardlinks or {}).items():
            ti = tarfile.TarInfo(name)
            ti.type = tarfile.LNKTYPE
            ti.linkname = target
            tf.addfile(ti)
    return path


class CompilerLauncherTests(unittest.TestCase):
    def test_auto_prefers_ccache_and_never_uses_sccache_on_cuda(self):
        which_both = lambda n: {"ccache": "/usr/bin/ccache", "sccache": "/usr/bin/sccache"}.get(n)
        which_sc_only = lambda n: {"sccache": "/usr/bin/sccache"}.get(n)
        which_none = lambda n: None

        launcher, defs = pbc.resolve_compiler_launcher(None, backend="cuda", which=which_both, env={})
        self.assertEqual(launcher, "/usr/bin/ccache")
        self.assertEqual(defs, [
            "-DCMAKE_C_COMPILER_LAUNCHER=/usr/bin/ccache",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/ccache",
            "-DCMAKE_CUDA_COMPILER_LAUNCHER=/usr/bin/ccache",
        ])

        # Auto on CUDA must NOT fall back to sccache (#6172)
        self.assertEqual(pbc.resolve_compiler_launcher("auto", backend="cuda", which=which_sc_only, env={}), (None, []))
        self.assertEqual(pbc.resolve_compiler_launcher("auto", backend="cuda", which=which_none, env={}), (None, []))

        # Auto on HIP falls back to sccache with HIP launcher enabled
        launcher, defs = pbc.resolve_compiler_launcher("auto", backend="hip", which=which_sc_only, env={})
        self.assertEqual(launcher, "/usr/bin/sccache")
        self.assertEqual(defs, [
            "-DCMAKE_C_COMPILER_LAUNCHER=/usr/bin/sccache",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/sccache",
            "-DCMAKE_HIP_COMPILER_LAUNCHER=/usr/bin/sccache",
        ])

    def test_sccache_cuda_guard_skips_cuda_launcher_for_all_spellings(self):
        # Explicit 'sccache' on CUDA emits C/CXX only, never CUDA (#6172)
        launcher, defs = pbc.resolve_compiler_launcher(
            "sccache", backend="cuda", which=lambda n: r"C:\tools\SCCACHE.EXE" if n == "sccache" else None, env={}
        )
        self.assertEqual(launcher, r"C:\tools\SCCACHE.EXE")
        self.assertIn(r"-DCMAKE_C_COMPILER_LAUNCHER=C:\tools\SCCACHE.EXE", defs)
        self.assertIn(r"-DCMAKE_CXX_COMPILER_LAUNCHER=C:\tools\SCCACHE.EXE", defs)
        self.assertFalse(any("CMAKE_CUDA_COMPILER_LAUNCHER" in d for d in defs))

        # Explicit path to sccache on CUDA also triggers the #6172 guard (including .cmd/.bat/.com shims and symlinks)
        for shim in (r"C:\shims\sccache.cmd", r"C:\shims\SCCACHE.BAT", r"C:\shims\sccache.com"):
            launcher, defs = pbc.resolve_compiler_launcher(
                "sccache", backend="cuda", which=lambda n, s=shim: s if n == "sccache" else None, env={}
            )
            self.assertEqual(launcher, shim)
            self.assertIn(f"-DCMAKE_C_COMPILER_LAUNCHER={shim}", defs)
            self.assertIn(f"-DCMAKE_CXX_COMPILER_LAUNCHER={shim}", defs)
            self.assertFalse(any("CMAKE_CUDA_COMPILER_LAUNCHER" in d for d in defs), shim)

        with tempfile.TemporaryDirectory() as td:
            sc_exe = Path(td) / "sccache.exe"
            sc_exe.write_bytes(b"")
            launcher, defs = pbc.resolve_compiler_launcher(str(sc_exe), backend="cuda", env={})
            self.assertEqual(launcher, str(sc_exe))
            self.assertFalse(any("CMAKE_CUDA_COMPILER_LAUNCHER" in d for d in defs))

            if os.name == "posix":
                real_sc = Path(td) / "sccache"
                real_sc.write_bytes(b"")
                alias = Path(td) / "mycache"
                alias.symlink_to(real_sc)
                launcher, defs = pbc.resolve_compiler_launcher(str(alias), backend="cuda", env={})
                self.assertEqual(launcher, str(alias))
                self.assertIn(f"-DCMAKE_C_COMPILER_LAUNCHER={alias}", defs)
                self.assertIn(f"-DCMAKE_CXX_COMPILER_LAUNCHER={alias}", defs)
                self.assertFalse(any("CMAKE_CUDA_COMPILER_LAUNCHER" in d for d in defs))

            cc_exe = Path(td) / "ccache.exe"
            cc_exe.write_bytes(b"")
            launcher, defs = pbc.resolve_compiler_launcher(str(cc_exe), backend="cuda", env={})
            self.assertEqual(launcher, str(cc_exe))
            self.assertIn(f"-DCMAKE_CUDA_COMPILER_LAUNCHER={cc_exe}", defs)

    def test_precedence_and_errors(self):
        which_cc = lambda n: "/usr/bin/ccache" if n == "ccache" else None
        # Env wins over default auto
        self.assertEqual(
            pbc.resolve_compiler_launcher(None, backend="cuda", which=which_cc, env={"STRATA_POLY_COMPILER_LAUNCHER": "none"}),
            (None, []),
        )
        # Explicit mode wins over env
        launcher, _ = pbc.resolve_compiler_launcher(
            "ccache", backend="cuda", which=which_cc, env={"STRATA_POLY_COMPILER_LAUNCHER": "none"}
        )
        self.assertEqual(launcher, "/usr/bin/ccache")
        # Unknown or missing explicit launchers fail closed
        with self.assertRaises(SystemExit):
            pbc.resolve_compiler_launcher("ccache", backend="cuda", which=lambda _: None, env={})
        with self.assertRaises(SystemExit):
            pbc.resolve_compiler_launcher("bogus_tool", backend="cuda", which=which_cc, env={})
        with self.assertRaises(SystemExit):
            pbc.resolve_compiler_launcher("/nonexistent/path/ccache", backend="cuda", which=lambda _: None, env={})


class BuildParallelismTests(unittest.TestCase):
    def test_defaults_and_overrides(self):
        self.assertEqual(pbc.resolve_build_parallelism(16, backend="cuda", arch_count=5), (16, 4, 4))
        self.assertEqual(pbc.resolve_build_parallelism(16, backend="cuda", arch_count=1), (16, 0, 0))
        self.assertEqual(pbc.resolve_build_parallelism(2, backend="hip", arch_count=4), (2, 2, 1))
        self.assertEqual(pbc.resolve_build_parallelism(10, backend="metal", arch_count=0), (10, 0, 0))
        self.assertEqual(pbc.resolve_build_parallelism(10, backend="metal", arch_count=0, jobs=6), (6, 0, 0))
        self.assertEqual(pbc.resolve_build_parallelism(None, backend="cuda", arch_count=5), (4, 4, 1))
        # Explicit disable of gpu_threads cascades gpu_job_pool to 0 unless overridden
        self.assertEqual(pbc.resolve_build_parallelism(16, backend="cuda", arch_count=5, gpu_threads=0), (16, 0, 0))
        self.assertEqual(
            pbc.resolve_build_parallelism(16, backend="cuda", arch_count=5, jobs=8, gpu_threads=2),
            (8, 2, 4),
        )
        self.assertEqual(
            pbc.resolve_build_parallelism(16, backend="cuda", arch_count=5, jobs=8, gpu_threads=0, gpu_job_pool=2),
            (8, 0, 2),
        )

    def test_rejects_invalid_values(self):
        for kw in (
            {"jobs": 0},
            {"jobs": -1},
            {"jobs": True},
            {"gpu_threads": -1},
            {"gpu_job_pool": -2},
        ):
            with self.assertRaises(SystemExit, msg=str(kw)):
                pbc.resolve_build_parallelism(8, backend="cuda", arch_count=5, **kw)
        with self.assertRaises(SystemExit):
            pbc.resolve_build_parallelism(8, backend="cuda", arch_count=-1)


class FingerprintedBuildDirTests(unittest.TestCase):
    def _sample_fp(self, **overrides):
        base = dict(
            target="strata-poly",
            platform_name="windows-x64",
            backend="cuda",
            archs=[75, 80, 86, 89, 120],
            compiler_id="nvcc-13.0",
            cmake_defs=["-DB=2", "-DA=1"],
            launcher="/usr/bin/ccache",
            msvc_z7=True,
        )
        base.update(overrides)
        return pbc.build_fingerprint(**base)

    def _populate_configured_dir(self, bdir: Path, fp: dict, status: str = "built"):
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "build.ninja").write_text("# ninja\n", encoding="utf-8")
        (bdir / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n", encoding="utf-8")
        (bdir / "keep.obj").write_bytes(b"obj")
        pbc.mark_build_fingerprint(bdir, fp, status)

    def test_reuse_hit_canonical_defs_downgrades_and_fails_closed_on_crash(self):
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "build-poly"
            fp1 = self._sample_fp(cmake_defs=["-DB=2", "-DA=1"])
            fp2 = self._sample_fp(cmake_defs=["-DA=1", "-DB=2"])
            self._populate_configured_dir(bdir, fp1, status="built")

            # Reusing a 'built' dir keeps artifacts and atomically downgrades disk status to 'configuring'
            reused, reason = pbc.prepare_fingerprinted_build_dir(bdir, fp2, reuse_build=True)
            self.assertTrue(reused, reason)
            self.assertTrue((bdir / "keep.obj").is_file())
            on_disk = json.loads((bdir / pbc.FINGERPRINT_FILE).read_text(encoding="utf-8"))
            self.assertEqual(on_disk["status"], "configuring")

            # If the reused build crashes before calling mark_build_fingerprint(..., 'built'),
            # the very next reuse attempt sees 'configuring' and wipes fail-closed!
            reused2, reason2 = pbc.prepare_fingerprinted_build_dir(bdir, fp2, reuse_build=True)
            self.assertFalse(reused2)
            self.assertIn("configuring", reason2)
            self.assertFalse((bdir / "keep.obj").exists())

            # Once rebuilt and marked 'built', subsequent reuse succeeds again.
            self._populate_configured_dir(bdir, fp1, status="built")
            reused3, reason3 = pbc.prepare_fingerprinted_build_dir(bdir, fp2, reuse_build=True)
            self.assertTrue(reused3, reason3)
            pbc.mark_build_fingerprint(bdir, fp2, "built")
            reused4, reason4 = pbc.prepare_fingerprinted_build_dir(bdir, fp2, reuse_build=True)
            self.assertTrue(reused4, reason4)

            # Invalid statuses (including removed 'in_progress') are rejected by mark_build_fingerprint and on load
            for bad_status in ("in_progress", "done", "", None):
                with self.assertRaises(ValueError, msg=repr(bad_status)):
                    pbc.mark_build_fingerprint(bdir, fp1, bad_status)  # type: ignore[arg-type]
                self._populate_configured_dir(bdir, fp1, status="built")
                raw = json.loads((bdir / pbc.FINGERPRINT_FILE).read_text(encoding="utf-8"))
                raw["status"] = bad_status
                (bdir / pbc.FINGERPRINT_FILE).write_text(json.dumps(raw), encoding="utf-8")
                ok, why = pbc.prepare_fingerprinted_build_dir(bdir, fp1, reuse_build=True)
                self.assertFalse(ok, repr(bad_status))
                self.assertFalse((bdir / "keep.obj").exists(), repr(bad_status))

    def test_fail_closed_on_configuring_drift_corrupt_missing_and_clean(self):
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "build-poly"
            fp = self._sample_fp()

            # 1. Interrupted configure (status='configuring') must wipe fail-closed
            self._populate_configured_dir(bdir, fp, status="configuring")
            reused, reason = pbc.prepare_fingerprinted_build_dir(bdir, fp, reuse_build=True)
            self.assertFalse(reused)
            self.assertIn("configuring", reason)
            self.assertFalse((bdir / "keep.obj").exists())

            # 2. Config drift names the drifted key and wipes
            self._populate_configured_dir(bdir, fp, status="built")
            reused, reason = pbc.prepare_fingerprinted_build_dir(
                bdir, self._sample_fp(msvc_z7=False), reuse_build=True
            )
            self.assertFalse(reused)
            self.assertIn("msvc_z7", reason)
            self.assertFalse((bdir / "keep.obj").exists())

            # 3. Corrupt JSON wipes
            self._populate_configured_dir(bdir, fp, status="built")
            (bdir / pbc.FINGERPRINT_FILE).write_text("{not json", encoding="utf-8")
            reused, reason = pbc.prepare_fingerprinted_build_dir(bdir, fp, reuse_build=True)
            self.assertFalse(reused)
            self.assertIn("corrupt", reason)
            self.assertFalse((bdir / "keep.obj").exists())

            # 4. Missing build.ninja wipes
            self._populate_configured_dir(bdir, fp, status="built")
            (bdir / "build.ninja").unlink()
            reused, reason = pbc.prepare_fingerprinted_build_dir(bdir, fp, reuse_build=True)
            self.assertFalse(reused)
            self.assertIn("build.ninja", reason)
            self.assertFalse((bdir / "keep.obj").exists())

            # 5. Missing fingerprint in populated dir wipes
            self._populate_configured_dir(bdir, fp, status="built")
            (bdir / pbc.FINGERPRINT_FILE).unlink()
            reused, reason = pbc.prepare_fingerprinted_build_dir(bdir, fp, reuse_build=True)
            self.assertFalse(reused)
            self.assertIn("missing", reason)
            self.assertFalse((bdir / "keep.obj").exists())

            # 6. clean=True overrides reuse_build=True
            self._populate_configured_dir(bdir, fp, status="built")
            reused, reason = pbc.prepare_fingerprinted_build_dir(bdir, fp, clean=True, reuse_build=True)
            self.assertFalse(reused)
            self.assertIn("clean", reason)
            self.assertFalse((bdir / "keep.obj").exists())
            saved = json.loads((bdir / pbc.FINGERPRINT_FILE).read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "configuring")


class BinaryReuseTests(unittest.TestCase):
    def test_detect_binary_format(self):
        self.assertEqual(pbc.detect_binary_format(PE_BYTES), "pe")
        self.assertEqual(pbc.detect_binary_format(ELF_BYTES), "elf")
        self.assertEqual(pbc.detect_binary_format(MACHO_BYTES), "macho")
        self.assertEqual(pbc.detect_binary_format(b"\xca\xfe\xba\xbe" + b"\x00" * 8), "macho")
        self.assertIsNone(pbc.detect_binary_format(b"#!/bin/sh\n"))
        self.assertIsNone(pbc.detect_binary_format(b"MZ"))

    def test_reuse_from_zip_tar_and_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda_meta = json.dumps({
                "source": "release",
                "archs": [75, 80, 86, 89, 120],
                "cuda": "13.0",
                "src": "eng111",
                "vision": "gpu",
                "vision_src": "vis222",
            }).encode()
            z = _make_zip(
                root / "cuda.zip",
                {"BUILD.json": cuda_meta, "strata-poly.exe": PE_BYTES, "strata-vision.exe": PE_BYTES + b"V"},
            )
            dst_eng = root / "out" / "strata-poly.exe"
            ok, reason = pbc.try_reuse_binary(
                z,
                kind="engine",
                binary_name="strata-poly.exe",
                expected_src="eng111",
                expected_platform="windows-x64",
                expected_backend="cuda",
                expected_archs=[75, 89, 120],  # subset of archive archs -> OK
                expected_toolkit="13.0",
                dest=dst_eng,
                strict=True,
            )
            self.assertTrue(ok, reason)
            self.assertEqual(dst_eng.read_bytes(), PE_BYTES)

            dst_vis = root / "out" / "strata-vision.exe"
            ok, reason = pbc.try_reuse_binary(
                z,
                kind="vision",
                binary_name="strata-vision.exe",
                expected_src="vis222",
                expected_platform="windows-x64",
                expected_backend="cuda",
                expected_archs=[75, 80, 86, 89, 120],
                expected_toolkit="13.0",
                dest=dst_vis,
                strict=True,
            )
            self.assertTrue(ok, reason)
            self.assertEqual(dst_vis.read_bytes(), PE_BYTES + b"V")

            # tar.gz Linux ELF
            linux_meta = json.dumps({
                "source": "release",
                "platform": "linux-x64",
                "archs": [75, 80, 86, 89, 120],
                "cuda": "13.0.1",
                "src": "eng111",
            }).encode()
            tgz = _make_tar_gz(root / "linux.tar.gz", {"./BUILD.json": linux_meta, "./strata-poly": ELF_BYTES})
            dst_elf = root / "out" / "strata-poly"
            ok, reason = pbc.try_reuse_binary(
                tgz,
                kind="engine",
                binary_name="strata-poly",
                expected_src="eng111",
                expected_platform="linux-x64",
                expected_backend="cuda",
                expected_archs=[75, 89],
                expected_toolkit="13.0",
                dest=dst_elf,
                strict=True,
            )
            self.assertTrue(ok, reason)
            self.assertEqual(dst_elf.read_bytes(), ELF_BYTES)

            # Unpacked directory HIP
            hip_dir = root / "hip_unpacked"
            hip_dir.mkdir()
            (hip_dir / "BUILD.json").write_text(json.dumps({
                "backend": "hip",
                "platform": "windows-x64",
                "family": "rdna4",
                "archs": ["gfx1200", "gfx1201"],
                "rocm": "10.2.0",
                "src": "hip999",
                "portable": True,
            }), encoding="utf-8")
            (hip_dir / "strata-poly.exe").write_bytes(PE_BYTES)
            dst_hip = root / "out" / "hip-poly.exe"
            ok, reason = pbc.try_reuse_binary(
                hip_dir,
                kind="engine",
                binary_name="strata-poly.exe",
                expected_src="hip999",
                expected_platform="windows-x64",
                expected_backend="hip",
                expected_archs=["gfx1200", "gfx1201"],
                expected_toolkit="10.2.0",
                expected_family="rdna4",
                dest=dst_hip,
                strict=True,
            )
            self.assertTrue(ok, reason)
            self.assertEqual(dst_hip.read_bytes(), PE_BYTES)

    def test_negative_metadata_magic_and_strict_mode(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_meta = {
                "backend": "hip",
                "platform": "windows-x64",
                "family": "rdna4",
                "archs": ["gfx1200", "gfx1201"],
                "rocm": "10.2.0",
                "src": "hip999",
                "portable": True,
            }
            cases = [
                ("src mismatch", {**base_meta, "src": "other"}, PE_BYTES, "hip", "rdna4", "10.2.0", "src"),
                ("missing arch", {**base_meta, "archs": ["gfx1200"]}, PE_BYTES, "hip", "rdna4", "10.2.0", "archs"),
                ("wrong backend", {**base_meta, "backend": "cuda"}, PE_BYTES, "hip", "rdna4", "10.2.0", "backend"),
                ("wrong family", {**base_meta, "family": "rdna3"}, PE_BYTES, "hip", "rdna4", "10.2.0", "family"),
                ("wrong rocm", {**base_meta, "rocm": "7.2.0"}, PE_BYTES, "hip", "rdna4", "10.2.0", "ROCm"),
                ("non-portable", {**base_meta, "portable": False}, PE_BYTES, "hip", "rdna4", "10.2.0", "portable"),
                ("wrong magic", base_meta, ELF_BYTES, "hip", "rdna4", "10.2.0", "binary format"),
                ("empty binary", base_meta, b"", "hip", "rdna4", "10.2.0", "empty"),
            ]
            for label, meta, payload, backend, family, toolkit, needle in cases:
                z = _make_zip(root / f"{label.replace(' ', '_')}.zip", {
                    "BUILD.json": json.dumps(meta).encode(),
                    "strata-poly.exe": payload,
                })
                dst = root / "dst" / f"{label.replace(' ', '_')}.exe"
                ok, reason = pbc.try_reuse_binary(
                    z,
                    kind="engine",
                    binary_name="strata-poly.exe",
                    expected_src="hip999",
                    expected_platform="windows-x64",
                    expected_backend=backend,
                    expected_archs=["gfx1200", "gfx1201"],
                    expected_toolkit=toolkit,
                    expected_family=family,
                    dest=dst,
                    strict=False,
                )
                self.assertFalse(ok, label)
                self.assertIn(needle, reason, label)
                self.assertFalse(dst.exists(), label)
                with self.assertRaises(SystemExit, msg=label):
                    pbc.try_reuse_binary(
                        z,
                        kind="engine",
                        binary_name="strata-poly.exe",
                        expected_src="hip999",
                        expected_platform="windows-x64",
                        expected_backend=backend,
                        expected_archs=["gfx1200", "gfx1201"],
                        expected_toolkit=toolkit,
                        expected_family=family,
                        dest=dst,
                        strict=True,
                    )

            # CUDA toolkit prefix must reject 13.01 when expecting 13.0
            z_bad_cuda = _make_zip(root / "bad_cuda.zip", {
                "BUILD.json": json.dumps({"source": "release", "archs": [75], "cuda": "13.01", "src": "s1"}).encode(),
                "strata-poly.exe": PE_BYTES,
            })
            ok, reason = pbc.try_reuse_binary(
                z_bad_cuda,
                kind="engine",
                binary_name="strata-poly.exe",
                expected_src="s1",
                expected_platform="windows-x64",
                expected_backend="cuda",
                expected_archs=[75],
                expected_toolkit="13.0",
                dest=root / "bad_cuda.exe",
            )
            self.assertFalse(ok)
            self.assertIn("CUDA version", reason)

    def test_portability_and_vision_validation_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_cuda = {
                "source": "release",
                "archs": [75, 80, 86, 89, 120],
                "cuda": "13.0",
                "src": "eng1",
                "vision": "gpu",
                "vision_src": "vis1",
            }

            # Non-bool "portable": "false" must be rejected (not truthy)
            z_str_false = _make_zip(root / "str_false.zip", {
                "BUILD.json": json.dumps({**base_cuda, "portable": "false"}).encode(),
                "strata-poly.exe": PE_BYTES,
            })
            ok, reason = pbc.try_reuse_binary(
                z_str_false, kind="engine", binary_name="strata-poly.exe", expected_src="eng1",
                expected_platform="windows-x64", expected_backend="cuda", expected_archs=[75],
                expected_toolkit="13.0", expected_portable=True, dest=root / "out_str_false.exe",
            )
            self.assertFalse(ok)
            self.assertIn("portable", reason)

            # "source": "local" without "portable" must be rejected when expected_portable=True
            z_local = _make_zip(root / "local.zip", {
                "BUILD.json": json.dumps({**base_cuda, "source": "local"}).encode(),
                "strata-poly.exe": PE_BYTES,
            })
            ok, reason = pbc.try_reuse_binary(
                z_local, kind="engine", binary_name="strata-poly.exe", expected_src="eng1",
                expected_platform="windows-x64", expected_backend="cuda", expected_archs=[75],
                expected_toolkit="13.0", expected_portable=True, dest=root / "out_local.exe",
            )
            self.assertFalse(ok)
            self.assertIn("portable", reason)

            # "source": "release" without "portable" is still accepted when expected_portable=True
            z_rel = _make_zip(root / "rel.zip", {
                "BUILD.json": json.dumps(base_cuda).encode(),
                "strata-poly.exe": PE_BYTES,
            })
            ok, reason = pbc.try_reuse_binary(
                z_rel, kind="engine", binary_name="strata-poly.exe", expected_src="eng1",
                expected_platform="windows-x64", expected_backend="cuda", expected_archs=[75],
                expected_toolkit="13.0", expected_portable=True, dest=root / "out_rel.exe",
            )
            self.assertTrue(ok, reason)

            # Vision on CUDA rejected when vision="cpu", vision="none", or vision missing
            for label, patch in (
                ("cpu", {"vision": "cpu"}),
                ("none", {"vision": "none"}),
                ("missing", {}),
            ):
                meta = {k: v for k, v in base_cuda.items() if k != "vision"}
                meta.update(patch)
                zv = _make_zip(root / f"vis_{label}.zip", {
                    "BUILD.json": json.dumps(meta).encode(),
                    "strata-vision.exe": PE_BYTES,
                })
                ok, reason = pbc.try_reuse_binary(
                    zv, kind="vision", binary_name="strata-vision.exe", expected_src="vis1",
                    expected_platform="windows-x64", expected_backend="cuda", expected_archs=[75, 86, 89, 120],
                    expected_toolkit="13.0", dest=root / f"out_vis_{label}.exe",
                )
                self.assertFalse(ok, label)
                self.assertIn("vision mode", reason, label)

            # vision_archs as list or ";" string overrides archs for vision
            for label, va in (("list", [75, 86, 89, 120]), ("str", "75;86;89;120")):
                zv = _make_zip(root / f"va_ok_{label}.zip", {
                    "BUILD.json": json.dumps({**base_cuda, "archs": [75], "vision_archs": va}).encode(),
                    "strata-vision.exe": PE_BYTES,
                })
                ok, reason = pbc.try_reuse_binary(
                    zv, kind="vision", binary_name="strata-vision.exe", expected_src="vis1",
                    expected_platform="windows-x64", expected_backend="cuda", expected_archs=[75, 86, 89, 120],
                    expected_toolkit="13.0", dest=root / f"out_va_ok_{label}.exe",
                )
                self.assertTrue(ok, (label, reason))

            # Fails when archs includes 120 but vision_archs omits 120 (both list & string), or when empty/invalid
            for label, va in (
                ("list_missing_120", [75, 86, 89]),
                ("str_missing_120", "75;86;89"),
                ("empty_str", ""),
                ("invalid_int", 120),
            ):
                zv = _make_zip(root / f"va_bad_{label}.zip", {
                    "BUILD.json": json.dumps({**base_cuda, "vision_archs": va}).encode(),
                    "strata-vision.exe": PE_BYTES,
                })
                ok, reason = pbc.try_reuse_binary(
                    zv, kind="vision", binary_name="strata-vision.exe", expected_src="vis1",
                    expected_platform="windows-x64", expected_backend="cuda", expected_archs=[75, 86, 89, 120],
                    expected_toolkit="13.0", dest=root / f"out_va_bad_{label}.exe",
                )
                self.assertFalse(ok, label)
                self.assertIn("vision_archs", reason, label)

    def test_security_traversal_and_symlinks_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meta = json.dumps({"source": "release", "archs": [75], "cuda": "13.0", "src": "s1"}).encode()

            # Zip path traversal
            z_trav = _make_zip(root / "trav.zip", {
                "BUILD.json": meta,
                "strata-poly.exe": PE_BYTES,
                "../escape.txt": b"boom",
            })
            ok, reason = pbc.try_reuse_binary(
                z_trav, kind="engine", binary_name="strata-poly.exe", expected_src="s1",
                expected_platform="windows-x64", expected_backend="cuda", expected_archs=[75],
                expected_toolkit="13.0", dest=root / "out1.exe",
            )
            self.assertFalse(ok)
            self.assertIn("unsafe path", reason)

            # Zip symlink
            z_sym = _make_zip(
                root / "sym.zip",
                {"BUILD.json": meta, "strata-poly.exe": PE_BYTES},
                symlinks={"link.exe": "/etc/passwd"},
            )
            ok, reason = pbc.try_reuse_binary(
                z_sym, kind="engine", binary_name="strata-poly.exe", expected_src="s1",
                expected_platform="windows-x64", expected_backend="cuda", expected_archs=[75],
                expected_toolkit="13.0", dest=root / "out2.exe",
            )
            self.assertFalse(ok)
            self.assertIn("symlink", reason)

            # Tar traversal, symlink, hardlink
            for label, extra in (
                ("trav", {"files": {"BUILD.json": meta, "strata-poly": ELF_BYTES, "../evil": b"x"}}),
                ("sym", {"files": {"BUILD.json": meta, "strata-poly": ELF_BYTES}, "symlinks": {"s": "/etc/passwd"}}),
                ("hard", {"files": {"BUILD.json": meta, "strata-poly": ELF_BYTES}, "hardlinks": {"h": "strata-poly"}}),
            ):
                t = _make_tar_gz(root / f"{label}.tar.gz", **extra)
                ok, reason = pbc.try_reuse_binary(
                    t, kind="engine", binary_name="strata-poly", expected_src="s1",
                    expected_platform="linux-x64", expected_backend="cuda", expected_archs=[75],
                    expected_toolkit="13.0", dest=root / f"out_{label}",
                )
                self.assertFalse(ok, label)
                self.assertTrue("unsafe" in reason or "symlink" in reason, (label, reason))

            # Duplicate normalized member paths in zip and tar must fail closed
            z_dup = _make_zip(root / "dup.zip", {
                "BUILD.json": meta,
                "./BUILD.json": meta,
                "strata-poly.exe": PE_BYTES,
            })
            ok, reason = pbc.try_reuse_binary(
                z_dup, kind="engine", binary_name="strata-poly.exe", expected_src="s1",
                expected_platform="windows-x64", expected_backend="cuda", expected_archs=[75],
                expected_toolkit="13.0", dest=root / "out_dup.exe",
            )
            self.assertFalse(ok)
            self.assertIn("duplicate member path", reason)

            t_dup = _make_tar_gz(root / "dup.tar.gz", {
                "BUILD.json": meta,
                "./BUILD.json": meta,
                "strata-poly": ELF_BYTES,
            })
            ok, reason = pbc.try_reuse_binary(
                t_dup, kind="engine", binary_name="strata-poly", expected_src="s1",
                expected_platform="linux-x64", expected_backend="cuda", expected_archs=[75],
                expected_toolkit="13.0", dest=root / "out_dup_tar",
            )
            self.assertFalse(ok)
            self.assertIn("duplicate member path", reason)


class ReleaseScriptsAndSetupTests(unittest.TestCase):
    def test_setup_cmake_build_jobs_default_and_override(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seen = []

            def fake_run(cmd, **kw):
                seen.append([str(c) for c in cmd])
                return mock.Mock(returncode=0)

            with mock.patch.object(setup, "ensure_build_tools", return_value=("cmake", "ninja")), \
                    mock.patch.object(setup.acquisition, "require"), \
                    mock.patch.object(setup, "WIN", False), \
                    mock.patch.object(setup, "run", fake_run), \
                    mock.patch("os.cpu_count", return_value=12):
                setup.cmake_build(root, root / "b1", "strata-poly", [], None, "b.bat")
                setup.cmake_build(root, root / "b2", "strata-poly", [], None, "b.bat", jobs=10)

            # Default keeps -DGGML_CCACHE=OFF and cpu_count // 2
            self.assertIn("-DGGML_CCACHE=OFF", seen[0])
            self.assertEqual(seen[1][-2:], ["-j", "6"])
            # Explicit override passes -j 10
            self.assertIn("-DGGML_CCACHE=OFF", seen[2])
            self.assertEqual(seen[3][-2:], ["-j", "10"])

            with mock.patch.object(setup, "ensure_build_tools", return_value=("cmake", "ninja")), \
                    mock.patch.object(setup.acquisition, "require"):
                for bad in (0, -1, True):
                    with self.assertRaises(ValueError):
                        setup.cmake_build(root, root / "b3", "strata-poly", [], None, "b.bat", jobs=bad)

    def test_make_poly_release_speedup_cli_and_cmake_defs(self):
        ap = make_poly_release.build_arg_parser()
        a_def = ap.parse_args(["out"])
        self.assertTrue(a_def.minimal_upstream)
        self.assertIsNone(a_def.jobs)
        self.assertIsNone(a_def.nvcc_threads)
        self.assertIsNone(a_def.gpu_job_pool)

        a_rb = ap.parse_args([
            "out", "--no-minimal-upstream", "--jobs", "6", "--nvcc-threads", "0", "--gpu-job-pool", "0",
        ])
        self.assertFalse(a_rb.minimal_upstream)
        self.assertEqual(a_rb.jobs, 6)
        self.assertEqual(a_rb.nvcc_threads, 0)
        self.assertEqual(a_rb.gpu_job_pool, 0)

        self.assertEqual(
            make_poly_release.engine_speedup_cmake_defs(),
            [
                "-DSTRATA_POLY_MINIMAL_UPSTREAM=ON",
                "-DSTRATA_POLY_NVCC_THREADS=0",
                "-DSTRATA_POLY_GPU_JOB_POOL=0",
            ],
        )
        self.assertEqual(
            make_poly_release.engine_speedup_cmake_defs(minimal_upstream=True, nvcc_threads=4, gpu_job_pool=2),
            [
                "-DSTRATA_POLY_MINIMAL_UPSTREAM=ON",
                "-DSTRATA_POLY_NVCC_THREADS=4",
                "-DSTRATA_POLY_GPU_JOB_POOL=2",
            ],
        )
        self.assertEqual(
            make_poly_release.engine_speedup_cmake_defs(minimal_upstream=False, nvcc_threads=0, gpu_job_pool=0),
            [
                "-DSTRATA_POLY_MINIMAL_UPSTREAM=OFF",
                "-DSTRATA_POLY_NVCC_THREADS=0",
                "-DSTRATA_POLY_GPU_JOB_POOL=0",
            ],
        )

        # Build fingerprint digest changes when --no-minimal-upstream or GPU parallelism flags change
        fp_on = make_poly_release.compute_build_fingerprint(
            target="strata-poly",
            platform_key="linux-x64",
            backend="cuda",
            compiler_versions={"nvcc": "13.0.88", "cxx": "g++-12"},
            cuda_archs=make_poly_release.ARCHS,
            cmake_defs=["-DSTRATA_ENABLE_CUDA=ON", *make_poly_release.engine_speedup_cmake_defs(minimal_upstream=True, nvcc_threads=4, gpu_job_pool=4)],
            launcher=None,
            launcher_kind="none",
        )
        fp_off = make_poly_release.compute_build_fingerprint(
            target="strata-poly",
            platform_key="linux-x64",
            backend="cuda",
            compiler_versions={"nvcc": "13.0.88", "cxx": "g++-12"},
            cuda_archs=make_poly_release.ARCHS,
            cmake_defs=["-DSTRATA_ENABLE_CUDA=ON", *make_poly_release.engine_speedup_cmake_defs(minimal_upstream=False, nvcc_threads=4, gpu_job_pool=4)],
            launcher=None,
            launcher_kind="none",
        )
        self.assertNotEqual(fp_on["digest"], fp_off["digest"])

    def test_make_poly_release_main_wires_speedup_defs_fingerprint_and_jobs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "out-cuda"
            cmake_calls = []

            def fake_cmake(src, bdir, target, defs, vcvars, bat, *, jobs=None):
                cmake_calls.append((target, list(defs), jobs))
                bdir = Path(bdir)
                bdir.mkdir(parents=True, exist_ok=True)
                if target == "strata-poly":
                    (bdir / "strata-poly").write_bytes(ELF_BYTES)
                else:
                    (bdir / "bin").mkdir(parents=True, exist_ok=True)
                    (bdir / "bin" / "strata-vision").write_bytes(ELF_BYTES + b"V")

            base_argv = [
                str(out),
                "--skip-clean-check",
                "--compiler-launcher", "none",
                "--no-emit-attestation",
                "--tag", "v0.2.20-poly.17",
                "--commit", "a" * 40,
            ]
            with mock.patch.object(make_poly_release, "detect_target_platform", return_value=("linux-x64", "cuda")), \
                    mock.patch.object(setup, "source_hash", return_value="0123456789abcdef"), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(setup, "find_nvcc", return_value=("/usr/local/cuda-13.0/bin/nvcc", (13, 0))), \
                    mock.patch.object(make_poly_release, "check_cuda13_toolchain_wheels", return_value=[]), \
                    mock.patch.object(make_poly_release, "_probe_nvcc_version", return_value="13.0.88"), \
                    mock.patch.object(make_poly_release, "_probe_cmd_first_line", return_value="g++-12"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    mock.patch.object(make_poly_release.shutil, "which", return_value=None), \
                    mock.patch.object(make_poly_release, "run_smoke_tests", return_value=True), \
                    mock.patch("os.cpu_count", return_value=16), \
                    contextlib.redirect_stdout(io.StringIO()):
                # Invalid parallelism flags fail closed immediately before invoking cmake_build
                for bad_flag in (["--jobs", "0"], ["--nvcc-threads", "-1"], ["--gpu-job-pool", "-1"]):
                    with self.assertRaises(SystemExit, msg=str(bad_flag)):
                        make_poly_release.main([*base_argv, *bad_flag])
                self.assertEqual(cmake_calls, [])

                # Default run passes P0-1 + P0-2 defs to strata-poly and jobs=16 to both targets
                self.assertEqual(make_poly_release.main(base_argv), 0)
                self.assertEqual(len(cmake_calls), 2)
                poly_tgt, poly_defs, poly_jobs = cmake_calls[0]
                vis_tgt, vis_defs, vis_jobs = cmake_calls[1]
                self.assertEqual((poly_tgt, poly_jobs), ("strata-poly", 16))
                self.assertEqual((vis_tgt, vis_jobs), ("strata-vision", 16))
                self.assertIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=ON", poly_defs)
                self.assertIn("-DSTRATA_POLY_NVCC_THREADS=4", poly_defs)
                self.assertIn("-DSTRATA_POLY_GPU_JOB_POOL=4", poly_defs)
                self.assertNotIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=ON", vis_defs)
                fp1 = make_poly_release.read_build_fingerprint(out / "build-poly")
                self.assertIsNotNone(fp1)
                self.assertIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=ON", fp1["cmake_defs"])

                # Same config reuses build-poly incrementally; toggling --no-minimal-upstream invalidates it
                marker = out / "build-poly" / "keep.o"
                marker.write_bytes(b"obj")
                self.assertEqual(make_poly_release.main(base_argv), 0)
                self.assertTrue(marker.is_file())

                cmake_calls.clear()
                self.assertEqual(
                    make_poly_release.main([*base_argv, "--no-minimal-upstream", "--jobs", "8", "--nvcc-threads", "0"]),
                    0,
                )
                self.assertFalse(marker.exists())
                poly_tgt2, poly_defs2, poly_jobs2 = cmake_calls[0]
                vis_tgt2, _, vis_jobs2 = cmake_calls[1]
                self.assertEqual((poly_tgt2, poly_jobs2, vis_tgt2, vis_jobs2), ("strata-poly", 8, "strata-vision", 8))
                self.assertIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=OFF", poly_defs2)
                self.assertIn("-DSTRATA_POLY_NVCC_THREADS=0", poly_defs2)
                self.assertIn("-DSTRATA_POLY_GPU_JOB_POOL=0", poly_defs2)
                self.assertNotIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=ON", poly_defs2)
                fp2 = make_poly_release.read_build_fingerprint(out / "build-poly")
                self.assertIsNotNone(fp2)
                self.assertNotEqual(fp1["digest"], fp2["digest"])

                # --reuse-build rollback also emits explicit OFF/0 overrides to overwrite stale CMakeCache.txt values
                cmake_calls.clear()
                self.assertEqual(
                    make_poly_release.main([
                        *base_argv, "--reuse-build", "--no-minimal-upstream", "--nvcc-threads", "0", "--gpu-job-pool", "0",
                    ]),
                    0,
                )
                _, poly_defs_rb, _ = cmake_calls[0]
                self.assertIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=OFF", poly_defs_rb)
                self.assertIn("-DSTRATA_POLY_NVCC_THREADS=0", poly_defs_rb)
                self.assertIn("-DSTRATA_POLY_GPU_JOB_POOL=0", poly_defs_rb)

            # macOS Metal path passes resolved jobs to both strata-poly and strata-vision without CUDA speedup flags
            out_mac = root / "out-mac"
            mcpp = root / "metal-cpp"
            (mcpp / "Metal").mkdir(parents=True)
            (mcpp / "Metal" / "Metal.hpp").write_text("// header\n", encoding="utf-8")
            mac_calls = []

            def fake_mac_cmake(src, bdir, target, defs, vcvars, bat, *, jobs=None):
                mac_calls.append((target, list(defs), jobs))
                bdir = Path(bdir)
                bdir.mkdir(parents=True, exist_ok=True)
                if target == "strata-poly":
                    (bdir / "strata-poly").write_bytes(MACHO_BYTES)
                else:
                    (bdir / "bin").mkdir(parents=True, exist_ok=True)
                    (bdir / "bin" / "strata-vision").write_bytes(MACHO_BYTES + b"V")

            with mock.patch.object(make_poly_release, "detect_target_platform", return_value=("darwin-arm64", "metal")), \
                    mock.patch.object(setup, "source_hash", return_value="0123456789abcdef"), \
                    mock.patch.object(setup, "source_version", return_value="0.1.66"), \
                    mock.patch.object(make_poly_release, "_probe_cmd_first_line", return_value="Apple clang 16"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_mac_cmake), \
                    mock.patch.object(make_poly_release, "stage_metal_poly_runtime_files", return_value=["a.metal"]), \
                    mock.patch.object(make_poly_release.binary_deps, "too_new_for_mac", return_value=[]), \
                    mock.patch.object(make_poly_release.binary_deps, "uncovered", return_value=[]), \
                    mock.patch.object(make_poly_release, "run_smoke_tests", return_value=True), \
                    mock.patch("os.cpu_count", return_value=10), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = make_poly_release.main([
                    str(out_mac),
                    "--skip-clean-check",
                    "--compiler-launcher", "none",
                    "--no-emit-attestation",
                    "--metal-cpp-dir", str(mcpp),
                    "--tag", "v0.2.20-poly.17",
                    "--commit", "a" * 40,
                ])
            self.assertEqual(rc, 0)
            self.assertEqual([(t, j) for t, _, j in mac_calls], [("strata-poly", 10), ("strata-vision", 10)])
            self.assertFalse(any("STRATA_POLY_MINIMAL_UPSTREAM" in d or "STRATA_POLY_NVCC_THREADS" in d for d in mac_calls[0][1]))

    def test_make_poly_hip_release_cli_defs_reuse_and_zip_level(self):
        rocm = Path("/rocm")
        a_def = make_poly_hip_release.parse_args(["out", "--families", "rdna4"])
        self.assertTrue(a_def.minimal_upstream)
        self.assertEqual(a_def.zip_level, 9)
        self.assertFalse(a_def.clean)

        defs_fast = make_poly_hip_release.build_family_cmake_defs(
            ["gfx1200", "gfx1201"], rocm,
            minimal_upstream=True, hip_parallel_jobs=2, gpu_job_pool=4,
            launcher_defs=["-DCMAKE_HIP_COMPILER_LAUNCHER=sccache"], ggml_defs=[],
        )
        self.assertIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=ON", defs_fast)
        self.assertIn("-DSTRATA_POLY_HIP_PARALLEL_JOBS=2", defs_fast)
        self.assertIn("-DSTRATA_POLY_GPU_JOB_POOL=4", defs_fast)
        self.assertIn("-DCMAKE_HIP_COMPILER_LAUNCHER=sccache", defs_fast)

        # Rollback defs emit explicit OFF/0 cache overrides (no launcher flags)
        defs_rb = make_poly_hip_release.build_family_cmake_defs(
            ["gfx1200", "gfx1201"], rocm,
            minimal_upstream=False, hip_parallel_jobs=0, gpu_job_pool=0,
            launcher_defs=[], ggml_defs=[],
        )
        self.assertIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=OFF", defs_rb)
        self.assertIn("-DSTRATA_POLY_HIP_PARALLEL_JOBS=0", defs_rb)
        self.assertIn("-DSTRATA_POLY_GPU_JOB_POOL=0", defs_rb)
        self.assertNotIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=ON", defs_rb)
        self.assertFalse(any("COMPILER_LAUNCHER" in d for d in defs_rb))

        # zip-level validation
        self.assertEqual(make_poly_hip_release.validate_zip_level(1), 1)
        self.assertEqual(make_poly_hip_release.validate_zip_level(9), 9)
        for bad in (0, 10, -1, True):
            with self.assertRaises(SystemExit):
                make_poly_hip_release.validate_zip_level(bad)

        # resolve_hip_reuse_source across directory of family zips & historical archive precedence
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            z_rdna4 = d / "strata-poly-windows-x64-hip-rdna4-abc123.zip"
            z_rdna4.write_bytes(b"zip")
            self.assertEqual(make_poly_hip_release.resolve_hip_reuse_source(d, "rdna4", "abc123"), z_rdna4)
            self.assertIsNone(make_poly_hip_release.resolve_hip_reuse_source(d, "rdna3", "abc123"))

            # Exact src under custom prefix / tar.gz beats a lexicographically newer non-matching archive
            d2 = Path(td) / "history"
            d2.mkdir()
            z_newer_other = d2 / "zz-strata-poly-windows-x64-hip-rdna3-ffffff.zip"
            z_exact_custom = d2 / "aa-custom-hip-rdna3-abc123.zip"
            z_newer_other.write_bytes(b"other")
            z_exact_custom.write_bytes(b"match")
            self.assertEqual(make_poly_hip_release.resolve_hip_reuse_source(d2, "rdna3", "abc123"), z_exact_custom)

            d3 = Path(td) / "history_tgz"
            d3.mkdir()
            (d3 / "zz-hip-rdna2-ffffff.zip").write_bytes(b"other")
            t_exact = d3 / "aa-hip-rdna2-abc123.tar.gz"
            t_exact.write_bytes(b"match")
            self.assertEqual(make_poly_hip_release.resolve_hip_reuse_source(d3, "rdna2", "abc123"), t_exact)

            # Unpacked stage-poly-hip-<fam> beats an older non-matching wildcard archive in the same folder
            d4 = Path(td) / "stage_vs_wildcard"
            d4.mkdir()
            (d4 / "strata-poly-windows-x64-hip-rdna4-OLD.zip").write_bytes(b"old")
            stage_rdna4 = d4 / "stage-poly-hip-rdna4"
            stage_rdna4.mkdir()
            (stage_rdna4 / "BUILD.json").write_text("{}", encoding="utf-8")
            self.assertEqual(make_poly_hip_release.resolve_hip_reuse_source(d4, "rdna4", "NEW123"), stage_rdna4)
            # Exact-src archive still takes precedence over stage-poly-hip-<fam>
            z_exact_new = d4 / "strata-poly-windows-x64-hip-rdna4-NEW123.zip"
            z_exact_new.write_bytes(b"exact")
            self.assertEqual(make_poly_hip_release.resolve_hip_reuse_source(d4, "rdna4", "NEW123"), z_exact_new)

    def test_make_poly_hip_release_parallelism_fails_fast_before_rocm_and_git_checks(self):
        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(
                    make_poly_hip_release, "check_engine_sources_clean",
                    side_effect=AssertionError("check_engine_sources_clean must not run before parallelism check"),
                ), \
                mock.patch.object(
                    make_poly_hip_release, "ensure_rocm_root",
                    side_effect=AssertionError("ensure_rocm_root must not run before parallelism check"),
                ), \
                mock.patch.object(
                    setup, "find_vcvars",
                    side_effect=AssertionError("find_vcvars must not run before parallelism check"),
                ):
            for bad_args in (
                ["out", "--jobs", "0"],
                ["out", "--hip-parallel-jobs", "-1"],
                ["out", "--gpu-job-pool", "-2"],
            ):
                with self.assertRaises(SystemExit, msg=str(bad_args)):
                    make_poly_hip_release.main(bad_args)

    def test_make_poly_hip_release_end_to_end_mocked_reuse_and_compile(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "out"
            rocm = root / "rocm"
            (rocm / "bin").mkdir(parents=True)
            reuse_dir = root / "prior_hip"
            reuse_dir.mkdir()
            _make_zip(reuse_dir / "strata-poly-windows-x64-hip-rdna4-HIPSRC.zip", {
                "BUILD.json": json.dumps({
                    "backend": "hip",
                    "platform": "windows-x64",
                    "family": "rdna4",
                    "archs": list(setup.POLY_HIP_FAMILIES["rdna4"]),
                    "rocm": "10.2.0",
                    "src": "HIPSRC",
                    "portable": True,
                }).encode(),
                "strata-poly.exe": PE_BYTES + b"RDNA4",
            })

            cmake_calls = []
            pkg_calls = []

            def fake_cmake(src, bdir, target, defs, vcvars, bat, *, jobs=None):
                cmake_calls.append((bdir.name, list(defs), jobs))
                bdir.mkdir(parents=True, exist_ok=True)
                (bdir / "build.ninja").write_text("# ninja\n", encoding="utf-8")
                (bdir / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n", encoding="utf-8")
                (bdir / "strata-poly.exe").write_bytes(PE_BYTES + b"BUILT")

            def fake_package(fam, archs, exe, rocm_root, rocm_ver, cdir, src, out_dir, *, zip_level=9):
                pkg_calls.append((fam, exe.read_bytes(), zip_level))
                return out_dir / f"strata-poly-windows-x64-hip-{fam}-{src}.zip"

            with mock.patch.object(setup, "WIN", True), \
                    mock.patch.object(setup, "POLY_EXE", "strata-poly.exe"), \
                    mock.patch.object(make_poly_hip_release, "check_engine_sources_clean"), \
                    mock.patch.object(setup, "find_vcvars", return_value=Path("/vs/vcvars64.bat")), \
                    mock.patch.object(make_poly_hip_release, "resolve_crt_dir", return_value=root / "crt"), \
                    mock.patch.object(make_poly_hip_release, "ensure_rocm_root", return_value=(rocm, "10.2.0")), \
                    mock.patch.object(setup, "source_hash", return_value="HIPSRC"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    mock.patch.object(make_poly_hip_release, "package_family", side_effect=fake_package), \
                    mock.patch("os.cpu_count", return_value=8), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = make_poly_hip_release.main([
                    str(out),
                    "--families", "rdna4,rdna3",
                    "--compiler-launcher", "none",
                    "--reuse-engine-from", str(reuse_dir),
                    "--zip-level", "6",
                ])
            self.assertEqual(rc, 0)
            # rdna4 reused without compiling; rdna3 compiled with speedup flags & jobs=8
            self.assertEqual(len(cmake_calls), 1)
            bname, defs, jobs = cmake_calls[0]
            self.assertEqual((bname, jobs), ("build-poly-hip-rdna3", 8))
            self.assertIn("-DSTRATA_POLY_MINIMAL_UPSTREAM=ON", defs)
            self.assertIn("-DSTRATA_POLY_HIP_PARALLEL_JOBS=4", defs)
            self.assertIn("-DSTRATA_POLY_GPU_JOB_POOL=2", defs)
            self.assertEqual([(f, zl) for f, _, zl in pkg_calls], [("rdna4", 6), ("rdna3", 6)])
            self.assertEqual(pkg_calls[0][1], PE_BYTES + b"RDNA4")
            self.assertEqual(pkg_calls[1][1], PE_BYTES + b"BUILT")
            # Switching vcvars invalidates the HIP family build fingerprint
            hip_marker = out / "build-poly-hip-rdna3" / "keep.obj"
            hip_marker.write_bytes(b"obj")
            with mock.patch.object(setup, "WIN", True), \
                    mock.patch.object(setup, "POLY_EXE", "strata-poly.exe"), \
                    mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    contextlib.redirect_stdout(io.StringIO()):
                make_poly_hip_release.build_family(
                    "rdna3", list(setup.POLY_HIP_FAMILIES["rdna3"]), out, rocm, Path("/vs/vcvars64.bat"),
                    rocm_ver="10.2.0", hip_parallel_jobs=4, gpu_job_pool=2,
                )
                self.assertTrue(hip_marker.is_file())
                make_poly_hip_release.build_family(
                    "rdna3", list(setup.POLY_HIP_FAMILIES["rdna3"]), out, rocm, Path("/vs_other/vcvars64.bat"),
                    rocm_ver="10.2.0", hip_parallel_jobs=4, gpu_job_pool=2,
                )
                self.assertFalse(hip_marker.exists())
                hip_fp = json.loads((out / "build-poly-hip-rdna3" / pbc.FINGERPRINT_FILE).read_text(encoding="utf-8"))
                self.assertIn(str(Path("/vs_other/vcvars64.bat")), hip_fp["compiler_id"])


class StaticCmakeInvariantsTests(unittest.TestCase):
    def setUp(self):
        self.cmake_path = REPO_ROOT / "engine" / "cmake" / "strata_poly.cmake"
        self.cmake_text = self.cmake_path.read_text(encoding="utf-8")

    def test_all_minimal_upstream_sources_exist(self):
        m = re.search(
            r"add_library\s*\(\s*strata_poly_upstream_min\s+STATIC\s+EXCLUDE_FROM_ALL(.*?)\)",
            self.cmake_text,
            re.S,
        )
        self.assertIsNotNone(m, "strata_poly_upstream_min target not found")
        unconditional_sources = re.findall(r"src/[^\s\)\"]+", m.group(1))
        # native_mmvq.cu calls rdna_mmvq.cu symbols unconditionally (stubs on CUDA), so rdna_mmvq.cu must not be HIP-only.
        self.assertIn("src/kernels/cuda/rdna_mmvq.cu", unconditional_sources)
        # Also include conditional target_sources / nvfp4 object library files inside STRATA_POLY_MINIMAL_UPSTREAM
        block_m = re.search(r"if\s*\(\s*STRATA_POLY_MINIMAL_UPSTREAM\s*\)(.*?)set\(_strata_poly_upstream_lib strata_poly_upstream_min\)", self.cmake_text, re.S)
        self.assertIsNotNone(block_m)
        sources = sorted(set(unconditional_sources) | set(re.findall(r"src/[^\s\)\"]+", block_m.group(1))))
        self.assertGreaterEqual(len(sources), 15)
        for rel in sources:
            self.assertTrue((REPO_ROOT / "engine" / rel).is_file(), f"missing source listed in strata_poly.cmake: {rel}")

    def test_third_party_subdirectories_covered_by_engine_sources(self):
        tp_names = re.findall(r"add_subdirectory\s*\([^)]*third_party/([A-Za-z0-9_.-]+)", self.cmake_text)
        self.assertTrue(tp_names, "expected at least third_party/xgrammar")
        for name in tp_names:
            self.assertIn(f"third_party/{name}", setup.ENGINE_SOURCES)

    def test_attach_stack_links_stack_limit_without_gen_barrier(self):
        m = re.search(r"macro\s*\(\s*_strata_poly_attach_stack\s+_tgt\s*\)(.*?)endmacro\s*\(\s*\)", self.cmake_text, re.S)
        self.assertIsNotNone(m, "_strata_poly_attach_stack macro not found")
        body = m.group(1)
        self.assertNotIn("add_dependencies(${_tgt} strata_poly_stack_gen)", body)
        self.assertIn("strata_poly_stack_limit", body)
        self.assertIn("STRATA_POLY_HAS_STACK_LIMIT=1", body)

    def test_new_cmake_speedup_options_default_off_or_zero(self):
        self.assertRegex(self.cmake_text, r'option\s*\(\s*STRATA_POLY_MINIMAL_UPSTREAM\s+"[^"]*"\s+OFF\s*\)')
        self.assertRegex(self.cmake_text, r'option\s*\(\s*STRATA_POLY_MSVC_Z7\s+"[^"]*"\s+OFF\s*\)')
        for var in ("STRATA_POLY_NVCC_THREADS", "STRATA_POLY_HIP_PARALLEL_JOBS", "STRATA_POLY_GPU_JOB_POOL"):
            self.assertRegex(self.cmake_text, rf'set\s*\(\s*{var}\s+"0"\s+CACHE\s+STRING\b')


if __name__ == "__main__":
    unittest.main()
