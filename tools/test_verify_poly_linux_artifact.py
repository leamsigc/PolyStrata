"""Unit tests for tools/packaging/verify_poly_linux_artifact.sh using mocked ELF/CUDA tools.

Runs cleanly on POSIX CI without a GPU or CUDA toolkit:
    python -m unittest tools.test_verify_poly_linux_artifact -v
    python -m pytest tools/test_verify_poly_linux_artifact.py -v
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "packaging" / "verify_poly_linux_artifact.sh"
COMMIT_40 = "b" * 40
SRC_ENGINE = "0123456789abcdef"
SRC_VISION = "fedcba9876543210"


def _write_exec(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@unittest.skipUnless(os.name == "posix", "verify_poly_linux_artifact.sh is a POSIX bash script")
class VerifyPolyLinuxArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bin_dir = self.root / "fake-bin"
        self.bin_dir.mkdir()
        self.stage = self.root / "stage"
        self.stage.mkdir()

        # Executable mock binaries (strata-poly --help exits 2; strata-vision --version exits 0)
        _write_exec(self.stage / "strata-poly", "#!/bin/sh\nexit 2\n")
        _write_exec(self.stage / "strata-vision", "#!/bin/sh\necho 0.1.66\nexit 0\n")

        self.build_meta = {
            "source": "release",
            "version": "0.1.66",
            "archs": [75, 80, 86, 89, 120],
            "cuda": "13.0",
            "toolkit": 13,
            "src": SRC_ENGINE,
            "engine_source_hash": SRC_ENGINE,
            "vision": "gpu",
            "vision_src": SRC_VISION,
            "vision_source_hash": SRC_VISION,
            "platform": "linux-x64",
            "commit": COMMIT_40,
            "polystrata": "v0.2.20-poly.17",
        }
        (self.stage / "BUILD.json").write_text(json.dumps(self.build_meta, indent=1), encoding="utf-8")

        self.cuobjdump = _write_exec(self.bin_dir / "cuobjdump", """#!/bin/sh
if [ "$1" = "--list-elf" ]; then
  printf '%b\n' "${FAKE_ELFS:-ELF file 1: x.sm_75.cubin\\nELF file 2: x.sm_80.cubin\\nELF file 3: x.sm_86.cubin\\nELF file 4: x.sm_89.cubin\\nELF file 5: x.sm_120.cubin}"
  exit 0
fi
if [ "$1" = "--list-ptx" ]; then
  if [ -n "${FAKE_PTX:-}" ]; then
    printf '%b\n' "${FAKE_PTX}"
  fi
  exit 0
fi
exit 1
""")
        self.readelf = _write_exec(self.bin_dir / "readelf", """#!/bin/sh
case "$1" in
  -h)
    echo "ELF Header: Class ELF64"
    exit 0
    ;;
  -V)
    printf '%b\n' "${FAKE_VERS:-  0x0010: Name: GLIBC_2.34\n  0x0020: Name: GLIBCXX_3.4.30}"
    exit 0
    ;;
  -d)
    printf '%b\n' "${FAKE_NEEDED:- 0x00000001 (NEEDED) Shared library: [libcublas.so.13]\n 0x00000001 (NEEDED) Shared library: [libcudart.so.13]\n 0x00000001 (NEEDED) Shared library: [libstdc++.so.6]\n 0x00000001 (NEEDED) Shared library: [libc.so.6]}"
    exit 0
    ;;
esac
exit 1
""")
        self.ldd = _write_exec(self.bin_dir / "ldd", """#!/bin/sh
printf '%b\n' "${FAKE_LDD:-	libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x0)\n	libcublas.so.13 => not found}"
exit 0
""")

    def _pack_archive(self, *, include_profile: bool = False, extra_file: tuple[str, bytes] | None = None) -> Path:
        arc = self.root / f"strata-poly-linux-x64-cuda13-{SRC_ENGINE}.tar.gz"
        with tarfile.open(arc, "w:gz") as tf:
            for name in ("strata-poly", "strata-vision", "BUILD.json"):
                tf.add(self.stage / name, arcname=name)
            if include_profile:
                prof_dir = self.stage / "profiles"
                prof_dir.mkdir(exist_ok=True)
                prof = prof_dir / "qwen4exp-40x256.prof"
                prof.write_bytes(b"prof")
                tf.add(prof, arcname="profiles/qwen4exp-40x256.prof")
            if extra_file is not None:
                ename, edata = extra_file
                tmpf = self.root / "extra.tmp"
                tmpf.write_bytes(edata)
                tf.add(tmpf, arcname=ename)
        return arc

    def _run(self, *args: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env.update({
            "CUOBJDUMP": str(self.cuobjdump),
            "READELF": str(self.readelf),
            "LDD": str(self.ldd),
            "PYTHON3": os.environ.get("PYTHON3", sys.executable),
        })
        if env_extra:
            env.update(env_extra)
        return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env)

    def test_happy_path_with_profile_smoke_and_g0_attestation(self):
        arc = self._pack_archive(include_profile=True)
        att = self.root / (arc.name + ".g0-attestation.json")
        r = self._run(
            "--emit-attestation", str(att),
            str(self.stage), str(arc),
            env_extra={
                "RUN_SMOKE": "1",
                "EXPECTED_SRC": SRC_ENGINE,
                "EXPECTED_VISION_SRC": SRC_VISION,
                "EXPECTED_TAG": "v0.2.20-poly.17",
                "REQUIRE_TOOLKIT": "1",
            },
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PASS: runtime smoke checks", r.stdout)
        self.assertTrue(arc.with_name(arc.name + ".sha256").is_file())
        self.assertTrue(att.is_file())

        doc = json.loads(att.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "polystrata.g0-attestation/v1")
        self.assertEqual(doc["tag"], "v0.2.20-poly.17")
        self.assertEqual(doc["commit"], COMMIT_40)
        self.assertEqual(doc["asset"]["name"], arc.name)
        self.assertEqual(doc["asset"]["sha256"], hashlib.sha256(arc.read_bytes()).hexdigest())
        self.assertEqual(doc["asset"]["platform"], "linux-x64")
        self.assertEqual(doc["asset"]["backend"], "cuda")
        self.assertEqual(doc["linux_elf"]["max_glibc"], "2.34")
        self.assertEqual(doc["linux_elf"]["max_glibcxx"], "3.4.30")
        self.assertEqual(doc["linux_elf"]["cuobjdump_sm_arches"], ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120"])
        self.assertEqual(doc["linux_elf"]["cuobjdump_ptx_arches"], [])
        self.assertEqual(doc["linux_elf"]["binaries"], ["strata-poly", "strata-vision"])
        self.assertNotIn("windows_pe", doc)
        self.assertNotIn("macos_metal", doc)

        # --verify-attestation passes on untouched attestation
        rv = self._run("--verify-attestation", str(att), str(self.stage), str(arc))
        self.assertEqual(rv.returncode, 0, rv.stdout + rv.stderr)
        self.assertIn("PASS: verified G0 attestation", rv.stdout)

        # Tampering with attestation fails --verify-attestation
        tampered = dict(doc)
        tampered["linux_elf"] = dict(doc["linux_elf"], max_glibc="2.17")
        att.write_text(json.dumps(tampered), encoding="utf-8")
        rbad = self._run("--verify-attestation", str(att), str(self.stage), str(arc))
        self.assertNotEqual(rbad.returncode, 0)
        self.assertIn("linux_elf mismatch", rbad.stderr)

    def test_rejects_glibc_and_glibcxx_ceiling_violations(self):
        r_glibc = self._run(
            str(self.stage),
            env_extra={"FAKE_VERS": "Name: GLIBC_2.38\\nName: GLIBCXX_3.4.30"},
        )
        self.assertNotEqual(r_glibc.returncode, 0)
        self.assertIn("GLIBC_2.38 > 2.34", r_glibc.stderr)

        r_cxx = self._run(
            str(self.stage),
            env_extra={"FAKE_VERS": "Name: GLIBC_2.34\\nName: GLIBCXX_3.4.32"},
        )
        self.assertNotEqual(r_cxx.returncode, 0)
        self.assertIn("GLIBCXX_3.4.32 > 3.4.30", r_cxx.stderr)

    def test_rejects_missing_cuda_arch(self):
        r = self._run(
            str(self.stage),
            env_extra={"FAKE_ELFS": "x.sm_75.cubin\nx.sm_80.cubin\nx.sm_86.cubin\nx.sm_89.cubin"},
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("missing CUDA architecture sm_120", r.stderr)

    def test_rejects_unexpected_needed_and_unresolved_non_cuda_lib(self):
        r_needed = self._run(
            str(self.stage),
            env_extra={"FAKE_NEEDED": "0x1 (NEEDED) Shared library: [libunexpected.so.1]"},
        )
        self.assertNotEqual(r_needed.returncode, 0)
        self.assertIn("unexpected shared library: libunexpected.so.1", r_needed.stderr)

        r_ldd = self._run(
            str(self.stage),
            env_extra={"FAKE_LDD": "libfoo.so.9 => not found"},
        )
        self.assertNotEqual(r_ldd.returncode, 0)
        self.assertIn("unresolved shared library dependencies", r_ldd.stderr)

    def test_rejects_invalid_build_json_and_unexpected_archive_member(self):
        bad_meta = dict(self.build_meta, toolkit=12)
        (self.stage / "BUILD.json").write_text(json.dumps(bad_meta), encoding="utf-8")
        r_tk = self._run(str(self.stage))
        self.assertNotEqual(r_tk.returncode, 0)
        self.assertIn("toolkit must be integer 13", r_tk.stderr)

        (self.stage / "BUILD.json").write_text(json.dumps(self.build_meta), encoding="utf-8")
        bad_arc = self._pack_archive(extra_file=("stray.bin", b"junk"))
        r_arc = self._run(str(self.stage), str(bad_arc))
        self.assertNotEqual(r_arc.returncode, 0)
        self.assertIn("stray.bin", r_arc.stderr)

    def test_emit_attestation_requires_archive_path(self):
        r = self._run("--emit-attestation", str(self.root / "att.json"), str(self.stage))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("require <archive-path>", r.stderr)

    def test_records_ptx_and_sm120a_arches_and_rejects_hash_disagreement(self):
        arc = self._pack_archive()
        att = self.root / "ptx.g0-attestation.json"
        r = self._run(
            "--emit-attestation", str(att),
            str(self.stage), str(arc),
            env_extra={
                "FAKE_ELFS": "x.sm_75.cubin\\nx.sm_80.cubin\\nx.sm_86.cubin\\nx.sm_89.cubin\\nx.sm_120.cubin\\nx.sm_120a.cubin",
                "FAKE_PTX": "PTX file 1: x.compute_120.ptx",
            },
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        doc = json.loads(att.read_text(encoding="utf-8"))
        self.assertEqual(
            doc["linux_elf"]["cuobjdump_sm_arches"],
            ["sm_75", "sm_80", "sm_86", "sm_89", "sm_120", "sm_120a"],
        )
        self.assertEqual(doc["linux_elf"]["cuobjdump_ptx_arches"], ["compute_120"])

        # engine_source_hash disagreeing with src must fail
        bad = dict(self.build_meta, engine_source_hash="0000000000000000")
        (self.stage / "BUILD.json").write_text(json.dumps(bad), encoding="utf-8")
        r_bad = self._run(str(self.stage))
        self.assertNotEqual(r_bad.returncode, 0)
        self.assertIn("engine_source_hash", r_bad.stderr)

    def test_run_smoke_uses_cuda_stub_when_libcuda_missing(self):
        _write_exec(self.stage / "strata-poly", """#!/bin/sh
IFS=:
for dir in ${LD_LIBRARY_PATH:-}; do
  if [ -n "$dir" ] && [ -e "$dir/libcuda.so.1" ]; then
    exit 2
  fi
done
echo "strata-poly: error while loading shared libraries: libcuda.so.1: cannot open shared object file" >&2
exit 127
""")
        _write_exec(self.stage / "strata-vision", """#!/bin/sh
IFS=:
for dir in ${LD_LIBRARY_PATH:-}; do
  if [ -n "$dir" ] && [ -e "$dir/libcuda.so.1" ]; then
    echo 0.1.66
    exit 0
  fi
done
echo "strata-vision: error while loading shared libraries: libcuda.so.1: cannot open shared object file" >&2
exit 127
""")
        stub_dir = self.root / "cuda-stubs"
        stub_dir.mkdir()
        stub_lib = stub_dir / "libcuda.so"
        stub_lib.write_bytes(b"stub-libcuda")
        smoke_tmp = self.root / "smoke-tmp"
        smoke_tmp.mkdir()
        fake_ldd = "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x0)\n\tlibcuda.so.1 => not found"

        # With CUDA_STUB_LIB supplied, smoke passes and cleans up the temporary symlink dir
        r = self._run(
            str(self.stage),
            env_extra={
                "RUN_SMOKE": "1",
                "FAKE_LDD": fake_ldd,
                "CUDA_STUB_LIB": str(stub_lib),
                "LD_LIBRARY_PATH": "",
                "TMPDIR": str(smoke_tmp),
            },
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(
            "PASS: runtime smoke checks (strata-poly --help rc=2, strata-vision --version rc=0)",
            r.stdout,
        )
        self.assertEqual(list(smoke_tmp.iterdir()), [])

        # Without CUDA_STUB_LIB, missing libcuda.so.1 fails with exit 127 and captured stderr
        r_fail = self._run(
            str(self.stage),
            env_extra={
                "RUN_SMOKE": "1",
                "FAKE_LDD": fake_ldd,
                "CUDA_STUB_LIB": "",
                "LD_LIBRARY_PATH": "",
                "TMPDIR": str(smoke_tmp),
            },
        )
        self.assertNotEqual(r_fail.returncode, 0)
        self.assertIn("strata-poly --help exited with unexpected status 127", r_fail.stderr)
        self.assertIn("libcuda.so.1: cannot open shared object file", r_fail.stderr)
        self.assertEqual(list(smoke_tmp.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
