"""Unit tests for tools/packaging/mac/verify_poly_archive.py."""
from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "packaging" / "mac"))

import verify_poly_archive as vpa  # noqa: E402


def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


class VerifyPolyMacArchiveTests(unittest.TestCase):
    def _build_archive(
        self,
        out_path: Path,
        *,
        include_quant_header: bool = True,
        quant_header_override: bytes | None = None,
        add_appledouble: bool = False,
        add_symlink: bool = False,
        build_json: dict | None = None,
    ) -> None:
        quant_bytes = (REPO_ROOT / vpa.QUANT_HEADER_REL).read_bytes()
        metal_files = sorted((REPO_ROOT / vpa.METAL_SRC_REL).glob("*.metal"))
        bj = build_json or {"commit": "abc123", "src": "1111", "vision_src": "2222"}

        with tarfile.open(out_path, "w:gz") as tf:
            _add_bytes(tf, "./strata-poly", b"macho")
            _add_bytes(tf, "./strata-vision", b"macho")
            _add_bytes(tf, "./LICENSE", b"MIT\n")
            _add_bytes(tf, "./BUILD.json", json.dumps(bj).encode("utf-8"))
            _add_bytes(tf, "./profiles/qwen4exp-40x256.prof", b"prof")
            for mf in metal_files:
                _add_bytes(tf, f"./metal/{mf.name}", b"// metal\n")
            if include_quant_header:
                _add_bytes(
                    tf,
                    "./metal/strata-quant-common.h",
                    quant_bytes if quant_header_override is None else quant_header_override,
                )
            if add_appledouble:
                _add_bytes(tf, "./metal/._qwen4.metal", b"junk")
            if add_symlink:
                ti = tarfile.TarInfo(name="./metal/link.metal")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "qwen4.metal"
                tf.addfile(ti)

    def test_valid_archive_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "ok.tar.gz"
            self._build_archive(arc)
            ok, errs, info = vpa.verify_poly_mac_archive(
                arc, REPO_ROOT, expected_commit="abc123", expected_src="1111", expected_vision_src="2222"
            )
            self.assertTrue(ok, errs)
            self.assertEqual(errs, [])
            self.assertTrue(info["strata_quant_common_h_bundled"])

    def test_missing_quant_header_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "missing_qh.tar.gz"
            self._build_archive(arc, include_quant_header=False)
            ok, errs, info = vpa.verify_poly_mac_archive(arc, REPO_ROOT)
            self.assertFalse(ok)
            self.assertFalse(info["strata_quant_common_h_bundled"])
            self.assertTrue(any("metal/strata-quant-common.h" in e for e in errs), errs)

    def test_forwarder_quant_header_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "fwd_qh.tar.gz"
            self._build_archive(arc, quant_header_override=b'#include "../../include/strata/quant/strata-quant-common.h"\n')
            ok, errs, _ = vpa.verify_poly_mac_archive(arc, REPO_ROOT)
            self.assertFalse(ok)
            self.assertTrue(any("not full quant header text" in e for e in errs), errs)

    def test_appledouble_and_symlink_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "bad_meta.tar.gz"
            self._build_archive(arc, add_appledouble=True, add_symlink=True)
            ok, errs, _ = vpa.verify_poly_mac_archive(arc, REPO_ROOT)
            self.assertFalse(ok)
            self.assertTrue(any("AppleDouble" in e for e in errs), errs)
            self.assertTrue(any("symlink" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
