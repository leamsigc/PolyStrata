"""Check setup's shipped expert profiles and the dense Inkling and Qwen4 seed files.

Run with python -m unittest tools.test_shipped_profiles.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "terminal" / "data"
SETUP = ROOT / "terminal" / "setup.py"

PROFILE_SHAPES = {
    "expert-profile-inkling-mini.txt": (24, 128),
    "expert-profile-qwen4.txt": (41, 256),  # 40 trunk layers and one MTP draft layer
}


class ShippedProfiles(unittest.TestCase):
    def test_qwen4_families_share_shipped_profile(self):
        with patch.object(sys, "path", [str(SETUP.parent), *sys.path]):
            from setup import QWEN4_FAMILIES
        for family in ("qwen4", "qwen4-gsq"):
            with self.subTest(family=family):
                self.assertEqual(QWEN4_FAMILIES[family]["profile"], "expert-profile-qwen4.txt")

    def test_every_named_profile_exists(self):
        names = set(re.findall(r'"profile":\s*"([^"]+)"', SETUP.read_text(encoding="utf-8")))
        self.assertFalse(PROFILE_SHAPES.keys() - names, "setup must name both Inkling and Qwen4 profiles")
        for name in sorted(names):
            with self.subTest(name=name):
                self.assertTrue((DATA / name).is_file())

    def test_dense_profiles_cover_every_expert_in_order(self):
        for name, (layers, experts) in PROFILE_SHAPES.items():
            with self.subTest(name=name):
                lines = (DATA / name).read_text(encoding="ascii").splitlines()
                self.assertEqual(len(lines), layers * experts)
                total = 0
                for i, line in enumerate(lines):
                    layer, expert, count = map(int, line.split())
                    self.assertEqual((layer, expert), divmod(i, experts), f"line {i + 1}")
                    self.assertGreaterEqual(count, 0, f"line {i + 1}")
                    total += count
                self.assertGreater(total, 0)


if __name__ == "__main__":
    unittest.main()
