#!/usr/bin/env python3
"""tools/blend_poly_profile.py on small made-up profiles: the format, delta, blend weights and total, the errors.

    python tools/test_blend_poly_profile.py      (or: python -m unittest tools/test_blend_poly_profile.py)
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blend_poly_profile as bp  # noqa: E402

TOOL = HERE / "blend_poly_profile.py"


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def put(self, name, text):
        p = self.dir / name
        p.write_bytes(text.encode("ascii"))
        return p


class Reader(Base):
    def test_engine_style_text(self):
        # what save_profile() writes, with CRLF, trailing blanks and a last empty line, all fine
        p = self.put("a.txt", "0 1 5\r\n0 2 7  \n40 3 2\n\n")
        self.assertEqual(bp.read_counts(p), {(0, 1): 5, (0, 2): 7, (40, 3): 2})

    def test_malformed(self):
        for text, what in (("0 1\n", "expected 'layer expert count'"), ("0 1 x\n", "three integers"),
                           ("0 1 2 3\n", "expected 'layer expert count'"), ("0 1 0\n", "count 0"),
                           ("0 1 -3\n", "count -3"), ("-1 1 3\n", "negative"), ("0 1 2\n0 1 3\n", "twice"),
                           ("0 1 2.5\n", "three integers")):
            p = self.put("bad.txt", text)
            with self.assertRaises(bp.ProfileError) as cm:
                bp.read_counts(p)
            self.assertIn(what, str(cm.exception), text)
            self.assertIn("bad.txt:", str(cm.exception))

    def test_bounds(self):
        p = self.put("a.txt", "0 1 5\n41 0 2\n0 300 4\n")
        with self.assertRaises(bp.ProfileError):
            bp.read_counts(p, n_layers=41, n_expert=256)
        self.assertEqual(bp.read_counts(p, n_layers=41, n_expert=256, filter_range=True), {(0, 1): 5})


class Delta(Base):
    def test_delta(self):
        out, short = bp.delta({(0, 1): 15, (0, 2): 7, (1, 0): 3}, {(0, 1): 10, (0, 2): 7})
        self.assertEqual((out, short), ({(0, 1): 5, (1, 0): 3}, 0))

    def test_negative_needs_clamp(self):
        with self.assertRaises(bp.ProfileError) as cm:
            bp.delta({(0, 1): 4}, {(0, 1): 10, (0, 2): 1})
        self.assertIn("--clamp", str(cm.exception))
        self.assertEqual(bp.delta({(0, 1): 4, (0, 3): 2}, {(0, 1): 10}, clamp=True), ({(0, 3): 2}, 1))

    def test_cli_filters_both_inputs_as_the_engine_does(self):
        # the engine dropped the out-of-range pair of START when it read it, so SAVED lacks it: not a shortfall
        start = self.put("start.txt", "0 1 10\n99 0 50\n")
        saved = self.put("saved.txt", "0 1 14\n0 2 3\n")
        out = self.dir / "work.txt"
        r = run("delta", saved, start, "--out", out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--clamp", r.stderr)
        self.assertFalse(out.exists())
        r = run("delta", saved, start, "--out", out, "--n-layers", "41", "--n-expert", "256")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(out.read_text(), "0 1 4\n0 2 3\n")


class Blend(Base):
    def test_each_input_counts_by_its_weight_not_its_size(self):
        base = {(0, 0): 9000, (0, 1): 1000}           # long-run counts
        work = {(0, 1): 30, (1, 5): 10}               # a short Linger run
        out = bp.blend([(base, 1.0), (work, 1.0)])
        # scores: (0,0) 0.45, (0,1) 0.05 + 0.375, (1,5) 0.125; total = the base's 10000
        self.assertEqual(out, {(0, 0): 4500, (0, 1): 4250, (1, 5): 1250})
        out = bp.blend([(base, 0.6), (work, 0.4)])
        self.assertEqual(out, {(0, 0): 5400, (0, 1): 3600, (1, 5): 1000})
        self.assertEqual(bp.blend([(base, 3.0), (work, 2.0)]), out)   # only the weights' ratio counts

    def test_total_and_floor(self):
        base = {(0, 0): 999_999, (0, 1): 1}
        out = bp.blend([(base, 1.0)], total=100)
        self.assertEqual(out, {(0, 0): 100, (0, 1): 1})   # a counted pair keeps at least 1
        self.assertEqual(bp.blend([({(0, 0): 3, (0, 1): 1}, 1.0)], total=8), {(0, 0): 6, (0, 1): 2})

    def test_errors(self):
        for w in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(bp.ProfileError):
                bp.blend([({(0, 0): 1}, w)])
        with self.assertRaises(bp.ProfileError):
            bp.blend([({}, 1.0)])
        with self.assertRaises(bp.ProfileError):
            bp.blend([({(0, 0): 1}, 1.0)], total=0)
        with self.assertRaises(bp.ProfileError):
            bp.blend([])

    def test_weights_parse(self):
        self.assertEqual(bp.parse_weighted("a.txt:0.4"), ("a.txt", 0.4))
        self.assertEqual(bp.parse_weighted("a.txt"), ("a.txt", 1.0))
        self.assertEqual(bp.parse_weighted("C:\\p\\a.txt"), ("C:\\p\\a.txt", 1.0))
        self.assertEqual(bp.parse_weighted("C:\\p\\a.txt:2"), ("C:\\p\\a.txt", 2.0))


class Cli(Base):
    def test_round_trip_and_determinism(self):
        base = self.put("base.txt", "1 3 600\r\n0 2 300\n0 0 100\n")
        work = self.put("work.txt", "0 0 4\n2 1 1\n")
        a, b = self.dir / "a.txt", self.dir / "b.txt"
        for out in (a, b):
            r = run("blend", f"{base}:0.75", f"{work}:0.25", "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        text = a.read_text()
        self.assertEqual(text, "0 0 275\n0 2 225\n1 3 450\n2 1 50\n")   # layer, then expert order; LF
        self.assertEqual(sum(bp.read_counts(a).values()), 1000)           # the base's total
        self.assertEqual([p for p in os.listdir(self.dir) if p.endswith(".tmp")], [])

    def test_total_option(self):
        base = self.put("base.txt", "0 0 3\n0 1 1\n")
        out = self.dir / "o.txt"
        self.assertEqual(run("blend", base, "--out", out, "--total", "8").returncode, 0)
        self.assertEqual(out.read_text(), "0 0 6\n0 1 2\n")
        r = run("blend", base, "--out", out, "--total", "lots")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--total", r.stderr)

    def test_refuses_to_overwrite_an_input(self):
        base = self.put("base.txt", "0 0 3\n")
        work = self.put("work.txt", "0 1 3\n")
        r = run("blend", base, work, "--out", base)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--force", r.stderr)
        self.assertEqual(base.read_text(), "0 0 3\n")
        r = run("blend", base, f"{work}:1", "--out", base, "--force")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(base.read_text(), "0 0 2\n0 1 2\n")
        r = run("delta", work, base, "--out", work)
        self.assertNotEqual(r.returncode, 0)

    def test_bad_input_writes_nothing(self):
        base = self.put("base.txt", "0 0 3\n0 0 4\n")
        out = self.dir / "o.txt"
        r = run("blend", base, "--out", out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("twice", r.stderr)
        self.assertFalse(out.exists())
        r_miss = run("blend", self.dir / "missing.txt", "--out", out)
        self.assertNotEqual(r_miss.returncode, 0)
        self.assertIn("blend_poly_profile:", r_miss.stderr)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
