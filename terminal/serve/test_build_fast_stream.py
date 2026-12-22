"""build_fast_stream.py: a missing compiler, missing headers or a failed compile never fail the launcher."""
from __future__ import annotations

import pathlib
import sys
import unittest
from unittest import mock

TERMINAL_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import build_fast_stream as bfs  # noqa: E402


class BuildFastStreamBestEffort(unittest.TestCase):
    def test_no_compiler_falls_back(self):
        with mock.patch.object(bfs, "_find_compiler", return_value=None):
            ok, msg = bfs.build_fast_stream(force=True, quiet=True)
            self.assertFalse(ok)
            self.assertIn("pure-Python fallback", msg)
            self.assertEqual(bfs.main(["--force", "--best-effort", "--quiet"]), 0)

    @unittest.skipIf(sys.platform == "win32", "no automatic build on Windows")
    def test_no_headers_falls_back(self):
        with mock.patch.object(bfs, "_find_compiler", return_value="/usr/bin/cc"), \
                mock.patch.object(bfs, "_python_includes", return_value=[]):
            ok, msg = bfs.build_fast_stream(force=True, quiet=True)
            self.assertFalse(ok)
            self.assertEqual(bfs.main(["--force", "--best-effort", "--quiet"]), 0)

    @unittest.skipIf(sys.platform == "win32", "no automatic build on Windows")
    def test_failed_compile_is_best_effort(self):
        failed = mock.Mock(returncode=1, stderr="boom", stdout="")
        with mock.patch.object(bfs, "_find_compiler", return_value="/usr/bin/cc"), \
                mock.patch.object(bfs, "_python_includes", return_value=["/nonexistent"]), \
                mock.patch.object(bfs.subprocess, "run", return_value=failed):
            ok, msg = bfs.build_fast_stream(force=True, quiet=True)
            self.assertFalse(ok)
            self.assertIn("compile failed", msg)
            self.assertEqual(bfs.main(["--force", "--best-effort", "--quiet"]), 0)


if __name__ == "__main__":
    unittest.main()
