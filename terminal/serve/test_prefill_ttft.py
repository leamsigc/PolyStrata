"""Tests for opt-in short-increment prefill TTFT flags (--prefill-cache-bias, --prefill-cache-bias-max,
--prefill-prefetch) in serve/server.py.

    python -m unittest terminal/serve/test_prefill_ttft.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from serve import server as S  # noqa: E402


class TestPrefillTtftForwarding(unittest.TestCase):
    def setUp(self):
        # Isolate prefill-TTFT flag forwarding from host-specific Windows Qwen4 WDDM/RAM reserve rules (#8413).
        p1 = mock.patch.object(S, "qwen4_with_windows_vram_rule", side_effect=lambda cfg, args, **kw: list(args))
        p2 = mock.patch.object(S, "qwen4_ram_floor_args", side_effect=lambda cfg, args, **kw: list(args))
        p1.start()
        p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)

    def _poly_cfg(self, **extra) -> dict:
        cfg = {
            "exe": "engine-poly/strata-poly",
            "arch": "qwen4exp",
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
            "args": ["--model", "qwen4.gguf", "--max-context", "32768"],
        }
        cfg.update(extra)
        return cfg

    def test_default_off_adds_no_flags(self):
        base = self._poly_cfg()
        args = S.engine_args(base, announce=False)
        self.assertEqual(args, ["--model", "qwen4.gguf", "--max-context", "32768"])

        # Explicit 0 / False / None also remain off — including when prefill_cache_bias_max is also set!
        for extra in (
            {"prefill_cache_bias": 0, "prefill_prefetch": False},
            {"prefill_cache_bias": 0.0, "prefill_cache_bias_max": None, "prefill_prefetch": None},
            {"prefill_cache_bias": 0, "prefill_cache_bias_max": 0},
            {"prefill_cache_bias": 0, "prefill_cache_bias_max": 256},
            {"prefill_cache_bias_max": 128},
        ):
            self.assertEqual(S.engine_args(self._poly_cfg(**extra), announce=False), args, extra)

        # When --prefill-cache-bias is already in args, valid prefill_cache_bias_max from cfg IS emitted
        with_arg_bias = self._poly_cfg(
            args=["--model", "qwen4.gguf", "--prefill-cache-bias", "0.5"],
            prefill_cache_bias_max=128,
        )
        self.assertEqual(
            S.engine_args(with_arg_bias, announce=False),
            ["--model", "qwen4.gguf", "--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "128"],
        )

    def test_opt_in_config_forwarding(self):
        cfg = self._poly_cfg(
            prefill_cache_bias=0.75,
            prefill_cache_bias_max=192,
            prefill_prefetch=True,
        )
        args = S.engine_args(cfg, announce=False)
        self.assertEqual(
            args,
            [
                "--model", "qwen4.gguf", "--max-context", "32768",
                "--prefill-cache-bias", "0.75",
                "--prefill-cache-bias-max", "192",
                "--prefill-prefetch",
            ],
        )

    def test_does_not_duplicate_explicit_args(self):
        cfg = self._poly_cfg(
            args=[
                "--model", "qwen4.gguf",
                "--prefill-cache-bias", "1.2",
                "--prefill-cache-bias-max", "128",
                "--prefill-prefetch",
            ],
            prefill_cache_bias=0.5,
            prefill_cache_bias_max=256,
            prefill_prefetch=True,
        )
        args = S.engine_args(cfg, announce=False)
        self.assertEqual(args.count("--prefill-cache-bias"), 1)
        self.assertEqual(args[args.index("--prefill-cache-bias") + 1], "1.2")
        self.assertEqual(args.count("--prefill-cache-bias-max"), 1)
        self.assertEqual(args[args.index("--prefill-cache-bias-max") + 1], "128")
        self.assertEqual(args.count("--prefill-prefetch"), 1)

    def test_non_poly_engine_ignores_prefill_ttft_config(self):
        cfg = {
            "exe": "engine/strata",
            "model_name": "qwen3.8-flash-next",
            "args": ["--model", "flash.gguf", "--max-context", "8192"],
            "prefill_cache_bias": 0.75,
            "prefill_cache_bias_max": 256,
            "prefill_prefetch": True,
        }
        args = S.engine_args(cfg, announce=False)
        self.assertNotIn("--prefill-cache-bias", args)
        self.assertNotIn("--prefill-cache-bias-max", args)
        self.assertNotIn("--prefill-prefetch", args)

    def test_ignores_bool_and_non_finite_config_values(self):
        for bad in (True, False, float("nan"), float("inf"), -1.0, 16.5, "0.5"):
            out = S.poly_prefill_ttft_args({"prefill_cache_bias": bad}, [])
            self.assertEqual(out, [], f"unexpected output for prefill_cache_bias={bad!r}")
        for bad_max in (True, False, "256", 256.5, -1, 16, 31, 1048577):
            out = S.poly_prefill_ttft_args({"prefill_cache_bias": 0.5, "prefill_cache_bias_max": bad_max}, [])
            self.assertEqual(out, ["--prefill-cache-bias", "0.5"], f"unexpected output for prefill_cache_bias_max={bad_max!r}")
        for ok_max in (0, 32, 4096, 1048576):
            out = S.poly_prefill_ttft_args({"prefill_cache_bias": 0.5, "prefill_cache_bias_max": ok_max}, [])
            self.assertEqual(out, ["--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", str(ok_max)])

    def test_info_line_parses_prefill_ttft_fields(self):
        stub = (
            "import sys\n"
            "print('INFO context=8192 prefill_cache_bias=0.75 prefill_cache_bias_max=192 prefill_prefetch=1 engine=dev', flush=True)\n"
            "print('READY 8192 stop', flush=True)\n"
            "for line in sys.stdin:\n"
            "    if line.strip() == 'QUIT': break\n"
        )
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "stub.py"
            script.write_text(stub, encoding="utf-8")
            real_popen = S.subprocess.Popen
            with mock.patch.object(
                S.subprocess,
                "Popen",
                lambda cmd, **kw: real_popen([sys.executable, "-u", str(script)], **kw),
            ):
                se = S.StrataEngine("strata-poly", [])
            try:
                self.assertEqual(se.info.get("prefill_cache_bias"), "0.75")
                self.assertEqual(se.info.get("prefill_cache_bias_max"), 192)
                self.assertEqual(se.info.get("prefill_prefetch"), 1)
            finally:
                se.close()

    def test_cli_validation_rejects_out_of_range(self):
        for bad_argv in (
            ["--engine", "mock", "--prefill-cache-bias", "-0.1"],
            ["--engine", "mock", "--prefill-cache-bias", "16.5"],
            ["--engine", "mock", "--prefill-cache-bias", "nan"],
            ["--engine", "mock", "--prefill-cache-bias-max", "-1"],
            ["--engine", "mock", "--prefill-cache-bias-max", "16"],
            ["--engine", "mock", "--prefill-cache-bias-max", "31"],
            ["--engine", "mock", "--prefill-cache-bias-max", "1048577"],
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
                S.main(bad_argv)
            self.assertEqual(ctx.exception.code, 2, f"argv={bad_argv!r} stderr={stderr.getvalue()!r}")

    def test_cli_forwards_overrides_to_engine_args(self):
        captured: list[dict] = []

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "strata-qwen4.json"
            cfg_path.write_text(json.dumps(self._poly_cfg()), encoding="utf-8")
            tok_dir = Path(td) / "tok"
            tok_dir.mkdir()
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")

            def fake_start_model(cfg, tok, lazy):
                captured.append(dict(cfg))
                raise RuntimeError("stop-after-capture")

            with mock.patch.object(S, "start_model", side_effect=fake_start_model), \
                 mock.patch.object(S, "load_tokenizer", return_value=S.ByteTokenizer()), \
                 mock.patch.object(S, "Server", side_effect=lambda *a, **kw: mock.MagicMock()), \
                 mock.patch.object(S, "lifeline") as _life:
                with self.assertRaisesRegex(RuntimeError, "stop-after-capture"):
                    S.main([
                        "--engine", "strata",
                        "--config", str(cfg_path),
                        "--tokenizer", str(tok_dir),
                        "--prefill-cache-bias", "0.8",
                        "--prefill-cache-bias-max", "160",
                        "--prefill-prefetch",
                    ])

        self.assertEqual(len(captured), 1)
        args = S.engine_args(captured[0], announce=False)
        self.assertIn("--prefill-cache-bias", args)
        self.assertEqual(args[args.index("--prefill-cache-bias") + 1], "0.8")
        self.assertIn("--prefill-cache-bias-max", args)
        self.assertEqual(args[args.index("--prefill-cache-bias-max") + 1], "160")
        self.assertIn("--prefill-prefetch", args)

    def test_cli_zero_and_override_strip_existing_cfg_args(self):
        with tempfile.TemporaryDirectory() as td:
            base_cfg = self._poly_cfg(
                args=[
                    "--model", "qwen4.gguf",
                    "--prefill-cache-bias", "1.0",
                    "--prefill-cache-bias-max", "128",
                ],
                prefill_cache_bias=1.0,
                prefill_cache_bias_max=128,
            )
            cfg_path = Path(td) / "strata-qwen4.json"
            cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")
            tok_dir = Path(td) / "tok"
            tok_dir.mkdir()
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")

            def capture_for(extra_cli: list[str]) -> list[str]:
                captured: list[dict] = []

                def fake_start_model(cfg, tok, lazy):
                    captured.append(dict(cfg))
                    raise RuntimeError("stop-after-capture")

                with mock.patch.object(S, "start_model", side_effect=fake_start_model), \
                     mock.patch.object(S, "load_tokenizer", return_value=S.ByteTokenizer()), \
                     mock.patch.object(S, "Server", side_effect=lambda *a, **kw: mock.MagicMock()), \
                     mock.patch.object(S, "lifeline"):
                    with self.assertRaisesRegex(RuntimeError, "stop-after-capture"):
                        S.main([
                            "--engine", "strata",
                            "--config", str(cfg_path),
                            "--tokenizer", str(tok_dir),
                            *extra_cli,
                        ])
                self.assertEqual(len(captured), 1)
                return S.engine_args(captured[0], announce=False)

            # CLI --prefill-cache-bias 0 disables and strips BOTH flags from cfg["args"]
            off_args = capture_for(["--prefill-cache-bias", "0"])
            self.assertEqual(off_args, ["--model", "qwen4.gguf"])

            # CLI --prefill-cache-bias 0.5 --prefill-cache-bias-max 192 overrides cfg["args"] cleanly
            over_args = capture_for(["--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "192"])
            self.assertEqual(over_args.count("--prefill-cache-bias"), 1)
            self.assertEqual(over_args[over_args.index("--prefill-cache-bias") + 1], "0.5")
            self.assertEqual(over_args.count("--prefill-cache-bias-max"), 1)
            self.assertEqual(over_args[over_args.index("--prefill-cache-bias-max") + 1], "192")


if __name__ == "__main__":
    unittest.main()
