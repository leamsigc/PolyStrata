"""Unit tests for Feature 3: persistent shared-prefix cache plumbing, validation, and ConvCacheLog observability."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import (
    ByteTokenizer,
    ConvCacheLog,
    MockEngine,
    Service,
    engine_args,
    main as server_main,
    model_settings,
)

ROOT = Path(__file__).resolve().parent.parent


class SharedPrefixPersistTests(unittest.TestCase):
    def test_engine_args_default_and_forwarding(self):
        base = {"exe": "strata-poly", "args": ["--model", "m.gguf"]}
        # Default path without opt-in flags is byte-identical.
        self.assertEqual(engine_args(base), ["--model", "m.gguf"])
        self.assertEqual(engine_args({**base, "shared_prefix_mib": 0}), ["--model", "m.gguf"])

        # RAM/Spill-only opt-in.
        self.assertEqual(
            engine_args({**base, "shared_prefix_mib": 256}),
            ["--model", "m.gguf", "--shared-prefix-mib", "256"],
        )

        # Full persistent opt-in resolves shared_prefix_dir to an absolute path.
        with tempfile.TemporaryDirectory() as d:
            rel = os.path.relpath(d)
            got = engine_args({**base, "shared_prefix_mib": 512, "shared_prefix_dir": rel})
            self.assertEqual(
                got,
                ["--model", "m.gguf", "--shared-prefix-mib", "512", "--shared-prefix-dir", os.path.abspath(rel)],
            )

            # Respects explicit --shared-prefix-mib already in cfg["args"] without duplicating it.
            with_arg = {"exe": "strata-poly", "args": ["--model", "m.gguf", "--shared-prefix-mib", "128"],
                        "shared_prefix_dir": d}
            self.assertEqual(
                engine_args(with_arg),
                ["--model", "m.gguf", "--shared-prefix-mib", "128", "--shared-prefix-dir", os.path.abspath(d)],
            )

            # Does not duplicate --shared-prefix-dir when already present in args.
            both_in_args = {
                "exe": "strata-poly",
                "args": ["--model", "m.gguf", "--shared-prefix-mib", "128", "--shared-prefix-dir", d],
                "shared_prefix_mib": 128,
                "shared_prefix_dir": d,
            }
            self.assertEqual(
                engine_args(both_in_args),
                ["--model", "m.gguf", "--shared-prefix-mib", "128", "--shared-prefix-dir", os.path.abspath(d)],
            )

            # Top-level config / CLI overrides replace pre-existing flags inside cfg["args"].
            d_new = os.path.join(d, "override_dir")
            override_mib_zero = {
                "exe": "strata-poly",
                "args": ["--model", "m.gguf", "--shared-prefix-mib", "256"],
                "shared_prefix_mib": 0,
            }
            self.assertEqual(engine_args(override_mib_zero), ["--model", "m.gguf"])

            override_both = {
                "exe": "strata-poly",
                "args": ["--model", "m.gguf", "--shared-prefix-mib", "256", "--shared-prefix-dir", d],
                "shared_prefix_mib": 512,
                "shared_prefix_dir": d_new,
            }
            self.assertEqual(
                engine_args(override_both),
                ["--model", "m.gguf", "--shared-prefix-mib", "512", "--shared-prefix-dir", os.path.abspath(d_new)],
            )

            # Explicitly clearing shared_prefix_dir="" strips --shared-prefix-dir from cfg["args"].
            clear_dir = {
                "exe": "strata-poly",
                "args": ["--model", "m.gguf", "--shared-prefix-mib", "256", "--shared-prefix-dir", d],
                "shared_prefix_dir": "",
            }
            self.assertEqual(engine_args(clear_dir), ["--model", "m.gguf", "--shared-prefix-mib", "256"])

            # Non-poly engine does not receive strata-poly-only flags.
            non_poly = {"exe": "strata", "args": ["--model", "m.gguf"], "shared_prefix_mib": 256, "shared_prefix_dir": d}
            self.assertEqual(engine_args(non_poly), ["--model", "m.gguf"])

    def test_validation_rejects_dir_without_budget_and_bad_values(self):
        base = {"exe": "strata-poly", "args": ["--model", "m.gguf"]}
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "shared-prefix-mib"):
                engine_args({**base, "shared_prefix_dir": d})
            with self.assertRaisesRegex(ValueError, "shared-prefix-mib"):
                engine_args({**base, "shared_prefix_mib": 0, "shared_prefix_dir": d})
            with self.assertRaisesRegex(ValueError, "shared-prefix-mib"):
                engine_args({"exe": "strata-poly", "args": ["--model", "m.gguf", "--shared-prefix-dir", d]})
            # Explicit shared_prefix_mib=0 overrides an older --shared-prefix-mib in args and rejects dir.
            with self.assertRaisesRegex(ValueError, "shared-prefix-mib"):
                engine_args({
                    "exe": "strata-poly",
                    "args": ["--model", "m.gguf", "--shared-prefix-mib", "256"],
                    "shared_prefix_mib": 0,
                    "shared_prefix_dir": d,
                })
            with self.assertRaisesRegex(ValueError, "shared_prefix_mib"):
                model_settings({**base, "shared_prefix_dir": d})
            with self.assertRaisesRegex(ValueError, "shared_prefix_mib"):
                model_settings(base, overrides={"shared_prefix_dir": d})
            # args-only --shared-prefix-dir without --shared-prefix-mib must also fail in model_settings().
            with self.assertRaisesRegex(ValueError, "shared_prefix_mib"):
                model_settings({"exe": "strata-poly", "args": ["--model", "m.gguf", "--shared-prefix-dir", d]})
            # CLI override shared_prefix_mib=0 against args-only --shared-prefix-dir must fail in model_settings().
            with self.assertRaisesRegex(ValueError, "shared_prefix_mib"):
                model_settings(
                    {"exe": "strata-poly", "args": ["--model", "m.gguf", "--shared-prefix-mib", "256", "--shared-prefix-dir", d]},
                    overrides={"shared_prefix_mib": 0},
                )

        for bad_mib in (-1, True, "64"):
            with self.assertRaises(ValueError):
                engine_args({**base, "shared_prefix_mib": bad_mib})
            with self.assertRaises(ValueError):
                model_settings({**base, "shared_prefix_mib": bad_mib})
        for bad_dir in (123, "   "):
            with self.assertRaises(ValueError):
                engine_args({**base, "shared_prefix_mib": 64, "shared_prefix_dir": bad_dir})
            with self.assertRaises(ValueError):
                model_settings({**base, "shared_prefix_mib": 64, "shared_prefix_dir": bad_dir})

    def test_model_settings_and_cli_validation(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {"exe": "strata-poly", "args": ["--model", "m.gguf"], "shared_prefix_mib": 128, "shared_prefix_dir": d}
            st = model_settings(cfg)
            self.assertEqual(st["shared_prefix_mib"], 128)
            self.assertEqual(st["shared_prefix_dir"], os.path.abspath(d))

            # CLI overrides win over config.
            d2 = os.path.join(d, "sub")
            st2 = model_settings(cfg, overrides={"shared_prefix_mib": 512, "shared_prefix_dir": d2})
            self.assertEqual(st2["shared_prefix_mib"], 512)
            self.assertEqual(st2["shared_prefix_dir"], os.path.abspath(d2))

            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            svc.apply_settings(st2)
            self.assertEqual(svc.shared_prefix_mib, 512)
            self.assertEqual(svc.shared_prefix_dir, os.path.abspath(d2))

            # CLI rejects --shared-prefix-dir without --shared-prefix-mib > 0, negative mib, blank dir,
            # AND args-only --shared-prefix-dir in a config file (failing cleanly via ap.error before start_model).
            args_only_cfg = Path(d) / "args_only.json"
            args_only_cfg.write_text(json.dumps({
                "exe": "strata-poly",
                "args": ["--model", "m.gguf", "--shared-prefix-dir", d],
            }), encoding="utf-8")
            args_both_cfg = Path(d) / "args_both.json"
            args_both_cfg.write_text(json.dumps({
                "exe": "strata-poly",
                "args": ["--model", "m.gguf", "--shared-prefix-mib", "256", "--shared-prefix-dir", d],
            }), encoding="utf-8")
            for bad_argv, expect in (
                (["--engine", "mock", "--shared-prefix-dir", d], "--shared-prefix-mib"),
                (["--engine", "mock", "--shared-prefix-mib", "0", "--shared-prefix-dir", d], "--shared-prefix-mib"),
                (["--engine", "mock", "--shared-prefix-mib", "-1"], "0 or more"),
                (["--engine", "mock", "--shared-prefix-mib", "64", "--shared-prefix-dir", "   "], "non-empty"),
                (["--engine", "mock", "--config", str(args_only_cfg)], "--shared-prefix-mib"),
                (["--engine", "mock", "--config", str(args_both_cfg), "--shared-prefix-mib", "0"], "--shared-prefix-mib"),
            ):
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                    server_main(bad_argv)
                self.assertEqual(cm.exception.code, 2, (bad_argv, err.getvalue()))
                self.assertIn(expect, err.getvalue())

    def test_conv_cache_log_tracks_shared_prefix_events_without_disturbing_parked(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text("", encoding="utf-8")
            c = ConvCacheLog()
            st0 = c.poll(str(log), 0)
            self.assertEqual(st0["shared_prefix"]["captured"], 0)
            self.assertEqual(st0["shared_prefix"]["indexed"], 0)

            with log.open("a", encoding="utf-8") as f:
                f.write(
                    "strata-poly: shared prefix cache: indexed 2 persisted prefix(es) from /tmp/sp\n"
                    "strata-poly: shared prefix cache: loaded 512 tokens from disk (/tmp/sp/prefix-01.bin, 14 ms)\n"
                    "strata-poly: conversation cache: restored 512 tokens (shared prefix) in 15.0 ms; parked=0 bytes=0 evictions=0\n"
                    "strata-poly: shared prefix cache: captured 768 tokens (42 MiB); slots=3 bytes=84 MiB\n"
                    "strata-poly: shared prefix cache: saved 768 tokens to disk (prefix-02.bin, 42 MiB in 18 ms)\n"
                    "strata-poly: shared prefix cache: skipped disk save (prefix-03.bin): needs 42 MiB + 2048 MiB free floor, disk has 100 MiB\n"
                    "strata-poly: shared prefix cache: cleared 1 entries, dehydrated 2 disk-backed entries (84 MiB)\n"
                )

            st = c.poll(str(log), 0)
            sp = st["shared_prefix"]
            self.assertEqual(sp["indexed"], 2)
            self.assertEqual(sp["disk_loads"], 1)
            self.assertEqual(sp["captured"], 1)
            self.assertEqual(sp["disk_saves"], 1)
            self.assertEqual(sp["disk_skips"], 1)
            self.assertEqual(sp["cleared"], 1)
            self.assertEqual(sp["dehydrated"], 2)
            self.assertEqual(sp["slots"], 2)
            self.assertEqual(sp["bytes_mib"], 0)
            self.assertEqual(sp["last_event"], "dehydrated")
            self.assertEqual(sp["last_tokens"], 768)
            # Conversation cache restore line still observed normally.
            self.assertEqual(st["restores"], 1)
            self.assertEqual(st["last_tokens"], 512)

            # Returned dict is a copy.
            sp["disk_saves"] = 999
            again = c.poll(str(log), 0)
            self.assertEqual(again["shared_prefix"]["disk_saves"], 1)

            # New engine start offset resets counters cleanly.
            reset_st = c.poll(str(log), log.stat().st_size)
            self.assertEqual(reset_st["shared_prefix"]["disk_saves"], 0)
            self.assertEqual(reset_st["shared_prefix"]["indexed"], 0)

            # Service.metrics() exposes shared_prefix observability under conversation_cache.
            tok = ByteTokenizer()
            eng = MockEngine(tok, "ok", max_context=4096)
            eng.log_path, eng.log_start = str(log), 0
            svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            m = svc.metrics()
            self.assertEqual(m["conversation_cache"]["shared_prefix"]["disk_saves"], 1)
            self.assertEqual(m["conversation_cache"]["shared_prefix"]["disk_loads"], 1)


    def test_conv_cache_log_parses_both_spill_and_cow_captured_lines(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata_cow.log"
            log.write_text("", encoding="utf-8")
            c = ConvCacheLog()

            with log.open("a", encoding="utf-8") as f:
                f.write("strata-poly: shared prefix cache: captured 512 tokens (128 MiB); slots=1 bytes=128 MiB\n")
            st1 = c.poll(str(log), 0)["shared_prefix"]
            self.assertEqual(st1["captured"], 1)
            self.assertEqual(st1["slots"], 1)
            self.assertEqual(st1["bytes_mib"], 128)
            self.assertEqual(st1["last_event"], "captured")
            self.assertEqual(st1["last_tokens"], 512)

            with log.open("a", encoding="utf-8") as f:
                f.write("strata-poly: shared prefix cache: captured 1024 tokens (CoW, 0 MiB); slots=2 bytes=130 MiB\n")
            st2 = c.poll(str(log), 0)["shared_prefix"]
            self.assertEqual(st2["captured"], 2)
            self.assertEqual(st2["slots"], 2)
            self.assertEqual(st2["bytes_mib"], 130)
            self.assertEqual(st2["last_event"], "captured")
            self.assertEqual(st2["last_tokens"], 1024)


if __name__ == "__main__":
    unittest.main()
