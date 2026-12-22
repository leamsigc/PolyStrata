"""Focused tests for Qwen4 / Linger server defaults, thinking-budget safety guard,
Apple Silicon <= 24 GiB metal_poly_setup presets, and the portable run-qwen4.sh launcher.

    python -m pytest terminal/tests/terminal/test_qwen4_linger_opt.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import server as S  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    DegenerateLoopGuard,
    MockEngine,
    Service,
    StrataEngine,
    effective_effort_position,
    effort_end_args,
    model_settings,
    resolve_effort_end,
    serve,
)
from tools import metal_poly_setup as P  # noqa: E402
from tools import test_setup_mac as H  # noqa: E402

QWEN4_TPL = TERMINAL / "serve" / "fixtures" / "qwen4_template.jinja"
RUN_QWEN4_SH = TERMINAL / "tools" / "run-qwen4.sh"


class _SysTok:
    def __init__(self, pre: str = ""):
        self.pre = pre

    def encode(self, text, parse_special=False):
        return [8678] if text == "system" else [1, 2]


class _ThinkingEngine(MockEngine):
    """Produces a long <think> stream on pass 1 and a final answer once the wrap-up closes thinking."""

    THOUGHT = "step-by-step reasoning " * 120
    ANSWER = "Final concise answer."

    def __init__(self, tok):
        super().__init__(tok, "", max_context=32768)
        self.prompts: list[list[int]] = []

    def generate(self, prompt, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(prompt))
        prompt_text = self.tok.decode(prompt)
        if prompt_text.endswith("<think></think>"):
            reply = self.ANSWER
        elif "</think>" in prompt_text.split("<|im_start|>assistant\n")[-1]:
            reply = self.ANSWER
        else:
            reply = self.THOUGHT + "</think>" + self.ANSWER
        ids = self.tok.encode(reply, parse_special=True)
        for t in ids[:max_new]:
            if cancel.is_set():
                break
            yield t


class TestQwen4EffortPositionStart(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate(QWEN4_TPL)
        self.svc = Service(MockEngine(self.tok, "ok", max_context=32768), self.tok, self.tpl,
                           model_name="qwen4-35b-a3b")

    def test_effective_effort_position_defaults_and_overrides(self):
        # Default is "start" everywhere, regardless of arch or KV caching flags (#913)
        self.assertEqual(effective_effort_position({}), "start")
        self.assertEqual(effective_effort_position({"arch": "qwen4exp"}), "start")
        self.assertEqual(effective_effort_position({"shared_prefix_mib": 512}), "start")
        self.assertEqual(effective_effort_position({"args": ["--shared-prefix-mib", "512"]}), "start")
        self.assertEqual(effective_effort_position({"args": ["--conversation-cache-mib", "1024"]}), "start")
        self.assertEqual(effective_effort_position({"args": ["--conversation-cache-mib", "auto"]}), "start")
        self.assertEqual(effective_effort_position({"args": ["--conversation-cache-mib", "0"]}), "start")
        # Qwen3.8-Flash-Next shares GGUF arch "qwen4exp" on upstream `strata` and keeps #458 opt-in "end"
        self.assertEqual(effective_effort_position({"arch": "qwen4exp", "effort_position": "end"}), "end")
        self.assertEqual(
            effective_effort_position({"exe": "/opt/bin/strata", "arch": "qwen4exp", "effort_position": "end"}),
            "end",
        )
        # Legacy Qwen4 configs on strata-poly (including case variants and arch-omitted hints) resolve to "start"
        self.assertEqual(
            effective_effort_position({
                "exe": "/opt/bin/strata-poly",
                "arch": "qwen4exp",
                "shared_prefix_mib": 512,
                "args": ["--conversation-cache-mib", "1024"],
                "effort_position": "end",
            }),
            "start",
        )
        self.assertEqual(
            effective_effort_position({
                "exe": "/opt/bin/strata-poly",
                "arch": "Qwen4Exp",
                "effort_position": "end",
            }),
            "start",
        )
        self.assertEqual(
            effective_effort_position({"effort_position": "end"}, tok=_SysTok(pre="qwen4")),
            "start",
        )
        self.assertEqual(
            effective_effort_position({
                "exe": "/opt/bin/strata-poly",
                "model_name": "qwen4-35b-a3b",
                "effort_position": "end",
            }),
            "start",
        )
        self.assertEqual(
            effective_effort_position({
                "exe": "/opt/bin/strata-poly",
                "args": ["--model", "/models/Qwen4-35B-A3B.gguf"],
                "effort_position": "end",
            }),
            "start",
        )
        self.assertEqual(effective_effort_position({"arch": "qwen4exp", "effort_position": "start"}), "start")
        # Upstream #458 opt-in "effort_position": "end" remains intact for non-Qwen4 configs
        self.assertEqual(effective_effort_position({"effort_position": "end"}), "end")
        self.assertEqual(effective_effort_position({"effort_position": "start"}), "start")
        with self.assertRaises(ValueError):
            effective_effort_position({"effort_position": "middle"})
        with self.assertRaises(ValueError):
            effective_effort_position({"exe": "/opt/bin/strata-poly", "arch": "qwen4exp", "effort_position": "middle"})

    def test_resolve_effort_end_ignores_qwen4_and_preserves_non_qwen4(self):
        q4_poly = {
            "exe": "/opt/bin/strata-poly",
            "arch": "qwen4exp",
            "args": ["--model", "qwen4.gguf", "--conversation-cache-mib", "1024"],
        }
        # Qwen4 default never enables effort_end or passes --tail-role-token
        self.assertIsNone(effort_end_args(q4_poly, "/opt/bin/strata-poly", _SysTok()))
        out_default = io.StringIO()
        with contextlib.redirect_stdout(out_default):
            enabled, cli = resolve_effort_end(q4_poly, "/opt/bin/strata-poly", _SysTok())
        self.assertFalse(enabled)
        self.assertIsNone(cli)
        self.assertEqual(out_default.getvalue(), "")

        # Legacy Qwen4 JSON with explicit "effort_position": "end" resolves to (False, None) and logs notice
        legacy_end = {**q4_poly, "effort_position": "end"}
        self.assertIsNone(effort_end_args(legacy_end, "/opt/bin/strata-poly", _SysTok()))
        out_legacy = io.StringIO()
        with contextlib.redirect_stdout(out_legacy):
            enabled_leg, cli_leg = resolve_effort_end(legacy_end, "/opt/bin/strata-poly", _SysTok(), announce=True)
        self.assertFalse(enabled_leg)
        self.assertIsNone(cli_leg)
        self.assertIn('[strata] effort_position "end" is ignored for Qwen4 (using "start", #913)',
                      out_legacy.getvalue())
        self.assertNotIn("effort_position end:", out_legacy.getvalue())

        # announce=False suppresses the startup notice
        out_quiet = io.StringIO()
        with contextlib.redirect_stdout(out_quiet):
            self.assertEqual(resolve_effort_end(legacy_end, "/opt/bin/strata-poly", _SysTok(), announce=False),
                             (False, None))
        self.assertEqual(out_quiet.getvalue(), "")

        # Legacy arch-omitted Qwen4 configs: detected via tok.pre=="qwen4", model_name, or --model arg
        for label, cfg_legacy, tok_legacy in (
            ("tok_pre_qwen4", {"exe": "/opt/bin/strata-poly", "effort_position": "end"}, _SysTok(pre="qwen4")),
            ("model_name_hint", {"exe": "/opt/bin/strata-poly", "model_name": "qwen4-35b-a3b",
                                 "effort_position": "end"}, _SysTok()),
            ("args_model_hint", {"exe": "/opt/bin/strata-poly", "args": ["--model", "/m/Qwen4-35B-A3B.gguf"],
                                 "effort_position": "end"}, _SysTok()),
        ):
            with self.subTest(legacy_case=label):
                out_case = io.StringIO()
                with contextlib.redirect_stdout(out_case):
                    res = resolve_effort_end(cfg_legacy, "/opt/bin/strata-poly", tok_legacy, announce=True)
                self.assertEqual(res, (False, None))
                self.assertIn('[strata] effort_position "end" is ignored for Qwen4 (using "start", #913)',
                              out_case.getvalue())
                self.assertNotIn("effort_position end:", out_case.getvalue())

        # Explicit effort_position="start" is silent and disabled
        explicit_start = {**q4_poly, "effort_position": "start"}
        self.assertEqual(resolve_effort_end(explicit_start, "/opt/bin/strata-poly", _SysTok(), announce=True),
                         (False, None))

        # Non-Qwen4 strata-poly config with explicit "end" still enables effort_end without CLI flag
        q36_poly = {
            "exe": "/opt/bin/strata-poly",
            "arch": "qwen35moe",
            "model_name": "qwen3.6-35b-a3b",
            "effort_position": "end",
        }
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(resolve_effort_end(q36_poly, "/opt/bin/strata-poly", _SysTok(pre="qwen35")),
                             (True, None))

        # Upstream Strata engine (including Qwen3.8-Flash-Next with arch=="qwen4exp") keeps #458 opt-in "end"
        with tempfile.TemporaryDirectory() as td:
            eng_bin = Path(td) / "strata"
            eng_bin.write_bytes(b"\x7fELF ... --tail-role-token ... --serve ...")
            for cfg_end in (
                {"effort_position": "end"},
                {"arch": "qwen4exp", "effort_position": "end"},
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    enabled_s, cli_s = resolve_effort_end(cfg_end, str(eng_bin), _SysTok(pre="qwen35"))
                self.assertTrue(enabled_s, cfg_end)
                self.assertEqual(cli_s, ["--tail-role-token", "8678"], cfg_end)
            # Without explicit "end", arch="qwen4exp" and caching flags stay "start"
            self.assertEqual(resolve_effort_end({"arch": "qwen4exp"}, str(eng_bin), _SysTok(), announce=False),
                             (False, None))
            self.assertEqual(resolve_effort_end({"shared_prefix_mib": 512}, str(eng_bin), _SysTok(), announce=False),
                             (False, None))
            # If tok.pre == "qwen4", even a non-poly exe resolves to (False, None)
            out_q4tok = io.StringIO()
            with contextlib.redirect_stdout(out_q4tok):
                self.assertEqual(
                    resolve_effort_end({"arch": "qwen4exp", "effort_position": "end"}, str(eng_bin),
                                       _SysTok(pre="qwen4")),
                    (False, None),
                )
            self.assertIn('[strata] effort_position "end" is ignored for Qwen4 (using "start", #913)',
                          out_q4tok.getvalue())

    def test_qwen4_always_uses_native_start_header_even_when_effort_end_forced(self):
        long_sys = "You are Linger local agent. " + ("Policy rule alpha beta gamma. " * 40)
        tools = [{
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }]
        msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "hi"},
        ]
        cases = (
            ("omit", {}, "high", "<think>"),
            ("high", {"reasoning_effort": "high"}, "high", "<think>"),
            ("medium", {"reasoning_effort": "medium"}, "high", "<think>"),
            ("low", {"reasoning_effort": "low"}, "low", "<think>"),
            ("xhigh", {"reasoning_effort": "xhigh"}, "xhigh", "<think>"),
            ("none", {"reasoning_effort": "none"}, "off", "<think></think>"),
            ("off", {"enable_thinking": False}, "off", "<think></think>"),
        )

        # Baseline with effort_end=False
        self.svc.effort_end = False
        base_prompts = {label: self.svc.render_prompt(msgs, tools, kw) for label, kw, _, _ in cases}
        base_encoded = {label: self.svc.encode_prompt(msgs, tools, kw) for label, kw, _, _ in cases}

        # Forcing effort_end=True (and re-running _read_tokenizer) must be a complete no-op on Qwen4
        self.svc.effort_end = True
        self.assertEqual(self.svc.effective_effort_position(), "start")
        self.assertEqual(self.svc._effort_tail_ids, ())
        self.assertEqual(self.svc.engine.effort_tail_ids, ())
        self.svc._read_tokenizer(self.tok)
        self.assertEqual(self.svc._effort_tail_ids, ())
        self.assertEqual(self.svc.engine.effort_tail_ids, ())

        # Verify switch_model order (effort_end=True before _read_tokenizer) also keeps effort_tail_ids empty
        eng2 = MockEngine(self.tok, "ok", max_context=32768)
        svc2 = Service(eng2, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        svc2.qwen4 = False
        svc2.effort_end = True
        self.assertTrue(eng2.effort_tail_ids)
        svc2._read_tokenizer(self.tok)
        self.assertTrue(svc2.qwen4)
        self.assertEqual(svc2._effort_tail_ids, ())
        self.assertEqual(eng2.effort_tail_ids, ())

        prompts = {}
        for label, kw, want_level, want_gen in cases:
            prompt = self.svc.render_prompt(msgs, tools, kw)
            prompts[label] = prompt
            self.assertEqual(prompt, base_prompts[label], f"effort_end=True altered Qwen4 prompt for {label}")
            self.assertEqual(self.svc.encode_prompt(msgs, tools, kw), base_encoded[label], label)
            self.assertTrue(
                prompt.startswith(f"<|im_start|>system\nReasoning effort is set to {want_level}.\n\n# Tools\n"),
                f"{label}: {prompt[:140]!r}",
            )
            self.assertTrue(
                prompt.endswith(f"<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n{want_gen}"),
                f"{label}: {prompt[-140:]!r}",
            )
            after_user = prompt.split("<|im_start|>user\n", 1)[1]
            self.assertNotIn("<|im_start|>system\nReasoning effort is set to", after_user, label)
            self.assertNotIn("Keep your thinking brief", prompt, label)
            self.assertNotIn("Please think carefully", prompt, label)

        self.assertEqual(prompts["omit"], prompts["high"])
        self.assertEqual(prompts["omit"], prompts["medium"])
        self.assertEqual(prompts["none"], prompts["off"])

    def test_qwen4_same_effort_prefix_and_multiturn_alignment(self):
        self.svc.effort_end = True
        eng = StrataEngine("strata-poly", [], lazy=True)
        eng.turn_ids = self.svc.turn_ids
        eng.effort_tail_ids = self.svc.engine.effort_tail_ids
        self.assertEqual(eng.effort_tail_ids, ())

        long_sys = "You are Linger local agent. " + ("Policy rule alpha beta gamma. " * 40)
        tools = [{
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }]
        turn1 = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "hi"},
        ]
        turn2 = turn1 + [
            {"role": "assistant", "content": "Hello! How can I help?", "reasoning_content": "greet"},
            {"role": "user", "content": "Follow-up question."},
        ]
        marker_msgs = [{"role": "system", "content": long_sys[:80] + Service.PREFIX_END + long_sys[80:]}]

        effort_cases = (
            ("omit", {}, "high", "<think>"),
            ("low", {"reasoning_effort": "low"}, "low", "<think>"),
            ("high", {"reasoning_effort": "high"}, "high", "<think>"),
            ("xhigh", {"reasoning_effort": "xhigh"}, "xhigh", "<think>"),
            ("none", {"reasoning_effort": "none"}, "off", "<think></think>"),
        )

        # 1) Multi-turn with tools: same effort keeps exact system prefix, marker prefix, and turn_key checkpoint
        for label, kw, want_level, want_gen in effort_cases:
            with self.subTest(case="tools_multiturn", effort=label):
                ids1 = self.svc.encode_prompt(turn1, tools, kw)
                ids2 = self.svc.encode_prompt(turn2, tools, kw)
                sys_end1 = self.svc._system_turn_end(ids1)
                sys_end2 = self.svc._system_turn_end(ids2)
                self.assertIsNotNone(sys_end1)
                self.assertGreater(sys_end1, 256)
                self.assertEqual(sys_end2, sys_end1)
                self.assertEqual(ids1[:sys_end1], ids2[:sys_end1])
                self.assertTrue(self.tok.decode(ids1[sys_end1:]).startswith("<|im_start|>user\n"))

                head_ids = self.svc._head_prefix_ids(turn1[:1], tools, kw)
                self.assertEqual(head_ids, ids1[:sys_end1])
                hm_ids = self.svc._head_prefix_ids(marker_msgs, tools, kw)
                self.assertEqual(hm_ids, ids1[:len(hm_ids)])
                self.assertEqual(hm_ids, ids2[:len(hm_ids)])
                self.assertLess(len(hm_ids), sys_end1)

                at1 = int(eng.turn_key(ids1).split("=")[1])
                self.assertTrue(self.tok.decode(ids1[at1:]).startswith(f"<|im_start|>assistant\n{want_gen}"))
                self.assertEqual(ids2[:at1], ids1[:at1])

        # 2) Tool-less system + user
        sys_user = [
            {"role": "system", "content": "Be concise and accurate. " * 15},
            {"role": "user", "content": "What is 2 + 2?"},
        ]
        for label, kw, want_level, want_gen in effort_cases:
            with self.subTest(case="toolless_sys_user", effort=label):
                p = self.svc.render_prompt(sys_user, None, kw)
                self.assertTrue(
                    p.startswith(
                        f"<|im_start|>system\nReasoning effort is set to {want_level}.<|im_end|>\n"
                        f"<|im_start|>system\nBe concise and accurate."
                    ),
                    f"{label}: {p[:140]!r}",
                )
                self.assertTrue(p.endswith(f"<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n{want_gen}"))
                ids = self.svc.encode_prompt(sys_user, None, kw)
                sys_end = self.svc._system_turn_end(ids)
                self.assertIsNotNone(sys_end)
                self.assertTrue(self.tok.decode(ids[sys_end:]).startswith("<|im_start|>user\n"))
                self.assertEqual(self.svc._head_prefix_ids(sys_user[:1], None, kw), ids[:sys_end])
                at = int(eng.turn_key(ids).split("=")[1])
                self.assertTrue(self.tok.decode(ids[at:]).startswith("<|im_start|>assistant\n"))

        # 3) Tool-less user-only
        user_only = [{"role": "user", "content": "Just a quick question about prefix caching."}]
        u_marker = [{"role": "user", "content": "Just a quick " + Service.PREFIX_END + "question about prefix caching."}]
        for label, kw, want_level, want_gen in effort_cases:
            with self.subTest(case="toolless_user_only", effort=label):
                p = self.svc.render_prompt(user_only, None, kw)
                self.assertTrue(
                    p.startswith(
                        f"<|im_start|>system\nReasoning effort is set to {want_level}.<|im_end|>\n"
                        f"<|im_start|>user\nJust a quick"
                    ),
                    f"{label}: {p[:140]!r}",
                )
                self.assertTrue(
                    p.endswith(f"<|im_start|>user\nJust a quick question about prefix caching.<|im_end|>\n"
                               f"<|im_start|>assistant\n{want_gen}")
                )
                ids = self.svc.encode_prompt(user_only, None, kw)
                sys_end = self.svc._system_turn_end(ids)
                self.assertIsNotNone(sys_end)
                self.assertTrue(self.tok.decode(ids[sys_end:]).startswith("<|im_start|>user\n"))
                u_head = self.svc._head_prefix_ids(u_marker, None, kw)
                self.assertEqual(u_head, ids[:len(u_head)])
                at = int(eng.turn_key(ids).split("=")[1])
                self.assertTrue(self.tok.decode(ids[at:]).startswith("<|im_start|>assistant\n"))

        # 4) Tool-less system-only
        sys_only = [{"role": "system", "content": "Only system warmup prompt. " * 20}]
        for label, kw, want_level, want_gen in effort_cases:
            with self.subTest(case="toolless_sys_only", effort=label):
                p = self.svc.render_prompt(sys_only, None, kw)
                self.assertTrue(
                    p.startswith(
                        f"<|im_start|>system\nReasoning effort is set to {want_level}.<|im_end|>\n"
                        f"<|im_start|>system\nOnly system warmup prompt."
                    ),
                    f"{label}: {p[:140]!r}",
                )
                self.assertTrue(p.endswith(f"<|im_start|>assistant\n{want_gen}"))
                ids = self.svc.encode_prompt(sys_only, None, kw)
                s_end = self.svc._system_turn_end(ids)
                self.assertIsNotNone(s_end)
                self.assertTrue(self.tok.decode(ids[s_end:]).startswith("<|im_start|>assistant\n"))
                self.assertEqual(self.svc._head_prefix_ids(sys_only, None, kw), ids[:s_end])
                at = int(eng.turn_key(ids).split("=")[1])
                self.assertEqual(at, s_end)

    def test_qwen4_agp_false_and_user_system_literal_under_forced_effort_end(self):
        tools = [{
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }]
        msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hello"},
        ]

        # 1) add_generation_prompt=False keeps native Turn-0 header with no assistant turn, even if effort_end=True
        for effort_end in (False, True):
            self.svc.effort_end = effort_end
            for kw, want_level in (
                ({"add_generation_prompt": False}, "high"),
                ({"add_generation_prompt": False, "reasoning_effort": "low"}, "low"),
                ({"add_generation_prompt": False, "reasoning_effort": "high"}, "high"),
                ({"add_generation_prompt": False, "reasoning_effort": "xhigh"}, "xhigh"),
                ({"add_generation_prompt": False, "reasoning_effort": "none"}, "off"),
                ({"add_generation_prompt": False, "enable_thinking": False}, "off"),
            ):
                hist = self.svc.render_prompt(msgs, tools, kw)
                self.assertTrue(
                    hist.startswith(f"<|im_start|>system\nReasoning effort is set to {want_level}.\n\n# Tools\n"),
                    (effort_end, kw),
                )
                self.assertNotIn("<|im_start|>assistant", hist, (effort_end, kw))
                self.assertTrue(hist.endswith("<|im_start|>user\nhello<|im_end|>\n"), (effort_end, kw))

            hist_notools = self.svc.render_prompt(msgs, None, {"add_generation_prompt": False, "reasoning_effort": "low"})
            self.assertEqual(
                hist_notools,
                "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
                "<|im_start|>system\nYou are helpful.<|im_end|>\n"
                "<|im_start|>user\nhello<|im_end|>\n",
            )

        # 2) A user system message containing "Reasoning effort is set to high." stays untouched alongside Turn-0 header
        self.svc.effort_end = True
        literal_msgs = [
            {"role": "system", "content": "Reasoning effort is set to high."},
            {"role": "user", "content": "hi"},
        ]
        p_lit_none = self.svc.render_prompt(literal_msgs, None, {"reasoning_effort": "none"})
        self.assertEqual(
            p_lit_none,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>",
        )
        p_lit_low = self.svc.render_prompt(literal_msgs, None, {"reasoning_effort": "low"})
        self.assertEqual(
            p_lit_low,
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think>",
        )
        p_lit_tools = self.svc.render_prompt(literal_msgs, tools, {"reasoning_effort": "none"})
        self.assertTrue(p_lit_tools.startswith("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n"))
        self.assertIn("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n", p_lit_tools)

    def test_qwen4_system_turn_end_few_shot_assistant_after_effort_like_system_msg(self):
        self.svc.effort_end = True
        tools = [{
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }]
        scenarios = (
            (
                "with_tools",
                tools,
                [
                    {"role": "system", "content": "Reasoning effort is set to low."},
                    {"role": "assistant", "content": "Acknowledged."},
                    {"role": "user", "content": "Hello"},
                ],
                1,
            ),
            (
                "toolless_two_system_msgs",
                None,
                [
                    {"role": "system", "content": "Policy."},
                    {"role": "system", "content": "Reasoning effort is set to low."},
                    {"role": "assistant", "content": "Acknowledged."},
                    {"role": "user", "content": "Hello"},
                ],
                2,
            ),
        )
        for name, sc_tools, msgs, n_sys in scenarios:
            leading_sys = msgs[:n_sys]
            for kw in ({}, {"reasoning_effort": "low"}, {"reasoning_effort": "high"},
                       {"reasoning_effort": "xhigh"}, {"reasoning_effort": "none"}):
                with self.subTest(scenario=name, kw=kw):
                    ids = self.svc.encode_prompt(msgs, sc_tools, kw)
                    sys_end = self.svc._system_turn_end(ids)
                    head_ids = self.svc._head_prefix_ids(leading_sys, sc_tools, kw)
                    self.assertEqual(sys_end, len(head_ids))
                    self.assertEqual(ids[:sys_end], head_ids)
                    self.assertTrue(self.tok.decode(ids[sys_end:]).startswith("<|im_start|>assistant\n"))

    def test_turn_key_preserves_checkpoint_for_system_only_prompt(self):
        self.svc.effort_end = True
        msgs = [{"role": "system", "content": "Only system warmup prompt. " * 20}]
        ids = self.svc.encode_prompt(msgs, None, {"reasoning_effort": "none"})
        eng = StrataEngine("strata-poly", [], lazy=True)
        eng.turn_ids = self.svc.turn_ids
        eng.effort_tail_ids = self.svc.engine.effort_tail_ids
        self.assertEqual(eng.effort_tail_ids, ())
        at = int(eng.turn_key(ids).split("=")[1])
        # Must checkpoint right before <|im_start|>assistant, NOT step back over the user's real system turn
        self.assertTrue(self.tok.decode(ids[at:]).startswith("<|im_start|>assistant\n"))

    def test_non_chatml_templates_ignore_effort_end_even_when_caching_enabled(self):
        # GLM / Gemma configs with --conversation-cache-mib must NEVER get ChatML <|im_start|>system injected
        # or lose their own thinking-off handling.
        with tempfile.TemporaryDirectory() as td:
            glm_tpl = Path(td) / "glm.jinja"
            glm_tpl.write_text(
                "{%- for m in messages -%}<|{{ m.role }}|>\n{{ m.content }}{%- endfor -%}"
                "{%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}",
                encoding="utf-8",
            )
            tok = ByteTokenizer()
            tok.pre = "glm5"
            eng = MockEngine(tok, "ok", max_context=8192)
            svc = Service(eng, tok, ChatTemplate(glm_tpl), model_name="glm-5.3-flash")
            svc.effort_end = True
            self.assertEqual(svc.call_format, "glm")
            self.assertEqual(eng.effort_tail_ids, ())
            p_off = svc.render_prompt([{"role": "user", "content": "hi"}], None, {"reasoning_effort": "none"})
            self.assertTrue(p_off.endswith("<|assistant|><think></think>"), p_off)
            self.assertNotIn("<|im_start|>", p_off)
            p_low = svc.render_prompt([{"role": "user", "content": "hi"}], None, {"reasoning_effort": "low"})
            self.assertTrue(p_low.endswith("<|assistant|><think>"), p_low)
            self.assertNotIn("<|im_start|>", p_low)

    def test_switch_model_and_counter_for_qwen38_and_qwen4(self):
        import struct
        from serve import models as registry

        def write_gguf(path: Path, arch: str, name: str) -> Path:
            def text(s: str) -> bytes:
                b = s.encode()
                return struct.pack("<Q", len(b)) + b
            meta = {"general.architecture": arch, "general.name": name, f"{arch}.context_length": 262144}
            out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta))
            for k, v in meta.items():
                if isinstance(v, int):
                    out += text(k) + struct.pack("<II", 4, v)
                else:
                    out += text(k) + struct.pack("<I", 8) + text(v)
            path.write_bytes(out)
            return path

        class _SwitchTok(ByteTokenizer):
            def __init__(self, pre: str):
                super().__init__()
                self.pre = pre

            def encode(self, text, parse_special=False, plain=()):
                if text == "system" and parse_special and not plain:
                    return [8678]
                return super().encode(text, parse_special=parse_special, plain=plain)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            strata_bin = root / "strata"
            strata_bin.write_bytes(b"\x7fELF ... --tail-role-token ... --serve ...")
            poly_bin = root / "strata-poly"
            poly_bin.write_bytes(b"\x7fELF ... --serve ...")

            q38_gguf = write_gguf(root / "qwen38.gguf", "qwen4exp", "Qwen3.8-Flash-Next")
            q4_gguf = write_gguf(root / "qwen4.gguf", "qwen4exp", "Qwen4-35B-A3B")

            q38_tok_dir = root / "q38-tok"
            q38_tok_dir.mkdir()
            (q38_tok_dir / "vocab.json").write_text("{}", encoding="utf-8")

            q4_tok_dir = root / "q4-tok"
            q4_tok_dir.mkdir()
            (q4_tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
            (q4_tok_dir / "chat_template.jinja").write_text(QWEN4_TPL.read_text(encoding="utf-8"), encoding="utf-8")

            cfg_q38 = root / "strata-qwen38.json"
            cfg_q38.write_text(json.dumps({
                "exe": str(strata_bin),
                "arch": "qwen4exp",
                "effort_position": "end",
                "args": ["--model", str(q38_gguf), "--max-context", "8192"],
                "cwd": str(root),
                "tokenizer": str(q38_tok_dir),
                "model_name": "qwen38",
            }), encoding="utf-8")

            cfg_q4 = root / "strata-qwen4.json"
            cfg_q4.write_text(json.dumps({
                "exe": str(poly_bin),
                "arch": "qwen4exp",
                "effort_position": "end",
                "args": ["--model", str(q4_gguf), "--max-context", "8192"],
                "cwd": str(root),
                "tokenizer": str(q4_tok_dir),
                "model_name": "qwen4",
            }), encoding="utf-8")

            tok_q38 = _SwitchTok(pre="qwen35")
            tok_q4 = _SwitchTok(pre="qwen4")

            def fake_load_tok(p):
                return tok_q4 if Path(p).resolve() == q4_tok_dir.resolve() else tok_q38

            def fake_start_model(cfg, tok, lazy=False):
                with contextlib.redirect_stdout(io.StringIO()):
                    eff_on, eff_cli = resolve_effort_end(cfg, S.engine_exe(cfg), tok)
                eff = eff_cli if eff_cli is not None else (True if eff_on else None)
                return MockEngine(tok, "ok", max_context=8192), None, {}, eff, []

            registry._seen.clear()
            try:
                svc = Service(MockEngine(tok_q38, "ok", max_context=8192), tok_q38,
                              ChatTemplate(TERMINAL / "serve" / "chat_template.jinja"), model_name="qwen38")
                svc.effort_end = True
                svc.switch_on_request = True
                svc.config_path = str(cfg_q38)
                svc.models_root = root

                with mock.patch.object(S, "load_tokenizer", side_effect=fake_load_tok), \
                        mock.patch.object(S, "start_model", side_effect=fake_start_model), \
                        contextlib.redirect_stdout(io.StringIO()):
                    # Initial Qwen3.8 state (effort_position="end" on strata with arch="qwen4exp")
                    self.assertFalse(svc.qwen4)
                    self.assertTrue(svc.effort_end)
                    self.assertEqual(svc.effective_effort_position(), "end")
                    self.assertTrue(svc._effort_tail_ids)
                    self.assertTrue(svc.engine.effort_tail_ids)

                    # counter_for("qwen4") from Qwen3.8 sees legacy "end" -> False / "start" / ()
                    c_q4 = svc.counter_for("qwen4")
                    self.assertIsNot(c_q4, svc)
                    self.assertTrue(c_q4.qwen4)
                    self.assertFalse(c_q4.effort_end)
                    self.assertEqual(c_q4.effective_effort_position(), "start")
                    self.assertEqual(c_q4._effort_tail_ids, ())
                    self.assertEqual(c_q4.engine.effort_tail_ids, ())

                    # Switch Qwen3.8 -> Qwen4 (legacy "effort_position": "end")
                    svc.switch_model("qwen4")
                    self.assertTrue(svc.qwen4)
                    self.assertFalse(svc.effort_end)
                    self.assertEqual(svc.effective_effort_position(), "start")
                    self.assertEqual(svc._effort_tail_ids, ())
                    self.assertEqual(svc.engine.effort_tail_ids, ())

                    # counter_for("qwen38") from Qwen4 keeps Qwen3.8's #458 opt-in "end"
                    c_q38 = svc.counter_for("qwen38")
                    self.assertIsNot(c_q38, svc)
                    self.assertFalse(c_q38.qwen4)
                    self.assertTrue(c_q38.effort_end)
                    self.assertEqual(c_q38.effective_effort_position(), "end")
                    self.assertTrue(c_q38._effort_tail_ids)
                    self.assertTrue(c_q38.engine.effort_tail_ids)

                    # Switch Qwen4 -> Qwen3.8 restores #458 opt-in "end" and tail IDs
                    svc.switch_model("qwen38")
                    self.assertFalse(svc.qwen4)
                    self.assertTrue(svc.effort_end)
                    self.assertEqual(svc.effective_effort_position(), "end")
                    self.assertTrue(svc._effort_tail_ids)
                    self.assertTrue(svc.engine.effort_tail_ids)
            finally:
                registry._seen.clear()


class TestReasoningBudgetSafetyGuard(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate(QWEN4_TPL)
        self.engine = _ThinkingEngine(self.tok)
        self.svc = Service(self.engine, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        self.svc.effort_end = True
        self.svc.reasoning_budget_tokens = 32
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_config_budget_caps_omitted_effort_but_respects_none_and_caller_budget(self):
        # 1) Client omits reasoning_effort & budget -> Qwen4 thinks, but config budget caps it at 32 tokens + answers!
        status, body = self._post("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["content"], _ThinkingEngine.ANSWER)
        self.assertTrue(msg["reasoning_content"].startswith(_ThinkingEngine.THOUGHT[:32]))
        self.assertLess(len(msg["reasoning_content"]), len(_ThinkingEngine.THOUGHT))
        self.assertEqual(len(self.engine.prompts), 2)

        # 2) Client explicitly sends reasoning_effort="none" -> skips thinking cleanly (1 engine pass, no reasoning)
        self.engine.prompts.clear()
        status, body = self._post("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["content"], _ThinkingEngine.ANSWER)
        self.assertFalse(msg.get("reasoning_content"))
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertTrue(self.tok.decode(self.engine.prompts[0]).endswith("<|im_start|>assistant\n<think></think>"))

        # 3) Client explicitly overrides with reasoning_budget_tokens=0 (unlimited) -> full thinking runs in 1 pass
        self.engine.prompts.clear()
        status, body = self._post("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": 0,
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["reasoning_content"], _ThinkingEngine.THOUGHT)
        self.assertEqual(len(self.engine.prompts), 1)

        # 4) Client explicitly passes larger caller budget (100) -> caller budget wins over config 32
        self.engine.prompts.clear()
        status, body = self._post("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": 100,
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        self.assertTrue(body["choices"][0]["message"]["reasoning_content"].startswith(_ThinkingEngine.THOUGHT[:100]))
        self.assertEqual(len(self.engine.prompts), 2)

        # 5) Anthropic /v1/messages honors config budget when omitted AND honors thinking.budget_tokens & disabled
        self.engine.prompts.clear()
        status, body = self._post("/v1/messages", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
        })
        self.assertEqual(status, 200)
        thinking_text = "".join(b.get("thinking", "") for b in body["content"] if b["type"] == "thinking")
        self.assertTrue(thinking_text.startswith(_ThinkingEngine.THOUGHT[:32]))
        self.assertEqual(len(self.engine.prompts), 2)

        self.engine.prompts.clear()
        status, body = self._post("/v1/messages", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
            "thinking": {"type": "disabled"},
        })
        self.assertEqual(status, 200)
        self.assertFalse([b for b in body["content"] if b["type"] == "thinking"])
        self.assertEqual(len(self.engine.prompts), 1)

        self.engine.prompts.clear()
        status, body = self._post("/v1/messages", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4096,
            "thinking": {"type": "enabled", "budget_tokens": 90},
        })
        self.assertEqual(status, 200)
        thinking_text = "".join(b.get("thinking", "") for b in body["content"] if b["type"] == "thinking")
        self.assertTrue(thinking_text.startswith(_ThinkingEngine.THOUGHT[:90]))
        self.assertEqual(len(self.engine.prompts), 2)

    def test_cli_reasoning_budget_tokens_override_and_validation(self):
        st = model_settings({"reasoning_budget_tokens": 1024})
        self.assertEqual(st["reasoning_budget_tokens"], 1024)
        self.assertTrue(st["reasoning_budget_configured"])
        # CLI override wins over config (including 0 to disable)
        st_zero = model_settings({"reasoning_budget_tokens": 1024}, overrides={"reasoning_budget_tokens": 0})
        self.assertEqual(st_zero["reasoning_budget_tokens"], 0)
        self.assertTrue(st_zero["reasoning_budget_configured"])
        # Negative CLI value is rejected with exit code 2
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            S.main(["--engine", "mock", "--reasoning-budget-tokens", "-5"])
        self.assertEqual(cm.exception.code, 2)

    def test_reasoning_budget_alias_precedence_and_validation(self):
        self.svc.reasoning_budget_tokens = 256
        # Recognized alias when reasoning_budget_tokens is omitted
        self.assertEqual(self.svc.reasoning_budget({"reasoning_budget": 64}), 64)
        self.assertEqual(
            self.svc.reasoning_budget({
                "reasoning_budget_tokens": 100,
                "reasoning_budget": 50,
                "thinking_token_budget": 25,
            }),
            100,
        )
        self.assertEqual(
            self.svc.reasoning_budget({
                "reasoning_budget": 50,
                "thinking_token_budget": 25,
                "thinking_budget": 15,
                "thinking_budget_tokens": 10,
            }),
            50,
        )
        # 0 disables configured default
        self.assertIsNone(self.svc.reasoning_budget({"reasoning_budget": 0}))
        # None falls through to later aliases, then to config default
        self.assertEqual(
            self.svc.reasoning_budget({
                "reasoning_budget_tokens": None,
                "reasoning_budget": None,
                "thinking_token_budget": 40,
            }),
            40,
        )
        self.assertEqual(
            self.svc.reasoning_budget({"reasoning_budget_tokens": None, "reasoning_budget": None}),
            256,
        )
        # Invalid types raise ValueError
        for bad in ("64", True, 12.5, [64], {"tokens": 64}):
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                self.svc.reasoning_budget({"reasoning_budget": bad})

    def test_shared_settings_overridden_by_request_reasoning_budget_and_anthropic_near_limit(self):
        self.svc.reasoning_budget_tokens = 0
        self.svc.shared = {"reasoning_budget_tokens": 512}
        for value, expected in ((64, 64), (0, None), (None, 512)):
            with self.subTest(reasoning_budget=value):
                self.engine.prompts.clear()
                status, body = self._post("/v1/chat/completions", {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_budget": value,
                    "max_tokens": 4096,
                })
                self.assertEqual(status, 200)
                thought = body["choices"][0]["message"]["reasoning_content"]
                if expected is None:
                    self.assertEqual(thought, _ThinkingEngine.THOUGHT)
                    self.assertEqual(len(self.engine.prompts), 1)
                else:
                    self.assertTrue(thought.startswith(_ThinkingEngine.THOUGHT[:expected]))
                    self.assertLess(len(thought), 200 if expected == 64 else len(_ThinkingEngine.THOUGHT))
                    self.assertEqual(len(self.engine.prompts), 2)

        # Above 85% of the context limit, only the explicit budget keeps thinking enabled.
        self.svc.shared = {}
        req = {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "x" * 28200}],
            "max_tokens": 1024,
        }
        self.engine.prompts.clear()
        status, body = self._post("/v1/messages", req)
        self.assertEqual(status, 200)
        self.assertFalse([b for b in body["content"] if b["type"] == "thinking"])
        self.assertEqual(len(self.engine.prompts), 1)

        self.engine.prompts.clear()
        status, body = self._post("/v1/messages", {**req, "reasoning_budget": 128})
        self.assertEqual(status, 200)
        thought = "".join(b.get("thinking", "") for b in body["content"] if b["type"] == "thinking")
        self.assertTrue(thought.startswith(_ThinkingEngine.THOUGHT[:128]))
        self.assertLess(len(thought), len(_ThinkingEngine.THOUGHT))
        self.assertEqual(len(self.engine.prompts), 2)


class TestLoadSavedPins(unittest.TestCase):
    def test_load_saved_pins_skips_when_cli_pin_dir_present_and_reloads_when_absent(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(QWEN4_TPL)
        with tempfile.TemporaryDirectory() as td:
            pins_dir = Path(td) / "pins"
            (pins_dir / "disk").mkdir(parents=True)
            ram_pin = pins_dir / "sys.bin"
            disk_pin = pins_dir / "disk" / "lazy.bin"
            ram_pin.write_bytes(b"pin-bytes")
            disk_pin.write_bytes(b"disk-pin-bytes")

            def load(eng):
                eng.info = {"pinned_tokens": 0, "pinned_slots": 0, "disk_pins": 1}
                eng.pin_load = mock.Mock(return_value={"tokens": 16, "bytes": 1024})
                svc = Service(eng, tok, tpl, model_name="qwen4-35b-a3b")
                svc.pin_dir = str(pins_dir)
                with contextlib.redirect_stdout(io.StringIO()):
                    svc.load_saved_pins()
                return eng.pin_load.call_args_list

            # The engine handles both tiers even when INFO reports no pinned slots.
            for args in (
                ["--model", "m.gguf", "--pin-dir", str(pins_dir)],
                ["--model", "m.gguf", f"--pin-dir={pins_dir}"],
            ):
                with self.subTest(args=args):
                    eng = MockEngine(tok, "ok", max_context=8192)
                    eng.args = args
                    self.assertEqual(load(eng), [])
                    self.assertEqual(load(StrataEngine("strata-poly", args, lazy=True)), [])

            # Without a usable CLI path, the server restores RAM pins and indexes disk pins.
            for args in (None, [], ["--model", "m.gguf", "--pins"], ["--pin-dir", ""], ["--pin-dir="]):
                with self.subTest(args=args):
                    eng = MockEngine(tok, "ok", max_context=8192)
                    if args is not None:
                        eng.args = args
                    self.assertEqual(load(eng), [
                        mock.call("sys", str(ram_pin)),
                        mock.call("lazy", str(disk_pin), resident="disk"),
                    ])


class TestMetalPolySetupAndLauncher(unittest.TestCase):
    def setUp(self):
        H.no_feed(self)
        self.qwen4_spec = H.M.S.family_models("qwen4")["UD-IQ2_XS"]
        self.qwen4_q4_spec = H.M.S.family_models("qwen4")["UD-Q4_K_XL"]

    def test_16gb_and_24gb_qwen4_presets_and_48gb_lossless_preserved(self):
        # 16 GB Apple Silicon fast preset includes full Linger-safe flags + persistent shared-prefix dir
        cfg_16 = {
            "args": ["--metal-optimize", "--metal-memory", "balanced"],
            "tokenizer": "/tmp/qwen4-pack/tokenizer",
        }
        ns_fast = type("A", (), {"poly_profile": "fast"})()
        plan_16 = P.apply_auto_profile(
            cfg_16, ns_fast, {},
            info={"chip": "Apple M4", "ram_gb": 16.0, "perf_cores": 4},
            family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
            context=24576, parallel=1, draft=True,
        )
        args_16 = cfg_16["args"]
        self.assertEqual(P.flag_value(args_16, "--shared-prefix-mib"), "512")
        self.assertEqual(Path(P.flag_value(args_16, "--shared-prefix-dir")), Path("/tmp/qwen4-pack/shared-prefix"))
        self.assertEqual(P.flag_value(args_16, "--conversation-cache-mib"), "1024")
        self.assertEqual(P.flag_value(args_16, "--conversation-cache-min-free-mib"), "1024")
        self.assertEqual(P.flag_value(args_16, "--prefill-cache-bias"), "1.0")
        self.assertEqual(P.flag_value(args_16, "--prefill-cache-bias-max"), "2048")
        self.assertIn("--prefill-prefetch", args_16)
        self.assertEqual(P.flag_value(args_16, "--snap-dtype"), "fp16")
        self.assertEqual(args_16.count("--snap-dtype"), 1)
        self.assertNotIn("effort_position", cfg_16)
        self.assertNotIn("effort_position", plan_16["cfg_updates"])
        self.assertNotIn("reasoning_budget_tokens", cfg_16)
        self.assertEqual(plan_16["profile"], "fast")

        # 24 GB single-stream lossless also enables --snap-dtype fp16 when caches are active,
        # while disabling BOTH caches (--shared-prefix-mib 0 & --conversation-cache-mib 0) suppresses auto --snap-dtype
        cfg_24 = {"args": ["--metal-optimize", "--metal-memory", "balanced"]}
        ns_ll = type("A", (), {"poly_profile": "lossless"})()
        P.apply_auto_profile(
            cfg_24, ns_ll, {},
            info={"chip": "Apple M4", "ram_gb": 24.0, "perf_cores": 4},
            family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
            context=16384, parallel=1, draft=True,
        )
        self.assertEqual(P.flag_value(cfg_24["args"], "--snap-dtype"), "fp16")

        cfg_no_cache = {
            "args": ["--metal-optimize", "--metal-memory", "balanced",
                     "--shared-prefix-mib", "0", "--conversation-cache-mib", "0"],
        }
        P.apply_auto_profile(
            cfg_no_cache, ns_ll, {},
            info={"chip": "Apple M4", "ram_gb": 16.0, "perf_cores": 4},
            family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
            context=16384, parallel=1, draft=True,
        )
        self.assertNotIn("--snap-dtype", cfg_no_cache["args"])

        # Rerunning setup on a legacy config with auto-owned "effort_position": "end" cleans it up cleanly (#913)
        legacy_old = {
            **cfg_16,
            "effort_position": "end",
            "poly_auto_cfg_defaults": {"effort_position": "end"},
        }
        for prof in ("fast", "off"):
            cfg_up = {"args": ["--metal-optimize", "--metal-memory", "balanced"]}
            ns_up = type("A", (), {"poly_profile": prof})()
            plan_up = P.apply_auto_profile(
                cfg_up, ns_up, legacy_old,
                info={"chip": "Apple M4", "ram_gb": 16.0, "perf_cores": 4},
                family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
                context=24576, parallel=1, draft=True,
            )
            done = {**legacy_old, **cfg_up}
            P.reconcile_carried_config(done, plan_up, legacy_old)
            self.assertNotIn("effort_position", done, prof)
            self.assertNotIn("reasoning_budget_tokens", done, prof)
            self.assertNotIn("poly_auto_cfg_defaults", done, prof)

        # User hand-edits reasoning_budget_tokens=0 and effort_position="start" -> rerun preserves both
        edited_old = {**legacy_old, "reasoning_budget_tokens": 0, "effort_position": "start"}
        cfg_rerun = {"args": ["--metal-optimize", "--metal-memory", "balanced"]}
        plan_rerun = P.apply_auto_profile(
            cfg_rerun, ns_fast, edited_old,
            info={"chip": "Apple M4", "ram_gb": 16.0, "perf_cores": 4},
            family="qwen4", model="UD-IQ2_XS", model_spec=self.qwen4_spec,
            context=24576, parallel=1, draft=True,
        )
        self.assertNotIn("effort_position", cfg_rerun)
        self.assertNotIn("reasoning_budget_tokens", cfg_rerun)
        done_edited = {**edited_old, **cfg_rerun}
        P.reconcile_carried_config(done_edited, plan_rerun, edited_old)
        self.assertEqual(done_edited["effort_position"], "start")
        self.assertEqual(done_edited["reasoning_budget_tokens"], 0)

        # >= 48 GB Mac lossless behavior must NOT regress (no fast bias/requant/forced budget cap),
        # while enabling --kv-whole and proportional conversation cache (effort_position stays default "start").
        for ram_gb, exp_conv in ((48.0, "2048"), (96.0, "8192"), (256.0, "8192")):
            plan_hi = P.recommend_poly_args(
                {"chip": "Apple M5 Ultra" if ram_gb >= 96.0 else "Apple M4 Max", "ram_gb": ram_gb, "perf_cores": 12},
                family="qwen4", model="UD-Q4_K_XL", model_spec=self.qwen4_q4_spec,
                context=16384, parallel=1, draft=True, profile="fast",
            )
            self.assertEqual(plan_hi["regime"], "all_cached")
            self.assertIn("--kv-whole", plan_hi["args"])
            self.assertEqual(P.flag_value(plan_hi["args"], "--conversation-cache-mib"), exp_conv)
            self.assertNotIn("effort_position", plan_hi["cfg_updates"])
            for forbidden in ("--dense-requant", "--cache-bias", "--prefill-cache-bias",
                              "--prefill-cache-bias-max", "--snap-dtype", "--basinkv"):
                self.assertNotIn(forbidden, plan_hi["args"])
            self.assertNotIn("reasoning_budget_tokens", plan_hi["cfg_updates"])

    @unittest.skipIf(sys.platform == "win32", "run-qwen4.sh is a macOS Apple Silicon bash launcher")
    def test_run_qwen4_launcher_flags_are_all_parsed_by_strata_poly(self):
        """Every engine flag the launcher passes, in every mode and RAM tier, is one strata-poly's main.cpp parses.
        --basinkv-pool-mib is the one exception: the launcher drops it when the engine's --help does not list it."""
        import re
        main_cpp = (TERMINAL.parent / "engine" / "src" / "poly" / "main.cpp").read_text(encoding="utf-8")
        parsed = set(re.findall(r'a == "(--[a-z0-9-]+)"', main_cpp))
        self.assertIn("--ple-direct", parsed)
        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "Qwen4-35B-A3B-00001-of-00002.gguf"
            model_file.write_bytes(b"GGUF")
            (Path(td) / "df2").mkdir()
            (Path(td) / "mm.gguf").write_bytes(b"GGUF")
            seen = set()
            extras = ((), ("--batch", "1"), ("--lossless",), ("--force-fast",), ("--basinkv",), ("--no-basinkv",),
                      ("--trace",), ("--dflash2", str(Path(td) / "df2")), ("--ple-mmap", "--window", "4"),
                      ("--draft-vocab",))
            for ram_gb in (16, 24, 32, 48, 96):
                for mode in ("multi", "linger", "linger-batch2", "single", "single-lossless"):
                    for extra in extras:
                        env = {**os.environ, "POLYSTRATA_TEST_RAM_GB": str(ram_gb),
                               "POLYSTRATA_TEST_CHIP": "Apple M4",
                               "POLYSTRATA_BIN": str(Path(td) / "no-engine")}
                        out = subprocess.run(
                            ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir",
                             str(Path(td) / "cache"), "--dry-run", "--mode", mode, *extra],
                            capture_output=True, text=True, check=True, env=env).stdout
                        cfg = json.loads(out[out.index("\n", out.index("Config JSON (")) + 1:])
                        seen.update(a for a in cfg["args"] if a.startswith("--"))
        self.assertIn("--ple-mmap", seen)
        self.assertEqual(sorted(seen - parsed - {"--basinkv-pool-mib"}), [])

    def test_run_qwen4_excludes_held_features(self):
        launcher = RUN_QWEN4_SH.read_text(encoding="utf-8")
        for held in ("STRATA_METAL_Q4_PREFILL_F16", "STRATA_METAL_QSA_DECODE_FAST",
                     "STRATA_METAL_GDN_CHUNK", "STRATA_METAL_GDN_FUSE", "STRATA_METAL_Q4_GR_HALF",
                     "STRATA_METAL_Q4_DEFER_GR", "STRATA_METAL_DMTP_MMA", "STRATA_METAL_DF2_",
                     "--prefill-cold-min-weight", "STRATA_METAL_MTP_CHAIN"):
            self.assertNotIn(held, launcher)

    @unittest.skipIf(sys.platform == "win32", "run-qwen4.sh is a macOS Apple Silicon bash launcher")
    def test_run_qwen4_launcher_dry_run_modes_and_ram_scaling(self):
        self.assertTrue(RUN_QWEN4_SH.is_file(), f"missing launcher: {RUN_QWEN4_SH}")
        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "Qwen4-35B-A3B-00001-of-00002.gguf"
            model_file.write_bytes(b"GGUF")
            cache_dir = Path(td) / "cache"

            def dry_run_full(ram_gb: int, *extra: str, chip_brand: str = "Apple M4",
                             extra_env: dict | None = None, **overrides: str) -> tuple[str, dict]:
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith(("STRATA_", "POLYSTRATA_")) and k != "USE_DRAFT_VOCAB"}
                env.update(
                    POLYSTRATA_TEST_RAM_GB=str(ram_gb),
                    POLYSTRATA_TEST_CHIP=chip_brand,
                    POLYSTRATA_BIN=str(Path(td) / "no-engine"),
                )
                if extra_env:
                    env.update(extra_env)
                env.update(overrides)
                proc = subprocess.run(
                    ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                     "--dry-run", *extra],
                    capture_output=True, text=True, check=True, env=env,
                )
                marker = "Config JSON ("
                idx = proc.stdout.index(marker)
                json_text = proc.stdout[proc.stdout.index("\n", idx) + 1:].strip()
                # --dry-run must never create cache directories on disk
                self.assertFalse(cache_dir.exists())
                return proc.stdout, json.loads(json_text)

            def dry_run(ram_gb: int, *extra: str) -> dict:
                return dry_run_full(ram_gb, *extra)[1]

            for mode in ("linger", "linger-batch2", "multi", "single", "single-lossless"):
                default = mode in ("linger", "linger-batch2", "multi")
                for flags, enabled in (((), default), (("--radix-prefix",), True), (("--no-radix-prefix",), False),
                                       (("--radix-prefix", "--no-radix-prefix"), False),
                                       (("--no-radix-prefix", "--radix-prefix"), True)):
                    with self.subTest(mode=mode, flags=flags):
                        cfg = dry_run(16, "--mode", mode, *flags)
                        self.assertEqual(cfg["args"].count("--radix-prefix"), int(enabled))
                        self.assertNotIn("--no-radix-prefix", cfg["args"])
                        if enabled:
                            self.assertIs(cfg["radix_prefix"], True)
                        else:
                            self.assertNotIn("radix_prefix", cfg)

            for mode, exp_conv in (("linger", "512"), ("linger-batch2", "1024"), ("multi", "1024"), ("single", "1024")):
                cfg = dry_run(16, "--mode", mode)
                args = cfg["args"]
                self.assertEqual(cfg["arch"], "qwen4exp")
                self.assertEqual(cfg["effort_position"], "start")
                self.assertEqual(cfg["reasoning_budget_tokens"], 0)
                self.assertEqual(cfg["shared_prefix_mib"], 512)
                self.assertEqual(P.flag_value(args, "--shared-prefix-mib"), "512")
                self.assertIsNotNone(P.flag_value(args, "--shared-prefix-dir"))
                self.assertEqual(P.flag_value(args, "--conversation-cache-mib"), exp_conv)
                self.assertEqual(P.flag_value(args, "--conversation-cache-min-free-mib"), "1024")
                self.assertEqual(P.flag_value(args, "--prefill-cache-bias"), "1.0")
                self.assertEqual(P.flag_value(args, "--prefill-cache-bias-max"), "2048")
                self.assertEqual(P.flag_value(args, "--snap-dtype"), "fp16")
                self.assertEqual(args.count("--snap-dtype"), 1)
                self.assertIn("--prefill-prefetch", args)

            for mode in ("linger", "linger-batch2", "multi"):
                args = dry_run(16, "--mode", mode)["args"]
                self.assertEqual(P.flag_value(args, "--kv"), "nvfp4", mode)
                self.assertNotIn("--basinkv", args, mode)
                self.assertNotIn("--basinkv-pool-mib", args, mode)
                self.assertNotIn("--kv-whole", args, mode)

                args_no_bkv = dry_run(16, "--mode", mode, "--no-basinkv")["args"]
                self.assertEqual(P.flag_value(args_no_bkv, "--kv"), "q8_0", mode)
                self.assertNotIn("--basinkv", args_no_bkv, mode)

            # Explicit --basinkv on 16 / 24 / 64 GB emits full BasinKV QSA flags and no --kv / --kv-whole
            for ram_gb, exp_pool in ((16, "384"), (24, "512"), (64, "1024")):
                for mode in ("linger", "multi"):
                    with self.subTest(explicit_basinkv_ram_gb=ram_gb, mode=mode):
                        args_bkv = dry_run(ram_gb, "--mode", mode, "--basinkv")["args"]
                        self.assertIn("--basinkv", args_bkv)
                        self.assertIn("--basinkv-qsa", args_bkv)
                        self.assertEqual(P.flag_value(args_bkv, "--basinkv-index"), "sphere")
                        self.assertEqual(P.flag_value(args_bkv, "--basinkv-kv-quant"), "wht_int4")
                        self.assertEqual(P.flag_value(args_bkv, "--basinkv-hot-quant"), "q8_0")
                        self.assertEqual(P.flag_value(args_bkv, "--basinkv-pool-mib"), exp_pool)
                        self.assertNotIn("--kv", args_bkv)
                        self.assertNotIn("--kv-whole", args_bkv)

            # Long-context (<48 GB, CTX >= 32768) single / solo linger default to --kv nvfp4,
            # while --no-basinkv falls back to --kv q8_0 and short contexts stay on --kv q8_0.
            for mode_extra in (("--mode", "single", "--context", "32768"),
                               ("--mode", "linger", "--batch", "1", "--context", "32768")):
                a_long = dry_run(16, *mode_extra)["args"]
                self.assertEqual(P.flag_value(a_long, "--kv"), "nvfp4", mode_extra)
                self.assertNotIn("--basinkv", a_long, mode_extra)
                a_long_q8 = dry_run(16, *mode_extra, "--no-basinkv")["args"]
                self.assertEqual(P.flag_value(a_long_q8, "--kv"), "q8_0", mode_extra)
                self.assertNotIn("--basinkv", a_long_q8, mode_extra)
            self.assertEqual(P.flag_value(dry_run(16, "--mode", "single")["args"], "--kv"), "q8_0")

            # Explicit --reasoning-budget override remains opt-in and renders directly into config JSON
            cfg_budget = dry_run(16, "--mode", "linger", "--reasoning-budget", "2048")
            self.assertEqual(cfg_budget["effort_position"], "start")
            self.assertEqual(cfg_budget["reasoning_budget_tokens"], 2048)

            # --effort-position accepts only "start"; "end" is rejected with exit 2 (#913)
            cfg_ep_start = dry_run(16, "--mode", "linger", "--effort-position", "start")
            self.assertEqual(cfg_ep_start["effort_position"], "start")
            bad_ep = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                 "--dry-run", "--mode", "linger", "--effort-position", "end"],
                capture_output=True, text=True,
                env={**os.environ, "POLYSTRATA_TEST_RAM_GB": "16", "POLYSTRATA_TEST_CHIP": "Apple M4"},
            )
            self.assertEqual(bad_ep.returncode, 2)
            self.assertIn("start", bad_ep.stderr)

            # Auto-tiered --mode linger matrix across 16 / 18 / 24 / 32 / 36 / 48 / 64 / 96 / 128 / 256 GB Macs,
            # matching metal_poly_setup.recommend_linger_tier() 1-to-1 and removing <=24 GB crutches on >=32 GB Macs
            for ram_gb in (8, 16, 18, 24, 28, 32, 36, 48, 64, 96, 128, 256):
                with self.subTest(linger_auto_ram_gb=ram_gb):
                    tier = P.recommend_linger_tier(ram_gb)
                    stdout, cfg = dry_run_full(ram_gb, "--mode", "linger")
                    args = cfg["args"]
                    self.assertIn(f"Tier: {tier['tier']}", stdout)
                    self.assertIn(f"Mode: {tier['mode']}", stdout)
                    self.assertEqual(cfg["arch"], "qwen4exp")
                    self.assertEqual(cfg["effort_position"], tier["effort_position"])
                    self.assertEqual(cfg["reasoning_budget_tokens"], tier["reasoning_budget_tokens"])
                    self.assertEqual(cfg["shared_prefix_mib"], tier["shared_prefix_mib"])
                    self.assertEqual(P.flag_value(args, "--shared-prefix-mib"), str(tier["shared_prefix_mib"]))
                    self.assertEqual(P.flag_value(args, "--conversation-cache-mib"), str(tier["conversation_cache_mib"]))
                    self.assertEqual(P.flag_value(args, "--conversation-cache-min-free-mib"), str(tier["min_free_mib"]))
                    self.assertEqual(P.flag_value(args, "--max-context"), str(tier["context"]))
                    self.assertEqual(cfg["parallel"], tier["parallel"])
                    self.assertEqual(cfg["max_active_decode"], tier["max_active_decode"])
                    self.assertEqual(cfg["decode_quantum"], tier["decode_quantum"])
                    self.assertEqual(P.flag_value(args, "--batch-mtp"), "auto")
                    if ram_gb < 32:
                        self.assertIn("--ple-direct", args)
                        self.assertNotIn("--ple-mmap", args)
                        self.assertEqual(P.flag_value(args, "--prompt-batch"), "256")
                        self.assertEqual(P.flag_value(args, "--defer-rank"), "0")
                        if ram_gb <= 24:
                            self.assertEqual(P.flag_value(args, "--partial-window"), "4")
                            self.assertNotIn("--window", args)
                        else:
                            self.assertEqual(P.flag_value(args, "--window"), "2")
                    else:
                        self.assertIn("--ple-mmap", args)
                        self.assertNotIn("--ple-direct", args)
                        self.assertNotIn("--prompt-batch", args)
                        self.assertNotIn("--defer-rank", args)
                        self.assertNotIn("--window", args)
                    if tier["kv"] == "nvfp4":
                        self.assertEqual(P.flag_value(args, "--kv"), "nvfp4")
                        self.assertEqual(P.flag_value(args, "--consensus-bias"), "0.8")
                        self.assertNotIn("--basinkv", args)
                        self.assertNotIn("--kv-whole", args)
                    elif tier["kv"] == "basinkv":
                        self.assertIn("--basinkv", args)
                        self.assertIn("--basinkv-qsa", args)
                        self.assertEqual(P.flag_value(args, "--basinkv-index"), "sphere")
                        self.assertEqual(P.flag_value(args, "--basinkv-kv-quant"), "wht_int4")
                        self.assertEqual(P.flag_value(args, "--basinkv-hot-quant"), "q8_0")
                        self.assertEqual(P.flag_value(args, "--basinkv-pool-mib"), str(tier["basinkv_pool_mib"]))
                        self.assertEqual(P.flag_value(args, "--consensus-bias"), "0.8")
                        self.assertNotIn("--kv", args)
                        self.assertNotIn("--kv-whole", args)
                    else:
                        self.assertEqual(P.flag_value(args, "--kv"), tier["kv"])
                        self.assertEqual("--kv-whole" in args, bool(tier["kv_whole"]))
                        self.assertNotIn("--basinkv", args)
                    if tier["snap_dtype"] is not None:
                        self.assertEqual(P.flag_value(args, "--snap-dtype"), tier["snap_dtype"])
                        self.assertEqual(args.count("--snap-dtype"), 1)
                    else:
                        self.assertNotIn("--snap-dtype", args)
                    self.assertEqual("--swap-adaptive" in args, tier["swap_adaptive"])
                    if tier["lossless"]:
                        for approx in ("--dense-requant", "--skip-weight", "--cache-bias",
                                       "--prefill-cache-bias", "--prefill-cache-bias-max", "--consensus-bias"):
                            self.assertNotIn(approx, args)
                    else:
                        self.assertEqual(P.flag_value(args, "--prefill-cache-bias-max"), "2048")
                        self.assertIn("--prefill-prefetch", args)

            # Explicit --ple-direct / --prompt-batch / --window / --reasoning-budget overrides work on >= 96 GB Mac
            cfg_ovr = dry_run(
                128, "--mode", "linger", "--ple-direct", "--prompt-batch", "512",
                "--window", "4", "--reasoning-budget", "2048",
            )
            a_ovr = cfg_ovr["args"]
            self.assertIn("--ple-direct", a_ovr)
            self.assertNotIn("--ple-mmap", a_ovr)
            self.assertEqual(P.flag_value(a_ovr, "--prompt-batch"), "512")
            self.assertEqual(P.flag_value(a_ovr, "--window"), "4")
            self.assertEqual(cfg_ovr["reasoning_budget_tokens"], 2048)
            cfg_pb1024 = dry_run(128, "--mode", "linger", "--prompt-batch", "1024")
            self.assertEqual(P.flag_value(cfg_pb1024["args"], "--prompt-batch"), "1024")

            # --no-swap-adaptive cleanly disables --swap-adaptive on <= 24 GB Macs, and multi/single leave it off
            cfg_no_sa = dry_run(16, "--mode", "linger", "--no-swap-adaptive")
            self.assertNotIn("--swap-adaptive", cfg_no_sa["args"])
            self.assertNotIn("--swap-adaptive", dry_run(16, "--mode", "multi")["args"])
            self.assertNotIn("--swap-adaptive", dry_run(16, "--mode", "single")["args"])

            # Only explicit staging and aggregation choices should reach the engine.
            toggles = {"--stage-fit", "--no-stage-fit", "--moe-agg", "--no-moe-agg"}
            for mode in ("linger", "linger-batch2", "multi", "single", "single-lossless"):
                out, cfg = dry_run_full(16, "--mode", mode)
                self.assertNotIn("STRATA_METAL_AUTOTUNE=", out)
                self.assertTrue(toggles.isdisjoint(cfg["args"]), mode)
                self.assertNotIn("--stage-mib", cfg["args"])
            out, cfg = dry_run_full(16, STRATA_METAL_AUTOTUNE="0")
            self.assertIn("STRATA_METAL_AUTOTUNE=0", out)
            self.assertTrue(toggles.isdisjoint(cfg["args"]))
            for flags in (("--stage-fit", "--moe-agg"), ("--no-stage-fit", "--no-moe-agg"),
                          ("--no-stage-fit", "--moe-agg"), ("--stage-fit", "--no-moe-agg")):
                _, cfg = dry_run_full(16, *flags, STRATA_METAL_AUTOTUNE="0")
                self.assertEqual([a for a in cfg["args"] if a in toggles], list(flags))
            args = dry_run(16, "--stage-fit", "--no-stage-fit", "--moe-agg", "--no-moe-agg", "--stage-mib", "192")["args"]
            self.assertEqual([a for a in args if a in toggles], ["--no-stage-fit", "--no-moe-agg"])
            self.assertEqual(P.flag_value(args, "--stage-mib"), "192")
            for bad in (("--stage-fit", "--stage-mib", "128"), ("--stage-mib", "128", "--stage-fit"),
                        ("--stage-mib", "0"), ("--stage-mib", "-1"), ("--stage-mib", "abc")):
                with self.subTest(bad=bad):
                    with self.assertRaises(subprocess.CalledProcessError) as cm:
                        dry_run(16, *bad)
                    self.assertEqual(cm.exception.returncode, 2)
                    self.assertIn("--stage-mib", cm.exception.stderr)

            # Omitting --prompt-batch on >= 32 GB lets strata-poly's hw_topo + STRATA_METAL_AUTOTUNE
            # choose 1024 (or 4096 on >= 64 GiB Apple10), while explicit --prompt-batch passes through verbatim.
            ultra = {"STRATA_METAL_DENSE_I8_MIN_N": "256", "STRATA_METAL_DENSE_I8_MIN_K": "512",
                     "STRATA_POLY_MTP_WINDOW": "4", "STRATA_METAL_MOE_DQ_MIN_ROWS": "640"}
            for chip in ("Apple M4", "Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra", "Apple M6 Ultra"):
                out, cfg = dry_run_full(64, POLYSTRATA_TEST_CHIP=chip)
                self.assertNotIn("--prompt-batch", cfg["args"], chip)
                self.assertNotIn("STRATA_METAL_DENSE_I8=", out)
                self.assertNotIn("STRATA_METAL_MOE_I8=", out)
                for key, value in ultra.items():
                    if chip == "Apple M5 Ultra":
                        self.assertIn(f"{key}={value}", out, chip)
                    else:
                        self.assertNotIn(f"{key}=", out, chip)
            custom = {"STRATA_METAL_DENSE_I8_MIN_N": "0", "STRATA_METAL_DENSE_I8_MIN_K": "128",
                      "STRATA_POLY_MTP_WINDOW": "6", "STRATA_METAL_MOE_DQ_MIN_ROWS": "0"}
            out, cfg = dry_run_full(128, "--prompt-batch", "512", POLYSTRATA_TEST_CHIP="Apple M5 Ultra", **custom)
            self.assertEqual(P.flag_value(cfg["args"], "--prompt-batch"), "512")
            for key, value in custom.items():
                self.assertIn(f"{key}={value}", out)
            out_1024, cfg_1024 = dry_run_full(128, "--prompt-batch", "1024", POLYSTRATA_TEST_CHIP="Apple M5 Ultra")
            self.assertEqual(P.flag_value(cfg_1024["args"], "--prompt-batch"), "1024")
            for off_val in ("0", "off", "OFF", "false", "no"):
                with self.subTest(autotune_off=off_val):
                    out_off, cfg_off = dry_run_full(
                        128, POLYSTRATA_TEST_CHIP="Apple M5 Ultra", STRATA_METAL_AUTOTUNE=off_val
                    )
                    self.assertNotIn("--prompt-batch", cfg_off["args"])
                    self.assertIn(f"STRATA_METAL_AUTOTUNE={off_val}", out_off)
                    for key in ultra:
                        self.assertNotIn(f"{key}=", out_off, key)
            out_off_custom, _ = dry_run_full(
                128, POLYSTRATA_TEST_CHIP="Apple M5 Ultra", STRATA_METAL_AUTOTUNE="0", **custom
            )
            for key, value in custom.items():
                self.assertIn(f"{key}={value}", out_off_custom)
            out_diag, _ = dry_run_full(
                16, "--mode", "linger",
                STRATA_METAL_SERVE_WARMUP="0", STRATA_METAL_BELL_DIRECT="0",
            )
            self.assertIn("STRATA_METAL_SERVE_WARMUP=0", out_diag)
            self.assertIn("STRATA_METAL_BELL_DIRECT=0", out_diag)

            # Below 32 GB, Apple M5+ promotes default --prompt-batch from 256 to 512 when autotune is active;
            # M1-M4 / unknown chips and STRATA_METAL_AUTOTUNE=0 keep 256; >= 32 GB omits --prompt-batch.
            non_m5_chips = (
                "Apple M1", "Apple M2 Pro", "Apple M3 Max", "Apple M4", "Apple M4 Max",
                "", "Intel(R) Core(TM) i7", "Apple M0", "Apple M05",
            )
            for ram_gb in (16, 18, 24):
                for chip in non_m5_chips:
                    with self.subTest(prompt_batch_non_m5=chip, ram_gb=ram_gb):
                        out_lo, cfg_lo = dry_run_full(ram_gb, "--mode", "linger", chip_brand=chip)
                        self.assertEqual(P.flag_value(cfg_lo["args"], "--prompt-batch"), "256")
                        if chip == "":
                            for key in ultra:
                                self.assertNotIn(f"{key}=", out_lo, key)
            m5_plus_chips = (
                "Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra",
                "Apple M6", "Apple M9", "Apple M10", "Apple M12 Pro",
            )
            for ram_gb in (16, 18, 24):
                for chip in m5_plus_chips:
                    with self.subTest(prompt_batch_m5_plus=chip, ram_gb=ram_gb):
                        _, cfg_m5 = dry_run_full(ram_gb, "--mode", "linger", chip_brand=chip)
                        self.assertEqual(P.flag_value(cfg_m5["args"], "--prompt-batch"), "512")
            for ram_gb in (32, 48, 96):
                with self.subTest(prompt_batch_m5_ge32=ram_gb):
                    _, cfg_hi = dry_run_full(ram_gb, "--mode", "linger", chip_brand="Apple M5")
                    self.assertNotIn("--prompt-batch", cfg_hi["args"])
            for off_val in ("0", "off", "OFF", "false", "no"):
                with self.subTest(prompt_batch_m5_autotune_off=off_val):
                    _, cfg_m5_off = dry_run_full(
                        16, "--mode", "linger", chip_brand="Apple M5", STRATA_METAL_AUTOTUNE=off_val
                    )
                    self.assertEqual(P.flag_value(cfg_m5_off["args"], "--prompt-batch"), "256")
            for chip, extra_pb, extra_env_pb, expected_pb in (
                ("Apple M5", ("--prompt-batch", "256"), {}, "256"),
                ("Apple M5", ("--prompt-batch", "1024"), {}, "1024"),
                ("Apple M4", ("--prompt-batch", "512"), {}, "512"),
                ("Apple M5", ("--prompt-batch", "512"), {"STRATA_METAL_AUTOTUNE": "0"}, "512"),
            ):
                with self.subTest(chip=chip, extra_pb=extra_pb, extra_env_pb=extra_env_pb):
                    _, cfg_ovr_pb = dry_run_full(
                        16, "--mode", "linger", *extra_pb, chip_brand=chip, **extra_env_pb
                    )
                    self.assertEqual(P.flag_value(cfg_ovr_pb["args"], "--prompt-batch"), expected_pb)

            # STRATA_METAL_GR_FUSED=1 defaults ON across ALL modes (overridable to 0),
            # and --trace / --trace-events opt-in forwards --trace-events cleanly
            for m in ("linger", "linger-batch2", "multi", "single", "single-lossless"):
                out_m, cfg_m = dry_run_full(16, "--mode", m)
                self.assertIn("STRATA_METAL_GR_FUSED=1", out_m, m)
                self.assertNotIn("--trace-events", cfg_m["args"], m)

            out_linger, cfg_linger_def = dry_run_full(16, "--mode", "linger")
            self.assertIn("STRATA_METAL_STAGE_SORT=1", out_linger)
            self.assertIn("STRATA_METAL_STAGERS=8", out_linger)
            self.assertNotIn("STRATA_METAL_BASINKV_QSA_PREFILL=", out_linger)
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--partial-window"), "4")
            self.assertNotIn("--window", cfg_linger_def["args"])
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--prefill-skip-weight"), "0.04")
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--checkpoint-dtype"), "bf16")
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--park-checkpoints"), "2")
            self.assertEqual(P.flag_value(cfg_linger_def["args"], "--conversation-cache-disk-mib"), "512")
            self.assertTrue(P.flag_value(cfg_linger_def["args"], "--conversation-cache-dir").endswith("/conv-disk"))

            env_gr0 = {**os.environ, "POLYSTRATA_TEST_RAM_GB": "16", "STRATA_METAL_GR_FUSED": "0",
                       "STRATA_METAL_BASINKV_QSA_PREFILL": "1"}
            proc_gr0 = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                 "--dry-run", "--mode", "linger", "--trace"],
                capture_output=True, text=True, check=True, env=env_gr0,
            )
            self.assertIn("STRATA_METAL_GR_FUSED=0", proc_gr0.stdout)
            self.assertIn("STRATA_METAL_BASINKV_QSA_PREFILL=1", proc_gr0.stdout)
            marker = "Config JSON ("
            idx = proc_gr0.stdout.index(marker)
            cfg_tr = json.loads(proc_gr0.stdout[proc_gr0.stdout.index("\n", idx) + 1:].strip())
            self.assertIn("--trace-events", cfg_tr["args"])

            out_qsa0, _ = dry_run_full(16, "--mode", "linger", STRATA_METAL_BASINKV_QSA_PREFILL="0")
            self.assertIn("STRATA_METAL_BASINKV_QSA_PREFILL=0", out_qsa0)

            # Explicit --mode linger --batch 1 escape hatch on 16 / 18 / 24 / 48 / 96 GB switches cleanly to 1-slot Q8_0 KV
            for ram_gb, exp_ctx, exp_conv, exp_sp, exp_snap, exp_budget in (
                (16, "24576", "1024", 512, "fp16", 0),
                (18, "24576", "1024", 512, "fp16", 0),
                (24, "24576", "1024", 512, "fp16", 0),
                (48, "65536", "2048", 2048, None, 0),
                (96, "131072", "8192", 8192, None, 0),
            ):
                with self.subTest(linger_batch1_ram_gb=ram_gb):
                    cfg_b1 = dry_run(ram_gb, "--mode", "linger", "--batch", "1")
                    a_b1 = cfg_b1["args"]
                    self.assertNotIn("parallel", cfg_b1)
                    self.assertEqual(P.flag_value(a_b1, "--max-context"), exp_ctx)
                    self.assertEqual(P.flag_value(a_b1, "--kv"), "q8_0")
                    self.assertEqual("--kv-whole" in a_b1, ram_gb >= 48)
                    self.assertNotIn("--basinkv", a_b1)
                    self.assertNotIn("--consensus-bias", a_b1)
                    self.assertEqual(P.flag_value(a_b1, "--conversation-cache-mib"), exp_conv)
                    self.assertEqual(cfg_b1["shared_prefix_mib"], exp_sp)
                    self.assertEqual(P.flag_value(a_b1, "--snap-dtype"), exp_snap)
                    self.assertEqual(cfg_b1["reasoning_budget_tokens"], exp_budget)

            # --mode multi: <48 GB defaults to native --kv nvfp4 + fp16 snapshots; >=48 GB stays on lossless
            # --kv-whole --kv q8_0 (unless explicit --basinkv is passed)
            for ram_gb in (16, 24, 36):
                cfg_m_lo = dry_run(ram_gb, "--mode", "multi")
                self.assertEqual(P.flag_value(cfg_m_lo["args"], "--kv"), "nvfp4", ram_gb)
                self.assertNotIn("--basinkv", cfg_m_lo["args"], ram_gb)
                self.assertEqual(P.flag_value(cfg_m_lo["args"], "--snap-dtype"), "fp16", ram_gb)
                self.assertNotIn("--kv-whole", cfg_m_lo["args"], ram_gb)
            for ram_gb in (48, 64, 96, 256):
                cfg_m_hi = dry_run(ram_gb, "--mode", "multi")
                a_m_hi = cfg_m_hi["args"]
                self.assertEqual(P.flag_value(a_m_hi, "--max-context"), "32768", ram_gb)
                self.assertIn("--kv-whole", a_m_hi, ram_gb)
                self.assertEqual(P.flag_value(a_m_hi, "--kv"), "q8_0", ram_gb)
                self.assertNotIn("--basinkv", a_m_hi, ram_gb)
                self.assertNotIn("--snap-dtype", a_m_hi, ram_gb)
                self.assertEqual(cfg_m_hi["parallel"], 2, ram_gb)
            cfg_m_bkv = dry_run(64, "--mode", "multi", "--basinkv")
            self.assertIn("--basinkv", cfg_m_bkv["args"])
            self.assertNotIn("--kv", cfg_m_bkv["args"])
            self.assertEqual(P.flag_value(cfg_m_bkv["args"], "--snap-dtype"), "fp16")
            self.assertNotIn("--kv-whole", cfg_m_bkv["args"])

            # Use the bundled vocabulary by default on <=24 GB Macs, off by default on >=32 GB Macs.
            # Explicit flags take priority over the environment, and empty env falls back to RAM tier.
            vocab_bin = str((RUN_QWEN4_SH.parent.parent / "data" / "draft_vocab.bin").resolve())
            for ram_gb in (16, 18, 24):
                for mode in ("linger", "multi", "single"):
                    with self.subTest(draft_vocab_default_on_ram_gb=ram_gb, mode=mode):
                        default = dry_run(ram_gb, "--mode", mode)["args"]
                        self.assertEqual(str(Path(P.flag_value(default, "--draft-vocab-file")).resolve()), vocab_bin)
                        self.assertEqual(default.count("--draft-vocab-file"), 1)
            for ram_gb in (32, 48, 64, 128):
                for mode in ("linger", "multi", "single"):
                    with self.subTest(draft_vocab_default_off_ram_gb=ram_gb, mode=mode):
                        default = dry_run(ram_gb, "--mode", mode)["args"]
                        self.assertNotIn("--draft-vocab-file", default)
            for ram_gb in (48, 128):
                for mode in ("linger", "multi", "single"):
                    with self.subTest(draft_vocab_explicit_on_ram_gb=ram_gb, mode=mode):
                        on = dry_run(ram_gb, "--mode", mode, "--draft-vocab")["args"]
                        self.assertEqual(str(Path(P.flag_value(on, "--draft-vocab-file")).resolve()), vocab_bin)
                        self.assertEqual(on.count("--draft-vocab-file"), 1)
            for ram_gb in (16, 48):
                for mode in ("linger", "multi", "single"):
                    with self.subTest(draft_vocab_last_flag_wins_ram_gb=ram_gb, mode=mode):
                        self.assertNotIn("--draft-vocab-file",
                                         dry_run(ram_gb, "--mode", mode, "--draft-vocab", "--no-draft-vocab")["args"])
                        self.assertEqual(
                            dry_run(ram_gb, "--mode", mode, "--no-draft-vocab", "--draft-vocab")["args"].count("--draft-vocab-file"),
                            1,
                        )
            _, disabled_env = dry_run_full(16, USE_DRAFT_VOCAB="0")
            self.assertNotIn("--draft-vocab-file", disabled_env["args"])
            for ram_gb in (48, 128):
                _, enabled_env = dry_run_full(ram_gb, USE_DRAFT_VOCAB="1")
                self.assertEqual(str(Path(P.flag_value(enabled_env["args"], "--draft-vocab-file")).resolve()), vocab_bin)
                self.assertEqual(enabled_env["args"].count("--draft-vocab-file"), 1)
            _, cli_on_beats_env = dry_run_full(16, "--draft-vocab", USE_DRAFT_VOCAB="0")
            self.assertEqual(str(Path(P.flag_value(cli_on_beats_env["args"], "--draft-vocab-file")).resolve()), vocab_bin)
            self.assertEqual(cli_on_beats_env["args"].count("--draft-vocab-file"), 1)
            _, cli_off_beats_env = dry_run_full(48, "--no-draft-vocab", USE_DRAFT_VOCAB="1")
            self.assertNotIn("--draft-vocab-file", cli_off_beats_env["args"])
            _, empty_env_lo = dry_run_full(16, USE_DRAFT_VOCAB="")
            self.assertEqual(str(Path(P.flag_value(empty_env_lo["args"], "--draft-vocab-file")).resolve()), vocab_bin)
            self.assertEqual(empty_env_lo["args"].count("--draft-vocab-file"), 1)
            _, empty_env_hi = dry_run_full(48, USE_DRAFT_VOCAB="")
            self.assertNotIn("--draft-vocab-file", empty_env_hi["args"])

            # --api-monitor is opt-in (default off, sets cfg["api_monitor"] = True when passed, documented in --help)
            out_base, cfg_base_mon = dry_run_full(16, "--mode", "linger")
            self.assertNotIn("api_monitor", cfg_base_mon)
            self.assertNotIn("STRATA_TRACE_EVENTS=", out_base)
            cfg_mon = dry_run(16, "--mode", "linger", "--api-monitor")
            self.assertIs(cfg_mon.get("api_monitor"), True)
            help_out = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--help"], capture_output=True, text=True, check=True
            ).stdout
            self.assertIn("--api-monitor", help_out)
            self.assertIn("<32 GB M1–M4 默认 256、M5+ 默认 512", help_out)

            # STRATA_TRACE_EVENTS is passed through cleanly in --dry-run ENV summary when set
            out_te, _ = dry_run_full(16, "--mode", "linger", extra_env={"STRATA_TRACE_EVENTS": "1"})
            self.assertIn("STRATA_TRACE_EVENTS=1", out_te)
            out_te0, _ = dry_run_full(16, "--mode", "linger", extra_env={"STRATA_TRACE_EVENTS": "0"})
            self.assertIn("STRATA_TRACE_EVENTS=0", out_te0)

            # --dflash2 and --mmproj support
            dflash_dir = Path(td) / "qwen4-dflash2"
            dflash_dir.mkdir()
            mmproj_file = Path(td) / "mmproj-BF16.gguf"
            mmproj_file.write_bytes(b"GGUF")

            # --dflash2 without --batch (or with --batch 0) disables batch for full 7-draft solo window
            for extra_b in ((), ("--batch", "0")):
                cfg_df = dry_run(256, "--mode", "linger", "--dflash2", str(dflash_dir), *extra_b)
                self.assertNotIn("parallel", cfg_df)
                self.assertNotIn("--batch-mtp", cfg_df["args"])
                self.assertNotIn("--window", cfg_df["args"])
                self.assertEqual(P.flag_value(cfg_df["args"], "--dflash2"), str(dflash_dir.resolve()))
                self.assertEqual(cfg_df.get("drafting"), "dflash2")
                self.assertIn("--kv-whole", cfg_df["args"])
                self.assertEqual(P.flag_value(cfg_df["args"], "--max-context"), "131072")

            # --dflash2 combined with explicit --batch > 0 prints a clear note on stderr and passes both through
            env_df = {**os.environ, "POLYSTRATA_TEST_RAM_GB": "256"}
            proc_df = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                 "--dry-run", "--mode", "linger", "--dflash2", str(dflash_dir), "--batch", "4"],
                capture_output=True, text=True, check=True, env=env_df,
            )
            self.assertIn("--dflash2", proc_df.stderr)
            self.assertIn("--batch 4", proc_df.stderr)
            idx_df = proc_df.stdout.index("Config JSON (")
            cfg_df_b4 = json.loads(proc_df.stdout[proc_df.stdout.index("\n", idx_df) + 1:].strip())
            self.assertEqual(cfg_df_b4["parallel"], 4)
            self.assertEqual(P.flag_value(cfg_df_b4["args"], "--dflash2"), str(dflash_dir.resolve()))

            # --mmproj populates serve.server's "vision" config block
            env_mm = {**os.environ, "POLYSTRATA_TEST_RAM_GB": "96", "POLYSTRATA_VISION_BIN": "/opt/bin/strata-vision"}
            proc_mm = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                 "--dry-run", "--mode", "linger", "--mmproj", str(mmproj_file)],
                capture_output=True, text=True, check=True, env=env_mm,
            )
            idx_mm = proc_mm.stdout.index("Config JSON (")
            cfg_mm = json.loads(proc_mm.stdout[proc_mm.stdout.index("\n", idx_mm) + 1:].strip())
            self.assertEqual(cfg_mm["vision"]["exe"], "/opt/bin/strata-vision")
            self.assertEqual(Path(cfg_mm["vision"]["mmproj"]).resolve(), mmproj_file.resolve())
            self.assertEqual(Path(cfg_mm["vision"]["model"]).resolve(), model_file.resolve())
            self.assertTrue(cfg_mm["vision"]["gpu"])
            self.assertEqual(cfg_mm["vision"]["max_tokens"], 1024)

            cfg_24_ll = dry_run(24, "--mode", "linger", "--lossless")
            for approx in ("--dense-requant", "--skip-weight", "--cache-bias", "--consensus-bias"):
                self.assertNotIn(approx, cfg_24_ll["args"])
            self.assertEqual(cfg_24_ll["parallel"], 2)

            cfg_64_fast = dry_run(64, "--mode", "linger", "--force-fast")
            self.assertEqual(P.flag_value(cfg_64_fast["args"], "--dense-requant"), "q4_k")
            self.assertEqual(P.flag_value(cfg_64_fast["args"], "--consensus-bias"), "0.8")

            # Explicit --mode linger-batch2 on 16 GB yields full 32K 2-slot native NVFP4 KV (conv 1024)
            cfg_lb2 = dry_run(16, "--mode", "linger-batch2")
            a_lb2 = cfg_lb2["args"]
            self.assertEqual(P.flag_value(a_lb2, "--max-context"), "32768")
            self.assertEqual(cfg_lb2["parallel"], 2)
            self.assertEqual(cfg_lb2["max_active_decode"], 2)
            self.assertEqual(cfg_lb2["decode_quantum"], 8)
            self.assertEqual(P.flag_value(a_lb2, "--kv"), "nvfp4")
            self.assertNotIn("--basinkv", a_lb2)
            self.assertNotIn("--kv-whole", a_lb2)
            self.assertEqual(P.flag_value(a_lb2, "--conversation-cache-mib"), "1024")
            self.assertEqual(P.flag_value(a_lb2, "--batch-mtp"), "auto")
            self.assertEqual(P.flag_value(a_lb2, "--consensus-bias"), "0.8")
            self.assertEqual(P.flag_value(a_lb2, "--snap-dtype"), "fp16")
            self.assertEqual(a_lb2.count("--snap-dtype"), 1)

            # --save-profile passes exact strata-poly --expert-profile flag (and dry-run creates no dirs)
            profile_target = Path(td) / "new-profiles" / "expert-profile-linger.txt"
            cfg_prof = dry_run(16, "--mode", "linger", "--save-profile", str(profile_target))
            self.assertEqual(P.flag_value(cfg_prof["args"], "--expert-profile"), str(profile_target.resolve()))
            self.assertFalse(profile_target.parent.exists())

            cfg_multi = dry_run(16, "--mode", "multi")
            self.assertEqual(P.flag_value(cfg_multi["args"], "--max-context"), "32768")
            self.assertEqual(cfg_multi["parallel"], 2)
            self.assertEqual(P.flag_value(cfg_multi["args"], "--kv"), "nvfp4")
            self.assertNotIn("--basinkv", cfg_multi["args"])
            self.assertNotIn("--kv-whole", cfg_multi["args"])

            # Binary --help compatibility check for Metal --kv nvfp4:
            # an older strata-poly without "nvfp4.*Apple Silicon Metal" falls back to --kv q8_0 with a warning,
            # while a current binary advertising Metal nvfp4 keeps --kv nvfp4 cleanly.
            old_stub = Path(td) / "strata-poly-old"
            old_stub.write_text(
                "#!/bin/sh\necho '  --kv fmt   nvfp4 (alias fp4, Qwen4 on CUDA SM80+)' >&2\nexit 2\n",
                encoding="utf-8",
            )
            old_stub.chmod(0o755)
            new_stub = Path(td) / "strata-poly-new"
            new_stub.write_text(
                "#!/bin/sh\necho '  --kv fmt   nvfp4 (alias fp4, Qwen4 on CUDA SM80+ and Apple Silicon Metal: native unrotated)' >&2\nexit 2\n",
                encoding="utf-8",
            )
            new_stub.chmod(0o755)
            env_base = {k: v for k, v in os.environ.items()
                        if not k.startswith(("STRATA_", "POLYSTRATA_")) and k != "USE_DRAFT_VOCAB"}
            env_base.update(POLYSTRATA_TEST_RAM_GB="16", POLYSTRATA_TEST_CHIP="Apple M4")
            proc_old = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                 "--dry-run", "--mode", "linger"],
                capture_output=True, text=True, check=True,
                env={**env_base, "POLYSTRATA_BIN": str(old_stub)},
            )
            idx_old = proc_old.stdout.index("Config JSON (")
            cfg_old = json.loads(proc_old.stdout[proc_old.stdout.index("\n", idx_old) + 1:].strip())
            self.assertEqual(P.flag_value(cfg_old["args"], "--kv"), "q8_0")
            self.assertIn("2-slot Q8_0 compact", proc_old.stdout)
            self.assertNotIn("2-slot NVFP4 compact", proc_old.stdout)
            self.assertIn("--kv nvfp4", proc_old.stderr)
            self.assertIn("q8_0", proc_old.stderr)

            proc_new = subprocess.run(
                ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                 "--dry-run", "--mode", "linger"],
                capture_output=True, text=True, check=True,
                env={**env_base, "POLYSTRATA_BIN": str(new_stub)},
            )
            idx_new = proc_new.stdout.index("Config JSON (")
            cfg_new = json.loads(proc_new.stdout[proc_new.stdout.index("\n", idx_new) + 1:].strip())
            self.assertEqual(P.flag_value(cfg_new["args"], "--kv"), "nvfp4")
            self.assertNotIn("回退到 --kv q8_0", proc_new.stderr)

            # single-lossless (16 GB) and >=48 GB linger disable approximation flags while keeping lossless KV caches
            for ram_gb, extra, exp_conv, exp_sp in (
                (16, ("--mode", "single-lossless"), "1024", "512"),
                (64, ("--mode", "linger"), "2048", "2048"),
                (256, ("--mode", "linger"), "8192", "8192"),
            ):
                cfg_ll = dry_run(ram_gb, *extra)
                for approx in ("--dense-requant", "--skip-weight", "--cache-bias",
                               "--prefill-cache-bias", "--prefill-cache-bias-max", "--consensus-bias"):
                    self.assertNotIn(approx, cfg_ll["args"])
                self.assertEqual(P.flag_value(cfg_ll["args"], "--conversation-cache-mib"), exp_conv)
                self.assertEqual(P.flag_value(cfg_ll["args"], "--shared-prefix-mib"), exp_sp)
                self.assertEqual(cfg_ll["effort_position"], "start")
                if ram_gb <= 24:
                    self.assertEqual(P.flag_value(cfg_ll["args"], "--snap-dtype"), "fp16")
                else:
                    self.assertNotIn("--snap-dtype", cfg_ll["args"])

    @unittest.skipIf(sys.platform == "win32", "run-qwen4.sh is a macOS Apple Silicon bash launcher")
    def test_run_qwen4_launcher_forwards_pin_dir_to_config_json(self):
        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "Qwen4-35B-A3B-00001-of-00002.gguf"
            model_file.write_bytes(b"GGUF")
            cache_dir = Path(td) / "cache"
            work_cwd = Path(td) / "caller-cwd"
            work_cwd.mkdir()
            env = {**os.environ, "POLYSTRATA_TEST_RAM_GB": "16", "POLYSTRATA_TEST_CHIP": "Apple M4"}

            def render_cfg(*extra: str, cwd: Path | None = None) -> dict:
                proc = subprocess.run(
                    ["bash", str(RUN_QWEN4_SH), "--model", str(model_file), "--cache-dir", str(cache_dir),
                     "--dry-run", "--mode", "linger", *extra],
                    capture_output=True, text=True, check=True, env=env,
                    cwd=str(cwd) if cwd is not None else None,
                )
                idx = proc.stdout.index("Config JSON (")
                raw = proc.stdout[proc.stdout.index("\n", idx) + 1:].strip()
                self.assertFalse(cache_dir.exists())
                return json.loads(raw)

            def assert_canonical_pin_dir(cfg: dict, expected: str) -> None:
                args = cfg["args"]
                self.assertEqual(cfg.get("pin_dir"), expected)
                self.assertEqual(P.flag_value(args, "--pin-dir"), expected)
                self.assertEqual(args.count("--pin-dir"), 1, args)
                self.assertFalse(any(a.startswith("--pin-dir=") for a in args), args)

            # 1) Omitting --pin-dir leaves "pin_dir" absent from runtime JSON and engine args (opt-in preserved).
            cfg_base = render_cfg()
            self.assertNotIn("pin_dir", cfg_base)
            self.assertNotIn("--pin-dir", cfg_base["args"])
            self.assertFalse(any(a.startswith("--pin-dir=") for a in cfg_base["args"]))

            # 2) First-class `--pin-dir /custom/pins` emits matching JSON pin_dir and single two-token --pin-dir.
            cfg_first_class = render_cfg("--pin-dir", "/custom/pins")
            assert_canonical_pin_dir(cfg_first_class, "/custom/pins")

            # 3) Space-separated `-- --pin-dir /path/to/pins` populates cfg["pin_dir"] and keeps single canonical flag.
            cfg_space = render_cfg("--", "--pin-dir", "/path/to/pins")
            assert_canonical_pin_dir(cfg_space, "/path/to/pins")

            # 4) Equals form `-- --pin-dir=/path/to/eq-pins` is normalized to two-token `--pin-dir <path>`
            #    (strata-poly rejects `--pin-dir=` as unknown option).
            cfg_eq = render_cfg("--", "--pin-dir=/path/to/eq-pins")
            assert_canonical_pin_dir(cfg_eq, "/path/to/eq-pins")

            # 5) Relative `--pin-dir ./rel-pins` and `-- --pin-dir=./rel-eq-pins` resolve against caller cwd.
            cfg_rel_fc = render_cfg("--pin-dir", "./rel-pins", cwd=work_cwd)
            assert_canonical_pin_dir(cfg_rel_fc, str(work_cwd.resolve() / "rel-pins"))
            cfg_rel_eq = render_cfg("--", "--pin-dir=./rel-eq-pins", cwd=work_cwd)
            assert_canonical_pin_dir(cfg_rel_eq, str(work_cwd.resolve() / "rel-eq-pins"))

            # 6) Combined `--pin-dir /a/pins -- --pin-dir /b/pins`: last non-empty wins, single two-token flag.
            cfg_both = render_cfg("--pin-dir", "/a/pins", "--", "--pin-dir", "/b/pins")
            assert_canonical_pin_dir(cfg_both, "/b/pins")

            # 7) Combined `--pin-dir /a/pins -- --pin-dir ""`: trailing empty does not clobber earlier non-empty.
            for trailing in (("--pin-dir", ""), ("--pin-dir=",), ("--", "--pin-dir", ""), ("--", "--pin-dir=")):
                with self.subTest(trailing=trailing):
                    cfg_keep = render_cfg("--pin-dir", "/a/pins", *trailing)
                    assert_canonical_pin_dir(cfg_keep, "/a/pins")

            # 8) Multiple occurrences: last non-empty value wins, all raw --pin-dir[=] tokens normalized away.
            cfg_multi = render_cfg(
                "--", "--pin-dir", "/first/pins", "--pin-dir=/second/pins", "--pin-dir=", "--pin-dir", ""
            )
            assert_canonical_pin_dir(cfg_multi, "/second/pins")

            # 9) Empty/dangling `-- --pin-dir= --pin-dir` leaves "pin_dir" absent and strips broken tokens from args.
            cfg_empty = render_cfg("--", "--pin-dir=", "--pin-dir")
            self.assertNotIn("pin_dir", cfg_empty)
            self.assertNotIn("--pin-dir", cfg_empty["args"])
            self.assertFalse(any(a.startswith("--pin-dir=") for a in cfg_empty["args"]))


class _SubwordTok(ByteTokenizer):
    """Word/punctuation-level stand-in tokenizer (~3-4 chars/token) for testing realistic BPE-period
    repeating cycles (e.g. 65-85 token prose + structural-tag loops)."""

    _CHUNK_RE = re.compile(r"</?[A-Za-z_]+(?:=[A-Za-z_]+)?>|[A-Za-z0-9_]+|\s+|[^\sA-Za-z0-9_]+")

    def __init__(self):
        self._s2id: dict[str, int] = {}
        self._id2s: dict[int, str] = {}
        self._next = 1000

    def _intern(self, piece: str) -> int:
        tid = self._s2id.get(piece)
        if tid is None:
            tid = self._next
            self._next += 1
            self._s2id[piece] = tid
            self._id2s[tid] = piece
        return tid

    def encode_marked(self, text, parse_special=False, plain=()):
        out, marks, i = [], [], 0
        while i < len(text):
            matched_special = False
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    marks.append((i, len(out)))
                    matched_special = True
                    break
            if matched_special:
                continue
            nxt = len(text)
            for s in self.SPECIALS:
                if parse_special or s in self.ALWAYS:
                    pos = text.find(s, i)
                    if pos >= 0 and pos < nxt:
                        nxt = pos
            seg = text[i:nxt]
            for m in self._CHUNK_RE.finditer(seg):
                out.append(self._intern(m.group(0)))
            i = nxt
        return out, marks

    def decode(self, ids, errors="replace"):
        parts = []
        for t in ids:
            if t >= 1000:
                parts.append(self._id2s[t])
            elif t >= 256:
                parts.append(self.SPECIALS[t - 256])
            else:
                parts.append(bytes([t]).decode("utf-8", errors=errors))
        return "".join(parts)


class TestDegenerateLoopCircuitBreaker(unittest.TestCase):
    """Phase B: 3-bit malformed tool-call / orphan structural-tag loop guard + zero false-positive suite."""

    BASH_TOOLS = [{
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    }]
    WRITE_TOOLS = [{
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    }]

    def _serve_scripted(self, reply: str, *, thinking: bool = False, tok=None):
        tok = tok or ByteTokenizer()
        tpl = ChatTemplate(QWEN4_TPL)
        eng = MockEngine(tok, reply, max_context=32768)
        svc = Service(eng, tok, tpl, model_name="qwen4-35b-a3b")
        svc.effort_end = True
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        return svc, httpd, port

    def _post_raw(self, port: int, path: str, body: dict) -> tuple[int, str]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _get_text(self, port: int, path: str) -> str:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
            return resp.read().decode("utf-8")

    def test_malformed_tool_call_and_orphan_tag_loop_breaks_early_across_apis(self):
        # Exact Phase 3 live 3-bit IQ3_XXS failure: `<tool_call>bash>` followed by `</reasoning>`/`</think>` loop
        runaway = "<tool_call>bash>\n" + ("</reasoning>\n</think>\n" * 400)
        svc, httpd, port = self._serve_scripted(runaway)
        try:
            # 1) OpenAI Chat non-streaming -> stops cleanly well below 128 repeated tokens, finish_reason='length'
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                st, raw = self._post_raw(port, "/v1/chat/completions", {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": self.BASH_TOOLS,
                    "reasoning_effort": "none",
                    "max_tokens": 6144,
                })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertLessEqual(body["usage"]["completion_tokens"], 128)
            self.assertIn("[strata] degenerate loop guard triggered", out.getvalue())

            # 2) OpenAI Chat SSE streaming -> emits valid finish_reason='length' chunk and ends with [DONE]
            st, sse = self._post_raw(port, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 6144,
                "stream": True,
            })
            self.assertEqual(st, 200)
            self.assertIn("data: [DONE]", sse)
            chunks = [json.loads(line[6:]) for line in sse.splitlines()
                      if line.startswith("data: {")]
            self.assertTrue(any(c["choices"][0].get("finish_reason") == "length" for c in chunks), chunks)

            # 3) Anthropic /v1/messages -> clean max_tokens stop_reason (no crash)
            st, raw_anth = self._post_raw(port, "/v1/messages", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
                "max_tokens": 6144,
            })
            self.assertEqual(st, 200)
            anth = json.loads(raw_anth)
            self.assertEqual(anth["stop_reason"], "max_tokens")
            self.assertLessEqual(anth["usage"]["output_tokens"], 128)

            # 4) OpenAI /v1/responses -> clean incomplete status (max_output_tokens)
            st, raw_resp = self._post_raw(port, "/v1/responses", {
                "model": "qwen4-35b-a3b",
                "input": "hi",
                "reasoning": {"effort": "none"},
                "max_output_tokens": 6144,
            })
            self.assertEqual(st, 200)
            resp_obj = json.loads(raw_resp)
            self.assertEqual(resp_obj["status"], "incomplete")
            self.assertEqual(resp_obj["incomplete_details"]["reason"], "max_output_tokens")

            # 5) /metrics JSON and /metrics/prometheus expose degenerate_loop_aborts counter
            metrics = json.loads(self._get_text(port, "/metrics"))
            self.assertEqual(metrics["totals"]["degenerate_loop_aborts"], 4)
            prom = self._get_text(port, "/metrics/prometheus")
            self.assertIn("strata:degenerate_loop_aborts_total 4", prom)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_repeating_ngram_tag_loop_and_open_tool_call_loop_break_within_128_tokens(self):
        # A) Interstitial text between repeating tags (bypasses consecutive-tag check -> caught by 128-tok n-gram rule)
        tag_ngram_loop = "oops </reasoning> ok </think>\n" * 60   # 30-byte cycle -> 128 bytes in ByteTokenizer
        svc, httpd, port = self._serve_scripted(tag_ngram_loop)
        try:
            st, raw = self._post_raw(port, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertEqual(body["usage"]["completion_tokens"], 128)
            self.assertEqual(svc.totals["degenerate_loop_aborts"], 1)
        finally:
            httpd.shutdown()
            httpd.server_close()

        # B) Malformed `<tool_call>bash>` followed by non-tag repeating text -> caught within 128 repeated tokens
        malformed_prefix = "<tool_call>bash>\n"
        malformed_loop = malformed_prefix + ("echo hello && " * 80)
        svc2, httpd2, port2 = self._serve_scripted(malformed_loop)
        try:
            st, raw = self._post_raw(port2, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "run"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertLessEqual(body["usage"]["completion_tokens"], len(malformed_prefix) + 128)
            self.assertEqual(svc2.totals["degenerate_loop_aborts"], 1)
        finally:
            httpd2.shutdown()
            httpd2.server_close()

        # C) Realistic Phase 3 Turn 1 P0 failure: 65-85 token prose + `</reasoning>` + `<tool_call><function=bash>`
        #    repeating cycle WITHOUT prior malformed `<tool_call>bash>` -> caught by extended p<=128 rule at 3x period
        sw_tok = _SubwordTok()
        phase3_cycle = (
            "<tool_call>\n<function=bash>\n<parameter=command>\n"
            'teamhub message send --room general --text "Hello! How can I help you today?"\n'
            "</reasoning>The user said \"hi\" so I should greet them warmly and send a friendly message "
            "via teamhub right away without extra delay.\n\n"
        )
        cycle_len = len(sw_tok.encode(phase3_cycle, parse_special=True))
        self.assertTrue(65 <= cycle_len <= 85, f"expected 65..85 token cycle, got {cycle_len}")
        svc_p3, httpd_p3, port_p3 = self._serve_scripted(phase3_cycle * 30, tok=sw_tok)
        try:
            st, raw = self._post_raw(port_p3, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertEqual(body["usage"]["completion_tokens"], 3 * cycle_len)
            self.assertEqual(svc_p3.totals["degenerate_loop_aborts"], 1)
        finally:
            httpd_p3.shutdown()
            httpd_p3.server_close()

        # D) Realistic Phase 3 Turn 1 P0 failure with initial `<tool_call>bash>` AND alternating non-verbatim prose
        #    (so it never locks into a verbatim period) -> caught early by nested malformed tool-loop guard
        sw_tok2 = _SubwordTok()
        alt_a = (
            "<tool_call>\n<function=bash>\n<parameter=command>\n"
            'teamhub message send --text "Hi there, version A"\n'
            "</reasoning>The user greeted me with hi so let me reply cleanly via bash.\n"
        )
        alt_b = (
            "<tool_call>\n<function=bash>\n<parameter=command>\n"
            'teamhub message send --text "Hello again, version B"\n'
            "</reasoning>I noticed the user said hello so I will send a quick response now.\n"
        )
        non_verbatim_p3 = "<tool_call>bash>\n" + "".join(
            f"{alt_a if i % 2 == 0 else alt_b}note_{i}\n" for i in range(20)
        )
        svc_p3b, httpd_p3b, port_p3b = self._serve_scripted(non_verbatim_p3, tok=sw_tok2)
        try:
            st, raw = self._post_raw(port_p3b, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            self.assertLess(body["usage"]["completion_tokens"], 400)
            self.assertEqual(svc_p3b.totals["degenerate_loop_aborts"], 1)
        finally:
            httpd_p3b.shutdown()
            httpd_p3b.server_close()

        # E) Repeated reasoning inside `<think>...</think>` must NOT trigger the answering/tool-call loop guard
        #    and normal answer after `</think>` completes with finish_reason='stop'
        thinking_then_answer = ("step </reasoning> check\n" * 20) + "</think>All good, here is the answer."
        svc3, httpd3, port3 = self._serve_scripted(thinking_then_answer)
        try:
            st, raw = self._post_raw(port3, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "think"}],
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "stop")
            self.assertEqual(body["choices"][0]["message"]["content"], "All good, here is the answer.")
            self.assertEqual(svc3.totals["degenerate_loop_aborts"], 0)
        finally:
            httpd3.shutdown()
            httpd3.server_close()

    def test_zero_false_positives_on_valid_code_json_tables_assertions_and_prose(self):
        tok = ByteTokenizer()

        nested_code = (
            "function buildConfig(items: Array<Record<string, unknown>>): Record<string, unknown> {\n"
            + "".join(f"    if (items.length > {i}) {{\n" for i in range(12))
            + "        const nested = {{{{{{{{ value: 42 }}}}}}}};\n"
            + "        return nested;\n"
            + ("    }\n" * 12)
            + "}\n"
            + "def check_matrix():\n"
            + "".join(f"    assert compute_row({i}, {i + 1}) == {2 * i + 1}\n" for i in range(40))
            + "func handle(w http.ResponseWriter, r *http.Request) {\n"
            + "".join(f'    if r.Header.Get("X-Key-{i}") != "" {{\n        w.WriteHeader(200)\n    }}\n' for i in range(20))
            + "}\n"
        )
        long_json = json.dumps(
            [{"id": i, "name": f"worker_{i}", "status": "ok", "tags": ["a", "b"], "meta": {"n": i * 3}}
             for i in range(80)],
            indent=2,
        )
        # Even a JSON array with repeated identical entries in normal content must NEVER trigger
        repeated_json_content = "[\n" + '  {"ok": true, "value": 0},\n' * 40 + '  {"ok": true, "value": 0}\n]'
        markdown_table = (
            "| Metric | Before | After | Delta | Status |\n"
            "| --- | --- | --- | --- | --- |\n"
            + "".join(f"| Turn {i} latency | {10 + i}.2s | {1 + i % 5}.4s | -{80 + i % 10}% | PASS |\n"
                      for i in range(60))
        )
        html_and_prose = (
            "<div>" * 12 + "Hello world" + "</div>" * 12 + "\n\n"
            + "这是一段正常的中文技术说明，用于验证循环检测器不会误伤中文段落与技术文档。" * 3
            + "\nIn English, mentioning <tool_call> or </think> once in documentation is completely valid.\n"
        )
        valid_multi_tools = "".join(
            f"<tool_call>\n<function=bash>\n<parameter=command>ls -la /tmp/dir_{i}</parameter>\n</function>\n</tool_call>\n"
            for i in range(5)
        )

        # Valid repetitive JSON and markdown payloads inside a well-formed `write` tool call (`state="call"`)
        repetitive_json_fixture = "[\n" + '  {"status": "pending", "retries": 0},\n' * 25 + '  {"status": "pending", "retries": 0}\n]'
        repetitive_md_table = "| A | B | C |\n| --- | --- | --- |\n" + ("| TBD | TBD | TBD |\n" * 25)
        docs_with_tags_in_write = "\n".join(
            f"Example {i}: the parser ignores stray </reasoning> before a valid <tool_call> block for tool_{i}."
            for i in range(6)
        )

        # 1) Direct DegenerateLoopGuard stress test across all valid payloads (both byte and subword tokenizers)
        for tok_name, active_tok in (("byte", tok), ("subword", _SubwordTok())):
            for name, payload, state in (
                ("nested_code_and_assertions", nested_code, "content"),
                ("long_json_array", long_json, "content"),
                ("repeated_json_content", repeated_json_content, "content"),
                ("markdown_table", markdown_table, "content"),
                ("html_and_zh_en_prose", html_and_prose, "content"),
                ("valid_multi_tools", valid_multi_tools, "content"),
                ("braces_and_indent_in_tool", ("    " * 60) + ("}" * 160) + ("|---" * 50), "call"),
                ("valid_code_in_tool_call", nested_code, "call"),
                ("valid_json_in_tool_call", long_json, "call"),
                ("valid_table_in_tool_call", markdown_table, "call"),
                ("valid_write_25_repeated_json_rows", repetitive_json_fixture, "call"),
                ("valid_write_25_repeated_md_rows", repetitive_md_table, "call"),
                ("valid_write_docs_with_tag_examples", docs_with_tags_in_write, "call"),
            ):
                guard = DegenerateLoopGuard(active_tok)
                ids = active_tok.encode(payload, parse_special=True)
                for t in ids:
                    hit = guard.feed(t, active_tok.decode([t]), state=state)
                    self.assertIsNone(hit, f"false positive ({tok_name}) on {name}: {hit}")

        # 2) End-to-end HTTP checks for valid `write` tool calls with 25 repeated JSON objects,
        #    25 repeated markdown rows, and docs mentioning </reasoning>/<tool_call> -> finish_reason='tool_calls'
        for filename, content_body in (
            ("fixtures.json", repetitive_json_fixture),
            ("table.md", repetitive_md_table),
            ("docs/prompt.md", docs_with_tags_in_write),
        ):
            write_reply = (
                "<tool_call>\n<function=write>\n"
                f"<parameter=path>{filename}</parameter>\n"
                f"<parameter=content>\n{content_body}\n</parameter>\n"
                "</function>\n</tool_call>"
            )
            svc_w, httpd_w, port_w = self._serve_scripted(write_reply, tok=_SubwordTok())
            try:
                st, raw = self._post_raw(port_w, "/v1/chat/completions", {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": f"write {filename}"}],
                    "tools": self.WRITE_TOOLS,
                    "reasoning_effort": "none",
                    "max_tokens": 4096,
                })
                self.assertEqual(st, 200)
                body = json.loads(raw)
                self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls", f"false abort on {filename}")
                self.assertEqual(len(body["choices"][0]["message"]["tool_calls"]), 1)
                self.assertEqual(svc_w.totals["degenerate_loop_aborts"], 0)
            finally:
                httpd_w.shutdown()
                httpd_w.server_close()

        # 3) End-to-end HTTP check with valid bash tool call containing real code/JSON/table -> finish_reason='tool_calls'
        valid_call_reply = (
            "<tool_call>\n<function=bash>\n<parameter=command>\n"
            "cat <<'EOF'\n" + markdown_table[:800] + "\nEOF\n"
            "</parameter>\n</function>\n</tool_call>"
        )
        svc, httpd, port = self._serve_scripted(valid_call_reply)
        try:
            st, raw = self._post_raw(port, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "write table"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(len(body["choices"][0]["message"]["tool_calls"]), 1)
            self.assertEqual(svc.totals["degenerate_loop_aborts"], 0)
        finally:
            httpd.shutdown()
            httpd.server_close()

        # 3) An earlier unreadable <tool_call> followed by a valid tool call must not poison
        # subsequent normal repeated JSON content in `content` state.
        recovered_reply = (
            "<tool_call>\n<function=nonexistent_tool>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=bash>\n<parameter=command>echo ok</parameter>\n</function>\n</tool_call>\n"
            + repeated_json_content
        )
        svc, httpd, port = self._serve_scripted(recovered_reply)
        try:
            st, raw = self._post_raw(port, "/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "check"}],
                "tools": self.BASH_TOOLS,
                "reasoning_effort": "none",
                "max_tokens": 4096,
            })
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(svc.totals["degenerate_loop_aborts"], 0)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
