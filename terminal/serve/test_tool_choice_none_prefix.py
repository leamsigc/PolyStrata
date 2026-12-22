"""Regression tests for tool_choice="none" KV prefix preservation and tool-call suppression.

Verifies that when tools are declared and tool_choice is "none" (OpenAI /v1/chat/completions,
/v1/responses) or {"type": "none"} (Anthropic /v1/messages):
  1. Prompt token IDs [0..K] are bit-for-bit identical to tool_choice="auto" with the same
     tools and messages (preserving full KV cache reuse on summary/non-tool turns).
  2. When tools are absent/empty, no tool block is rendered.
  3. On engines advertising logit_bias=1, the model family's single-token tool-call opening
     marker(s) are hard-banned (-100.0) without banning thinking/stop tokens, and compose
     cleanly with client logit_bias, script_filter, response_format, and thinking continuations.
  4. Even if an engine lacks logit_bias or outputs tool markup in plain tokens, parsers across
     every model family (Qwen4, Inkling 2, GLM, Gemma 4, DeepSeek V4, LFM2.5, Hy4) never emit
     OpenAI tool_calls, Anthropic tool_use, or Responses function_call items in either
     streaming or non-streaming mode.
"""
from __future__ import annotations

import gzip
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import hy4_dialect
from serve.frontend import ChatTemplate, DSML, GEMMA_CALL, LFM2_CALL, OutputParser
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve
from serve.test_family_parsers import CALLS, FAMILIES, JSON_CALL, MATRIX, TOOL as FAMILY_TOOL, Tokens as FamilyTokens

HERE = Path(__file__).resolve().parent
QWEN4_TEMPLATE = HERE / "fixtures" / "qwen4_template.jinja"
HY4_TEMPLATE = HERE.parent / "tests" / "data" / "hy4" / "chat_template.jinja"
DEFAULT_TEMPLATE = HERE / "chat_template.jinja"

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the repository for files and text.",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file by path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]

ANTHROPIC_TOOLS = [
    {
        "name": "search",
        "description": "Search the repository for files and text.",
        "input_schema": {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a file by path.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
]

RESPONSES_TOOLS = [
    {
        "type": "function",
        "name": "search",
        "description": "Search the repository for files and text.",
        "parameters": {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        },
    },
]


class Qwen4Tokens(ByteTokenizer):
    """ByteTokenizer with Qwen4 control/tool special tokens as single IDs."""

    pre = "qwen4"
    SPECIALS = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
    ]
    ALWAYS = ("<think>", "</think>", "<tool_call>", "</tool_call>")

    def __init__(self):
        self.tokens = [bytes([i]).decode("latin1") for i in range(256)] + list(self.SPECIALS)


class InklingTokens(FamilyTokens):
    """Inkling 2 tokenizer with vocabulary table for logit_bias bounds checks."""

    def __init__(self):
        super().__init__("inkling", "inkling2")
        self.tokens = [bytes([i]).decode("latin1") for i in range(256)] + list(self.SPECIALS)


class Hy4Tokens(ByteTokenizer):
    """Hy4-Flash tokenizer with Hy4 control/tool special tokens as single IDs."""

    pre = "hy4"
    SPECIALS = [
        "<｜hy_start:opensource｜>",
        "<｜hy_middle:opensource｜>",
        "<｜hy_end:opensource｜>",
        "<｜reasoning_mode:opensource｜>",
        hy4_dialect.THINK,
        hy4_dialect.THINK_END,
        hy4_dialect.CALLS,
        hy4_dialect.CALLS_END,
        hy4_dialect.CALL,
        hy4_dialect.CALL_END,
        hy4_dialect.KEY,
        hy4_dialect.KEY_END,
        hy4_dialect.VAL,
        hy4_dialect.VAL_END,
        "<tool_response:opensource>",
        "</tool_response:opensource>",
    ]

    def __init__(self):
        self.tokens = [bytes([i]).decode("latin1") for i in range(256)] + list(self.SPECIALS)
        self.special_ids = {"tokenizer.ggml.eos_token_id": 256 + self.SPECIALS.index("<｜hy_end:opensource｜>")}


class RecordingEngine(MockEngine):
    """MockEngine that records every prompt token sequence and sampling dict."""

    def __init__(self, tok, reply_text: str, *, logit_bias: bool = True, hy4: bool = False, stop_token: str = "<|im_end|>"):
        super().__init__(tok, "x", max_context=16384)
        self.info = {"logit_bias": 1} if logit_bias else {}
        self.hy4_engine = hy4
        self.reply_text = reply_text
        self.stop_token = stop_token
        self.calls: list[dict] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append({"ids": list(ids), "max_new": max_new, "sampling": dict(sampling or {})})
        text = self.reply_text(ids, sampling) if callable(self.reply_text) else self.reply_text
        out = self.tok.encode(text, parse_special=True) + self.tok.encode(self.stop_token, parse_special=True)
        for t in out[:max_new]:
            if cancel.is_set():
                return
            yield t


def _post(base: str, path: str, body: dict, headers: dict | None = None) -> tuple[int, str]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.read().decode("utf-8")


def _parse_openai(raw: str, stream: bool) -> tuple[str | None, str, str, list[dict]]:
    """-> (finish_reason, reasoning, content, tool_calls)."""
    if not stream:
        b = json.loads(raw)
        ch = b["choices"][0]
        msg = ch["message"]
        return (
            ch["finish_reason"],
            msg.get("reasoning_content") or "",
            msg.get("content") or "",
            list(msg.get("tool_calls") or []),
        )
    chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
    reasoning, content, finish = "", "", None
    calls: list[dict] = []
    for c in chunks:
        ch = c["choices"][0]
        d = ch["delta"]
        reasoning += d.get("reasoning_content") or ""
        content += d.get("content") or ""
        if d.get("tool_calls"):
            calls.extend(d["tool_calls"])
        finish = ch.get("finish_reason") or finish
    return finish, reasoning, content, calls


def _parse_anthropic(raw: str, stream: bool) -> tuple[str | None, str, str, list[dict]]:
    """-> (stop_reason, thinking, text, tool_use_blocks)."""
    if not stream:
        b = json.loads(raw)
        thinking = "".join(blk.get("thinking", "") for blk in b["content"] if blk["type"] == "thinking")
        text = "".join(blk.get("text", "") for blk in b["content"] if blk["type"] == "text")
        uses = [blk for blk in b["content"] if blk["type"] == "tool_use"]
        return b["stop_reason"], thinking, text, uses
    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
    thinking, text, stop = "", "", None
    uses: list[dict] = []
    for ev in events:
        t = ev.get("type")
        if t == "content_block_start" and ev["content_block"]["type"] == "tool_use":
            uses.append(ev["content_block"])
        elif t == "content_block_delta":
            d = ev["delta"]
            if d["type"] == "thinking_delta":
                thinking += d.get("thinking", "")
            elif d["type"] == "text_delta":
                text += d.get("text", "")
        elif t == "message_delta":
            stop = ev["delta"].get("stop_reason")
    return stop, thinking, text, uses


class ToolChoiceNoneQwen4Tests(unittest.TestCase):
    """Qwen4 end-to-end prefix preservation, logit_bias ban, and parser suppression."""

    def setUp(self):
        self.tok = Qwen4Tokens()
        self.engine = RecordingEngine(self.tok, "Thinking briefly.</think>Summary complete.")
        self.svc = Service(self.engine, self.tok, ChatTemplate(QWEN4_TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _multiturn_openai_messages(self) -> list[dict]:
        return [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": "Find where foo is defined."},
            {
                "role": "assistant",
                "reasoning_content": "I should search for foo.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"q": "def foo"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "src/app.py:42: def foo():"},
            {"role": "user", "content": "Summarize what you found without calling any tools."},
        ]

    def _multiturn_anthropic_messages(self) -> list[dict]:
        return [
            {"role": "user", "content": "Find where foo is defined."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "I should search for foo."},
                    {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {"q": "def foo"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "src/app.py:42: def foo():"},
                    {"type": "text", "text": "Summarize what you found without calling any tools."},
                ],
            },
        ]

    def test_openai_prefix_identical_to_auto_across_thinking_and_effort_positions(self):
        msgs = self._multiturn_openai_messages()
        tool_call_tid = self.tok.encode("<tool_call>", parse_special=True)[0]
        think_tid = self.tok.encode("<think>", parse_special=True)[0]
        think_end_tid = self.tok.encode("</think>", parse_special=True)[0]

        for effort_end in (False, True):
            self.svc.effort_end = effort_end
            for extra in ({}, {"reasoning_effort": "low"}, {"chat_template_kwargs": {"enable_thinking": False}}):
                with self.subTest(effort_end=effort_end, extra=extra):
                    self.engine.calls.clear()
                    # Earlier turn prefix (before final user summary turn)
                    s0, _ = _post(self.base, "/v1/chat/completions", {
                        "model": "m", "messages": msgs[:-1], "tools": OPENAI_TOOLS, "tool_choice": "auto",
                        "max_tokens": 128, **extra,
                    })
                    self.assertEqual(s0, 200)
                    # Summary turn with tool_choice="auto"
                    s1, _ = _post(self.base, "/v1/chat/completions", {
                        "model": "m", "messages": msgs, "tools": OPENAI_TOOLS, "tool_choice": "auto",
                        "max_tokens": 128, **extra,
                    })
                    self.assertEqual(s1, 200)
                    # Summary turn with tool_choice="none"
                    s2, raw_none = _post(self.base, "/v1/chat/completions", {
                        "model": "m", "messages": msgs, "tools": OPENAI_TOOLS, "tool_choice": "none",
                        "max_tokens": 128, **extra,
                    })
                    self.assertEqual(s2, 200, raw_none)

                    prior_ids = self.engine.calls[0]["ids"]
                    auto_ids = self.engine.calls[1]["ids"]
                    none_ids = self.engine.calls[2]["ids"]

                    # Prompt tokens for tool_choice="none" must be 100% bit-identical to tool_choice="auto"
                    self.assertEqual(none_ids, auto_ids)
                    # And must preserve the entire rendered tools + conversation prefix from the prior turn
                    prior_prompt = self.tok.decode(prior_ids)
                    none_prompt = self.tok.decode(none_ids)
                    self.assertIn("<tools>", none_prompt)
                    self.assertIn("Search the repository", none_prompt)
                    # Common prefix covers at least the system + tools + prior turns up to the trailing assistant prompt
                    prefix_cut = prior_prompt.rfind("<|im_start|>assistant\n")
                    if effort_end:
                        tail_eff = prior_prompt.rfind("<|im_start|>system\nReasoning effort is set to")
                        if tail_eff > 0:
                            prefix_cut = tail_eff
                    self.assertTrue(none_prompt.startswith(prior_prompt[:prefix_cut]))

                    # tool_choice="auto" leaves logit_bias unset; tool_choice="none" bans only <tool_call>
                    self.assertNotIn("logit_bias", self.engine.calls[1]["sampling"])
                    lb = self.engine.calls[2]["sampling"].get("logit_bias")
                    self.assertEqual(lb, {tool_call_tid: -100.0})
                    self.assertNotIn(think_tid, lb)
                    self.assertNotIn(think_end_tid, lb)

    def test_anthropic_prefix_identical_to_auto_and_matches_count_tokens(self):
        msgs = self._multiturn_anthropic_messages()
        tool_call_tid = self.tok.encode("<tool_call>", parse_special=True)[0]
        hdrs = {"anthropic-version": "2023-06-01"}

        for extra in ({}, {"thinking": {"type": "disabled"}}):
            with self.subTest(extra=extra):
                self.engine.calls.clear()
                base_body = {
                    "model": "m",
                    "system": "You are a coding assistant.",
                    "messages": msgs,
                    "tools": ANTHROPIC_TOOLS,
                    "max_tokens": 128,
                    **extra,
                }
                s_auto, _ = _post(self.base, "/v1/messages", {**base_body, "tool_choice": {"type": "auto"}}, hdrs)
                s_none, _ = _post(self.base, "/v1/messages", {**base_body, "tool_choice": {"type": "none"}}, hdrs)
                s_cnt, raw_cnt = _post(
                    self.base, "/v1/messages/count_tokens", {**base_body, "tool_choice": {"type": "none"}}, hdrs
                )
                self.assertEqual((s_auto, s_none, s_cnt), (200, 200, 200))

                auto_ids = self.engine.calls[0]["ids"]
                none_ids = self.engine.calls[1]["ids"]
                self.assertEqual(none_ids, auto_ids)
                self.assertEqual(json.loads(raw_cnt)["input_tokens"], len(none_ids))
                self.assertNotIn("logit_bias", self.engine.calls[0]["sampling"])
                self.assertEqual(self.engine.calls[1]["sampling"].get("logit_bias"), {tool_call_tid: -100.0})

    def test_responses_prefix_identical_to_auto_and_suppresses_calls(self):
        tool_call_tid = self.tok.encode("<tool_call>", parse_special=True)[0]
        self.engine.reply_text = (
            "Thinking.</think><tool_call>\n<function=search>\n<parameter=q>\nfoo\n</parameter>\n</function>\n</tool_call>"
        )
        base_body = {
            "model": "m",
            "instructions": "You are a coding assistant.",
            "input": [{"role": "user", "content": "Summarize."}],
            "tools": RESPONSES_TOOLS,
            "max_output_tokens": 128,
        }
        s_auto, raw_auto = _post(self.base, "/v1/responses", {**base_body, "tool_choice": "auto"})
        s_none, raw_none = _post(self.base, "/v1/responses", {**base_body, "tool_choice": "none"})
        self.assertEqual((s_auto, s_none), (200, 200))
        self.assertEqual(self.engine.calls[1]["ids"], self.engine.calls[0]["ids"])
        self.assertEqual(self.engine.calls[1]["sampling"].get("logit_bias"), {tool_call_tid: -100.0})

        r_auto = json.loads(raw_auto)
        r_none = json.loads(raw_none)
        self.assertIn("function_call", [item["type"] for item in r_auto["output"]])
        self.assertNotIn("function_call", [item["type"] for item in r_none["output"]])

    def test_empty_or_absent_tools_with_tool_choice_none_preserves_behavior(self):
        for tools_extra in ({}, {"tools": []}):
            with self.subTest(tools_extra=tools_extra):
                self.engine.calls.clear()
                s_auto, _ = _post(self.base, "/v1/chat/completions", {
                    "model": "m", "messages": [{"role": "user", "content": "hi"}],
                    "tool_choice": "auto", "max_tokens": 64, **tools_extra,
                })
                s_none, _ = _post(self.base, "/v1/chat/completions", {
                    "model": "m", "messages": [{"role": "user", "content": "hi"}],
                    "tool_choice": "none", "max_tokens": 64, **tools_extra,
                })
                self.assertEqual((s_auto, s_none), (200, 200))
                self.assertEqual(self.engine.calls[1]["ids"], self.engine.calls[0]["ids"])
                self.assertNotIn("<tools>", self.tok.decode(self.engine.calls[1]["ids"]))

    def test_parser_suppresses_declared_and_history_tool_calls_even_with_undeclared_call_mode(self):
        """Even if the model writes a call to a declared/history tool (or undeclared_tool_calls=='call' or
        Anthropic defer_loading==True), tool_choice='none' must never emit tool_calls or tool_use."""
        self.engine.reply_text = (
            "Checking.</think>Done.\n<tool_call>\n<function=search>\n<parameter=q>\nhi\n</parameter>\n</function>\n</tool_call>"
        )
        self.svc.undeclared_tool_calls = "call"
        try:
            for stream in (False, True):
                with self.subTest(api="openai", stream=stream):
                    code, raw = _post(self.base, "/v1/chat/completions", {
                        "model": "m",
                        "messages": self._multiturn_openai_messages(),
                        "tools": OPENAI_TOOLS,
                        "tool_choice": "none",
                        "stream": stream,
                        "max_tokens": 256,
                    })
                    self.assertEqual(code, 200, raw)
                    finish, reasoning, content, calls = _parse_openai(raw, stream)
                    self.assertEqual(finish, "stop")
                    self.assertEqual(reasoning, "Checking.")
                    self.assertEqual(calls, [])
                    self.assertIn("Done.", content)

                with self.subTest(api="anthropic", stream=stream):
                    deferred_tools = [*ANTHROPIC_TOOLS, {
                        "name": "deferred_tool", "description": "Deferred.", "defer_loading": True,
                        "input_schema": {"type": "object", "properties": {}},
                    }]
                    code, raw = _post(self.base, "/v1/messages", {
                        "model": "m",
                        "messages": self._multiturn_anthropic_messages(),
                        "tools": deferred_tools,
                        "tool_choice": {"type": "none"},
                        "stream": stream,
                        "max_tokens": 256,
                    }, {"anthropic-version": "2023-06-01"})
                    self.assertEqual(code, 200, raw)
                    stop, thinking, text, uses = _parse_anthropic(raw, stream)
                    self.assertEqual(stop, "end_turn")
                    self.assertEqual(thinking, "Checking.")
                    self.assertEqual(uses, [])
                    self.assertIn("Done.", text)
        finally:
            self.svc.undeclared_tool_calls = "text"

    def test_logit_bias_merges_with_client_bias_and_script_filter_and_gracefully_skips_when_unsupported(self):
        tool_call_tid = self.tok.encode("<tool_call>", parse_special=True)[0]
        # 1) Client logit_bias + tool_choice="none": client boost on another token kept, boost on tool opener overridden
        self.engine.calls.clear()
        code, raw = _post(self.base, "/v1/chat/completions", {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": OPENAI_TOOLS,
            "tool_choice": "none",
            "logit_bias": {"65": 3.5, str(tool_call_tid): 5.0},
            "max_tokens": 64,
        })
        self.assertEqual(code, 200, raw)
        lb = self.engine.calls[0]["sampling"]["logit_bias"]
        self.assertEqual(lb[65], 3.5)
        self.assertEqual(lb[tool_call_tid], -100.0)
        # Verify wire serialization carries the hard ban (-100) cleanly
        wire = StrataEngine.sampling_keys(self.engine.calls[0]["sampling"])
        self.assertIn(f"{tool_call_tid}:-100", wire)
        self.assertIn("65:3.5", wire)

        # 2) Client script_filter + client logit_bias + tool_choice="none": all three merge cleanly
        cjk_tid = len(self.tok.tokens)
        self.tok.tokens.append("中")
        self.svc._script_vocab_cache = None
        try:
            self.engine.calls.clear()
            code, raw = _post(self.base, "/v1/chat/completions", {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": OPENAI_TOOLS,
                "tool_choice": "none",
                "script_filter": "ban-cjk",
                "logit_bias": {"65": 1.25},
                "max_tokens": 64,
            })
            self.assertEqual(code, 200, raw)
            lb = self.engine.calls[0]["sampling"]["logit_bias"]
            self.assertEqual(lb[cjk_tid], -100.0)
            self.assertEqual(lb[tool_call_tid], -100.0)
            self.assertEqual(lb[65], 1.25)
        finally:
            self.tok.tokens.pop()
            self.svc._script_vocab_cache = None

        # 3) Engine lacking logit_bias=1: no 400 error, no logit_bias injected, parser still blocks calls
        self.engine.info = {}
        self.engine.reply_text = (
            "Ok.</think><tool_call>\n<function=search>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"
        )
        self.engine.calls.clear()
        code, raw = _post(self.base, "/v1/chat/completions", {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": OPENAI_TOOLS,
            "tool_choice": "none",
            "max_tokens": 128,
        })
        self.assertEqual(code, 200, raw)
        self.assertNotIn("logit_bias", self.engine.calls[0]["sampling"])
        finish, _, _, calls = _parse_openai(raw, False)
        self.assertEqual((finish, calls), ("stop", []))

    def test_response_format_composes_with_tool_choice_none_and_preserves_prefix(self):
        tool_call_tid = self.tok.encode("<tool_call>", parse_special=True)[0]
        fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": "summary",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            },
        }
        self.engine.reply_text = 'Planning.</think>{"answer":"ok"}'
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.engine.calls.clear()
                s_auto, _ = _post(self.base, "/v1/chat/completions", {
                    "model": "m",
                    "messages": self._multiturn_openai_messages(),
                    "tools": OPENAI_TOOLS,
                    "tool_choice": "auto",
                    "response_format": fmt,
                    "stream": stream,
                    "max_tokens": 128,
                })
                s_none, raw_none = _post(self.base, "/v1/chat/completions", {
                    "model": "m",
                    "messages": self._multiturn_openai_messages(),
                    "tools": OPENAI_TOOLS,
                    "tool_choice": "none",
                    "response_format": fmt,
                    "stream": stream,
                    "max_tokens": 128,
                })
                self.assertEqual((s_auto, s_none), (200, 200))
                self.assertEqual(self.engine.calls[1]["ids"], self.engine.calls[0]["ids"])
                self.assertEqual(self.engine.calls[1]["sampling"].get("logit_bias"), {tool_call_tid: -100.0})
                finish, reasoning, content, calls = _parse_openai(raw_none, stream)
                self.assertEqual((finish, reasoning, json.loads(content), calls), ("stop", "Planning.", {"answer": "ok"}, []))

        # If a model ignores schema and writes tool markup under tool_choice="none", it must NOT bypass JSON validation
        self.engine.reply_text = (
            "Thinking.</think><tool_call>\n<function=search>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"
        )
        code, raw = _post(self.base, "/v1/chat/completions", {
            "model": "m",
            "messages": self._multiturn_openai_messages(),
            "tools": OPENAI_TOOLS,
            "tool_choice": "none",
            "response_format": fmt,
            "stream": False,
            "max_tokens": 128,
        })
        self.assertEqual(code, 502, raw)
        self.assertEqual(json.loads(raw)["error"]["code"], "structured_output_failed")

    def test_reasoning_budget_continuation_keeps_tool_ban_on_second_pass(self):
        tool_call_tid = self.tok.encode("<tool_call>", parse_special=True)[0]
        thought = "Step by step reasoning. " * 6

        def reply(ids, sampling):
            if self.tok.decode(ids).endswith("</think>"):
                return "Final summary."
            return thought + "</think>Final summary."

        self.engine.reply_text = reply
        self.engine.calls.clear()
        code, raw = _post(self.base, "/v1/chat/completions", {
            "model": "m",
            "messages": [{"role": "user", "content": "summarize"}],
            "tools": OPENAI_TOOLS,
            "tool_choice": "none",
            "reasoning_budget_tokens": 20,
            "max_tokens": 256,
        })
        self.assertEqual(code, 200, raw)
        self.assertEqual(len(self.engine.calls), 2)
        for call in self.engine.calls:
            self.assertEqual(call["sampling"].get("logit_bias"), {tool_call_tid: -100.0})
        finish, reasoning, content, calls = _parse_openai(raw, False)
        self.assertEqual(finish, "stop")
        self.assertTrue(reasoning.startswith(thought[:20]))
        self.assertEqual(content, "Final summary.")
        self.assertEqual(calls, [])

    def test_auto_required_and_named_tool_choices_unaffected(self):
        self.engine.reply_text = (
            "Let me look.</think><tool_call>\n<function=search>\n<parameter=q>\nfoo\n</parameter>\n</function>\n</tool_call>"
        )
        # "auto" still returns tool_calls and has no injected logit_bias
        self.engine.calls.clear()
        code, raw = _post(self.base, "/v1/chat/completions", {
            "model": "m",
            "messages": [{"role": "user", "content": "find foo"}],
            "tools": OPENAI_TOOLS,
            "tool_choice": "auto",
            "max_tokens": 256,
        })
        self.assertEqual(code, 200, raw)
        self.assertNotIn("logit_bias", self.engine.calls[0]["sampling"])
        finish, _, _, calls = _parse_openai(raw, False)
        self.assertEqual(finish, "tool_calls")
        self.assertEqual([c["function"]["name"] for c in calls], ["search"])

        # Named function and "required" still force the call with no injected logit_bias
        def forced_reply(ids, sampling):
            p = self.tok.decode(ids)
            if p.endswith("<function=search>\n"):
                return "<parameter=q>\nfoo\n</parameter>\n</function>\n</tool_call>"
            if p.endswith("<tool_call>\n"):
                return "<function=search>\n<parameter=q>\nfoo\n</parameter>\n</function>\n</tool_call>"
            return "Thinking.</think>Done."

        self.engine.reply_text = forced_reply
        for choice in ("required", {"type": "function", "function": {"name": "search"}}):
            with self.subTest(choice=choice):
                self.engine.calls.clear()
                code, raw = _post(self.base, "/v1/chat/completions", {
                    "model": "m",
                    "messages": [{"role": "user", "content": "find foo"}],
                    "tools": OPENAI_TOOLS,
                    "tool_choice": choice,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 256,
                })
                self.assertEqual(code, 200, raw)
                self.assertNotIn("logit_bias", self.engine.calls[0]["sampling"])
                finish, _, _, calls = _parse_openai(raw, False)
                self.assertEqual(finish, "tool_calls")
                self.assertEqual([c["function"]["name"] for c in calls], ["search"])


class ToolChoiceNoneInklingTests(unittest.TestCase):
    """Inkling-2-Mini prefix preservation, <|content_invoke_tool_json|> ban, and parser suppression."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        tpl_path = Path(self.dir.name) / "inkling.jinja"
        tpl_path.write_text(FAMILIES["inkling"]["chat_template"], encoding="utf-8")
        self.tok = InklingTokens()
        self.engine = RecordingEngine(
            self.tok,
            "<|message_model|><|content_thinking|>Reasoning briefly.<|end_message|>"
            "<|message_model|><|content_text|>Summary complete.<|end_message|>",
            stop_token="<|content_model_end_sampling|>",
        )
        self.svc = Service(self.engine, self.tok, ChatTemplate(tpl_path))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_inkling_openai_and_anthropic_prefix_identical_and_bans_invoke_token_only(self):
        invoke_tid = self.tok.encode("<|content_invoke_tool_json|>", parse_special=True)[0]
        think_tid = self.tok.encode("<|content_thinking|>", parse_special=True)[0]
        text_tid = self.tok.encode("<|content_text|>", parse_special=True)[0]
        msgs = [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": "Find foo."},
            {
                "role": "assistant",
                "reasoning_content": "Search first.",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"q": "foo"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "found at line 10"},
            {"role": "user", "content": "Now summarize."},
        ]

        for extra in ({}, {"chat_template_kwargs": {"enable_thinking": False}}):
            with self.subTest(api="openai", extra=extra):
                self.engine.calls.clear()
                s_auto, _ = _post(self.base, "/v1/chat/completions", {
                    "model": "m", "messages": msgs, "tools": OPENAI_TOOLS, "tool_choice": "auto",
                    "max_tokens": 128, **extra,
                })
                s_none, raw_none = _post(self.base, "/v1/chat/completions", {
                    "model": "m", "messages": msgs, "tools": OPENAI_TOOLS, "tool_choice": "none",
                    "max_tokens": 128, **extra,
                })
                self.assertEqual((s_auto, s_none), (200, 200))
                self.assertEqual(self.engine.calls[1]["ids"], self.engine.calls[0]["ids"])
                self.assertIn("tool_declare", self.tok.decode(self.engine.calls[1]["ids"]))
                self.assertNotIn("logit_bias", self.engine.calls[0]["sampling"])
                lb = self.engine.calls[1]["sampling"].get("logit_bias")
                self.assertEqual(lb, {invoke_tid: -100.0})
                self.assertNotIn(think_tid, lb)
                self.assertNotIn(text_tid, lb)
                finish, _, content, calls = _parse_openai(raw_none, False)
                self.assertEqual((finish, calls), ("stop", []))
                self.assertIn("Summary complete.", content)

        # Anthropic /v1/messages on Inkling 2
        self.engine.calls.clear()
        anth_msgs = [
            {"role": "user", "content": "Find foo."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Search first."},
                    {"type": "tool_use", "id": "u1", "name": "search", "input": {"q": "foo"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "u1", "content": "found at line 10"},
                    {"type": "text", "text": "Now summarize."},
                ],
            },
        ]
        hdrs = {"anthropic-version": "2023-06-01"}
        s_auto, _ = _post(self.base, "/v1/messages", {
            "model": "m", "messages": anth_msgs, "tools": ANTHROPIC_TOOLS,
            "tool_choice": {"type": "auto"}, "max_tokens": 128,
        }, hdrs)
        s_none, raw_none = _post(self.base, "/v1/messages", {
            "model": "m", "messages": anth_msgs, "tools": ANTHROPIC_TOOLS,
            "tool_choice": {"type": "none"}, "max_tokens": 128,
        }, hdrs)
        self.assertEqual((s_auto, s_none), (200, 200))
        self.assertEqual(self.engine.calls[1]["ids"], self.engine.calls[0]["ids"])
        self.assertEqual(self.engine.calls[1]["sampling"].get("logit_bias"), {invoke_tid: -100.0})
        stop, thinking, text, uses = _parse_anthropic(raw_none, False)
        self.assertEqual((stop, thinking, text, uses), ("end_turn", "Reasoning briefly.", "Summary complete.", []))

    def test_inkling_parser_suppresses_tool_call_block_when_tool_choice_none(self):
        self.engine.reply_text = (
            '<|message_model|><|content_thinking|>Thinking.<|end_message|>'
            '<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"q":"foo"}}<|end_message|>'
        )
        for stream in (False, True):
            with self.subTest(api="openai", stream=stream):
                code, raw = _post(self.base, "/v1/chat/completions", {
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": OPENAI_TOOLS,
                    "tool_choice": "none",
                    "stream": stream,
                    "max_tokens": 256,
                })
                self.assertEqual(code, 200, raw)
                finish, reasoning, _, calls = _parse_openai(raw, stream)
                self.assertEqual((finish, reasoning, calls), ("stop", "Thinking.", []))

            with self.subTest(api="anthropic", stream=stream):
                code, raw = _post(self.base, "/v1/messages", {
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": ANTHROPIC_TOOLS,
                    "tool_choice": {"type": "none"},
                    "stream": stream,
                    "max_tokens": 256,
                }, {"anthropic-version": "2023-06-01"})
                self.assertEqual(code, 200, raw)
                stop, thinking, _, uses = _parse_anthropic(raw, stream)
                self.assertEqual((stop, thinking, uses), ("end_turn", "Thinking.", []))


class ToolChoiceNoneAllFamiliesTests(unittest.TestCase):
    """Verify prefix preservation, ban token selection, and parser suppression across all other families."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def test_whole_call_families_suppress_tool_calls_and_preserve_prefix(self):
        """GLM, Gemma 4, DeepSeek V4 (DSML), and LFM2.5 must preserve prompt prefix, ban their
        single-token opener when present, and never emit tool_calls/tool_use under tool_choice='none'."""
        extra_specials = {
            "glm": ["<tool_call>", "</tool_call>"],
            "gemma": [],
            "dsml": [f"<{DSML}tool_calls>", f"<{DSML}invoke"],
            "lfm2": [],
            "function": ["<tool_call>", "</tool_call>"],
        }
        expected_banned_marker = {
            "glm": "<tool_call>",
            "gemma": GEMMA_CALL,
            "dsml": f"<{DSML}tool_calls>",
            "lfm2": LFM2_CALL,
            "function": "<tool_call>",
        }
        for family in ("glm", "gemma4", "deepseek", "lfm25", "kolibri"):
            call_format = MATRIX[family][2]
            with self.subTest(family=family, call_format=call_format):
                tpl_path = Path(self.dir.name) / f"{family}.jinja"
                tpl_path.write_text(FAMILIES[family]["chat_template"], encoding="utf-8")
                tok = FamilyTokens(call_format, FAMILIES[family]["pre"])
                tok.SPECIALS = list(tok.SPECIALS) + extra_specials[call_format]
                tok.tokens = [bytes([i]).decode("latin1") for i in range(256)] + list(tok.SPECIALS)

                call_text, end_tok = (JSON_CALL, "<|im_end|>") if family == "kolibri" else CALLS[call_format]
                eng = RecordingEngine(tok, call_text, stop_token=end_tok)
                svc = Service(eng, tok, ChatTemplate(tpl_path))
                expected_tid = tok.encode(expected_banned_marker[call_format], parse_special=True)[0]
                self.assertIn(expected_tid, svc.tool_call_ban_ids)

                httpd = serve(svc, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    # Auto emits tool_calls
                    s_auto, raw_auto = _post(base, "/v1/chat/completions", {
                        "model": "m",
                        "messages": [{"role": "user", "content": "Weather in Paris?"}],
                        "tools": [FAMILY_TOOL],
                        "tool_choice": "auto",
                        "chat_template_kwargs": {"enable_thinking": False},
                        "max_tokens": 256,
                    })
                    self.assertEqual(s_auto, 200, raw_auto)
                    fin_a, _, _, calls_a = _parse_openai(raw_auto, False)
                    self.assertEqual(fin_a, "tool_calls")
                    self.assertEqual(len(calls_a), 1)
                    auto_ids = eng.calls[0]["ids"]

                    # None keeps identical prompt tokens, injects opener ban, and emits zero tool_calls (stream & non-stream)
                    for stream in (False, True):
                        eng.calls.clear()
                        s_none, raw_none = _post(base, "/v1/chat/completions", {
                            "model": "m",
                            "messages": [{"role": "user", "content": "Weather in Paris?"}],
                            "tools": [FAMILY_TOOL],
                            "tool_choice": "none",
                            "chat_template_kwargs": {"enable_thinking": False},
                            "stream": stream,
                            "max_tokens": 256,
                        })
                        self.assertEqual(s_none, 200, raw_none)
                        self.assertEqual(eng.calls[0]["ids"], auto_ids)
                        lb = eng.calls[0]["sampling"].get("logit_bias") or {}
                        self.assertEqual(lb.get(expected_tid), -100.0)
                        fin_n, _, _, calls_n = _parse_openai(raw_none, stream)
                        self.assertEqual((fin_n, calls_n), ("stop", []))
                finally:
                    httpd.shutdown()
                    httpd.server_close()

    def test_hy4_prefix_identical_bans_hy4_openers_and_suppresses_calls(self):
        tok = Hy4Tokens()
        call_reply = (
            f"Thinking.{hy4_dialect.THINK_END}"
            f"{hy4_dialect.CALLS}{hy4_dialect.CALL}search"
            f"{hy4_dialect.KEY}q{hy4_dialect.KEY_END}"
            f"{hy4_dialect.VAL}foo{hy4_dialect.VAL_END}"
            f"{hy4_dialect.CALL_END}{hy4_dialect.CALLS_END}"
        )
        eng = RecordingEngine(tok, call_reply, hy4=True, stop_token="<｜hy_end:opensource｜>")
        svc = Service(eng, tok, ChatTemplate(HY4_TEMPLATE))
        calls_tid = tok.encode(hy4_dialect.CALLS, parse_special=True)[0]
        call_tid = tok.encode(hy4_dialect.CALL, parse_special=True)[0]
        think_tid = tok.encode(hy4_dialect.THINK, parse_special=True)[0]
        self.assertEqual(set(svc.tool_call_ban_ids), {calls_tid, call_tid})
        self.assertNotIn(think_tid, svc.tool_call_ban_ids)

        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            s_auto, raw_auto = _post(base, "/v1/chat/completions", {
                "model": "m",
                "messages": [{"role": "user", "content": "find foo"}],
                "tools": OPENAI_TOOLS,
                "tool_choice": "auto",
                "max_tokens": 256,
            })
            s_none, raw_none = _post(base, "/v1/chat/completions", {
                "model": "m",
                "messages": [{"role": "user", "content": "find foo"}],
                "tools": OPENAI_TOOLS,
                "tool_choice": "none",
                "max_tokens": 256,
            })
            self.assertEqual((s_auto, s_none), (200, 200))
            self.assertEqual(eng.calls[1]["ids"], eng.calls[0]["ids"])
            self.assertEqual(eng.calls[1]["sampling"].get("logit_bias"), {calls_tid: -100.0, call_tid: -100.0})

            fin_a, _, _, calls_a = _parse_openai(raw_auto, False)
            fin_n, reasoning_n, _, calls_n = _parse_openai(raw_none, False)
            self.assertEqual(fin_a, "tool_calls")
            self.assertEqual(len(calls_a), 1)
            self.assertEqual((fin_n, reasoning_n, calls_n), ("stop", "Thinking.", []))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_output_parser_whole_declared_only_with_no_tools_stays_content(self):
        for fmt in ("glm", "gemma", "dsml", "lfm2"):
            with self.subTest(call_format=fmt):
                call_text, _ = CALLS[fmt]
                p = OutputParser(thinking=False, tools=None, stream_tools=True, declared_only=True, call_format=fmt)
                evs = p.feed(call_text) + p.finish("stop")
                self.assertFalse([e for e in evs if e.kind in ("tool_start", "tool_args", "tool_call")], evs)


if __name__ == "__main__":
    unittest.main()
