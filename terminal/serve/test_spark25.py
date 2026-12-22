"""Spark-X2.6-4B (`spark2_5`) behind the server: its pre-tokenizer sequence, GLM tool calls, OpenAI tool format,
historical arguments dict normalization, reasoning_effort clamping, turn opener, stops, and thinking switch.

    python -m unittest serve.test_spark25
"""
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import strata_tokenizer as ST  # noqa: E402
from serve import models as registry  # noqa: E402
from serve.frontend import ChatTemplate, OutputParser, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine  # noqa: E402


def _write_gguf(path: Path, meta: dict) -> Path:
    """Write a minimal GGUF v3 header (no tensors) with scalar and array metadata."""
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta)))
    for k, v in meta.items():
        out += pack_str(k)
        if isinstance(v, bool):
            out += struct.pack("<I?", 7, v)
        elif isinstance(v, int):
            out += struct.pack("<II", 4, v)
        elif isinstance(v, str):
            out += struct.pack("<I", 8) + pack_str(v)
        elif isinstance(v, list):
            if not v or isinstance(v[0], str):
                out += struct.pack("<IIQ", 9, 8, len(v))
                for s in v:
                    out += pack_str(s)
            elif isinstance(v[0], int):
                out += struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
            else:
                out += struct.pack("<IIQ", 9, 6, len(v)) + struct.pack(f"<{len(v)}f", *v)
        else:
            raise TypeError(f"unsupported metadata value: {v!r}")
    path.write_bytes(bytes(out))
    return path


class PreTokenizer(unittest.TestCase):
    def pieces(self, pre, text):
        return ST.Tokenizer(["a"], [], pre=pre)._pieces(text)

    def test_numbers_cjk_punctuation_ascii_and_newlines(self):
        # LLAMA_VOCAB_PRE_TYPE_SPARK2_5: \p{N}{1,3} isolates digit groups before letters, then CJK/kana,
        # then [punct][A-Za-z]+ / words / punct / single CR or LF / spaces, then \p{N} splits digits singly.
        self.assertEqual(self.pieces("spark2_5", "12345"), ["1", "2", "3", "4", "5"])
        self.assertEqual(self.pieces("spark2_5", "123abc"), ["1", "2", "3", "abc"])
        self.assertEqual(self.pieces("spark2_5", "你好1234世界"), ["你好", "1", "2", "3", "4", "世界"])
        self.assertEqual(self.pieces("spark2_5", "ひらがなカタカナab"), ["ひらがなカタカナ", "ab"])
        self.assertEqual(self.pieces("spark2_5", "foo.bar"), ["foo", ".bar"])
        self.assertEqual(self.pieces("spark2_5", '"hello" [foo] \\bar'),
                         ['"hello', '"', " [", "foo", "]", " \\", "bar"])
        # Single CR/LF split; trailing spaces before a newline stay separate (unlike deepseek-v3's \s*[\r\n]+)
        self.assertEqual(self.pieces("spark2_5", "a  \nb"), ["a", "  ", "\n", "b"])
        self.assertEqual(self.pieces("spark2_5", "a\r\n\nb"), ["a", "\r", "\n", "\n", "b"])
        self.assertEqual(self.pieces("deepseek-v3", "a  \nb"), ["a", "  \n", "b"])
        # Combining marks stay attached to their base letter
        self.assertEqual(self.pieces("spark2_5", "cafe\u0301!"), ["cafe\u0301", "!"])

    def test_extract_and_from_dir_round_trip(self):
        byte_tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        tokens = ["<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<|Bot|>", "<think>", "</think>"] + byte_tokens
        types = [3, 3, 3, 4, 4] + [1] * 256
        merges = [f"{ST.BYTE_TO_UNICODE[ord('h')]} {ST.BYTE_TO_UNICODE[ord('i')]}"]
        tokens.append(ST.BYTE_TO_UNICODE[ord("h")] + ST.BYTE_TO_UNICODE[ord("i")])
        types.append(1)
        with tempfile.TemporaryDirectory() as d:
            gguf_path = _write_gguf(Path(d) / "spark.gguf", {
                "general.architecture": "spark2_5",
                "tokenizer.ggml.model": "gpt2",
                "tokenizer.ggml.pre": "spark2_5",
                "tokenizer.ggml.tokens": tokens,
                "tokenizer.ggml.merges": merges,
                "tokenizer.ggml.token_type": types,
                "tokenizer.ggml.bos_token_id": 0,
                "tokenizer.ggml.eos_token_id": 1,
                "tokenizer.ggml.add_bos_token": False,
                "tokenizer.ggml.add_eos_token": False,
            })
            cfg = ST.extract(gguf_path, Path(d) / "pack")
            self.assertEqual(cfg["pre"], "spark2_5")
            self.assertEqual(cfg["pre_pattern_source"],
                             "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_SPARK2_5)")
            self.assertEqual(cfg["pre_sequence"], list(ST.SPARK2_5_SEQUENCE))
            self.assertFalse(cfg["add_bos_token"])
            tk = ST.Tokenizer.from_dir(Path(d) / "pack" / "tokenizer")
            sample = "<｜start▁of▁sentence｜><|Bot|><think>hi 1234 你好\r\n</think><｜end▁of▁sentence｜>"
            ids = tk.encode(sample, parse_special=True)
            self.assertEqual(ids[0], 0)
            self.assertEqual(ids[-1], 1)
            self.assertEqual(tk.decode(ids), sample)
            # _fast_bpe opt-in path initializes or falls back cleanly without mismatch/crash
            with mock.patch.dict(os.environ, {"STRATA_FAST_BPE": "1"}):
                tk_fast = ST.Tokenizer.from_dir(Path(d) / "pack" / "tokenizer")
                self.assertEqual(tk_fast.encode(sample, parse_special=True), ids)


class ToolCalls(unittest.TestCase):
    SCHEMA = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"},
                                                                    "days": {"type": "integer"}}}}]
    TEXT = ("need weather data</think>Checking.<tool_call>get_weather<arg_key>city</arg_key><arg_value>"
            "Tokyo</arg_value><arg_key>days</arg_key><arg_value>2</arg_value></tool_call>")

    def test_glm_tool_call_parsed_at_all_chunk_sizes(self):
        for stream_tools in (False, True):
            for step in (1, 5, 10_000):
                with self.subTest(stream_tools=stream_tools, step=step):
                    p = OutputParser(thinking=True, tools=self.SCHEMA, stream_tools=stream_tools,
                                     call_format="glm", opened=True)
                    evs = [e for i in range(0, len(self.TEXT), step) for e in p.feed(self.TEXT[i:i + step])] + p.finish()
                    calls = [e.call for e in evs if e.kind == "tool_call"]
                    self.assertEqual([(c.name, c.arguments) for c in calls],
                                     [("get_weather", {"city": "Tokyo", "days": 2})])
                    self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "need weather data")
                    self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Checking.")


class SparkTokens(ByteTokenizer):
    SPECIALS = ["<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<|User|>", "<|Bot|>",
                "<think>", "</think>", "<tool_call>", "</tool_call>", "<|System|>", "<|Tool|>"]
    ALWAYS = ("<think>", "</think>", "<tool_call>", "</tool_call>")
    pre = "spark2_5"
    special_ids = {"tokenizer.ggml.bos_token_id": 256, "tokenizer.ggml.eos_token_id": 257}


# Faithful slice of Spark-X2.6-4B's Jinja contract:
# - emits <｜start▁of▁sentence｜>, OpenAI tools via tool.function | tojson,
# - enforces tool_call.function.arguments is mapping,
# - enforces reasoning_effort in ('high', 'low') when enable_thinking is true,
# - ends generation prompt with <|Bot|><think> (thinking on) or <|Bot|></think> (thinking off).
TEMPLATE = """{{- bos_token -}}
{%- set thinking = enable_thinking | default(true) -%}
{%- if thinking and reasoning_effort is defined -%}
  {%- if reasoning_effort not in ('high', 'low') -%}
    {{- raise_exception('Invalid reasoning_effort: ' ~ reasoning_effort) -}}
  {%- endif -%}
  {{- '<|Effort:' ~ reasoning_effort ~ '|>' -}}
{%- endif -%}
{%- if tools -%}
  {%- for tool in tools -%}
    {{- tool.function | tojson -}}
  {%- endfor -%}
{%- endif -%}
{%- for m in messages -%}
  {%- if m.role == 'user' -%}
    {{- '<|User|>' ~ m.content -}}
  {%- elif m.role == 'tool' -%}
    {{- '<|Tool|>' ~ m.content -}}
  {%- elif m.role == 'assistant' -%}
    {{- '<|Bot|><think></think>' ~ (m.content or '') -}}
    {%- for tc in m.tool_calls or [] -%}
      {%- if tc.function.arguments is not mapping -%}
        {{- raise_exception('tool_call.function.arguments must be a dictionary') -}}
      {%- endif -%}
      {{- '<tool_call>' ~ tc.function.name -}}
      {%- for k, v in tc.function.arguments.items() -%}
        {{- '<arg_key>' ~ k ~ '</arg_key><arg_value>' ~ (v if v is string else (v | tojson)) ~ '</arg_value>' -}}
      {%- endfor -%}
      {{- '</tool_call>' -}}
    {%- endfor -%}
    {{- eos_token -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<|Bot|>' ~ ('<think>' if thinking else '</think>') -}}
{%- endif -%}"""


class ServiceForSpark25(unittest.TestCase):
    def setUp(self):
        self.tok = SparkTokens()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tpl_path = Path(self.dir.name) / "chat_template.jinja"
        self.tpl_path.write_text(TEMPLATE, encoding="utf-8")
        self.svc = Service(MockEngine(self.tok, "hi"), self.tok, ChatTemplate(self.tpl_path))
        self.chat = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
                     {"role": "user", "content": "q2"}]

    def test_call_format_stops_turn_opener_openai_tools_and_think_open(self):
        self.assertEqual(self.svc.call_format, "glm")
        self.assertTrue(self.svc.openai_tools)
        self.assertEqual(self.svc.stop_ids, {257})                   # <｜end▁of▁sentence｜>
        self.assertEqual(self.svc.turn_ids, frozenset({258, 259, 264, 265}))  # <|User|>, <|Bot|>, <|System|>, <|Tool|>
        self.assertEqual(self.svc.think_open_ids, [260])             # <think>

    def test_prompt_bos_and_thinking_switch(self):
        for kwargs, last in (({}, 260), ({"enable_thinking": False}, 261)):
            with self.subTest(**kwargs):
                ids = self.svc.encode_prompt(self.chat, None, kwargs)
                self.assertEqual(ids[0], 256)                        # <｜start▁of▁sentence｜>
                self.assertEqual(ids.count(256), 1)
                self.assertEqual(ids[-2:], [259, last])              # <|Bot|> + <think> or </think>

    def test_openai_tools_and_arguments_dict_normalization(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        raw_msgs = [
            {"role": "user", "content": "weather in Tokyo?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "20C"},
        ]
        # Path 1: HTTP OpenAI request path (openai_to_messages normalizes arguments to dict)
        msgs, norm_tools, kw = openai_to_messages({"messages": raw_msgs, "tools": tools})
        rendered = self.svc.render_prompt(msgs, norm_tools, kw)
        self.assertIn('{"name": "get_weather", "parameters": {"type": "object"}}', rendered)
        self.assertIn("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>", rendered)
        # Path 2: Direct Service.render_prompt / encode_prompt with JSON-string arguments (must NOT raise Jinja error)
        direct = self.svc.render_prompt(raw_msgs, [tools[0]["function"]], {})
        self.assertIn("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>", direct)
        ids = self.svc.encode_prompt(raw_msgs, [tools[0]["function"]], {})
        self.assertEqual(ids[0], 256)

    def test_reasoning_effort_variants_render_without_jinja_errors(self):
        # Default (no reasoning_effort), thinking off, and all OpenAI effort levels render cleanly
        for body, expect_in, expect_end in (
            ({"messages": self.chat}, None, "<|Bot|><think>"),
            ({"messages": self.chat, "chat_template_kwargs": {"enable_thinking": False}}, None, "<|Bot|></think>"),
            ({"messages": self.chat, "reasoning_effort": "none"}, None, "<|Bot|></think>"),
            ({"messages": self.chat, "reasoning_effort": "low"}, "<|Effort:low|>", "<|Bot|><think>"),
            ({"messages": self.chat, "reasoning_effort": "medium"}, "<|Effort:high|>", "<|Bot|><think>"),
            ({"messages": self.chat, "reasoning_effort": "high"}, "<|Effort:high|>", "<|Bot|><think>"),
            ({"messages": self.chat, "reasoning_effort": "xhigh"}, "<|Effort:high|>", "<|Bot|><think>"),
        ):
            with self.subTest(body=body):
                msgs, tools, kw = openai_to_messages(body)
                out = self.svc.render_prompt(msgs, tools, kw)
                self.assertTrue(out.endswith(expect_end), out)
                if expect_in is not None:
                    self.assertIn(expect_in, out)
        # Direct render_prompt with medium/none/None does not crash Spark's strict Jinja check
        self.assertIn("<|Effort:high|>", self.svc.render_prompt(self.chat, None, {"reasoning_effort": "medium"}))
        self.assertTrue(self.svc.render_prompt(self.chat, None, {"enable_thinking": True, "reasoning_effort": "none"})
                        .endswith("<|Bot|></think>"))
        self.assertTrue(self.svc.render_prompt(self.chat, None, {"reasoning_effort": None})
                        .endswith("<|Bot|><think>"))

    def test_system_turn_end_for_spark25(self):
        # Single <|System|> followed by <｜start▁of▁sentence｜><|User|> ends right before BOS preceding <|User|>.
        sys_bos = self.tok.encode(
            "<｜start▁of▁sentence｜><|System|>rules<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>hi<|Bot|><think>",
            parse_special=True,
        )
        end = self.svc._system_turn_end(sys_bos)
        self.assertIsNotNone(end)
        self.assertEqual(self.tok.decode(sys_bos[:end]), "<｜start▁of▁sentence｜><|System|>rules<｜end▁of▁sentence｜>")
        self.assertEqual(self.tok.decode(sys_bos[end:]), "<｜start▁of▁sentence｜><|User|>hi<|Bot|><think>")

        # Single <|System|> followed directly by <|User|> (no BOS) ends right at <|User|>.
        sys_direct = self.tok.encode(
            "<｜start▁of▁sentence｜><|System|>rules<|User|>hi<|Bot|><think>",
            parse_special=True,
        )
        end_direct = self.svc._system_turn_end(sys_direct)
        self.assertIsNotNone(end_direct)
        self.assertEqual(self.tok.decode(sys_direct[:end_direct]), "<｜start▁of▁sentence｜><|System|>rules")
        self.assertEqual(self.tok.decode(sys_direct[end_direct:]), "<|User|>hi<|Bot|><think>")

        # Multiple consecutive <|System|> turns span all leading <|System|> turns before <|User|>.
        multi_bos = self.tok.encode(
            "<｜start▁of▁sentence｜><|System|>s1<｜end▁of▁sentence｜>"
            "<｜start▁of▁sentence｜><|System|>s2<｜end▁of▁sentence｜>"
            "<｜start▁of▁sentence｜><|User|>hi<|Bot|><think>",
            parse_special=True,
        )
        end_multi_bos = self.svc._system_turn_end(multi_bos)
        self.assertIsNotNone(end_multi_bos)
        self.assertEqual(
            self.tok.decode(multi_bos[:end_multi_bos]),
            "<｜start▁of▁sentence｜><|System|>s1<｜end▁of▁sentence｜>"
            "<｜start▁of▁sentence｜><|System|>s2<｜end▁of▁sentence｜>",
        )
        self.assertEqual(self.tok.decode(multi_bos[end_multi_bos:]), "<｜start▁of▁sentence｜><|User|>hi<|Bot|><think>")

        multi_direct = self.tok.encode(
            "<｜start▁of▁sentence｜><|System|>s1<|System|>s2<|User|>hi<|Bot|><think>",
            parse_special=True,
        )
        end_multi_direct = self.svc._system_turn_end(multi_direct)
        self.assertIsNotNone(end_multi_direct)
        self.assertEqual(self.tok.decode(multi_direct[:end_multi_direct]), "<｜start▁of▁sentence｜><|System|>s1<|System|>s2")
        self.assertEqual(self.tok.decode(multi_direct[end_multi_direct:]), "<|User|>hi<|Bot|><think>")

        # Prompt starting with <|User|> (no leading <|System|>) returns None.
        user_first = self.tok.encode(
            "<｜start▁of▁sentence｜><|User|>hi<|Bot|><think>",
            parse_special=True,
        )
        self.assertIsNone(self.svc._system_turn_end(user_first))

        # Prompt with only <|System|> (no subsequent non-system opener) returns None.
        only_sys = self.tok.encode("<｜start▁of▁sentence｜><|System|>rules only", parse_special=True)
        self.assertIsNone(self.svc._system_turn_end(only_sys))
        only_multi_sys = self.tok.encode("<｜start▁of▁sentence｜><|System|>s1<|System|>s2", parse_special=True)
        self.assertIsNone(self.svc._system_turn_end(only_multi_sys))

    def test_turn_key_checkpoints_at_bot_opener_and_shares_prefix(self):
        engine = StrataEngine("missing-executable", [], lazy=True)
        svc = Service(engine, self.tok, ChatTemplate(self.tpl_path))
        ids = svc.encode_prompt(self.chat, None, {})
        at = int(engine.turn_key(ids).split("=")[1])
        self.assertEqual(at, len(ids) - 2)                           # <|Bot|> before <think>
        nxt = svc.encode_prompt(self.chat + [{"role": "assistant", "content": "Tokyo"},
                                             {"role": "user", "content": "more"}], None, {})
        self.assertEqual(nxt[:at + 1], ids[:at + 1])

    def test_run_parses_opened_thinking_and_glm_tool_call(self):
        tools = [{"name": "lookup", "parameters": {"properties": {"q": {"type": "string"}}}}]
        for kwargs, reply, want_r, want_c, want_calls in (
            ({}, "plan</think>Hi<tool_call>lookup<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>"
                 "<｜end▁of▁sentence｜>", "plan", "Hi", [("lookup", {"q": "x"})]),
            ({"enable_thinking": False}, "Direct<｜end▁of▁sentence｜>", "", "Direct", []),
        ):
            with self.subTest(**kwargs):
                ids = self.svc.encode_prompt(self.chat, tools, kwargs)
                self.svc.engine = MockEngine(self.tok, reply)
                evs = [e for kind, e in self.svc.run(ids, not kwargs, tools, 64, {}, threading.Event())
                       if kind == "event"]
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), want_r)
                self.assertEqual("".join(e.text for e in evs if e.kind == "content"), want_c)
                self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], want_calls)

    def test_dense_backends_registered_in_models_registry(self):
        for arch in ("qwen35", "spark2_5", "nanbeige"):
            self.assertEqual(registry.BACKENDS.get(arch), arch)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, arch in (("spark", "spark2_5"), ("nanbeige", "nanbeige"), ("qwen35d", "qwen35")):
                model_path = _write_gguf(root / f"{name}-4B-Q4_K_M.gguf", {
                    "general.architecture": arch,
                    "general.name": name,
                    "general.size_label": "4B",
                    f"{arch}.context_length": 32768,
                })
                tok_dir = root / f"{name}-tok"
                tok_dir.mkdir()
                (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
                exe = root / "strata-poly"
                exe.write_text("", encoding="utf-8")
                cfg = root / f"strata-{name}.json"
                cfg.write_text(json.dumps({
                    "exe": str(exe),
                    "args": ["--model", str(model_path), "--max-context", "8192"],
                    "cwd": str(root),
                    "tokenizer": str(tok_dir),
                    "model_name": name,
                }), encoding="utf-8")
                registry._seen.clear()
                entry = registry.describe(cfg)
                self.assertEqual((entry["backend"], entry["status"], entry["problem"]), (arch, "available", None))


if __name__ == "__main__":
    unittest.main()
