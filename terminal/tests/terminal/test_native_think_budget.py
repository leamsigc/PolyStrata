"""Unit tests for opt-in engine-native Thinking Budget (STRATA_NATIVE_THINK_BUDGET).

    python3 -m pytest terminal/tests/terminal/test_native_think_budget.py -v
"""
from __future__ import annotations

import json
import os
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server as S  # noqa: E402
from serve.frontend import ChatTemplate, OutputParser  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    HOLD_KEY,
    MockEngine,
    Service,
    StrataEngine,
    THINK_BUDGET_KEY,
    _advance_think_budget_cfg,
    budget_tokens,
    serve,
)

QWEN4_TPL = TERMINAL / "serve" / "fixtures" / "qwen4_template.jinja"


class _FakePipeProc:
    def __init__(self, lines: list[str]):
        self.stdout = iter(lines)
        self.stdin = mock.MagicMock()
        self.returncode = None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.returncode = -9

    def poll(self):
        return self.returncode


class _NativeBudgetMockEngine(MockEngine):
    """Records sampling dicts and wire keys; simulates engine-native in-place end_ids injection."""

    THOUGHT = "long internal reasoning chain " * 40
    ANSWER = "Concise final answer."

    def __init__(self, tok, *, advertise: bool = True, can_hold: bool = False, unclosed_eos: bool = False):
        super().__init__(tok, "", max_context=32768)
        self.info = {"logit_bias": 1, **({"think_budget": 1} if advertise else {})}
        self.can_hold = can_hold
        self.unclosed_eos = unclosed_eos
        self.calls: list[dict] = []

    def generate(self, prompt, max_new, sampling, cancel, embeddings=None):
        s_copy = dict(sampling or {})
        wire = StrataEngine.sampling_keys(s_copy)
        self.calls.append({"prompt": list(prompt), "sampling": s_copy, "wire": wire})

        prompt_text = self.tok.decode(prompt)
        tb = s_copy.get(THINK_BUDGET_KEY)
        if self.unclosed_eos and "</think>" not in prompt_text.split("<|im_start|>assistant\n")[-1]:
            reply = "partial thought before eos<|im_end|>"
        elif "</think>" in prompt_text.split("<|im_start|>assistant\n")[-1]:
            reply = self.ANSWER + "<|im_end|>"
        elif isinstance(tb, dict):
            # Simulate engine-native in-place budget enforcement in 1 pass (zero cancel/restart).
            inj_ids = list(tb.get("inject_ids") or tb["end_ids"])
            budget = int(tb["budget"])
            thought_ids = self.tok.encode(self.THOUGHT, parse_special=True)[:budget]
            ans_ids = self.tok.encode(self.ANSWER + "<|im_end|>", parse_special=True)
            out_ids = thought_ids + inj_ids + ans_ids
            for t in out_ids[:max_new]:
                if cancel.is_set():
                    break
                yield t
            return
        else:
            reply = self.THOUGHT + "</think>" + self.ANSWER + "<|im_end|>"
        ids = self.tok.encode(reply, parse_special=True)
        for t in ids[:max_new]:
            if cancel.is_set():
                break
            yield t


class TestNativeThinkBudgetUnit(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate(QWEN4_TPL)
        self.think_end_id = self.tok.encode("</think>", parse_special=True)[0]

    def test_budget_tokens_preserves_legacy_zero_unless_opt_in(self):
        self.assertIsNone(budget_tokens(0))
        self.assertIsNone(budget_tokens(-1))
        self.assertEqual(budget_tokens(128), 128)
        self.assertEqual(budget_tokens(0, allow_zero=True), 0)
        self.assertIsNone(budget_tokens(-1, allow_zero=True))
        self.assertEqual(budget_tokens(64, allow_zero=True), 64)

    def test_default_off_keeps_legacy_behavior_and_zero_wire_overhead(self):
        eng = _NativeBudgetMockEngine(self.tok, advertise=True, can_hold=False)
        svc = Service(eng, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        svc.answer_room = False

        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "0"}, clear=False):
            # 1) Positive budget falls back to legacy 2-pass Python cancel + wrap-up, no think_budget wire keys.
            ids, thinking, max_new = svc.prepare(
                [{"role": "user", "content": "hi"}], None, {}, 2048,
                req={"thinking_budget": 16},
            )
            evs = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {"thinking_budget": 16}, threading.Event())
                   if kind == "event"]
            self.assertEqual(len(eng.calls), 2)
            for call in eng.calls:
                self.assertNotIn(THINK_BUDGET_KEY, call["sampling"])
                self.assertNotIn("think_budget=", call["wire"])
            content = "".join(e.text for e in evs if e.kind == "content")
            self.assertEqual(content, _NativeBudgetMockEngine.ANSWER)

            # 2) thinking_budget=0 when switch is OFF still means unlimited (legacy behavior).
            eng.calls.clear()
            evs0 = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {"thinking_budget": 0}, threading.Event())
                    if kind == "event"]
            self.assertEqual(len(eng.calls), 1)
            self.assertNotIn("think_budget=", eng.calls[0]["wire"])
            reasoning = "".join(e.text for e in evs0 if e.kind == "reasoning")
            self.assertEqual(reasoning, _NativeBudgetMockEngine.THOUGHT)

    def test_opt_in_native_passthrough_positive_and_zero_budget(self):
        eng = _NativeBudgetMockEngine(self.tok, advertise=True, can_hold=True)
        svc = Service(eng, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        svc.answer_room = True  # verify explicit 0 is NOT overwritten by answer_room!

        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1"}, clear=False):
            ids, thinking, max_new = svc.prepare(
                [{"role": "user", "content": "hi"}], None, {}, 4096,
                req={"thinking_budget": 24},
            )

            # 1) Positive budget -> single engine pass, think_budget=24, no legacy hold=, no 2nd wrap-up pass.
            evs = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {"thinking_budget": 24}, threading.Event())
                   if kind == "event"]
            self.assertEqual(len(eng.calls), 1)
            wire = eng.calls[0]["wire"]
            self.assertIn(" think_budget=24", wire)
            self.assertIn(f" think_end_ids={self.think_end_id}", wire)
            self.assertIn(" think_initially_open=1", wire)
            self.assertNotIn(" think_open_ids=", wire)
            self.assertNotIn(" hold=", wire)
            self.assertNotIn(HOLD_KEY, eng.calls[0]["sampling"])
            self.assertEqual("".join(e.text for e in evs if e.kind == "content"), _NativeBudgetMockEngine.ANSWER)
            self.assertTrue(len("".join(e.text for e in evs if e.kind == "reasoning")) > 0)

            # 2) Explicit thinking_budget=0 -> single engine pass, think_budget=0, empty reasoning, direct answer!
            eng.calls.clear()
            evs0 = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {"thinking_budget": 0}, threading.Event())
                    if kind == "event"]
            self.assertEqual(len(eng.calls), 1)
            wire0 = eng.calls[0]["wire"]
            self.assertIn(" think_budget=0", wire0)
            self.assertIn(f" think_end_ids={self.think_end_id}", wire0)
            self.assertIn(" think_initially_open=1", wire0)
            self.assertEqual("".join(e.text for e in evs0 if e.kind == "reasoning"), "")
            self.assertEqual("".join(e.text for e in evs0 if e.kind == "content"), _NativeBudgetMockEngine.ANSWER)

            # 3) No budget key and config default 0 (with answer_room=False) -> unlimited, no think_budget=0 leak!
            svc.answer_room = False
            svc.reasoning_budget_tokens = 0
            eng.calls.clear()
            evs_none = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {}, threading.Event())
                        if kind == "event"]
            self.assertEqual(len(eng.calls), 1)
            self.assertNotIn("think_budget=", eng.calls[0]["wire"])
            self.assertEqual("".join(e.text for e in evs_none if e.kind == "reasoning"), _NativeBudgetMockEngine.THOUGHT)

    def test_old_engine_without_capability_downgrades_cleanly(self):
        eng = _NativeBudgetMockEngine(self.tok, advertise=False)
        svc = Service(eng, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        svc.answer_room = False

        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1"}, clear=False):
            ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 2048, req={})
            # Positive budget -> legacy 2-pass wrap-up without think_budget= on the wire
            evs = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {"thinking_budget": 16}, threading.Event())
                   if kind == "event"]
            self.assertEqual(len(eng.calls), 2)
            for call in eng.calls:
                self.assertNotIn("think_budget=", call["wire"])
            self.assertEqual("".join(e.text for e in evs if e.kind == "content"), _NativeBudgetMockEngine.ANSWER)

            # Explicit 0 on legacy engine -> falls back to legacy unlimited behavior
            eng.calls.clear()
            evs0 = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {"thinking_budget": 0}, threading.Event())
                    if kind == "event"]
            self.assertEqual(len(eng.calls), 1)
            self.assertNotIn("think_budget=", eng.calls[0]["wire"])
            self.assertEqual("".join(e.text for e in evs0 if e.kind == "reasoning"), _NativeBudgetMockEngine.THOUGHT)

    def test_initially_open_false_passes_open_ids(self):
        eng = _NativeBudgetMockEngine(self.tok, advertise=True)
        svc = Service(eng, self.tok, self.tpl, model_name="glm-test")
        svc.call_format = "glm"
        svc.think_open_ids = self.tok.encode("<think>", parse_special=True)
        svc.answer_room = False

        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1"}, clear=False):
            # Prompt WITHOUT trailing <think> -> think_initially_open=0 + think_open_ids=...
            prompt_closed = self.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
            list(svc.run(prompt_closed, True, None, 256, {"thinking_budget": 20}, threading.Event()))
            wire = eng.calls[0]["wire"]
            open_str = ",".join(str(i) for i in svc.think_open_ids)
            self.assertIn(" think_budget=20", wire)
            self.assertIn(" think_initially_open=0", wire)
            self.assertIn(f" think_open_ids={open_str}", wire)

            # Prompt WITH trailing <think> -> think_initially_open=1, no think_open_ids
            eng.calls.clear()
            prompt_opened = prompt_closed + list(svc.think_open_ids)
            list(svc.run(prompt_opened, True, None, 256, {"thinking_budget": 20}, threading.Event()))
            wire2 = eng.calls[0]["wire"]
            self.assertIn(" think_initially_open=1", wire2)
            self.assertNotIn(" think_open_ids=", wire2)

    def test_unclosed_eos_fallback_still_recovers_without_resending_budget_on_pass2(self):
        eng = _NativeBudgetMockEngine(self.tok, advertise=True, unclosed_eos=True)
        svc = Service(eng, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        svc.reasoning_close_retry = True
        svc.answer_room = False

        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1"}, clear=False):
            ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 512, req={})
            evs = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {"thinking_budget": 50}, threading.Event())
                   if kind == "event"]
            self.assertEqual(len(eng.calls), 2)
            self.assertIn(" think_budget=50", eng.calls[0]["wire"])
            self.assertNotIn("think_budget=", eng.calls[1]["wire"])
            self.assertEqual("".join(e.text for e in evs if e.kind == "content"), _NativeBudgetMockEngine.ANSWER)

    def test_split_and_hy4_engines_never_receive_think_budget_wire_keys(self):
        tb = {"budget": 10, "end_ids": (151668,), "open_ids": (), "initially_open": True}
        self.assertNotIn("think_budget", StrataEngine.sampling_keys({THINK_BUDGET_KEY: tb}, split=True))
        self.assertNotIn("think_budget", StrataEngine.sampling_keys({THINK_BUDGET_KEY: tb}, hy4=True))
        self.assertIn(" think_budget=10", StrataEngine.sampling_keys({THINK_BUDGET_KEY: tb}))

    def test_advance_think_budget_cfg_across_batched_legs(self):
        cfg = {"budget": 20, "end_ids": (10, 20), "open_ids": (), "initially_open": True}
        # Mid-thinking leg inside soft zone (18 tokens emitted, ending with partial end_ids[0]=10):
        # preserves original budget=20 + elapsed=18 + end_match=1 so soft_start (17) never drifts!
        leg1 = _advance_think_budget_cfg(cfg, list(range(100, 117)) + [10])
        self.assertEqual(leg1["budget"], 20)
        self.assertEqual(leg1["elapsed"], 18)
        self.assertEqual(leg1["end_match"], 1)
        self.assertTrue(leg1["initially_open"])
        wire1 = StrataEngine._think_budget_wire_keys(leg1)
        self.assertIn(" think_budget=20", wire1)
        self.assertIn(" think_elapsed=18", wire1)
        self.assertIn(" think_end_match=1", wire1)
        # Next leg immediately seeing end_ids[1]=20 closes thinking cleanly!
        self.assertIsNone(_advance_think_budget_cfg(leg1, [20]))

        # Naturally closed with [10, 20] -> None
        self.assertIsNone(_advance_think_budget_cfg(cfg, [1, 10, 20, 99]))

        # Hit hard budget with partial prefix [10] at token 5 -> remaining suffix (20,) with budget=0
        cfg5 = {"budget": 5, "end_ids": (10, 20), "open_ids": (), "initially_open": True}
        leg_part = _advance_think_budget_cfg(cfg5, [1, 2, 3, 4, 10])
        self.assertEqual(leg_part["budget"], 0)
        self.assertEqual(leg_part["inject_ids"], (20,))

        # Initially closed: multi-token open_ids=(5, 6, 7) split after [5, 6] preserves open_match=2
        cfg_closed = {"budget": 4, "end_ids": (99,), "open_ids": (5, 6, 7), "initially_open": False}
        mid_open = _advance_think_budget_cfg(cfg_closed, [5, 6])
        self.assertFalse(mid_open["initially_open"])
        self.assertEqual(mid_open["open_match"], 2)
        self.assertIn(" think_open_match=2", StrataEngine._think_budget_wire_keys(mid_open))
        # Finishing [7] + one thinking token [50] transitions cleanly into thinking with elapsed=1
        opened = _advance_think_budget_cfg(mid_open, [7, 50])
        self.assertTrue(opened["initially_open"])
        self.assertEqual(opened["budget"], 4)
        self.assertEqual(opened["elapsed"], 1)
        # First non-open token on direct reply immediately returns None (never hijacks later body open_ids!)
        self.assertIsNone(_advance_think_budget_cfg(cfg_closed, [1, 5, 6, 7]))

    def test_shared_settings_zero_is_unlimited_not_forced_zero_thinking(self):
        # POST /settings shared reasoning_budget_tokens=0 means unlimited, not explicit zero thinking.
        eng = _NativeBudgetMockEngine(self.tok, advertise=True)
        svc = Service(eng, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        svc.answer_room = False
        svc.shared = {"reasoning_budget_tokens": 0}

        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1"}, clear=False):
            ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 2048, req={})
            # 1) Client omits budget -> shared 0 means unlimited (no think_budget=0 sent!)
            evs = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {}, threading.Event())
                   if kind == "event"]
            self.assertEqual(len(eng.calls), 1)
            self.assertNotIn("think_budget=", eng.calls[0]["wire"])
            self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), _NativeBudgetMockEngine.THOUGHT)

            # 2) Client explicitly sends thinking_budget=0 -> honored as zero thinking!
            eng.calls.clear()
            evs0 = [ev for kind, ev in svc.run(ids, thinking, None, max_new, {"thinking_budget": 0}, threading.Event())
                    if kind == "event"]
            self.assertEqual(len(eng.calls), 1)
            self.assertIn(" think_budget=0", eng.calls[0]["wire"])
            self.assertEqual("".join(e.text for e in evs0 if e.kind == "reasoning"), "")
            self.assertEqual("".join(e.text for e in evs0 if e.kind == "content"), _NativeBudgetMockEngine.ANSWER)

            # 3) Shared positive budget (64) applies when client omits budget
            svc.shared = {"reasoning_budget_tokens": 64}
            eng.calls.clear()
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            self.assertIn(" think_budget=64", eng.calls[0]["wire"])

    def test_gemma_open_ids_matches_prefix_with_or_without_newline(self):
        # Gemma 4 enters thinking on "<|channel>thought" with or without trailing "\n".
        eng = _NativeBudgetMockEngine(self.tok, advertise=True)
        svc = Service(eng, self.tok, self.tpl, model_name="gemma4-test")
        svc.call_format = "gemma"
        parser = OutputParser(thinking=True, call_format="gemma", opened=False)
        spec = svc._native_think_budget_spec(parser, 32)
        self.assertIsNotNone(spec)
        self.assertFalse(spec["initially_open"])
        self.assertEqual(self.tok.decode(spec["open_ids"]), "<|channel>thought")
        self.assertEqual(self.tok.decode(spec["end_ids"]), "<channel|>")

    def test_quotes_end_safe_inject_ids_survives_trailing_quote_and_backtick(self):
        # On quotes_end=True models, hard injection uses newline-bounded inject_ids so
        # OutputParser._quoted_think_end never swallows </think> after a trailing opening quote or backtick.
        eng = _NativeBudgetMockEngine(self.tok, advertise=True)
        svc = Service(eng, self.tok, self.tpl, model_name="qwen35-test")
        svc.call_format = "function"
        svc.compact_think = False

        parser = OutputParser(thinking=True, call_format="function", compact_think=False, plain_content=False)
        self.assertTrue(parser.quotes_end)
        spec = svc._native_think_budget_spec(parser, 32)
        self.assertIsNotNone(spec)
        self.assertEqual(self.tok.decode(spec["end_ids"]), "</think>")
        self.assertEqual(self.tok.decode(spec["inject_ids"]), "\n\n</think>\n")
        wire = StrataEngine._think_budget_wire_keys(spec)
        self.assertIn(" think_end_ids=", wire)
        self.assertIn(" think_inject_ids=", wire)

        # Real OutputParser end-to-end check: trailing opening quote + injected close + non-newline answer
        injected_text = self.tok.decode(spec["inject_ids"])
        evs = []
        for chunk in ('Let me reply "', injected_text, "The final answer is 42."):
            evs.extend(parser.feed(chunk))
        evs.extend(parser.finish("stop"))
        self.assertEqual(parser.state, "content")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "The final answer is 42.")

        # Real OutputParser end-to-end check: trailing unclosed inline backtick + answer starting with backtick
        parser_bt = OutputParser(thinking=True, call_format="function", compact_think=False, plain_content=False)
        evs_bt = []
        for chunk in ("Consider `", injected_text, "`bar`"):
            evs_bt.extend(parser_bt.feed(chunk))
        evs_bt.extend(parser_bt.finish("stop"))
        self.assertEqual(parser_bt.state, "content")
        self.assertEqual("".join(e.text for e in evs_bt if e.kind == "content"), "`bar`")

        # budget=0 with quotes_end=True emits zero reasoning and clean content
        parser0 = OutputParser(thinking=True, call_format="function", compact_think=False, plain_content=False)
        spec0 = svc._native_think_budget_spec(parser0, 0)
        self.assertIsNotNone(spec0)
        self.assertEqual(self.tok.decode(spec0["inject_ids"]), "</think>\n")
        evs0 = []
        for chunk in (self.tok.decode(spec0["inject_ids"]), "Direct answer."):
            evs0.extend(parser0.feed(chunk))
        evs0.extend(parser0.finish("stop"))
        self.assertEqual("".join(e.text for e in evs0 if e.kind == "reasoning"), "")
        self.assertEqual("".join(e.text for e in evs0 if e.kind == "content"), "Direct answer.")

        # compact_think=True or plain_content=True (XGrammar JSON) does NOT emit think_inject_ids
        parser_plain = OutputParser(thinking=True, call_format="function", compact_think=False, plain_content=True)
        spec_plain = svc._native_think_budget_spec(parser_plain, 32)
        self.assertEqual(spec_plain["inject_ids"], ())
        self.assertNotIn("think_inject_ids=", StrataEngine._think_budget_wire_keys(spec_plain))

    def test_inkling_disables_native_think_budget_and_keeps_answer_room(self):
        # Inkling does not support native think_budget and must not skip answer_room on budget=0.
        eng = _NativeBudgetMockEngine(self.tok, advertise=True)
        svc = Service(eng, self.tok, self.tpl, model_name="inkling-test")
        svc.call_format = "inkling"
        svc.answer_room = True

        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1"}, clear=False):
            self.assertFalse(svc._engine_supports_native_think_budget())
            # Passing thinking_budget=0 on Inkling must treat 0 as None (legacy) so answer_room applies
            ids = self.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
            list(svc.run(ids, True, None, 4096, {"thinking_budget": 0}, threading.Event()))
            self.assertNotIn("think_budget=", eng.calls[0]["wire"])
            self.assertEqual(svc.status.get("thinking_budget"), 3072)

    def test_handshake_parses_think_budget_from_info_and_ready(self):
        cases = [
            (["INFO context=4096 logit_bias=1 think_budget=1\n", "READY 4096 stop\n"], 1),
            (["INFO context=4096 logit_bias=1\n", "READY 4096 stop think_budget=1\n"], 1),
            (["INFO context=4096 logit_bias=1\n", "READY 4096 stop\n"], None),
        ]
        for lines, expected in cases:
            with mock.patch.object(S, "popen", return_value=_FakePipeProc(lines)), \
                    mock.patch.object(S, "end_leftover_engines"), \
                    mock.patch.object(S.oomd_pacer, "make_room"), \
                    mock.patch.object(S.oomd_pacer, "start"):
                eng = StrataEngine("strata-poly", [], cwd=None, log=None)
                try:
                    self.assertEqual(eng.info.get("think_budget"), expected)
                finally:
                    eng.ended = True

    def test_http_endpoint_strips_client_internal_key_and_honors_zero_budget(self):
        eng = _NativeBudgetMockEngine(self.tok, advertise=True)
        svc = Service(eng, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        svc.answer_room = True
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1"}, clear=False):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "qwen4-35b-a3b",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4096,
                        "thinking_budget": 0,
                        # Crafted client attempt to spoof internal key must be ignored
                        THINK_BUDGET_KEY: {"budget": 999, "end_ids": [1]},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(eng.calls), 1)
                self.assertIn(" think_budget=0", eng.calls[0]["wire"])
                self.assertIn(f" think_end_ids={self.think_end_id}", eng.calls[0]["wire"])
                msg = body["choices"][0]["message"]
                self.assertEqual(msg["content"], _NativeBudgetMockEngine.ANSWER)
                self.assertFalse(msg.get("reasoning_content"))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_quotes_end_python_backstop_wraps_after_quoted_think_end_disarms_engine(self):
        # On quotes_end=True models, a quoted `</think>` inside reasoning can disarm the C++ engine
        # while OutputParser stays in reasoning. Python must enforce a backstop wrap-up (including
        # when batched sse_fast streaming is active) so the request still produces an answer.
        tok = self.tok
        answer = _NativeBudgetMockEngine.ANSWER

        class _QuotedThinkDisarmEngine(MockEngine):
            def __init__(self, *, yield_batches: bool = False):
                super().__init__(tok, "", max_context=32768)
                self.info = {"logit_bias": 1, "think_budget": 1}
                self.yield_batches = yield_batches
                self.calls: list[dict] = []
                self.pass1_emitted = 0

            def generate(self, prompt, max_new, sampling, cancel, embeddings=None):
                s_copy = dict(sampling or {})
                wire = StrataEngine.sampling_keys(s_copy)
                self.calls.append({"prompt": list(prompt), "sampling": s_copy, "wire": wire})
                prompt_text = tok.decode(prompt)
                asst = prompt_text.split("<|im_start|>assistant\n")[-1]
                # Pass 2 (after Python wrap-up closed </think> on its own line) returns the answer.
                if "\n</think>" in asst:
                    for t in tok.encode(answer + "<|im_end|>", parse_special=True)[:max_new]:
                        if cancel.is_set():
                            break
                        yield t
                    return
                # Pass 1: emit 4 tokens + quoted `</think>` at token 5 (disarming engine), then
                # continue reasoning well past budget=16.
                prefix_ids = tok.encode("abcd`</think>` ", parse_special=True)
                tail_ids = tok.encode("x" * 120, parse_special=True)
                if self.yield_batches:
                    for t in prefix_ids:
                        if cancel.is_set():
                            return
                        self.pass1_emitted += 1
                        yield t
                    # Emit remaining reasoning as one large batch tuple to test sse_fast cap_n.
                    if not cancel.is_set():
                        self.pass1_emitted += len(tail_ids)
                        yield tuple(tail_ids)
                else:
                    for t in (prefix_ids + tail_ids)[:max_new]:
                        if cancel.is_set():
                            break
                        self.pass1_emitted += 1
                        yield t

        class _StubFastSseExt:
            def feed_tokens_plain_sse(self, cand, token_table, pfx, suffix, stop_chars, is_content):
                text = "".join(token_table[tid] for tid in cand)
                return (pfx + text.encode("utf-8") + suffix, len(cand), text)

        budget = 16
        inject_len = len(tok.encode("\n\n</think>\n", parse_special=True))
        expected_backstop = budget + inject_len + 4

        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1"}, clear=False):
            for use_sse_fast in (False, True):
                eng = _QuotedThinkDisarmEngine(yield_batches=use_sse_fast)
                svc = Service(eng, tok, self.tpl, model_name="qwen35-test")
                svc.call_format = "function"
                svc.compact_think = False
                svc.answer_room = False

                ids = tok.encode(
                    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n",
                    parse_special=True,
                )
                cancel = threading.Event()
                if use_sse_fast:
                    cancel._strata_sse_fast = {
                        "ext": _StubFastSseExt(),
                        "opened": True,
                        "prefixes": (b"c:", b"r:"),
                        "suffix": b"\n",
                    }
                out = list(svc.run(ids, True, None, 512, {"thinking_budget": budget}, cancel))
                evs = [ev for kind, ev in out if kind == "event"]
                sse_reasoning = "".join(
                    payload[2] for kind, payload in out if kind == "sse_batch" and payload[0] == "reasoning_content"
                )
                reasoning = sse_reasoning + "".join(e.text for e in evs if e.kind == "reasoning")
                content = "".join(e.text for e in evs if e.kind == "content")

                self.assertEqual(len(eng.calls), 2, f"use_sse_fast={use_sse_fast}")
                self.assertIn(f" think_budget={budget}", eng.calls[0]["wire"])
                self.assertNotIn("think_budget=", eng.calls[1]["wire"])
                self.assertIn("`</think>`", reasoning)
                self.assertEqual(content, answer)
                # Pass 1 must wrap right at native_backstop without emitting the full 120-token tail.
                if not use_sse_fast:
                    self.assertEqual(eng.pass1_emitted, expected_backstop)
                else:
                    # With sse_fast batching, the emitted reasoning before wrap-up must not overshoot backstop.
                    pre_wrap = reasoning.split("\n\nI have thought about this long enough")[0]
                    self.assertEqual(len(tok.encode(pre_wrap, parse_special=True)), expected_backstop)

    def test_wire_keys_and_spec_clamp_huge_ints_to_int32_max(self):
        tb = {
            "budget": 3_000_000_000,
            "end_ids": (self.think_end_id,),
            "elapsed": 4_000_000_000,
            "end_match": 5_000_000_000,
            "open_match": 6_000_000_000,
        }
        wire = StrataEngine.sampling_keys({THINK_BUDGET_KEY: tb})
        self.assertIn(" think_budget=2147483647", wire)
        self.assertIn(" think_elapsed=2147483647", wire)
        self.assertIn(" think_end_match=2147483647", wire)
        self.assertIn(" think_open_match=2147483647", wire)
        self.assertNotIn("3000000000", wire)

        eng = _NativeBudgetMockEngine(self.tok, advertise=True)
        svc = Service(eng, self.tok, self.tpl, model_name="qwen4-35b-a3b")
        parser = OutputParser(thinking=True, call_format="function", compact_think=True)
        spec = svc._native_think_budget_spec(parser, 3_000_000_000, elapsed=4_000_000_000)
        self.assertIsNotNone(spec)
        self.assertEqual(spec["budget"], 2_147_483_647)
        self.assertEqual(spec["elapsed"], 2_147_483_647)

    def test_lazy_started_unloaded_engine_zero_budget_syncs_status_and_defers_answer_room(self):
        class _LazyBudgetEngine(_NativeBudgetMockEngine):
            def __init__(self, tok, *, advertise_on_start: bool, batch: int = 0):
                super().__init__(tok, advertise=False)
                self._advertise_on_start = advertise_on_start
                self._alive = False
                self.unloaded = True
                self.max_context = 0
                self.known_ctx = 32768
                self.info = {}
                self.batch = batch
                self.restarts = 0

            def alive(self) -> bool:
                return self._alive

            def restart(self) -> None:
                self.restarts += 1
                self._alive = True
                self.unloaded = False
                self.max_context = 32768
                self.info = {"logit_bias": 1, **({"think_budget": 1} if self._advertise_on_start else {})}

        with mock.patch.dict(os.environ, {"STRATA_NATIVE_THINK_BUDGET": "1"}, clear=False):
            # 1) Lazy-started engine that advertises think_budget=1 (both single-stream and --batch):
            #    explicit thinking_budget=0 must keep self.status["thinking_budget"] == 0 and send think_budget=0.
            for batch in (0, 2):
                eng = _LazyBudgetEngine(self.tok, advertise_on_start=True, batch=batch)
                svc = Service(eng, self.tok, self.tpl, model_name="qwen4-35b-a3b")
                svc.answer_room = True
                ids, thinking, max_new = svc.prepare(
                    [{"role": "user", "content": "hi"}], None, {}, 4096,
                    req={"thinking_budget": 0},
                )
                evs = [
                    ev for kind, ev in svc.run(ids, thinking, None, max_new, {"thinking_budget": 0}, threading.Event())
                    if kind == "event"
                ]
                self.assertEqual(eng.restarts, 1, f"batch={batch}")
                self.assertEqual(svc.status.get("thinking_budget"), 0, f"batch={batch}")
                self.assertEqual(len(eng.calls), 1, f"batch={batch}")
                self.assertIn(" think_budget=0", eng.calls[0]["wire"], f"batch={batch}")
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "")
                self.assertEqual("".join(e.text for e in evs if e.kind == "content"), _NativeBudgetMockEngine.ANSWER)

            # 2) Lazy-started legacy engine (no think_budget capability): answer_room still applies after load.
            eng_old = _LazyBudgetEngine(self.tok, advertise_on_start=False, batch=2)
            svc_old = Service(eng_old, self.tok, self.tpl, model_name="qwen4-35b-a3b")
            svc_old.answer_room = True
            ids, thinking, max_new = svc_old.prepare(
                [{"role": "user", "content": "hi"}], None, {}, 4096,
                req={"thinking_budget": 0},
            )
            list(svc_old.run(ids, thinking, None, max_new, {"thinking_budget": 0}, threading.Event()))
            self.assertEqual(eng_old.restarts, 1)
            self.assertEqual(svc_old.status.get("thinking_budget"), 3072)
            self.assertNotIn("think_budget=", eng_old.calls[0]["wire"])


if __name__ == "__main__":
    unittest.main()
