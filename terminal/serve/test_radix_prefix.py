"""Unit & live protocol tests for Phase 3 Wave 3C:
- Anthropic `cache_control: {"type": "ephemeral", ...}` multi-breakpoint extraction (`anthropic_cache_breakpoints`)
- `Service.prepare()` / `Service.resolve_anthropic_cache_marks()` post-prepare resolution (`drop_oldest`,
  `preserve_thinking`, `truncate_middle`, Hy4 images, `tools_end` vs dynamic `system`, `preserve_thinking=False`)
- `Service.run()` / `anthropic_events()` default-OFF byte-identity, `PREFIX_AT_KEY` & `EXTRA_MARKS_KEY` gating,
  anti-spoofing, and pass-2 rebuild hygiene
- `StrataEngine.extra_marks_key()` gating & wire formatting (solo GEN & batch BGEN)
- `effective_radix_prefix()` / `engine_args()` / `model_settings()` CLI & config forwarding
- Live `strata-poly --serve` protocol smoke test on `tiny-qwen35moe.gguf` (when built), including hot-node
  promotion for both dynamic fork points and reused branch checkpoints
"""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TERMINAL_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import frontend as F  # noqa: E402
from serve import server as S  # noqa: E402
from serve.frontend import (  # noqa: E402
    ChatTemplate,
    anthropic_cache_breakpoints,
    anthropic_to_messages,
)
from serve.server import (  # noqa: E402
    EXTRA_MARKS_KEY,
    HIGH_EFFORT,
    PREFIX_AT_KEY,
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    anthropic_events,
    effective_radix_prefix,
    engine_args,
    model_settings,
)

QWEN4_TPL = TERMINAL_DIR / "serve" / "fixtures" / "qwen4_template.jinja"
CHAT_TPL = TERMINAL_DIR / "serve" / "chat_template.jinja"
HY4_TPL = TERMINAL_DIR / "tests" / "data" / "hy4" / "chat_template.jinja"


class AnthropicCacheBreakpointsTest(unittest.TestCase):
    def test_claude_code_system_and_tools(self):
        billing = "x-anthropic-billing-header: cc_version=2.1.170.bf4; cc_entrypoint=sdk-cli; cch=b145e;\n"
        static_sys = "You are Claude Code. " * 20
        dynamic_sys = "Current working directory: /tmp/work"
        req = {
            "tools": [
                {
                    "name": "bash",
                    "description": "Run shell",
                    "input_schema": {"type": "object", "properties": {}},
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                },
                {
                    "name": "lazy_tool",
                    "description": "Deferred tool",
                    "defer_loading": True,
                    "input_schema": {"type": "object", "properties": {}},
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            "system": [
                {"type": "text", "text": billing},
                {"type": "text", "text": static_sys, "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                {"type": "text", "text": dynamic_sys, "cache_control": {"type": "ephemeral"}},
            ],
            "messages": [{"role": "user", "content": "Hello"}],
        }
        messages, _, _ = anthropic_to_messages(req)
        bps = anthropic_cache_breakpoints(req, messages)
        self.assertEqual(
            bps,
            [
                {"kind": "tools_end"},
                {"kind": "message_chars", "message": 0, "chars": len(billing) + len(static_sys)},
                {"kind": "system_end"},
            ],
        )
        # Verify pin_billing_stamp preserved exact length so char slice matches static_sys end
        sliced = messages[0]["content"][:bps[1]["chars"]]
        self.assertTrue(sliced.endswith(static_sys))
        self.assertEqual(messages[0]["content"][bps[1]["chars"]:], dynamic_sys)

        # has_tools=False (e.g. tool_choice={"type": "none"}) omits tools_end
        bps_no_tools = anthropic_cache_breakpoints(req, messages, has_tools=False)
        self.assertEqual(
            bps_no_tools,
            [
                {"kind": "message_chars", "message": 0, "chars": len(billing) + len(static_sys)},
                {"kind": "system_end"},
            ],
        )

    def test_deferred_tool_cache_control_ignored(self):
        req = {
            "tools": [
                {
                    "name": "lazy_tool",
                    "description": "Deferred only",
                    "defer_loading": True,
                    "input_schema": {"type": "object", "properties": {}},
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": "Hi"}],
        }
        messages, _, _ = anthropic_to_messages(req)
        self.assertEqual(anthropic_cache_breakpoints(req, messages), [])

    def test_multiturn_messages_mid_block_and_tool_result_and_malformed(self):
        doc_part = "Long document context. " * 20
        q_part = "Summarize it."
        req = {
            "system": [
                {"type": "text", "text": "System instructions.", "cache_control": {"type": "ephemeral", "ttl": "5m"}},
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": doc_part, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": q_part, "cache_control": {"type": "non_ephemeral"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Checking files."},
                        {"type": "tool_use", "id": "call_1", "name": "read", "input": {"p": "a"}},
                        {"type": "tool_use", "id": "call_2", "name": "read", "input": {"p": "b"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        # Out-of-order parallel tool results (reordered to call_1, call_2)
                        {"type": "tool_result", "tool_use_id": "call_2", "content": "content_b"},
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": "content_a",
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": "Follow-up", "cache_control": "not-a-dict"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Final turn", "cache_control": {"type": "ephemeral"}},
                    ],
                },
            ],
        }
        messages, _, _ = anthropic_to_messages(req)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "tool", "tool", "user", "user"])
        bps = anthropic_cache_breakpoints(req, messages)
        self.assertEqual(
            bps,
            [
                {"kind": "system_end"},
                {"kind": "message_chars", "message": 1, "chars": len(doc_part)},
                {"kind": "messages", "messages": 5},
                {"kind": "messages", "messages": 7},
            ],
        )

    def test_image_message_skipped_and_malformed_inputs_never_raise(self):
        req_img = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this", "cache_control": {"type": "ephemeral"}},
                        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "And now text", "cache_control": {"type": "ephemeral"}},
                    ],
                },
            ]
        }
        messages, _, _ = anthropic_to_messages(req_img)
        self.assertEqual(anthropic_cache_breakpoints(req_img, messages), [{"kind": "messages", "messages": 2}])

        for bad_req, bad_msgs in (
            (None, []),
            ("bad", []),
            ({"tools": "not-json", "system": 123, "messages": "bad"}, []),
            ({"messages": [{"role": "user", "content": [None, 42, {"type": "text", "text": 99, "cache_control": {"type": "ephemeral"}}]}]}, []),
        ):
            self.assertEqual(anthropic_cache_breakpoints(bad_req, bad_msgs), [])

    def test_env_to_user_char_offset_adjustment(self):
        env_blk = "<env>\ncwd=/tmp/proj\ndate=2026-12-14\n</env>\n"
        static_part = "Static instructions. " * 10
        tail_part = "Trailing instructions."
        u_doc = "User doc block. " * 10
        u_q = "User question?"
        req = {
            "system": [
                {"type": "text", "text": env_blk},
                {"type": "text", "text": static_part, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": tail_part},
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": u_doc, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": u_q},
                    ],
                }
            ],
        }
        prev = F.ENV_TO_USER
        try:
            F.ENV_TO_USER = True
            messages, _, _ = anthropic_to_messages(req)
        finally:
            F.ENV_TO_USER = prev
        bps = anthropic_cache_breakpoints(req, messages)
        self.assertEqual(len(bps), 2)
        self.assertEqual(bps[0], {"kind": "message_chars", "message": 0, "chars": len(static_part)})
        self.assertEqual(messages[0]["content"][:bps[0]["chars"]], static_part)
        self.assertEqual(bps[1]["kind"], "message_chars")
        self.assertEqual(bps[1]["message"], 1)
        self.assertTrue(messages[1]["content"][:bps[1]["chars"]].endswith(u_doc))
        self.assertEqual(messages[1]["content"][bps[1]["chars"]:], u_q)


class ResolveAndRunRadixTest(unittest.TestCase):
    def _make_svc(self, template=None, max_context=32768):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "ok", max_context=max_context)
        tpl = template if template is not None else ChatTemplate(QWEN4_TPL)
        return Service(eng, tok, tpl, model_name="qwen4-35b-a3b"), eng, tok

    def test_resolve_anthropic_cache_marks_qwen4_and_system_only_refusal_template(self):
        svc, _, tok = self._make_svc()
        sys_p1 = "Static policy block one. " * 20
        sys_p2 = "Extra session notes block two. " * 15
        u1_p1 = "Repository snapshot text. " * 20
        u1_p2 = "Explain part A."
        req = {
            "system": [
                {"type": "text", "text": sys_p1, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": sys_p2, "cache_control": {"type": "ephemeral"}},
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": u1_p1, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": u1_p2},
                    ],
                },
                {"role": "assistant", "content": "Part A does X."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Now explain part B.", "cache_control": {"type": "ephemeral"}},
                    ],
                },
            ],
        }
        messages, tools, kw = anthropic_to_messages(req)
        kw_off = {**kw, "enable_thinking": False}
        ids = svc.encode_prompt(messages, tools, kw_off)
        marks = svc.resolve_anthropic_cache_marks(req, messages, tools, kw_off, ids, has_images=False)
        self.assertEqual(len(marks), 4)
        self.assertEqual(marks, sorted(set(marks)))
        self.assertTrue(all(1 <= p < len(ids) - 1 for p in marks))
        self.assertTrue(tok.decode(ids[:marks[0]]).endswith(sys_p1))
        self.assertEqual(marks[1], svc._system_turn_end(ids))
        self.assertTrue(tok.decode(ids[:marks[2]]).endswith(u1_p1))
        self.assertTrue(tok.decode(ids[marks[3]:]).startswith("<|im_start|>assistant\n"))

        self.assertEqual(svc.resolve_anthropic_cache_marks(req, messages, tools, kw_off, ids, has_images=True), [])

        # Template refusing system-only rendering ("No user query found in messages.")
        with tempfile.TemporaryDirectory() as td:
            tpl_path = Path(td) / "strict.jinja"
            tpl_path.write_text(
                "{% set ns = namespace(user=false) %}"
                "{% for m in messages %}{% if m.role == 'user' %}{% set ns.user = true %}{% endif %}{% endfor %}"
                "{% if not ns.user %}{{ raise_exception('No user query found in messages.') }}{% endif %}"
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
                encoding="utf-8",
            )
            strict_svc, _, _ = self._make_svc(template=ChatTemplate(tpl_path))
            s_ids = strict_svc.encode_prompt(messages, tools, {})
            s_marks = strict_svc.resolve_anthropic_cache_marks(req, messages, tools, {}, s_ids, has_images=False)
            self.assertEqual(len(s_marks), 4)
            self.assertEqual(s_marks[1], strict_svc._system_turn_end(s_ids))
            self.assertTrue(strict_svc.tok.decode(s_ids[:s_marks[0]]).endswith(sys_p1))

    def test_tools_end_stops_before_dynamic_system_and_tool_choice_none_emits_no_tools_mark(self):
        """Fix 5: tools[*].cache_control lands BEFORE dynamic system text on both Qwen4 & ChatML templates,
        and tool_choice={"type": "none"} suppresses tools breakpoints completely."""
        static_sys = "STATIC_SYS_BLOCK " * 15
        dynamic_sys = "DYNAMIC_PER_TURN_NONCE_999"
        req = {
            "tools": [
                {
                    "name": "bash",
                    "description": "Execute shell command",
                    "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "system": [
                {"type": "text", "text": static_sys, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": dynamic_sys},
            ],
            "messages": [{"role": "user", "content": "Run ls"}],
        }
        for tpl_path in (QWEN4_TPL, CHAT_TPL):
            svc, _, tok = self._make_svc(template=ChatTemplate(tpl_path))
            messages, tools, kw = anthropic_to_messages(req)
            kw_off = {**kw, "enable_thinking": False}
            ids = svc.encode_prompt(messages, tools, kw_off)
            marks = svc.resolve_anthropic_cache_marks(req, messages, tools, kw_off, ids, has_images=False)
            self.assertEqual(len(marks), 2, tpl_path.name)
            tools_pos, static_pos = marks[0], marks[1]
            tools_prefix = tok.decode(ids[:tools_pos])
            static_prefix = tok.decode(ids[:static_pos])
            # tools_pos MUST cover the tool definition and MUST stop strictly BEFORE static_sys & dynamic_sys!
            self.assertIn("Execute shell command", tools_prefix, tpl_path.name)
            self.assertNotIn("STATIC_SYS_BLOCK", tools_prefix, tpl_path.name)
            self.assertNotIn(dynamic_sys, tools_prefix, tpl_path.name)
            # static_pos MUST end right after static_sys and strictly BEFORE dynamic_sys!
            self.assertTrue(static_prefix.endswith(static_sys), tpl_path.name)
            self.assertNotIn(dynamic_sys, static_prefix, tpl_path.name)

        # tool_choice={"type": "none"} via HTTP /v1/messages emits NO tools breakpoint
        svc, eng, _ = self._make_svc()
        eng.info = {"sessions": 1, "shared_prefix_mib": 64, "prefix_at": 1, "radix_prefix": 1}
        seen: list[dict] = []
        orig_gen = eng.generate

        def spy_gen(ids, max_new, sampling, cancel, embeddings=None):
            seen.append(dict(sampling or {}))
            return orig_gen(ids, max_new, sampling, cancel, embeddings=embeddings)

        eng.generate = spy_gen
        srv = S.Server(("127.0.0.1", 0), S.make_handler(svc))
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            body = {
                "model": "qwen4-35b-a3b",
                "max_tokens": 16,
                "thinking": {"type": "disabled"},
                "tool_choice": {"type": "none"},
                "tools": req["tools"],
                "system": [{"type": "text", "text": "Plain system without cache_control."}],
                "messages": [{"role": "user", "content": "Hello"}],
            }
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200, resp.read())
            resp.read()
            conn.close()
            self.assertEqual(len(seen), 1)
            self.assertNotIn(EXTRA_MARKS_KEY, seen[0])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_multiturn_preserve_thinking_false_lands_at_tool_result_end(self):
        """Fix 4: with preserve_thinking=False, [sys, U1, A1(thinking, tool_calls), T1(cache_control), U2]
        must resolve T1's breakpoint at the exact end of T1 (NOT diverging inside A1's <think>) on both
        qwen4_template.jinja and chat_template.jinja."""
        req = {
            "tools": [
                {"name": "read", "description": "Read file", "input_schema": {"type": "object", "properties": {}}},
            ],
            "system": [{"type": "text", "text": "System instructions."}],
            "messages": [
                {"role": "user", "content": "Read file A"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Very long internal reasoning " * 15},
                        {"type": "text", "text": "Reading A."},
                        {"type": "tool_use", "id": "call_a", "name": "read", "input": {"path": "A"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_a",
                            "content": "UNIQUE_TOOL_RESULT_END_MARKER",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
                {"role": "user", "content": "FINAL_USER_TURN_U2"},
            ],
        }
        for tpl_path in (QWEN4_TPL, CHAT_TPL):
            svc, _, tok = self._make_svc(template=ChatTemplate(tpl_path))
            svc.preserve_thinking = False
            messages, tools, kw = anthropic_to_messages(req)
            kw_no_pt = {**kw, "preserve_thinking": False}
            ids = svc.encode_prompt(messages, tools, kw_no_pt)
            full_text = tok.decode(ids)
            self.assertNotIn("Very long internal reasoning", full_text, tpl_path.name)
            marks = svc.resolve_anthropic_cache_marks(req, messages, tools, kw_no_pt, ids, has_images=False)
            self.assertEqual(len(marks), 1, tpl_path.name)
            prefix = tok.decode(ids[:marks[0]])
            suffix = tok.decode(ids[marks[0]:])
            # Mark MUST be right after T1 and right before U2!
            self.assertIn("UNIQUE_TOOL_RESULT_END_MARKER", prefix, tpl_path.name)
            self.assertTrue(suffix.startswith("<|im_start|>user\nFINAL_USER_TURN_U2"), (tpl_path.name, suffix[:60]))

    def test_prepare_handles_drop_oldest_truncate_middle_restore_reasoning_and_hy4_images(self):
        """Fix 2: breakpoints resolve against POST-prepare() messages/ids after drop_oldest,
        preserve_thinking/restore_reasoning, truncate_middle, and Hy4 images."""
        # 2a. drop_oldest shifts surviving breakpoints and drops breakpoints inside dropped turns
        svc, eng, tok = self._make_svc(max_context=1200)
        eng.info = {"sessions": 1, "radix_prefix": 1}
        svc.drop_oldest = True
        req_drop = {
            "system": [{"type": "text", "text": "Sys rules.", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "OLD_TURN_1 " * 60, "cache_control": {"type": "ephemeral"}}]},
                {"role": "assistant", "content": "OLD_ANS_1 " * 20},
                {"role": "user", "content": [{"type": "text", "text": "KEPT_TURN_2 " * 15, "cache_control": {"type": "ephemeral"}}]},
            ],
        }
        messages, tools, kw = anthropic_to_messages(req_drop)
        kw_off = {**kw, "enable_thinking": False}
        out_marks: list[int] = []
        ids, _, _ = svc.prepare(messages, tools, kw_off, 64, req=req_drop, anthropic_req=req_drop,
                                cache_marks_out=out_marks)
        decoded = tok.decode(ids)
        self.assertNotIn("OLD_TURN_1", decoded)
        self.assertIn("KEPT_TURN_2", decoded)
        # Only system_end and KEPT_TURN_2 survive (OLD_TURN_1 dropped cleanly)
        self.assertEqual(len(out_marks), 2)
        self.assertEqual(out_marks[0], svc._system_turn_end(ids))
        self.assertTrue(tok.decode(ids[out_marks[1]:]).startswith("<|im_start|>assistant\n"))

        # 2b. truncate_middle clears cache_marks_out when truncation occurs
        svc_tr, eng_tr, _ = self._make_svc(max_context=500)
        eng_tr.info = {"sessions": 1, "radix_prefix": 1}
        svc_tr.truncate_middle = True
        req_tr = {
            "system": [{"type": "text", "text": "Sys.", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "BIG " * 200, "cache_control": {"type": "ephemeral"}}]}],
        }
        m_tr, t_tr, kw_tr = anthropic_to_messages(req_tr)
        tr_marks: list[int] = [99]
        svc_tr.prepare(m_tr, t_tr, {**kw_tr, "enable_thinking": False}, 32, req=req_tr,
                       anthropic_req=req_tr, cache_marks_out=tr_marks)
        self.assertEqual(tr_marks, [])

        # 2c. preserve_thinking + restore_reasoning: marks resolve against restored reasoning in ids
        svc_pt, eng_pt, tok_pt = self._make_svc(max_context=8192)
        eng_pt.info = {"sessions": 1, "radix_prefix": 1}
        svc_pt.preserve_thinking = True
        svc_pt.remember_reasoning("Previous answer text.", "RESTORED_HIDDEN_REASONING_BLOCK " * 10)
        req_pt = {
            "system": [{"type": "text", "text": "Sys."}],
            "messages": [
                {"role": "user", "content": "First Q"},
                {"role": "assistant", "content": "Previous answer text."},
                {"role": "user", "content": [{"type": "text", "text": "SECOND_Q_MARKER", "cache_control": {"type": "ephemeral"}}]},
            ],
        }
        m_pt, t_pt, kw_pt = anthropic_to_messages(req_pt)
        pt_marks: list[int] = []
        ids_pt, _, _ = svc_pt.prepare(m_pt, t_pt, kw_pt, 64, req=req_pt, anthropic_req=req_pt,
                                      cache_marks_out=pt_marks)
        self.assertIn("RESTORED_HIDDEN_REASONING_BLOCK", tok_pt.decode(ids_pt))
        self.assertEqual(len(pt_marks), 1)
        self.assertIn("SECOND_Q_MARKER", tok_pt.decode(ids_pt[:pt_marks[0]]))
        self.assertTrue(tok_pt.decode(ids_pt[pt_marks[0]:]).startswith("<|im_start|>assistant\n"))

        # 2d. Hy4 images: even if radix_prefix=1 were somehow present, has_any_images captured before Hy4 clears images
        svc_hy, eng_hy, _ = self._make_svc(template=ChatTemplate(HY4_TPL), max_context=8192)
        svc_hy.hy4 = True
        eng_hy.hy4_engine = False   # specifically test the has_any_images guard independent of hy4_engine
        eng_hy.info = {"sessions": 1, "radix_prefix": 1, "images": 1}
        req_hy = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
                        {"type": "text", "text": "Caption", "cache_control": {"type": "ephemeral"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Follow up", "cache_control": {"type": "ephemeral"}}],
                },
            ]
        }
        m_hy, t_hy, kw_hy = anthropic_to_messages(req_hy)
        hy_marks: list[int] = [77]
        with mock.patch.object(S.hy4_kind, "write_images", return_value=["/tmp/fake.png"]):
            svc_hy.prepare(m_hy, t_hy, {**kw_hy, "enable_thinking": False}, 32, req=req_hy,
                           anthropic_req=req_hy, cache_marks_out=hy_marks)
        self.assertEqual(hy_marks, [])

    def test_service_run_default_off_byte_identical_and_radix_no_prefix_thrashing(self):
        """Fix 1: default-OFF preserves exact prefix_at=sys_end and omits extra_marks;
        radix_prefix=1 ALSO preserves prefix_at=sys_end (no single-turn auto_prefixes_ thrashing!)
        and sends deeper cache_control marks exclusively in EXTRA_MARKS_KEY."""
        svc, eng, _ = self._make_svc()
        seen: list[dict] = []
        orig_gen = eng.generate

        def spy_gen(ids, max_new, sampling, cancel, embeddings=None):
            seen.append(dict(sampling or {}))
            return orig_gen(ids, max_new, sampling, cancel, embeddings=embeddings)

        eng.generate = spy_gen

        long_sys = "System instructions: " + ("rule text " * 40)
        long_u1 = "Document body: " + ("fact line " * 40)
        msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": long_u1},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Next question?"},
        ]
        ids = svc.encode_prompt(msgs, None, {"reasoning_effort": "off"})
        sys_end = svc._system_turn_end(ids)
        self.assertIsNotNone(sys_end)
        self.assertGreaterEqual(sys_end, 256)
        bp_mid = sys_end + 120
        bp_deep = len(ids) - 25

        # 1. Default-OFF (radix_prefix absent or 0): prefix_at stays sys_end (never overwritten by bp_deep!),
        # EXTRA_MARKS_KEY never sent, spoofed keys stripped without mutating caller dict.
        for info in (
            {"sessions": 1, "shared_prefix_mib": 64, "prefix_at": 1},
            {"sessions": 1, "shared_prefix_mib": 64, "prefix_at": 1, "radix_prefix": 0},
        ):
            eng.info = info
            seen.clear()
            caller = {"temperature": 0.0, EXTRA_MARKS_KEY: (111, 222), PREFIX_AT_KEY: 999}
            list(svc.run(ids, False, None, 16, caller, threading.Event(), cache_marks=[bp_mid, bp_deep]))
            self.assertEqual(seen[-1].get(PREFIX_AT_KEY), sys_end)
            self.assertNotIn(EXTRA_MARKS_KEY, seen[-1])
            self.assertEqual(caller[EXTRA_MARKS_KEY], (111, 222))
            self.assertEqual(caller[PREFIX_AT_KEY], 999)

        # 2. Radix ON + shared_prefix ON: prefix_at stays sys_end (no thrashing!), deeper marks go to EXTRA_MARKS_KEY
        eng.info = {"sessions": 1, "shared_prefix_mib": 64, "prefix_at": 1, "radix_prefix": 1}
        seen.clear()
        list(svc.run(ids, False, None, 16, {"temperature": 0.0}, threading.Event(),
                     cache_marks=[sys_end, bp_mid, bp_deep]))
        self.assertEqual(seen[-1].get(PREFIX_AT_KEY), sys_end)
        self.assertEqual(seen[-1].get(EXTRA_MARKS_KEY), (bp_mid, bp_deep))

        # 3. Radix ON + shared_prefix OFF: no PREFIX_AT_KEY, all explicit marks go to EXTRA_MARKS_KEY
        eng.info = {"sessions": 1, "shared_prefix_mib": 0, "prefix_at": 0, "radix_prefix": 1}
        seen.clear()
        list(svc.run(ids, False, None, 16, {"temperature": 0.0}, threading.Event(), cache_marks=[bp_mid, bp_deep]))
        self.assertNotIn(PREFIX_AT_KEY, seen[-1])
        self.assertEqual(seen[-1].get(EXTRA_MARKS_KEY), (bp_mid, bp_deep))

        # 4. Hy4 engine -> neither key sent, spoofed keys stripped
        eng.info = {"sessions": 1, "shared_prefix_mib": 64, "prefix_at": 1, "radix_prefix": 1}
        eng.hy4_engine = True
        seen.clear()
        list(svc.run(ids, False, None, 16, {"temperature": 0.0, EXTRA_MARKS_KEY: (100,)}, threading.Event(),
                     cache_marks=[bp_mid, bp_deep]))
        self.assertNotIn(PREFIX_AT_KEY, seen[-1])
        self.assertNotIn(EXTRA_MARKS_KEY, seen[-1])
        eng.hy4_engine = False

        # 5. Image request -> neither key sent, spoofed keys stripped
        seen.clear()
        svc.embeddings.path = "/tmp/fake.emb"
        svc.embeddings.pad = 1
        list(svc.run(ids, False, None, 16, {"temperature": 0.0, EXTRA_MARKS_KEY: (100,)}, threading.Event(),
                     cache_marks=[bp_mid, bp_deep]))
        self.assertNotIn(PREFIX_AT_KEY, seen[-1])
        self.assertNotIn(EXTRA_MARKS_KEY, seen[-1])

    def test_pass2_rebuild_drops_stale_extra_marks_and_recomputes_prefix_at(self):
        class ByteTokWithBytes(ByteTokenizer):
            def token_bytes(self, token):
                return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])

        tok = ByteTokWithBytes()
        loop_text = "Need maybe Agent support agent seven b. " * 700
        seen: list[tuple[list[int], dict]] = []

        class SpyEngine(MockEngine):
            def __init__(self):
                super().__init__(tok, [loop_text, "Done.\n</think>\nFinal answer."], max_context=100000)
                self.info = {"sessions": 1, "shared_prefix_mib": 64, "prefix_at": 1, "radix_prefix": 1}

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                seen.append((list(ids), dict(sampling or {})))
                yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        eng = SpyEngine()
        svc = Service(eng, tok, None)
        svc.answer_room = False
        svc.reasoning_loop_recovery = "recover"
        pad_sys = "Static system instructions padding. " * 10
        ids = tok.encode(
            "<|im_start|>system\n" + pad_sys + HIGH_EFFORT
            + "<|im_end|>\n<|im_start|>user\n" + ("context " * 50) + "<|im_end|>\n<|im_start|>assistant\n<think>\n",
            parse_special=True,
        )
        end1 = svc._system_turn_end(ids)
        deep_bp = len(ids) - 20
        list(svc.run(ids, True, [], 40000, {"temperature": 0.2}, threading.Event(), cache_marks=[end1, deep_bp]))
        self.assertEqual(len(seen), 2)
        _, s1 = seen[0]
        p2, s2 = seen[1]
        self.assertEqual(s1.get(PREFIX_AT_KEY), end1)
        self.assertEqual(s1.get(EXTRA_MARKS_KEY), (deep_bp,))
        end2 = svc._system_turn_end(p2)
        self.assertNotEqual(end1, end2)
        self.assertEqual(s2.get(PREFIX_AT_KEY), end2)
        self.assertNotIn(EXTRA_MARKS_KEY, s2)

    def test_anthropic_events_passes_cache_marks_without_mutating_req(self):
        svc, eng, _ = self._make_svc()
        eng.info = {"sessions": 1, "shared_prefix_mib": 64, "prefix_at": 1, "radix_prefix": 1}
        seen: list[dict] = []
        orig_gen = eng.generate

        def spy_gen(ids, max_new, sampling, cancel, embeddings=None):
            seen.append(dict(sampling or {}))
            return orig_gen(ids, max_new, sampling, cancel, embeddings=embeddings)

        eng.generate = spy_gen
        req = {
            "model": "qwen4-35b-a3b",
            "max_tokens": 16,
            "system": [{"type": "text", "text": "Sys " * 100, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Q " * 100, "cache_control": {"type": "ephemeral"}}]}],
        }
        req_before = dict(req)
        messages, tools, kw = anthropic_to_messages(req)
        ids = svc.encode_prompt(messages, tools, {**kw, "enable_thinking": False})
        marks = svc.resolve_anthropic_cache_marks(req, messages, tools, {**kw, "enable_thinking": False}, ids)
        self.assertEqual(len(marks), 2)
        list(anthropic_events(svc, req, ids, False, None, 16, threading.Event(), cache_marks=marks))
        self.assertEqual(req, req_before)
        self.assertEqual(seen[-1].get(PREFIX_AT_KEY), marks[0])
        self.assertEqual(seen[-1].get(EXTRA_MARKS_KEY), (marks[1],))

    def test_http_anthropic_default_off_zero_work_and_radix_on_with_6460_fallback(self):
        svc, eng, _ = self._make_svc(max_context=32768)
        seen: list[tuple[list[int], dict]] = []
        orig_gen = eng.generate

        def spy_gen(ids, max_new, sampling, cancel, embeddings=None):
            seen.append((list(ids), dict(sampling or {})))
            return orig_gen(ids, max_new, sampling, cancel, embeddings=embeddings)

        eng.generate = spy_gen
        srv = S.Server(("127.0.0.1", 0), S.make_handler(svc))
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            body = {
                "model": "qwen4-35b-a3b",
                "max_tokens": 16,
                "thinking": {"type": "disabled"},
                "system": [{"type": "text", "text": "Sys policy. " * 40, "cache_control": {"type": "ephemeral"}}],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Doc text. " * 40, "cache_control": {"type": "ephemeral"}},
                            {"type": "text", "text": "Answer concisely."},
                        ],
                    }
                ],
            }

            # 1) Default-OFF (radix_prefix=0): resolve_anthropic_cache_marks MUST NOT EVEN BE CALLED!
            eng.info = {"sessions": 1, "shared_prefix_mib": 64, "prefix_at": 1, "radix_prefix": 0}
            with mock.patch.object(svc, "resolve_anthropic_cache_marks", wraps=svc.resolve_anthropic_cache_marks) as spy_res:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200, resp.read())
                resp.read()
                conn.close()
                self.assertEqual(spy_res.call_count, 0)
            self.assertEqual(len(seen), 1)
            p0, s0 = seen[0]
            self.assertEqual(s0.get(PREFIX_AT_KEY), svc._system_turn_end(p0))
            self.assertNotIn(EXTRA_MARKS_KEY, s0)

            # 2) Radix ON: prefix_at stays sys_end, deeper doc breakpoint goes to EXTRA_MARKS_KEY
            seen.clear()
            eng.info = {"sessions": 1, "shared_prefix_mib": 64, "prefix_at": 1, "radix_prefix": 1}
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200, resp.read())
            resp.read()
            conn.close()
            self.assertEqual(len(seen), 1)
            p1, s1 = seen[0]
            sys_end1 = svc._system_turn_end(p1)
            self.assertEqual(s1.get(PREFIX_AT_KEY), sys_end1)
            self.assertEqual(len(s1.get(EXTRA_MARKS_KEY) or ()), 1)
            self.assertGreater(s1[EXTRA_MARKS_KEY][0], sys_end1)

            # 3) #6460 fallback (near 85% of 32768 ctx, unasked thinking): recomputes marks cleanly against kw_no_think
            seen.clear()
            big_body = {
                "model": "qwen4-35b-a3b",
                "max_tokens": 16,
                "system": [{"type": "text", "text": "Sys policy. " * 40, "cache_control": {"type": "ephemeral"}}],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "x" * 27600, "cache_control": {"type": "ephemeral"}},
                            {"type": "text", "text": "Summarize."},
                        ],
                    }
                ],
            }
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/messages", json.dumps(big_body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200, resp.read())
            resp.read()
            conn.close()
            self.assertEqual(len(seen), 1)
            p2, s2 = seen[0]
            sys_end2 = svc._system_turn_end(p2)
            self.assertEqual(s2.get(PREFIX_AT_KEY), sys_end2)
            self.assertEqual(len(s2.get(EXTRA_MARKS_KEY) or ()), 1)
            self.assertGreater(s2[EXTRA_MARKS_KEY][0], sys_end2)
            self.assertLess(s2[EXTRA_MARKS_KEY][0], len(p2) - 1)
        finally:
            srv.shutdown()
            srv.server_close()


class WireAndConfigRadixTest(unittest.TestCase):
    def test_extra_marks_key_gating_clamping_and_wire_lines(self):
        se = object.__new__(StrataEngine)
        se.hy4_engine = False
        se.info = {"radix_prefix": 1}
        ids = [1] * 500
        self.assertEqual(se.extra_marks_key({EXTRA_MARKS_KEY: (300, 100, 100, 50, 200, 400)}, ids),
                         " extra_marks=100,200,300,400")
        self.assertEqual(se.extra_marks_key({EXTRA_MARKS_KEY: (0, -5, True, 499, 500, 250)}, ids),
                         " extra_marks=250")
        se.info = {"radix_prefix": 0}
        self.assertEqual(se.extra_marks_key({EXTRA_MARKS_KEY: (100, 200)}, ids), "")
        se.info = {}
        self.assertEqual(se.extra_marks_key({EXTRA_MARKS_KEY: (100, 200)}, ids), "")
        se.info = {"radix_prefix": 1}
        se.hy4_engine = True
        self.assertEqual(se.extra_marks_key({EXTRA_MARKS_KEY: (100, 200)}, ids), "")

        stub = (
            "import sys\n"
            "info = sys.argv[1]\n"
            "log = open(sys.argv[2], 'w', encoding='utf-8')\n"
            "print('INFO ' + info, flush=True)\n"
            "print('READY 4096 stop', flush=True)\n"
            "for line in sys.stdin:\n"
            "    line = line.strip()\n"
            "    if not line or line == 'QUIT': break\n"
            "    log.write(line + '\\n'); log.flush()\n"
            "    f = line.split()\n"
            "    if f[0] in ('GEN', 'GENI'):\n"
            "        print('RESUME 0', flush=True)\n"
            "        print('T 42', flush=True)\n"
            "        print('DONE 1 10 1.0 1.0 stop 0 0 0 0 0 0 0 0.0 10 0', flush=True)\n"
            "    elif f[0] in ('BGEN', 'BGENI'):\n"
            "        slot = f[1]\n"
            "        print('RESUME 0', flush=True)\n"
            "        print('T 42', flush=True)\n"
            "        print('DONE 1 10 1.0 1.0 length 0 0 0 0 0 0 0 0.0 10 0', flush=True)\n"
            "        print(f'BADM {slot} 0', flush=True)\n"
            "log.close()\n"
        )

        def run_wire(info_str: str, max_new: int, emb_path: str | None = None) -> str:
            with tempfile.TemporaryDirectory() as td:
                script = Path(td) / "stub.py"
                log_path = Path(td) / "wire.log"
                script.write_text(stub, encoding="utf-8")
                real_popen = S.subprocess.Popen
                with mock.patch.object(
                    S.subprocess, "Popen",
                    lambda cmd, **kw: real_popen([sys.executable, "-u", str(script), info_str, str(log_path)], **kw),
                ):
                    eng = StrataEngine("strata-poly", [])
                try:
                    sampling = {PREFIX_AT_KEY: 300, EXTRA_MARKS_KEY: (120, 220)}
                    if emb_path:
                        sampling["image_pad"] = 1
                    toks = [t for t in eng.generate(ids, max_new, sampling, threading.Event(), embeddings=emb_path)
                            if t is not None]
                    self.assertEqual(toks, [42])
                finally:
                    eng.close()
                return log_path.read_text(encoding="utf-8").strip()

        line = run_wire("batch_slots=0 shared_prefix_mib=64 prefix_at=1 radix_prefix=1", 4)
        self.assertIn(" prefix_at=300 ", line)
        self.assertIn(" extra_marks=120,220 ", line)
        self.assertNotIn("extra_marks=", run_wire("batch_slots=0 shared_prefix_mib=64 prefix_at=1 radix_prefix=0", 4))
        self.assertNotIn("extra_marks=", run_wire("batch_slots=0 shared_prefix_mib=64 prefix_at=1 radix_prefix=1", 4, emb_path="/tmp/e"))

        line_b = run_wire("batch_slots=2 shared_prefix_mib=64 prefix_at=1 radix_prefix=1", 1)
        self.assertIn(" prefix_at=300 ", line_b)
        self.assertIn(" extra_marks=120,220 ", line_b)
        self.assertNotIn("extra_marks=", run_wire("batch_slots=2 shared_prefix_mib=64 prefix_at=1 radix_prefix=0", 1))
        self.assertNotIn("extra_marks=", run_wire("batch_slots=2 shared_prefix_mib=64 prefix_at=1 radix_prefix=1", 1, emb_path="/tmp/e"))

    def test_effective_radix_prefix_and_engine_args(self):
        self.assertFalse(effective_radix_prefix({}))
        self.assertTrue(effective_radix_prefix({"radix_prefix": True}))
        self.assertFalse(effective_radix_prefix({"radix_prefix": False, "args": ["--radix-prefix"]}))
        self.assertTrue(effective_radix_prefix({"args": ["--radix-prefix"]}))
        self.assertFalse(effective_radix_prefix({"args": ["--radix-prefix", "--no-radix-prefix"]}))
        with self.assertRaises(ValueError):
            effective_radix_prefix({"radix_prefix": "yes"})

        base_cfg = {"exe": "strata-poly", "args": ["--model", "m.gguf", "--serve"]}
        self.assertNotIn("--radix-prefix", engine_args(base_cfg, "strata-poly"))
        self.assertIn("--radix-prefix", engine_args({**base_cfg, "radix_prefix": True}, "strata-poly"))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_RADIX_PREFIX", None)
            off_args = engine_args({"exe": "strata-poly", "args": ["--model", "m.gguf", "--radix-prefix"],
                                    "radix_prefix": False}, "strata-poly")
            self.assertNotIn("--radix-prefix", off_args)
            self.assertNotIn("--no-radix-prefix", off_args)
        # Explicit radix_prefix=False overrides STRATA_RADIX_PREFIX=1 via --no-radix-prefix
        with mock.patch.dict(os.environ, {"STRATA_RADIX_PREFIX": "1"}):
            off_env_args = engine_args({"exe": "strata-poly", "args": ["--model", "m.gguf"],
                                        "radix_prefix": False}, "strata-poly")
            self.assertIn("--no-radix-prefix", off_env_args)
        self.assertFalse(model_settings(base_cfg)["radix_prefix"])
        self.assertTrue(model_settings(base_cfg, {"radix_prefix": True})["radix_prefix"])


class LiveStrataPolyRadixProtocolTest(unittest.TestCase):
    EXE = REPO_ROOT / "engine" / "build-metal" / "strata-poly"
    TINY_MODEL = REPO_ROOT / "engine" / "build-metal" / "tiny-qwen35moe.gguf"

    @unittest.skipUnless(EXE.exists() and TINY_MODEL.exists(), "requires built strata-poly and tiny-qwen35moe.gguf")
    def test_info_cli_env_validation_and_live_fork_and_branch_promotion(self):
        base_env = {k: v for k, v in os.environ.items() if k != "STRATA_RADIX_PREFIX"}
        base_env["STRATA_GPU_EXPERTS"] = "1"
        base_env["STRATA_FREEZE_EXPERTS"] = "1"

        def probe_info(extra_args: list[str], extra_env: dict[str, str] | None = None) -> str:
            env = {**base_env, **(extra_env or {})}
            cmd = [str(self.EXE), "--model", str(self.TINY_MODEL), "--serve", "--max-context", "512",
                   "--no-draft", "--threads", "2", *extra_args]
            proc = subprocess.run(cmd, input="QUIT\n", text=True, capture_output=True, env=env, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            info_lines = [l for l in proc.stdout.splitlines() if l.startswith("INFO ")]
            self.assertEqual(len(info_lines), 1, proc.stdout)
            return info_lines[0]

        # 1. INFO radix_prefix=0/1 CLI & env precedence
        self.assertIn("radix_prefix=0", probe_info([]))
        self.assertIn("radix_prefix=1", probe_info(["--radix-prefix"]))
        self.assertIn("radix_prefix=1", probe_info([], {"STRATA_RADIX_PREFIX": "1"}))
        self.assertIn("radix_prefix=0", probe_info(["--no-radix-prefix"], {"STRATA_RADIX_PREFIX": "1"}))

        # 2. Fail-fast on invalid env / CLI
        r_env = subprocess.run(
            [str(self.EXE), "--model", str(self.TINY_MODEL), "--serve"],
            input="QUIT\n", text=True, capture_output=True,
            env={**base_env, "STRATA_RADIX_PREFIX": "bogus"}, timeout=30,
        )
        self.assertEqual(r_env.returncode, 2)
        self.assertIn("STRATA_RADIX_PREFIX", r_env.stderr)

        r_min = subprocess.run(
            [str(self.EXE), "--model", str(self.TINY_MODEL), "--serve", "--radix-fork-min", "0"],
            input="QUIT\n", text=True, capture_output=True, env=base_env, timeout=30,
        )
        self.assertEqual(r_min.returncode, 2)
        self.assertIn("--radix-fork-min", r_min.stderr)

        # 3. Malformed extra_marks -> ERR bad request, plus live 3-request forked-prefix RESUME <fork>
        # surviving parked-slot eviction via hot-node auto-prefix promotion!
        shared_360 = [((i * 7 + 3) % 200) + 1 for i in range(360)]
        r1 = shared_360 + [((i * 3 + 11) % 200) + 1 for i in range(60)]
        r2 = shared_360 + [((i * 5 + 17) % 200) + 1 for i in range(60)]
        rx1 = [((i * 17 + 41) % 200) + 1 for i in range(180)]
        rx2 = [((i * 19 + 53) % 200) + 1 for i in range(180)]
        r3 = shared_360 + [((i * 11 + 23) % 200) + 1 for i in range(60)]
        probe_200 = shared_360[:200] + [((i * 13 + 29) % 200) + 1 for i in range(40)]

        # Also test reused_branch_pos() promotion for an explicit extra_mark=300 (no dynamic fork needed!):
        b_shared = [((i * 23 + 7) % 200) + 1 for i in range(300)]
        b1 = b_shared + [((i * 29 + 1) % 200) + 1 for i in range(60)]
        b2 = b_shared + [((i * 31 + 2) % 200) + 1 for i in range(60)]
        b3 = b_shared + [((i * 37 + 3) % 200) + 1 for i in range(60)]

        def fmt(toks: list[int]) -> str:
            return ",".join(str(t) for t in toks)

        bad_lines = [
            f"GEN 1 extra_marks=abc {fmt(r1[:10])}",
            f"GEN 1 extra_marks= {fmt(r1[:10])}",
            f"GEN 1 extra_marks=1,2,3,4,5 {fmt(r1[:10])}",
            f"GEN 1 extra_marks=0 {fmt(r1[:10])}",
            f"GEN 1 extra_marks=-5 {fmt(r1[:10])}",
            f"GEN 1 extra_marks=10, {fmt(r1[:10])}",
            f"GEN 1 extra_marks=,10 {fmt(r1[:10])}",
            f"GEN 1 extra_marks=10,,20 {fmt(r1[:10])}",
            f"GEN 1 extra_marks=999999999999999999999999999999 {fmt(r1[:10])}",
        ]
        good_lines = [
            f"GEN 1 extra_marks=120,200 {fmt(r1)}",
            f"GEN 1 {fmt(r2)}",
            f"GEN 1 {fmt(rx1)}",
            f"GEN 1 {fmt(rx2)}",
            f"GEN 1 {fmt(r3)}",
            f"GEN 1 {fmt(probe_200)}",
            # Explicit extra_marks=300 -> b2 branches at 300 (reused_branch_pos=300 promoted!) -> rx1/rx2 evict -> b3 STILL RESUME 300!
            f"GEN 1 extra_marks=300 {fmt(b1)}",
            f"GEN 1 {fmt(b2)}",
            f"GEN 1 {fmt(rx1)}",
            f"GEN 1 {fmt(rx2)}",
            f"GEN 1 {fmt(b3)}",
            "QUIT",
        ]
        stdin_payload = "\n".join(bad_lines + good_lines) + "\n"
        cmd = [
            str(self.EXE), "--model", str(self.TINY_MODEL), "--serve",
            "--max-context", "512", "--no-draft", "--threads", "2", "--prompt-batch", "32",
            "--radix-prefix", "--radix-fork-min", "16",
            "--shared-prefix-mib", "64", "--park-checkpoints", "2",
            "--conversation-cache-mib", "64", "--conversation-cache-slots", "1",
            "--conversation-cache-min-tokens", "64",
        ]
        proc = subprocess.run(cmd, input=stdin_payload, text=True, capture_output=True, env=base_env, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.splitlines()
        errs = [l for l in lines if l.startswith("ERR ")]
        resumes = [l for l in lines if l.startswith("RESUME ")]
        self.assertEqual(len(errs), len(bad_lines), (errs, lines))
        self.assertTrue(all(e == "ERR bad request" for e in errs), errs)
        self.assertEqual(
            resumes,
            [
                "RESUME 0", "RESUME 200", "RESUME 0", "RESUME 0", "RESUME 360", "RESUME 200",
                "RESUME 0", "RESUME 300", "RESUME 0", "RESUME 0", "RESUME 300",
            ],
            f"resumes={resumes}\nstderr={proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
