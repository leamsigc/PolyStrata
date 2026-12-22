"""serve/test_restore_reasoning.py - prefix-preserving restore of dropped assistant reasoning (no GPU).

OpenAI chat clients (Cline, OpenCode, Linger, Open WebUI, etc.) strip `reasoning_content` from assistant
turns sent back in conversation history. Templates that keep prior reasoning (such as Qwen4 and Qwen3.8,
plus multi-step tool-call turns on all thinking templates) then diverge from the cached KV/GDN prefix at
the first stripped turn.

Service._remember_reasoning / _restore_reasoning restores the server's own reasoning using an exact
rolling SHA-256 of the preceding conversation prefix plus normalized assistant answer and tool calls,
with bounded LRU eviction, thread safety, and STRATA_RESTORE_REASONING=0 opt-out.

    python -m unittest serve.test_restore_reasoning -v
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, Event  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


class RestoreReasoningHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "my private plan\n</think>\n\nthe answer", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()
        self.svc._prompt_conv_digests.clear()
        self.svc.restore_reasoning_enabled = True
        self.svc.recent_reasoning_max = 4096

    def chat(self, messages, stream=False, extra=None):
        payload = {"messages": messages, "stream": stream, **(extra or {})}
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_exact_match_restore_stream_and_nonstream(self):
        for stream in (False, True):
            for stripped in (None, ""):
                with self.subTest(stream=stream, stripped=stripped):
                    self.svc.recent_reasoning.clear()
                    self.svc._prompt_conv_digests.clear()
                    self.chat([{"role": "user", "content": "q1"}], stream=stream)
                    asst = {"role": "assistant", "content": "the answer"}
                    if stripped is not None:
                        asst["reasoning_content"] = stripped
                    prompt = self.chat(
                        [{"role": "user", "content": "q1"}, asst, {"role": "user", "content": "q2"}],
                        stream=stream,
                    )
                    self.assertIn("<think>\nmy private plan\n</think>\n\nthe answer", prompt)
                    self.assertNotIn("<think>\n<think>", prompt)

    def test_client_thinking_inline_thinking_and_unknown_stay(self):
        self.chat([{"role": "user", "content": "q1"}])
        prompt = self.chat([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "the answer", "reasoning_content": "theirs"},
            {"role": "user", "content": "q2"},
        ])
        self.assertIn("<think>\ntheirs\n</think>\n\nthe answer", prompt)
        self.assertNotIn("my private plan", prompt)

        prompt_inline = self.chat([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "<think>\ninline thought\n</think>\n\nthe answer"},
            {"role": "user", "content": "q2"},
        ])
        self.assertIn("inline thought", prompt_inline)
        self.assertNotIn("my private plan", prompt_inline)

        prompt_unknown = self.chat([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "another answer"},
            {"role": "user", "content": "q2"},
        ])
        self.assertIn("<think>\n\n</think>\n\nanother answer", prompt_unknown)

    def test_edited_assistant_or_prior_context_never_mismatches(self):
        self.chat([
            {"role": "system", "content": "system alpha"},
            {"role": "user", "content": "continue"},
        ])
        # Edited assistant text (even one character) must not restore stale reasoning.
        prompt_edited_ans = self.chat([
            {"role": "system", "content": "system alpha"},
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "the answer!"},
            {"role": "user", "content": "next"},
        ])
        self.assertNotIn("my private plan", prompt_edited_ans)

        # Edited preceding user message must not match.
        prompt_edited_user = self.chat([
            {"role": "system", "content": "system alpha"},
            {"role": "user", "content": "continue please"},
            {"role": "assistant", "content": "the answer"},
            {"role": "user", "content": "next"},
        ])
        self.assertNotIn("my private plan", prompt_edited_user)

        # Different system prompt with identical immediate user turn ("continue") and answer ("the answer")
        # must NEVER collide across unrelated conversations.
        prompt_other_conv = self.chat([
            {"role": "system", "content": "system beta"},
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "the answer"},
            {"role": "user", "content": "next"},
        ])
        self.assertNotIn("my private plan", prompt_other_conv)

    def test_per_request_preserve_thinking_false_opts_out(self):
        self.chat([{"role": "user", "content": "q1"}])
        prompt = self.chat(
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "the answer"},
                {"role": "user", "content": "q2"},
            ],
            extra={"chat_template_kwargs": {"preserve_thinking": False}},
        )
        self.assertNotIn("my private plan", prompt)


class RestoreReasoningMultiTurnChain(unittest.TestCase):
    """Multi-turn chain and identical-answer disambiguation with prefix-preservation verification."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(
            cls.tok,
            [
                "plan one\n</think>\n\nok",
                "plan two\n</think>\n\nok",
                "plan three\n</think>\n\nfinal answer",
            ],
            max_context=8192,
        )
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()
        self.svc._prompt_conv_digests.clear()
        self.engine.turns, self.engine.script = 0, self.engine.scripts[0]

    def chat(self, messages):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"messages": messages}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_multi_turn_chain_restores_each_turn_and_preserves_prefix(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}

        p1 = self.chat([u("first question")])
        p2 = self.chat([u("first question"), ok, u("second question")])
        p3 = self.chat([u("first question"), ok, u("second question"), ok, u("third question")])
        p4 = self.chat([
            u("first question"), ok,
            u("second question"), ok,
            u("third question"), {"role": "assistant", "content": "final answer"},
            u("fourth question"),
        ])

        # Every turn's prompt + model output is a strict byte-for-byte prefix of the next turn's prompt
        # (confirming zero KV/GDN prefix divergence even when the client strips reasoning_content).
        self.assertTrue(p2.startswith(p1 + "plan one\n</think>\n\nok<|im_end|>\n"))
        self.assertTrue(p3.startswith(p2 + "plan two\n</think>\n\nok<|im_end|>\n"))
        self.assertTrue(p4.startswith(p3 + "plan three\n</think>\n\nfinal answer<|im_end|>\n"))

        one, two, three = p4.index("plan one"), p4.index("plan two"), p4.index("plan three")
        self.assertLess(p4.index("first question"), one)
        self.assertLess(one, p4.index("second question"))
        self.assertLess(p4.index("second question"), two)
        self.assertLess(two, p4.index("third question"))
        self.assertLess(p4.index("third question"), three)

    def test_unseen_turn_with_same_answer_gets_none(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}
        self.chat([u("question x")])
        prompt = self.chat([u("question y"), ok, u("question z")])
        self.assertNotIn("plan", prompt)


class RestoreReasoningToolCalls(unittest.TestCase):
    """Tool-call turns without text restore reasoning by normalized tool calls and reject edited arguments."""

    TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "get",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                },
            },
        }
    ]

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(
            cls.tok,
            "plan the call\n</think>\n\n<tool_call>\n<function=get>\n"
            "<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>",
            max_context=8192,
        )
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()
        self.svc._prompt_conv_digests.clear()

    def chat(self, messages):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"messages": messages, "tools": self.TOOLS}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.loads(r.read())
        return body, self.tok.decode(self.engine.last_prompt)

    def test_tool_call_restores_with_reordered_args_and_new_id_but_rejects_edit(self):
        body, _ = self.chat([{"role": "user", "content": "find x"}])
        calls = body["choices"][0]["message"]["tool_calls"]
        # Reordered JSON keys + different tool_call_id must still match.
        reordered = [{
            "id": "call_different_id",
            "type": "function",
            "function": {"name": "get", "arguments": '{"b": "2", "a": "1"}'},
        }]
        _, prompt = self.chat([
            {"role": "user", "content": "find x"},
            {"role": "assistant", "content": None, "tool_calls": reordered},
            {"role": "tool", "tool_call_id": "call_different_id", "content": "x is 1"},
        ])
        self.assertIn("<think>\nplan the call\n</think>", prompt)

        # Edited tool argument must NOT restore.
        edited = [{
            "id": calls[0]["id"],
            "type": "function",
            "function": {"name": "get", "arguments": '{"a": "1", "b": "999"}'},
        }]
        _, prompt_edited = self.chat([
            {"role": "user", "content": "find x"},
            {"role": "assistant", "content": None, "tool_calls": edited},
            {"role": "tool", "tool_call_id": calls[0]["id"], "content": "x is 1"},
        ])
        self.assertNotIn("plan the call", prompt_edited)


class RestoreReasoningUnitHardening(unittest.TestCase):
    """Direct Service tests for LRU eviction, opt-out, immutability, images, cancel, sse_batch, and concurrency."""

    def _make_svc(self, script="secret\n</think>\n\nreply"):
        tok = ByteTokenizer()
        eng = MockEngine(tok, script, max_context=8192)
        return Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja")), tok

    def _turn(self, svc, messages):
        ids, thinking, max_new = svc.prepare(messages, None, {}, 64)
        list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        return ids

    def test_input_messages_not_mutated_in_place(self):
        svc, _ = self._make_svc("my thought\n</think>\n\nmy answer")
        self._turn(svc, [{"role": "user", "content": "hello"}])
        asst = {"role": "assistant", "content": "my answer"}
        msgs = [{"role": "user", "content": "hello"}, asst, {"role": "user", "content": "next"}]
        restored = svc._restore_reasoning(msgs)
        self.assertNotIn("reasoning_content", asst)
        self.assertEqual(restored[1]["reasoning_content"], "my thought")

    def test_lru_eviction_and_touch_on_hit(self):
        svc, _ = self._make_svc()
        svc.recent_reasoning_max = 3

        def put(i):
            msgs = [{"role": "user", "content": f"q{i}"}]
            ids, _, _ = svc.prepare(msgs, None, {}, 64)
            svc._remember_reasoning(ids, f"a{i}", (), f"r{i}")

        put(0)
        put(1)
        put(2)
        self.assertEqual(len(svc.recent_reasoning), 3)

        # Touch entry 0 so entry 1 becomes least-recently-used.
        hit0 = svc._restore_reasoning([{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}])
        self.assertEqual(hit0[1].get("reasoning_content"), "r0")

        # Insert entry 3 -> evicts entry 1, keeps 0, 2, 3.
        put(3)
        self.assertEqual(len(svc.recent_reasoning), 3)
        self.assertEqual(
            svc._restore_reasoning([{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}])[1].get("reasoning_content"),
            "r0",
        )
        self.assertIsNone(
            svc._restore_reasoning([{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}])[1].get("reasoning_content"),
        )
        self.assertEqual(
            svc._restore_reasoning([{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}])[1].get("reasoning_content"),
            "r2",
        )
        self.assertEqual(
            svc._restore_reasoning([{"role": "user", "content": "q3"}, {"role": "assistant", "content": "a3"}])[1].get("reasoning_content"),
            "r3",
        )

    def test_env_and_attribute_opt_out(self):
        for off_val in ("0", "false", "no", "off", "FALSE"):
            with self.subTest(off_val=off_val):
                with mock.patch.dict(os.environ, {"STRATA_RESTORE_REASONING": off_val}):
                    svc, tok = self._make_svc("hidden\n</think>\n\nanswer")
                self.assertFalse(svc.restore_reasoning_enabled)
                self._turn(svc, [{"role": "user", "content": "q1"}])
                self.assertEqual(len(svc.recent_reasoning), 0)
                ids, _, _ = svc.prepare(
                    [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "q2"}],
                    None,
                    {},
                    64,
                )
                self.assertNotIn("hidden", tok.decode(ids))

        svc2, tok2 = self._make_svc("hidden2\n</think>\n\nanswer")
        self._turn(svc2, [{"role": "user", "content": "q1"}])
        self.assertEqual(len(svc2.recent_reasoning), 1)
        svc2.restore_reasoning_enabled = False
        ids2, _, _ = svc2.prepare(
            [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "q2"}],
            None,
            {},
            64,
        )
        self.assertNotIn("hidden2", tok2.decode(ids2))

    def test_image_only_turns_disambiguate_cleanly(self):
        svc, _ = self._make_svc()
        # Use direct digest recording (no vision encoder required) to verify image-only content hashing.
        m_img1 = [{"role": "user", "content": [{"type": "image", "source": "data:image/png;base64,AAAA"}]}]
        m_img2 = [{"role": "user", "content": [{"type": "image", "source": "data:image/png;base64,BBBB"}]}]
        svc._record_prompt_digest([1, 2, 3], svc._conv_digest(m_img1))
        svc._remember_reasoning([1, 2, 3], "ok", (), "saw image A")
        svc._record_prompt_digest([4, 5, 6], svc._conv_digest(m_img2))
        svc._remember_reasoning([4, 5, 6], "ok", (), "saw image B")

        r1 = svc._restore_reasoning(m_img1 + [{"role": "assistant", "content": "ok"}])
        r2 = svc._restore_reasoning(m_img2 + [{"role": "assistant", "content": "ok"}])
        self.assertEqual(r1[1]["reasoning_content"], "saw image A")
        self.assertEqual(r2[1]["reasoning_content"], "saw image B")

    def test_cancelled_run_does_not_remember_partial_reasoning(self):
        svc, _ = self._make_svc()
        msgs = [{"role": "user", "content": "q_cancel"}]
        ids, thinking, max_new = svc.prepare(msgs, None, {}, 64)

        def fake_run(*args, **kwargs):
            yield "event", Event("reasoning", "partial secret")
            yield "event", Event("content", "partial answer")
            yield "done", {"finish": "cancel", "completion_tokens": 2}

        with mock.patch.object(svc, "_run", side_effect=fake_run):
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        self.assertEqual(len(svc.recent_reasoning), 0)

    def test_sse_batch_events_are_captured(self):
        svc, _ = self._make_svc()
        msgs = [{"role": "user", "content": "q_sse"}]
        ids, thinking, max_new = svc.prepare(msgs, None, {}, 64)

        def fake_run(*args, **kwargs):
            yield "sse_batch", ("reasoning_content", b"data: ...\n\n", "fast batch thought")
            yield "sse_batch", ("content", b"data: ...\n\n", "fast batch answer")
            yield "done", {"finish": "stop", "completion_tokens": 5}

        with mock.patch.object(svc, "_run", side_effect=fake_run):
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        restored = svc._restore_reasoning(msgs + [{"role": "assistant", "content": "fast batch answer"}])
        self.assertEqual(restored[1].get("reasoning_content"), "fast batch thought")

    def test_concurrent_requests_thread_safe_and_isolated(self):
        svc, _ = self._make_svc()
        svc.recent_reasoning_max = 128
        n_workers = 8
        n_iters = 25
        errors: list[Exception] = []

        def worker(wid: int):
            try:
                for it in range(n_iters):
                    u_msg = {"role": "user", "content": f"worker-{wid}-iter-{it}"}
                    ids, _, _ = svc.prepare([u_msg], None, {}, 64)
                    thought = f"thought-w{wid}-i{it}"
                    # Deliberately use the exact same assistant answer ("ok") across all threads!
                    svc._remember_reasoning(ids, "ok", (), thought)
                    restored = svc._restore_reasoning([u_msg, {"role": "assistant", "content": "ok"}])
                    got = restored[1].get("reasoning_content")
                    if got != thought:
                        raise AssertionError(f"worker {wid} iter {it}: expected {thought!r}, got {got!r}")
            except Exception as exc:
                errors.append(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(worker, wid) for wid in range(n_workers)]
            for f in futs:
                f.result()
        self.assertEqual(errors, [])
        self.assertLessEqual(len(svc.recent_reasoning), 128)


if __name__ == "__main__":
    unittest.main()
