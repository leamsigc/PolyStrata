"""Differential byte-exact SSE tests for _fast_stream.c (L260 stop_chars fix) and STRATA_FAST_SSE_BATCH=1."""
from __future__ import annotations

import json
import os
import pathlib
import queue
import re
import subprocess
import sys
import sysconfig
import tempfile
import threading
import unittest
import urllib.request

TERMINAL_DIR = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = TERMINAL_DIR / "tools"
for p in (str(TERMINAL_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import strata_tokenizer as ST
from serve import server
from serve.frontend import ChatTemplate, OutputParser
from serve.server import Service, StrataEngine, serve
from serve.server_parts.base import DegenerateLoopGuard
from serve.server_parts.core import Detokenizer, StopMatcher, ToolMarkupHold


def _ensure_fast_stream_compiled() -> bool:
    serve_dir = pathlib.Path(__file__).resolve().parent
    src = serve_dir / "_fast_stream.c"
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = serve_dir / f"_fast_stream{suffix}"
    if not out.is_file() or out.stat().st_mtime < src.stat().st_mtime:
        if sys.platform == "win32":
            return False
        inc_dirs = []
        for k in ("include", "platinclude"):
            p = sysconfig.get_paths().get(k)
            if p and p not in inc_dirs and (pathlib.Path(p) / "Python.h").is_file():
                inc_dirs.append(p)
        if not inc_dirs:
            return False
        cmd = ["cc", "-O3", "-shared", "-fPIC", *[f"-I{d}" for d in inc_dirs]]
        if sys.platform == "darwin":
            cmd += ["-undefined", "dynamic_lookup"]
        cmd += [str(src), "-o", str(out)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return False
    # Reload into serve.server if compiled after initial import
    if server._FAST_STREAM_MOD is None:
        from serve import _fast_stream as mod
        server._FAST_STREAM_MOD = mod
    return server._FAST_STREAM_MOD is not None


def _make_byte_level_tokenizer() -> ST.Tokenizer:
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    types = [1] * 256
    vocab = set(tokens)
    merges: list[str] = []

    def b2u(s: str) -> str:
        return "".join(ST.BYTE_TO_UNICODE[b] for b in s.encode("utf-8"))

    for word in (
        "Hello", " world", " fast", " stream", " token", " batch", " plain",
        " text", " reasoning", " step", " stop", "END", "你好", "世界", "🚀",
        "search", "query",
    ):
        u = b2u(word)
        cur = u[0]
        for ch in u[1:]:
            if cur in vocab and ch in vocab and (cur + ch) not in vocab:
                merges.append(f"{cur} {ch}")
                tokens.append(cur + ch)
                types.append(1)
                vocab.add(cur + ch)
            cur += ch
    for sp, ty in (("<think>", 4), ("</think>", 4), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<|endoftext|>", 3)):
        tokens.append(sp)
        types.append(ty)
    return ST.Tokenizer(tokens, merges, types, pre="qwen4")


class BurstMockEngine:
    """Mock engine that emits token streams either 1-by-1 or in bursts when cancel._strata_yield_batches is set."""

    def __init__(self, tok: ST.Tokenizer, token_seq: list[int], burst_size: int = 6,
                 cancel_after_yields: int | None = None):
        self.tok = tok
        self.token_seq = list(token_seq)
        self.burst_size = burst_size
        self.cancel_after_yields = cancel_after_yields
        self.max_context = 4096
        self.info = {"engine": "0.1.66"}
        self.eos_ids = frozenset(tok.encode("<|im_end|>", parse_special=True))
        self.last = None
        self.saw_batch_flag = False
        self.batches_yielded = 0

    def alive(self) -> bool:
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        want_batches = bool(getattr(cancel, "_strata_yield_batches", False))
        if want_batches:
            self.saw_batch_flag = True
        seq = self.token_seq[:max_new]
        i = 0
        yields = 0
        while i < len(seq):
            if cancel.is_set():
                break
            if want_batches:
                chunk = tuple(seq[i:i + self.burst_size])
                i += len(chunk)
                if len(chunk) > 1:
                    self.batches_yielded += 1
                    yield chunk
                else:
                    yield chunk[0]
            else:
                yield seq[i]
                i += 1
            yields += 1
            if self.cancel_after_yields is not None and yields >= self.cancel_after_yields:
                cancel.set()
                break
        self.last = {
            "generated": i,
            "prompt": len(ids),
            "prompt_ms": 1.0,
            "decode_ms": 10.0,
            "finish": "cancel" if cancel.is_set() else ("stop" if seq and i <= len(seq) and seq[i - 1] in self.eos_ids else "length"),
            "reused": 0,
            "prompt_read": len(ids),
        }


def _joined_sse_text(raw: bytes) -> tuple[str, str]:
    """Return (content_text, reasoning_text) concatenated from all OpenAI SSE data frames."""
    content, reasoning = [], []
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        obj = json.loads(line[6:])
        for ch in obj.get("choices") or ():
            d = ch.get("delta") or {}
            if isinstance(d.get("content"), str):
                content.append(d["content"])
            if isinstance(d.get("reasoning_content"), str):
                reasoning.append(d["reasoning_content"])
    return "".join(content), "".join(reasoning)


def _normalize_sse_bytes(raw: bytes) -> bytes:
    """Normalize dynamic chatcmpl/call IDs and created timestamp so slow vs fast SSE responses compare byte-for-byte."""
    text = raw.decode("utf-8")
    text = re.sub(r'"id": "chatcmpl-[0-9a-f]+"', '"id": "chatcmpl-NORM"', text)
    text = re.sub(r'"id": "call_[0-9a-f]+"', '"id": "call_NORM"', text)
    text = re.sub(r'"created": \d+', '"created": 1700000000', text)
    return text.encode("utf-8")


class TestFastStreamBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.have_ext = _ensure_fast_stream_compiled()
        tpl_path = pathlib.Path(__file__).resolve().parent / "chat_template.jinja"
        if tpl_path.is_file():
            cls._tpl = ChatTemplate(tpl_path)
            cls._tmpdir = None
        else:
            cls._tmpdir = tempfile.TemporaryDirectory()
            p = pathlib.Path(cls._tmpdir.name) / "chat_template.jinja"
            p.write_text(
                "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: ",
                encoding="utf-8",
            )
            cls._tpl = ChatTemplate(p)

    @classmethod
    def tearDownClass(cls):
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def _require_ext(self):
        if not self.have_ext:
            self.skipTest("_fast_stream extension unavailable")

    def test_fast_stream_stop_chars_non_ascii_before_ascii_l260_fix(self):
        """Regression test for _fast_stream.c:260: a non-ASCII stop byte must NOT hide subsequent ASCII stop bytes."""
        self._require_ext()
        fast = server._FAST_STREAM_MOD
        tok = _make_byte_level_tokenizer()
        detok = Detokenizer(tok)
        # Pre-populate detok string table for every token
        for tid in range(len(tok.tokens)):
            try:
                detok.push(tid)
            except Exception:
                pass
        # Sequence: "Hello" " world" "END" " plain"
        ids = tok.encode("Hello worldEND plain")
        # Warm table for these exact IDs
        detok = Detokenizer(tok)
        for tid in ids:
            detok.push(tid)
        prefix = b'data: {"delta": {"content": '
        suffix = b'}}\n\n'
        # Non-ASCII '你' BEFORE ASCII 'E' in stop_chars!
        stop_chars = "你E".encode("utf-8")
        res = fast.feed_tokens_plain_sse(ids, detok.token_str_table(), prefix, suffix, stop_chars, True)
        self.assertIsNotNone(res)
        sse_bytes, consumed, joined = res
        # Must stop BEFORE the token containing 'E' (i.e. NOT consume "END"!)
        self.assertNotIn("E", joined)
        self.assertLess(consumed, len(ids))
        self.assertEqual(joined, "Hello world")

    def test_public_fast_path_ok_guards(self):
        tok = _make_byte_level_tokenizer()
        detok = Detokenizer(tok)
        self.assertTrue(detok.fast_path_ok())
        # Feed first byte of 4-byte emoji U+1F680 (0xF0 0x9F 0x9A 0x80) -> partial UTF-8 pending!
        b0 = tok.ids[ST.BYTE_TO_UNICODE[0xF0]]
        b1 = tok.ids[ST.BYTE_TO_UNICODE[0x9F]]
        b2 = tok.ids[ST.BYTE_TO_UNICODE[0x9A]]
        b3 = tok.ids[ST.BYTE_TO_UNICODE[0x80]]
        self.assertEqual(detok.push(b0), "")
        self.assertFalse(detok.fast_path_ok())
        self.assertEqual(detok.push(b1), "")
        self.assertFalse(detok.fast_path_ok())
        self.assertEqual(detok.push(b2), "")
        self.assertFalse(detok.fast_path_ok())
        self.assertEqual(detok.push(b3), "🚀")
        self.assertTrue(detok.fast_path_ok())

        sm = StopMatcher(["END", "你好"])
        self.assertTrue(sm.fast_path_ok())
        self.assertEqual(sm.push("EN"), "")
        self.assertFalse(sm.fast_path_ok())
        self.assertEqual(sm.push("x"), "ENx")
        self.assertTrue(sm.fast_path_ok())

        hold = ToolMarkupHold(armed=True)
        self.assertTrue(hold.fast_path_ok())
        hold.push([server.Event("content", "<tool_")])
        self.assertFalse(hold.fast_path_ok())

        parser = OutputParser(thinking=False)
        parser.feed("Hi")
        self.assertTrue(parser.fast_path_ok("content"))
        self.assertFalse(parser.fast_path_ok("reasoning_content"))

        guard = DegenerateLoopGuard(tok)
        self.assertTrue(guard.fast_path_ok())
        guard.feed(1, "<tool_call>", state="content")
        self.assertFalse(guard.fast_path_ok())

    def _run_http_sse_pair(self, tok: ST.Tokenizer, token_seq: list[int], req_extra: dict,
                           *, burst_size: int = 6, cancel_after_yields: int | None = None,
                           expect_fast_batches: bool = True) -> tuple[bytes, bytes]:
        """Run the exact same request through real HTTP SSE handler with slow path vs STRATA_FAST_SSE_BATCH=1."""
        tpl = self._tpl
        results = []
        old_batch = os.environ.get("STRATA_FAST_SSE_BATCH")
        old_fast = os.environ.get("STRATA_FAST_STREAM")
        try:
            for mode in ("slow", "fast"):
                if mode == "slow":
                    os.environ["STRATA_FAST_SSE_BATCH"] = "0"
                    os.environ["STRATA_FAST_STREAM"] = "0"
                else:
                    os.environ["STRATA_FAST_SSE_BATCH"] = "1"
                    os.environ["STRATA_FAST_STREAM"] = "1"
                eng = BurstMockEngine(tok, token_seq, burst_size=burst_size,
                                      cancel_after_yields=cancel_after_yields)
                svc = Service(eng, tok, tpl, model_name="qwen4-test")
                # Pre-warm _detok_str_table for fast mode (simulating warm server after 1st turn)
                detok_warm = Detokenizer(tok)
                for tid in set(token_seq):
                    if tid not in eng.eos_ids:
                        try:
                            detok_warm.push(tid)
                        except Exception:
                            pass
                # Reset incremental decoder state on tok only keeps _detok_str_table populated
                srv = serve(svc, "127.0.0.1", 0)
                url = f"http://127.0.0.1:{srv.server_port}"
                fast_hits = [0]
                orig_mod = server._FAST_STREAM_MOD
                if mode == "fast" and orig_mod is not None:
                    class _CountingFastStream:
                        def __getattr__(self, name):
                            return getattr(orig_mod, name)
                        def feed_tokens_plain_sse(self, *args, **kwargs):
                            r = orig_mod.feed_tokens_plain_sse(*args, **kwargs)
                            if r is not None and r[1] > 0:
                                fast_hits[0] += r[1]
                            return r
                    server._FAST_STREAM_MOD = _CountingFastStream()
                try:
                    payload = {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                        **req_extra,
                    }
                    req = urllib.request.Request(
                        f"{url}/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        body = resp.read()
                    if mode == "slow":
                        self.assertFalse(eng.saw_batch_flag, "Default/slow path must NEVER set _strata_yield_batches!")
                    elif expect_fast_batches:
                        self.assertTrue(eng.saw_batch_flag, "Fast SSE batch path should arm _strata_yield_batches")
                        self.assertGreater(fast_hits[0], 0, "feed_tokens_plain_sse must actually consume tokens!")
                    results.append(_normalize_sse_bytes(body))
                finally:
                    server._FAST_STREAM_MOD = orig_mod
                    srv.shutdown()
                    srv.server_close()
        finally:
            if old_batch is None:
                os.environ.pop("STRATA_FAST_SSE_BATCH", None)
            else:
                os.environ["STRATA_FAST_SSE_BATCH"] = old_batch
            if old_fast is None:
                os.environ.pop("STRATA_FAST_STREAM", None)
            else:
                os.environ["STRATA_FAST_STREAM"] = old_fast
        return results[0], results[1]

    def test_differential_sse_byte_exact_all_scenarios(self):
        """Differential byte-for-byte parity across all 7 required edge scenarios."""
        self._require_ext()
        tok = _make_byte_level_tokenizer()
        eos = tok.encode("<|im_end|>", parse_special=True)
        b_id = lambda b: tok.ids[ST.BYTE_TO_UNICODE[b]]

        # 1. Plain prose + <think>...</think> (including split </think> across byte tokens!)
        think_split = (
            tok.encode("<think>reasoning step plain text reasoning step ", parse_special=True)
            + [b_id(b) for b in b"</thi"] + [b_id(b) for b in b"nk>"]
            + tok.encode("Hello world fast stream token batch plain text!", parse_special=True)
            + eos
        )
        slow, fast = self._run_http_sse_pair(tok, think_split, {"max_tokens": 200})
        self.assertEqual(fast, slow, "Mismatch on <think> split scenario")

        no_think = {"chat_template_kwargs": {"enable_thinking": False}}

        # 2. Tool calls (valid + code-fenced + malformed opener) in content mode
        tools = [{
            "type": "function",
            "function": {
                "name": "search",
                "description": "search",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }]
        tool_seq = tok.encode(
            "Hello world fast stream plain text before call.\n"
            "```xml\n<tool_call>\n```\n"
            "<tool_call>\n<function=search>\n<parameter=query>hello</parameter>\n</function>\n</tool_call>\n"
            "After call plain text fast stream.",
            parse_special=True,
        ) + eos
        slow, fast = self._run_http_sse_pair(tok, tool_seq, {"max_tokens": 200, "tools": tools, **no_think})
        self.assertEqual(fast, slow, "Mismatch on <tool_call> scenario")

        # 3. Cross-token stop strings in content mode (non-ASCII stop before ASCII stop + split across tokens!)
        stop_seq = (
            tok.encode("Hello world fast stream plain text ", parse_special=True)
            + [b_id(b) for b in b"ST"] + [b_id(b) for b in b"OP_NOW"]
            + tok.encode(" trailing should never appear", parse_special=True)
            + eos
        )
        slow, fast = self._run_http_sse_pair(
            tok, stop_seq, {"max_tokens": 200, "stop": ["你好", "STOP_NOW"], **no_think},
        )
        self.assertEqual(fast, slow, "Mismatch on cross-token stop string scenario")
        c_txt, _ = _joined_sse_text(fast)
        self.assertNotIn("trailing", c_txt)
        self.assertIn("Hello world fast stream plain text", c_txt)

        # 4. Byte-fallback / split multi-byte UTF-8 (3-byte CJK + 4-byte emoji split across single-byte tokens!)
        split_utf8 = (
            tok.encode("Hello world fast stream ", parse_special=True)
            + [b_id(b) for b in "你好🚀世界".encode("utf-8")]
            + tok.encode(" plain text after emoji fast stream.", parse_special=True)
            + eos
        )
        slow, fast = self._run_http_sse_pair(tok, split_utf8, {"max_tokens": 200, **no_think})
        self.assertEqual(fast, slow, "Mismatch on split multi-byte UTF-8 / byte-fallback scenario")
        c_txt, _ = _joined_sse_text(fast)
        self.assertIn("你好🚀世界", c_txt)

        # 5. stream_options: {"include_usage": true} in content mode
        usage_seq = tok.encode("Hello world fast stream token batch plain text " * 3, parse_special=True) + eos
        slow, fast = self._run_http_sse_pair(
            tok, usage_seq, {"max_tokens": 200, "stream_options": {"include_usage": True}, **no_think},
        )
        self.assertEqual(fast, slow, "Mismatch on include_usage scenario")
        self.assertIn(b'"choices": []', fast)
        self.assertIn(b'"usage":', fast)

        # 6. max_tokens cutting right in the middle of a burst (burst_size=6, max_tokens=10)
        long_seq = tok.encode("Hello world fast stream token batch plain text " * 5, parse_special=True) + eos
        slow, fast = self._run_http_sse_pair(tok, long_seq, {"max_tokens": 10, **no_think}, burst_size=6)
        self.assertEqual(fast, slow, "Mismatch on max_tokens mid-burst cut scenario")
        self.assertIn(b'"finish_reason": "length"', fast)

        # 7. Mid-burst cancellation (cancel triggers after 2 yields) + exact burst truncation parity
        _, fast_cancel = self._run_http_sse_pair(
            tok, long_seq, {"max_tokens": 100, **no_think}, burst_size=6, cancel_after_yields=2,
        )
        self.assertIn(b"data: [DONE]\n\n", fast_cancel)
        slow_c, fast_c = self._run_http_sse_pair(
            tok, long_seq[:12], {"max_tokens": 12, **no_think}, burst_size=5,
        )
        self.assertEqual(fast_c, slow_c)

    def test_strata_engine_non_token_line_order_preserved_on_drain(self):
        """Verify non-blocking burst drain in _generate_solo preserves DONE/ERR/None in exact FIFO order."""
        eng = StrataEngine.__new__(StrataEngine)
        eng.lines = queue.Queue()
        eng.proc = None
        eng.wlock = threading.Lock()
        eng.silence_s = 0
        eng.gpu_busy = None
        eng.last = None
        eng.turn_ids = frozenset()
        eng.effort_tail_ids = ()
        eng.eos_ids = frozenset()
        eng.info = {}
        eng.closing = False
        eng._activity = lambda: None
        eng._send_gen = lambda *a, **kw: None
        eng._parse_done = lambda line: setattr(eng, "last", {"finish": "stop", "generated": 4})
        eng._raise_if_closed_under = lambda *a, **kw: None
        eng._swallow_trailing_done = lambda *a, **kw: None

        for item in ("T 10\n", "T 11\n", "T 12\n", "DONE 3 1 1.0 2.0 stop 0 0 0 0 0 0 0 0.0 1 0\n"):
            eng.lines.put(item)

        cancel = threading.Event()
        cancel._strata_yield_batches = True
        got = list(eng._generate_solo([1], 10, {}, cancel))
        self.assertEqual(got, [(10, 11, 12)])
        self.assertEqual(eng.last["finish"], "stop")

        # Default (without _strata_yield_batches): yields individual ints, zero peek!
        for item in ("T 20\n", "T 21\n", "DONE 2 1 1.0 2.0 stop 0 0 0 0 0 0 0 0.0 1 0\n"):
            eng.lines.put(item)
        cancel2 = threading.Event()
        got2 = list(eng._generate_solo([1], 10, {}, cancel2))
        self.assertEqual(got2, [20, 21])


if __name__ == "__main__":
    unittest.main()
