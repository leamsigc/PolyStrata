"""serve/test_disk_park.py - Unit & streaming-SSE tests for Wave 1 Track W1-E:
  1. Async conversation disk-tier CLI/config -> STRATA_POLY_CONV_DISK_* / STRATA_POLY_CONV_PREFAULT_MIB env wiring
     (opt-in default off = untouched env) + ConvCacheLog disk telemetry parsing + runconfig.py editable keys.
  2. --script-filter off|auto|ban-cjk (Basalt #1967): Unicode script classification (incl. incomplete UTF-8 lead
     bytes, Greek math exclusion, Kana -> CJK unlock, system-turn prompt scan), ScriptVocab logit_bias generation
     & merge, 16-token adaptive unlock continuation, per-request override, streaming SSE, and 400 validation.
  3. --thinking-max-codeblocks N (Basalt 8636be73): opt-in default 0, wraps thinking after Nth completed ``` block
     (including fences split across token boundaries), resets on leaving reasoning & ignores answer code blocks,
     streaming SSE delivery, per-request override, and 400 validation.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import runconfig
from serve.frontend import ChatTemplate
from serve.server import (
    ALL_GUARDED_SCRIPTS,
    ByteTokenizer,
    ConvCacheLog,
    IM_END,
    MockEngine,
    SCRIPT_ARABIC,
    SCRIPT_AUTO_PENALTY,
    SCRIPT_CJK,
    SCRIPT_CYRILLIC,
    SCRIPT_DEVANAGARI,
    SCRIPT_GREEK,
    SCRIPT_HANGUL,
    SCRIPT_HARD_BAN,
    SCRIPT_HEBREW,
    SCRIPT_KANA,
    SCRIPT_THAI,
    ScriptGuard,
    ScriptVocab,
    Service,
    child_env,
    classify_utf8_scripts,
    configure_conv_disk_env,
    model_settings,
    serve,
    validate_script_filter,
    validate_thinking_max_codeblocks,
)


class _MiniVocabTokenizer:
    """Small deterministic BPE-like tokenizer with explicit ASCII, CJK, Hangul, Kana, Cyrillic, Greek, and special tokens."""

    def __init__(self):
        self.tokens = [
            "Hello",          # 0 ASCII
            " ",              # 1 ASCII
            "world",          # 2 ASCII
            ".",              # 3 ASCII
            "你好",            # 4 CJK
            "世界",            # 5 CJK
            "안녕",            # 6 Hangul
            "こん",            # 7 Kana
            "Привет",         # 8 Cyrillic
            "α",              # 9 Greek
            "```",            # 10 fence
            "``",             # 11 partial fence
            "`",              # 12 single backtick
            "python\nx=1\n",  # 13 code body
            "\n",             # 14 newline
            "<think>",        # 15 special
            "</think>",       # 16 special
            IM_END,           # 17 EOS
        ]
        self.token_types = [1] * 15 + [4, 4, 3]
        self.special_tokens = {"<think>": 15, "</think>": 16, IM_END: 17}
        self.control_tokens = [IM_END]
        self._by_str = {s: i for i, s in enumerate(self.tokens)}

    def token_bytes(self, i: int) -> bytes:
        return self.tokens[i].encode("utf-8")

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        out: list[int] = []
        pos = 0
        ordered = sorted(self.tokens, key=len, reverse=True)
        while pos < len(text):
            matched = False
            for tok in ordered:
                if text.startswith(tok, pos):
                    out.append(self._by_str[tok])
                    pos += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(0)
                pos += 1
        return out


class _RecordingEngine:
    """Mock engine that records every pass's prompt & sampling (including logit_bias) and advertises logit_bias=1."""

    def __init__(self, tok, passes: list[list[int]], *, logit_bias: bool = True, max_context: int = 8192):
        self.tok = tok
        self.passes = [list(p) for p in passes]
        self.max_context = max_context
        self.info = {"logit_bias": 1} if logit_bias else {}
        self.calls: list[dict] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        idx = min(len(self.calls), len(self.passes) - 1)
        self.calls.append({"ids": list(ids), "max_new": max_new, "sampling": dict(sampling or {})})
        for t in self.passes[idx][:max_new]:
            if cancel.is_set():
                return
            yield t


def _http_json(host: str, path: str, body: dict):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"http://{host}{path}", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _http_sse(host: str, path: str, body: dict):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"http://{host}{path}", data=data, headers={"Content-Type": "application/json"})
    chunks = []
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if line.startswith("data: "):
                payload = line[6:]
                if payload == "[DONE]":
                    break
                chunks.append(json.loads(payload))
    return chunks


class DiskCacheEnvAndConfigTests(unittest.TestCase):
    def test_default_off_leaves_env_untouched(self):
        env = {"KEEP": "1"}
        configure_conv_disk_env(env, {})
        self.assertEqual(env, {"KEEP": "1"})
        env2 = child_env({"args": []})
        for var in (
            "STRATA_POLY_CONV_DISK_DIR",
            "STRATA_POLY_CONV_DISK_MIB",
            "STRATA_POLY_CONV_DISK_QUEUE_MIB",
            "STRATA_POLY_CONV_DISK_MIN_TOKENS",
            "STRATA_POLY_CONV_PREFAULT_MIB",
        ):
            if var not in os.environ:
                self.assertNotIn(var, env2)

    def test_disk_config_sets_exact_env_vars(self):
        cfg = {
            "conversation_cache_disk_dir": "/nvme/poly-cache",
            "conversation_cache_disk_mib": 32768,
            "conversation_cache_disk_queue_mib": 2048,
            "conversation_cache_disk_min_tokens": 2048,
            "conversation_cache_prefault_mib": 256,
        }
        env: dict[str, str] = {}
        configure_conv_disk_env(env, cfg)
        self.assertEqual(env["STRATA_POLY_CONV_DISK_DIR"], "/nvme/poly-cache")
        self.assertEqual(env["STRATA_POLY_CONV_DISK_MIB"], "32768")
        self.assertEqual(env["STRATA_POLY_CONV_DISK_QUEUE_MIB"], "2048")
        self.assertEqual(env["STRATA_POLY_CONV_DISK_MIN_TOKENS"], "2048")
        self.assertEqual(env["STRATA_POLY_CONV_PREFAULT_MIB"], "256")
        # Also propagated through child_env()
        cenv = child_env(cfg)
        self.assertEqual(cenv["STRATA_POLY_CONV_DISK_DIR"], "/nvme/poly-cache")
        self.assertEqual(cenv["STRATA_POLY_CONV_PREFAULT_MIB"], "256")

    def test_disk_config_rejects_negative_and_bool(self):
        for bad in (-1, True, "123"):
            with self.assertRaises(ValueError):
                configure_conv_disk_env({}, {"conversation_cache_disk_mib": bad})

    def test_conv_cache_log_parses_disk_lines(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "engine.log"
            log.write_text(
                "strata-poly: conversation cache: parked 32768 tokens (disk, async) in 4.2 ms; "
                "parked=0 bytes=0 evictions=0 disk_files=1 disk_bytes=367001600\n"
                "strata-poly: conversation cache: restored 32768 tokens (disk) in 42.1 ms; "
                "parked=0 bytes=0 evictions=0 disk_files=1 disk_bytes=367001600\n",
                encoding="utf-8",
            )
            cl = ConvCacheLog()
            st = cl.poll(str(log), 0)
            self.assertEqual(st["parks"], 1)
            self.assertEqual(st["restores"], 1)
            self.assertEqual(st["disk_parks"], 1)
            self.assertEqual(st["disk_restores"], 1)
            self.assertEqual(st["disk_files"], 1)
            self.assertEqual(st["disk_bytes"], 367001600)

    def test_runconfig_editable_keys_and_help_length(self):
        base = {"exe": "engine/strata-poly", "args": []}
        new, changed = runconfig.apply(base, {
            "script_filter": "auto",
            "thinking_max_codeblocks": 6,
            "conversation_cache_disk_mib": 16384,
            "conversation_cache_disk_queue_mib": 4096,
            "conversation_cache_disk_min_tokens": 1024,
            "conversation_cache_prefault_mib": 512,
        })
        self.assertEqual(len(changed), 6)
        self.assertEqual(new["script_filter"], "auto")
        self.assertEqual(new["thinking_max_codeblocks"], 6)
        self.assertEqual(new["conversation_cache_disk_mib"], 16384)
        self.assertEqual(new["conversation_cache_prefault_mib"], 512)
        with self.assertRaises(ValueError):
            runconfig.apply(base, {"script_filter": "invalid"})
        with self.assertRaises(ValueError):
            runconfig.apply(base, {"thinking_max_codeblocks": -1})
        for key, _, help_text in runconfig.EDITABLE:
            self.assertLessEqual(len(help_text), 140, f"{key} help too long")

    def test_model_settings_defaults_and_overrides(self):
        ms = model_settings({})
        self.assertEqual(ms["script_filter"], "off")
        self.assertEqual(ms["thinking_max_codeblocks"], 0)
        ms2 = model_settings({"script_filter": "auto", "thinking_max_codeblocks": 5})
        self.assertEqual(ms2["script_filter"], "auto")
        self.assertEqual(ms2["thinking_max_codeblocks"], 5)
        ms3 = model_settings({"script_filter": "auto"}, {"script_filter": "ban-cjk", "thinking_max_codeblocks": 3})
        self.assertEqual(ms3["script_filter"], "ban-cjk")
        self.assertEqual(ms3["thinking_max_codeblocks"], 3)

    def test_cli_flags_present_in_help(self):
        import subprocess
        r = subprocess.run(
            [sys.executable, str(ROOT / "serve" / "server.py"), "--help"],
            capture_output=True, text=True, timeout=15, check=True,
        )
        for flag in (
            "--conversation-cache-dir",
            "--conversation-cache-disk-dir",
            "--conversation-cache-disk-mib",
            "--conversation-cache-disk-queue-mib",
            "--conversation-cache-disk-min-tokens",
            "--conversation-cache-prefault-mib",
            "--script-filter",
            "--thinking-max-codeblocks",
        ):
            self.assertIn(flag, r.stdout, f"missing CLI flag {flag}")

    def test_conversation_cache_dir_forwarded_to_poly_engine_args(self):
        from serve.server import engine_args
        import os
        cfg = {
            "exe": "strata-poly",
            "args": ["--model", "m.gguf", "--conversation-cache-mib", "1024"],
            "conversation_cache_dir": "conv_spill_dir",
            "conversation_cache_disk_mib": 4096,
        }
        out = engine_args(cfg)
        self.assertIn("--conversation-cache-dir", out)
        self.assertEqual(out[out.index("--conversation-cache-dir") + 1], os.path.abspath("conv_spill_dir"))
        self.assertIn("--conversation-cache-disk-mib", out)
        self.assertEqual(out[out.index("--conversation-cache-disk-mib") + 1], "4096")


class ScriptFilterTests(unittest.TestCase):
    def test_classify_utf8_scripts_and_incomplete_leads(self):
        self.assertEqual(classify_utf8_scripts("Hello 123!"), 0)
        self.assertEqual(classify_utf8_scripts("你好世界"), SCRIPT_CJK)
        self.assertEqual(classify_utf8_scripts("안녕하세요"), SCRIPT_HANGUL)
        self.assertEqual(classify_utf8_scripts("こんにちは"), SCRIPT_KANA)
        self.assertEqual(classify_utf8_scripts("Привет"), SCRIPT_CYRILLIC)
        self.assertEqual(classify_utf8_scripts("สวัสดี"), SCRIPT_THAI)
        self.assertEqual(classify_utf8_scripts("مرحبا"), SCRIPT_ARABIC)
        self.assertEqual(classify_utf8_scripts("שלום"), SCRIPT_HEBREW)
        self.assertEqual(classify_utf8_scripts("नमस्ते"), SCRIPT_DEVANAGARI)
        self.assertEqual(classify_utf8_scripts("α + β = γ"), SCRIPT_GREEK)
        # Greek is intentionally NOT in ALL_GUARDED_SCRIPTS (#1967 math formula exclusion)
        self.assertEqual(ALL_GUARDED_SCRIPTS & SCRIPT_GREEK, 0)
        # Incomplete 3-byte UTF-8 lead bytes split across BPE tokens (#1967)
        self.assertEqual(classify_utf8_scripts(b"\xe4"), SCRIPT_CJK)
        self.assertEqual(classify_utf8_scripts(b"\xe9\x80"), SCRIPT_CJK)
        self.assertEqual(classify_utf8_scripts(b"\xea\xb0"), SCRIPT_HANGUL)
        self.assertEqual(classify_utf8_scripts(b"\xea\x80"), 0)  # Yi range, NOT Hangul
        self.assertEqual(classify_utf8_scripts(b"\xeb"), SCRIPT_HANGUL)
        self.assertEqual(classify_utf8_scripts(b"\xec"), SCRIPT_HANGUL)

    def test_script_guard_rules_and_adaptive_unlock(self):
        tok = _MiniVocabTokenizer()
        sv = ScriptVocab(tok, exclude_ids={17})
        # Special tokens never biased
        self.assertEqual(sv.token_script(15), 0)
        self.assertEqual(sv.token_script(16), 0)
        self.assertEqual(sv.token_script(17), 0)
        self.assertEqual(sv.token_script(4), SCRIPT_CJK)
        self.assertEqual(sv.token_script(6), SCRIPT_HANGUL)
        self.assertEqual(sv.token_script(7), SCRIPT_KANA)
        self.assertEqual(sv.token_script(8), SCRIPT_CYRILLIC)
        self.assertEqual(sv.token_script(9), SCRIPT_GREEK)

        # English prompt in 'auto': all guarded scripts penalized, Greek NOT penalized
        g = ScriptGuard()
        g.begin("auto", sv, [0, 1, 2])
        self.assertTrue(g.on and not g.hard_ban)
        self.assertEqual(g.banned_mask, ALL_GUARDED_SCRIPTS)
        b = sv.bias_dict(g.banned_mask, g.hard_ban)
        self.assertEqual(b[4], SCRIPT_AUTO_PENALTY)
        self.assertEqual(b[6], SCRIPT_AUTO_PENALTY)
        self.assertEqual(b[8], SCRIPT_AUTO_PENALTY)
        self.assertNotIn(9, b)  # Greek math allowed!
        self.assertNotIn(0, b)  # ASCII allowed!

        # Japanese Kana in prompt automatically unlocks CJK (Kanji)
        g_jp = ScriptGuard()
        g_jp.begin("auto", sv, [7])
        self.assertEqual(g_jp.banned_mask & SCRIPT_KANA, 0)
        self.assertEqual(g_jp.banned_mask & SCRIPT_CJK, 0)
        self.assertNotEqual(g_jp.banned_mask & SCRIPT_CYRILLIC, 0)

        # Adaptive unlock: 1st hit within window does NOT unlock; 2nd hit within 16 tokens DOES unlock!
        self.assertFalse(g.observe_token(sv, 4, "你好"))  # pos 0: 1st CJK hit
        self.assertNotEqual(g.banned_mask & SCRIPT_CJK, 0)
        for _ in range(5):
            self.assertFalse(g.observe_token(sv, 0, "Hello"))
        self.assertTrue(g.observe_token(sv, 5, "世界"))   # pos 6: 2nd CJK hit within 16 -> unlocks CJK!
        self.assertEqual(g.banned_mask & SCRIPT_CJK, 0)
        self.assertNotEqual(g.banned_mask & SCRIPT_CYRILLIC, 0)

        # Hits separated by > 16 tokens do NOT unlock
        g_far = ScriptGuard()
        g_far.begin("auto", sv, [0])
        self.assertFalse(g_far.observe_token(sv, 8, "Привет"))  # pos 0
        for _ in range(17):
            self.assertFalse(g_far.observe_token(sv, 0, "Hello"))
        self.assertFalse(g_far.observe_token(sv, 8, "Привет"))  # pos 18 (delta 18 > 16)
        self.assertNotEqual(g_far.banned_mask & SCRIPT_CYRILLIC, 0)

        # ban-cjk hard-bans CJK & Hangul ONLY, never unlocks
        g_ban = ScriptGuard()
        g_ban.begin("ban-cjk", sv, [4, 6])  # even if prompt contains CJK!
        self.assertTrue(g_ban.on and g_ban.hard_ban)
        self.assertEqual(g_ban.banned_mask, SCRIPT_CJK | SCRIPT_HANGUL)
        b_hard = sv.bias_dict(g_ban.banned_mask, True)
        self.assertEqual(b_hard[4], SCRIPT_HARD_BAN)
        self.assertEqual(b_hard[6], SCRIPT_HARD_BAN)
        self.assertNotIn(8, b_hard)
        self.assertFalse(g_ban.observe_token(sv, 4, "你好"))
        self.assertFalse(g_ban.observe_token(sv, 5, "世界"))
        self.assertEqual(g_ban.banned_mask, SCRIPT_CJK | SCRIPT_HANGUL)

    def test_http_and_sse_script_filter_modes_and_override(self):
        tok = _MiniVocabTokenizer()
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        # Pass 1 emits two CJK tokens (triggering adaptive unlock in 'auto'), Pass 2 emits final English + CJK + EOS
        eng = _RecordingEngine(tok, [
            [16, 4, 1, 5, 1, 0, 17],   # </think>你好 世界 Hello<|im_end|>
            [1, 2, 17],                 #  world<|im_end|>
        ])
        svc = Service(eng, tok, tpl)
        svc.stop_ids = {17}
        svc.script_filter = "auto"
        httpd = serve(svc, port=0)
        host = f"127.0.0.1:{httpd.server_address[1]}"
        try:
            # 1) Invalid per-request script_filter returns HTTP 400
            code, err = _http_json(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Hello"}],
                "script_filter": "bogus",
                "max_tokens": 32,
            })
            self.assertEqual(code, 400, err)

            # 2) 'auto' mode with English prompt: pass 1 gets CJK penalty, 2nd CJK hit unlocks -> pass 2 has NO CJK penalty!
            eng.calls.clear()
            chunks = _http_sse(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
                "max_tokens": 32,
            })
            self.assertEqual(len(eng.calls), 2, "adaptive unlock triggers continuation pass without CJK penalty")
            self.assertEqual(eng.calls[0]["sampling"]["logit_bias"][4], SCRIPT_AUTO_PENALTY)
            self.assertNotIn(4, eng.calls[1]["sampling"].get("logit_bias", {}))
            self.assertEqual(eng.calls[1]["sampling"]["logit_bias"][8], SCRIPT_AUTO_PENALTY)
            streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
            self.assertIn("你好", streamed)
            self.assertIn("world", streamed)

            # 3) System-turn script scan (#1967): CJK in system prompt unlocks CJK from token 0!
            eng.calls.clear()
            code, out = _http_json(host, "/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "Always respond in 你好"},
                    {"role": "user", "content": "Hello"},
                ],
                "max_tokens": 32,
            })
            self.assertEqual(code, 200, out)
            self.assertEqual(len(eng.calls), 1)
            self.assertNotIn(4, eng.calls[0]["sampling"].get("logit_bias", {}))
            self.assertEqual(eng.calls[0]["sampling"]["logit_bias"][8], SCRIPT_AUTO_PENALTY)

            # 4) Per-request override 'off' disables server-level 'auto'
            eng.calls.clear()
            code, out = _http_json(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Hello"}],
                "script_filter": "off",
                "max_tokens": 32,
            })
            self.assertEqual(code, 200, out)
            self.assertEqual(len(eng.calls), 1)
            self.assertNotIn("logit_bias", eng.calls[0]["sampling"])

            # 5) Per-request override 'ban-cjk' applies -100 hard ban and merges with client logit_bias
            eng.calls.clear()
            code, out = _http_json(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "你好"}],
                "script_filter": "ban-cjk",
                "logit_bias": {"0": 5.0},
                "max_tokens": 32,
            })
            self.assertEqual(code, 200, out)
            self.assertEqual(len(eng.calls), 1)
            lb = eng.calls[0]["sampling"]["logit_bias"]
            self.assertEqual(lb[4], SCRIPT_HARD_BAN)
            self.assertEqual(lb[6], SCRIPT_HARD_BAN)
            self.assertEqual(lb[0], 5.0)
            self.assertNotIn(8, lb)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_ban_cjk_fallback_strips_text_when_engine_lacks_logit_bias(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        eng = MockEngine(tok, "</think>Hello 你好 world 안녕!", max_context=4096)
        svc = Service(eng, tok, tpl)
        svc.script_filter = "ban-cjk"
        httpd = serve(svc, port=0)
        host = f"127.0.0.1:{httpd.server_address[1]}"
        try:
            code, out = _http_json(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 128,
            })
            self.assertEqual(code, 200, out)
            content = out["choices"][0]["message"]["content"]
            self.assertEqual(classify_utf8_scripts(content) & (SCRIPT_CJK | SCRIPT_HANGUL), 0)
            self.assertIn("Hello", content)
            self.assertIn("world", content)
        finally:
            httpd.shutdown()
            httpd.server_close()


class ThinkingMaxCodeblocksTests(unittest.TestCase):
    def test_wraps_after_nth_codeblock_including_split_fences_and_sse(self):
        tok = _MiniVocabTokenizer()
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        # Pass 1: 4 fenced blocks inside thinking (with block 2's closing fence split as "``" + "`" across tokens!)
        blk = [10, 13, 10, 14]           # ```python\nx=1\n```\n
        split_blk = [10, 13, 11, 12, 14] # ```python\nx=1\n`` + `\n
        pass1 = blk + split_blk + blk + blk + [16, 0, 17]
        pass2 = [0, 1, 2, 3, 17]         # Hello world.<|im_end|>
        eng = _RecordingEngine(tok, [pass1, pass2])
        svc = Service(eng, tok, tpl)
        svc.stop_ids = {17}
        svc.answer_room = False
        svc.thinking_max_codeblocks = 2
        httpd = serve(svc, port=0)
        host = f"127.0.0.1:{httpd.server_address[1]}"
        try:
            # Non-streaming: wraps immediately after 2nd complete code block (4 fences = 2 blocks), then answers!
            code, out = _http_json(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "write code"}],
                "max_tokens": 256,
            })
            self.assertEqual(code, 200, out)
            self.assertEqual(len(eng.calls), 2, "must wrap thinking after 2nd code block and run pass 2 for answer")
            msg = out["choices"][0]["message"]
            self.assertEqual(msg["reasoning_content"].count("```"), 4)
            self.assertEqual(msg["content"].strip(), "Hello world.")

            # Streaming SSE delivers reasoning chunks, closes reasoning cleanly, then streams answer content!
            eng.calls.clear()
            chunks = _http_sse(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "write code"}],
                "stream": True,
                "max_tokens": 256,
            })
            self.assertEqual(len(eng.calls), 2)
            r_text = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
            c_text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
            self.assertEqual(r_text.count("```"), 4)
            self.assertEqual(c_text.strip(), "Hello world.")

            # Per-request override thinking_max_codeblocks=0 disables the server guardrail!
            eng.calls.clear()
            code, out = _http_json(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "write code"}],
                "thinking_max_codeblocks": 0,
                "max_tokens": 256,
            })
            self.assertEqual(code, 200, out)
            self.assertEqual(len(eng.calls), 1)
            self.assertEqual(out["choices"][0]["message"]["reasoning_content"].count("```"), 8)

            # Invalid value -> HTTP 400
            code, err = _http_json(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "thinking_max_codeblocks": -2,
                "max_tokens": 32,
            })
            self.assertEqual(code, 400, err)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_off_by_default_and_ignores_answer_codeblocks(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        blk = "```python\nx = 1\n```\n"
        # Default 0: 5 code blocks in thinking do NOT trigger wrap
        eng = MockEngine(tok, "Draft:\n" + blk * 5 + "</think>\nAnswer:\n" + blk * 5, max_context=4096)
        svc = Service(eng, tok, tpl)
        svc.answer_room = False
        self.assertEqual(svc.thinking_max_codeblocks, 0)
        httpd = serve(svc, port=0)
        host = f"127.0.0.1:{httpd.server_address[1]}"
        try:
            code, out = _http_json(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2000,
            })
            self.assertEqual(code, 200, out)
            self.assertEqual(out["choices"][0]["message"]["reasoning_content"].count("```"), 10)
            self.assertEqual(out["choices"][0]["message"]["content"].count("```"), 10)

            # Enabled (=2): 1 block in thinking + 5 blocks in answer MUST NOT wrap during answer!
            svc.thinking_max_codeblocks = 2
            eng.scripts = [tok.encode("Plan:\n" + blk + "</think>\nAnswer:\n" + blk * 5, parse_special=True)
                           + tok.encode(IM_END, parse_special=True)]
            eng.script = eng.scripts[0]
            code, out = _http_json(host, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2000,
            })
            self.assertEqual(code, 200, out)
            self.assertEqual(out["choices"][0]["message"]["reasoning_content"].count("```"), 2)
            self.assertEqual(out["choices"][0]["message"]["content"].count("```"), 10)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
