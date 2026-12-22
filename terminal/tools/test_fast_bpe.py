"""Parity, fuzz, canary, rollback, and GIL-release tests for terminal/tools/_fast_bpe.cpp."""
from __future__ import annotations

import os
import pathlib
import random
import sys
import threading
import time
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import strata_tokenizer as ST


def _make_synthetic_tokenizer(pre: str = "qwen4", extra_direct: bool = True) -> tuple[list[str], list[str], list[int]]:
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    types = [1] * 256
    vocab = set(tokens)
    merges: list[str] = []

    def b2u(s: str) -> str:
        return "".join(ST.BYTE_TO_UNICODE[b] for b in s.encode("utf-8"))

    def add_chain(word: str):
        u = b2u(word)
        cur = u[0]
        for ch in u[1:]:
            if cur in vocab and ch in vocab and (cur + ch) not in vocab:
                merges.append(f"{cur} {ch}")
                tokens.append(cur + ch)
                types.append(1)
                vocab.add(cur + ch)
            cur = cur + ch

    for w in (
        " the", " and", " hello", " world", " def", " return", " function",
        "你好", "世界", "模型", "推理", "e\u0301", "🚀", "    ", "\r\n",
        "aaaaaaaa", "abababab",
    ):
        add_chain(w)

    # Unreachable direct token (like Qwen4 tiktoken ignore_merges entries)
    if extra_direct:
        unreach = b2u("kwargs")
        if unreach not in vocab:
            tokens.append(unreach)
            types.append(1)
            vocab.add(unreach)
        # Also a special-typed entry matching plain text that ignore_merges must NOT hijack
        special_direct = b2u("direct_ctrl")
        if special_direct not in vocab:
            tokens.append(special_direct)
            types.append(3)
            vocab.add(special_direct)

    for sp, ty in (("<think>", 4), ("</think>", 4), ("<|im_start|>", 3), ("<|im_end|>", 3)):
        if sp not in vocab:
            tokens.append(sp)
            types.append(ty)
            vocab.add(sp)
    return tokens, merges, types


def _find_qwen4_tokenizer_dir() -> pathlib.Path | None:
    env_dir = os.environ.get("STRATA_QWEN4_TOKENIZER_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(pathlib.Path(env_dir))
    home = pathlib.Path.home()
    candidates += [
        home / "codex-projects" / "PolyStrata-data" / "packs" / "qwen4-ud-iq2_xs" / "tokenizer",
        home / "Desktop" / "Code" / "PolyStrata-m4" / "packs" / "qwen4-ud-iq2_xs" / "tokenizer",
        home / "Desktop" / "Code" / "PolyStrata-data" / "packs" / "qwen4-ud-iq2_xs" / "tokenizer",
    ]
    for p in candidates:
        if (p / "vocab.json").is_file() and (p / "merges.txt").is_file():
            return p
    return None


class TestFastBPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import build_fast_bpe
        ok, msg = build_fast_bpe.build_fast_bpe(quiet=True)
        cls.built = ok
        cls.build_msg = msg
        ST._FAST_BPE_TRIED = False
        ST._FAST_BPE_MOD = None

    def _require_ext(self):
        if not self.built or ST._load_fast_bpe_mod() is None:
            self.skipTest(f"_fast_bpe extension unavailable: {self.build_msg}")

    def test_default_is_opt_in_and_rollback_works(self):
        self._require_ext()
        tokens, merges, types = _make_synthetic_tokenizer("qwen4")
        old = os.environ.pop("STRATA_FAST_BPE", None)
        try:
            tk_default = ST.Tokenizer(tokens, merges, types, pre="qwen4")
            self.assertIsNone(tk_default._fast_bpe)

            os.environ["STRATA_FAST_BPE"] = "1"
            tk_fast = ST.Tokenizer(tokens, merges, types, pre="qwen4")
            self.assertIsNotNone(tk_fast._fast_bpe)
            s = "Hello world kwargs 你好 🚀 e\u0301\u0301"
            ids_fast = tk_fast.encode(s, parse_special=True)

            # Runtime rollback via STRATA_FAST_BPE=0
            os.environ["STRATA_FAST_BPE"] = "0"
            ids_py = tk_fast.encode(s, parse_special=True)
            self.assertEqual(ids_fast, ids_py)
            self.assertEqual(ids_fast, tk_default.encode(s, parse_special=True))
        finally:
            if old is None:
                os.environ.pop("STRATA_FAST_BPE", None)
            else:
                os.environ["STRATA_FAST_BPE"] = old

    def test_instance_cache_isolation(self):
        self._require_ext()
        tokens, merges, types = _make_synthetic_tokenizer("qwen4")
        old = os.environ.get("STRATA_FAST_BPE")
        os.environ["STRATA_FAST_BPE"] = "1"
        try:
            tk1 = ST.Tokenizer(tokens, merges, types, pre="qwen4")
            tk2 = ST.Tokenizer(tokens, merges, types, pre="qwen4")
            self.assertIsNotNone(tk1._fast_bpe)
            self.assertIsNotNone(tk2._fast_bpe)
            self.assertIsNot(tk1._fast_bpe, tk2._fast_bpe)
            tk1.encode("hello world unique_piece_12345")
            self.assertGreater(tk1._fast_bpe.cache_size(), 0)
            self.assertEqual(tk2._fast_bpe.cache_size(), 0)
        finally:
            if old is None:
                os.environ.pop("STRATA_FAST_BPE", None)
            else:
                os.environ["STRATA_FAST_BPE"] = old

    def test_canary_disables_on_mismatch(self):
        self._require_ext()
        tokens, merges, types = _make_synthetic_tokenizer("qwen4")
        old = os.environ.get("STRATA_FAST_BPE")
        os.environ["STRATA_FAST_BPE"] = "1"

        class BadFastBPE:
            def __init__(self, *args, **kwargs):
                pass
            def encode_pieces(self, pieces):
                return [0]
            def clear_cache(self):
                pass

        class FakeMod:
            FastBPE = BadFastBPE

        orig_mod = ST._FAST_BPE_MOD
        orig_tried = ST._FAST_BPE_TRIED
        try:
            ST._FAST_BPE_MOD = FakeMod
            ST._FAST_BPE_TRIED = True
            tk = ST.Tokenizer(tokens, merges, types, pre="qwen4")
            self.assertIsNone(tk._fast_bpe)
        finally:
            ST._FAST_BPE_MOD = orig_mod
            ST._FAST_BPE_TRIED = orig_tried
            if old is None:
                os.environ.pop("STRATA_FAST_BPE", None)
            else:
                os.environ["STRATA_FAST_BPE"] = old

    def test_10k_seeded_unicode_fuzz_and_surrogates(self):
        self._require_ext()
        old = os.environ.get("STRATA_FAST_BPE")
        try:
            for pre in ("qwen4", "qwen35", "qwen2", "glm4", "deepseek-v3"):
                tokens, merges, types = _make_synthetic_tokenizer(pre)
                os.environ["STRATA_FAST_BPE"] = "0"
                tk_py = ST.Tokenizer(tokens, merges, types, pre=pre)
                os.environ["STRATA_FAST_BPE"] = "1"
                tk_fast = ST.Tokenizer(tokens, merges, types, pre=pre)
                self.assertIsNotNone(tk_fast._fast_bpe)

                # Edge-case corpus including >64-byte heap BPE, ignore_merges, special tokens, plain spans
                edge_cases = [
                    "",
                    "kwargs direct_ctrl",
                    "Hello, world! It's we'll don't 'should 'hello",
                    "e\u0301\u0301\u0302 combining marks \u0915\u094d\u0937",
                    "\U0001f600\U0001f680\U0001f468\u200d\U0001f4bb\U0001f1fa\U0001f1f8",
                    "  \n\r\n  \t\x0b\x0c\x1c\x1f\x85\u00a0\u2028\u2029\u3000abc",
                    "<think>plan</think><|im_start|>user\nhi<|im_end|>",
                    "a" * 150 + "你好" * 40 + "abab" * 50,
                ]
                for s in edge_cases:
                    for ps in (False, True):
                        self.assertEqual(tk_fast.encode(s, parse_special=ps), tk_py.encode(s, parse_special=ps))
                        self.assertEqual(tk_fast.encode_marked(s, parse_special=ps), tk_py.encode_marked(s, parse_special=ps))

                # Lone surrogates must match pure-Python fallback behavior (UnicodeEncodeError)
                for bad in ("\ud800", "abc\udfffxyz", "\ud83d"):
                    with self.assertRaises(UnicodeEncodeError):
                        tk_py.encode(bad)
                    with self.assertRaises(UnicodeEncodeError):
                        tk_fast.encode(bad)

            # 10,000 seeded random Unicode strings on qwen4
            tokens, merges, types = _make_synthetic_tokenizer("qwen4")
            os.environ["STRATA_FAST_BPE"] = "0"
            tk_py = ST.Tokenizer(tokens, merges, types, pre="qwen4")
            os.environ["STRATA_FAST_BPE"] = "1"
            tk_fast = ST.Tokenizer(tokens, merges, types, pre="qwen4")
            rng = random.Random(20261210)
            alphabet = [
                "a", "b", " ", "\n", "\r", "\t", "'", "s", "t", "re", "ll", "1", "2", "!", "?",
                "kwargs", " the", "你好", "世界", "e\u0301", "\u0308", "🚀", "🧪", "\u00a0",
                "\u2028", "\x00", "\x1f", "<think>", "</think>", "<|im_start|>", "aaaa",
            ]
            for seed_i in range(10000):
                k = rng.randint(0, 14)
                s = "".join(rng.choice(alphabet) for _ in range(k))
                if seed_i % 50 == 0:
                    # Also test random BMP/SMP codepoints (excluding surrogates)
                    cp = rng.choice([rng.randint(0x0000, 0xD7FF), rng.randint(0xE000, 0x10FFFF)])
                    s += chr(cp)
                ps = (seed_i & 1) == 0
                got = tk_fast.encode(s, parse_special=ps)
                want = tk_py.encode(s, parse_special=ps)
                if got != want:
                    self.fail(f"Fuzz mismatch at seed={seed_i} ps={ps} s={s!r}: got={got} want={want}")
        finally:
            if old is None:
                os.environ.pop("STRATA_FAST_BPE", None)
            else:
                os.environ["STRATA_FAST_BPE"] = old

    def test_real_qwen4_tokenizer_parity_and_gil_release(self):
        self._require_ext()
        tok_dir = _find_qwen4_tokenizer_dir()
        if tok_dir is None:
            self.skipTest("Real Qwen4 tokenizer directory not present on this host")
        old = os.environ.get("STRATA_FAST_BPE")
        try:
            os.environ["STRATA_FAST_BPE"] = "0"
            tk_py = ST.Tokenizer.from_dir(tok_dir)
            os.environ["STRATA_FAST_BPE"] = "1"
            tk_fast = ST.Tokenizer.from_dir(tok_dir)
            self.assertIsNotNone(tk_fast._fast_bpe)

            samples = [
                "Hello, world! PolyStrata runs Qwen4-35B-A3B on Apple Silicon.",
                "你好，世界！测试中文标点、组合字符 e\u0301\u0302、emoji 🚀🔥👨‍💻 与代码。",
                "def foo(x, **kwargs):\n    return [x + i for i in range(10)]\r\n",
                "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\n<think>quoted</think><|im_end|>\n",
                "x" * 300 + "中" * 120,
            ]
            for s in samples:
                for ps in (False, True):
                    self.assertEqual(tk_fast.encode(s, parse_special=ps), tk_py.encode(s, parse_special=ps))
                    self.assertEqual(tk_fast.encode_marked(s, parse_special=ps), tk_py.encode_marked(s, parse_special=ps))

            # PromptEncoder parity
            pe_py = ST.PromptEncoder(tk_py)
            pe_fast = ST.PromptEncoder(tk_fast)
            p1 = "<|im_start|>system\nRules<|im_end|>\n<|im_start|>user\nFirst turn<|im_end|>\n"
            p2 = p1 + "<|im_start|>assistant\n<think>ok</think>Reply<|im_end|>\n<|im_start|>user\nSecond turn<|im_end|>\n"
            self.assertEqual(pe_fast.encode(p1), pe_py.encode(p1))
            self.assertEqual(pe_fast.encode(p2), pe_py.encode(p2))

            # Multi-threaded GIL-release verification on a ~200K-char prompt
            big_text = (samples[0] + "\n" + samples[1] + "\n" + samples[2]) * 1000
            tk_fast._fast_bpe.clear_cache()
            # Pre-split once to test pure C++ encode_pieces GIL release directly
            pieces = tk_fast._pieces_concurrent(big_text)
            max_gap_ms = 0.0
            ticks = 0
            stop = threading.Event()

            def watcher():
                nonlocal max_gap_ms, ticks
                prev = time.perf_counter()
                while not stop.is_set():
                    time.sleep(0.001)
                    now = time.perf_counter()
                    gap = (now - prev) * 1000.0
                    if gap > max_gap_ms:
                        max_gap_ms = gap
                    ticks += 1
                    prev = now

            th = threading.Thread(target=watcher)
            th.start()
            time.sleep(0.005)
            ids_fast = tk_fast._fast_bpe.encode_pieces(pieces)
            stop.set()
            th.join()
            self.assertEqual(ids_fast, tk_py.encode(big_text, parse_special=False))
            self.assertGreater(ticks, 0)
            # Generous bound for CI scheduler jitter; proves GIL is not held for the encode duration
            self.assertLess(max_gap_ms, 50.0)
        finally:
            if old is None:
                os.environ.pop("STRATA_FAST_BPE", None)
            else:
                os.environ["STRATA_FAST_BPE"] = old


if __name__ == "__main__":
    unittest.main()
