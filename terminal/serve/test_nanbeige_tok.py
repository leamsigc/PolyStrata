"""Nanbeige (`model == "llama"`, SentencePiece BPE with float32 scores) and its server wiring:
score-ordered bigram merging, leftmost tie-breaking, resegment + <0xXX> UTF-8 byte fallback,
add_space_prefix / prepend_scheme around special tokens, streaming Detokenizer parity,
extract()/from_dir() round-trip with scores.bin, PromptEncoder parity, and Service with
add_bos_token=True + XML tool calls + thinking switch.

    python -m unittest serve.test_nanbeige_tok
"""
import array
import json
import os
import random
import re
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
from serve.frontend import ChatTemplate, OutputParser  # noqa: E402
from serve.server import Detokenizer, MockEngine, Service  # noqa: E402

SP = ST.SPACE


def _write_gguf(path: Path, meta: dict) -> Path:
    """Write a minimal GGUF v3 header (no tensors) supporting string/i32/f32 arrays and scalars."""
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


def build_nanbeige_vocab():
    """Synthetic SentencePiece vocabulary shaped like Nanbeige4.3-3B:
    unknown, 256 byte tokens (<0x00>..<0xFF>), ASCII/metaspace/subword merges with float32 scores,
    user-defined <think>/</think>, and control tokens <|begin_of_text|>, <|im_start|>, <|im_end|>."""
    tokens: list[str] = ["<unk>"]
    scores: list[float] = [0.0]
    types: list[int] = [2]  # UNKNOWN

    # 256 SentencePiece byte fallback tokens (<0x00>..<0xFF>)
    for b in range(256):
        tokens.append("<0x%02X>" % b)
        scores.append(0.0)
        types.append(6)  # BYTE

    # Base characters (deliberately omitting CJK/emoji so UTF-8 byte fallback is exercised)
    base_chars = [SP] + [chr(c) for c in range(0x21, 0x7F)]
    for ch in base_chars:
        tokens.append(ch)
        scores.append(-100.0)
        types.append(1)

    # Scored multi-character tokens (higher score merges earlier)
    merges_with_scores = [
        ("he", -5.0),
        ("ll", -6.0),
        ("lo", -4.0),          # higher than "ll" -> "h"+"e" -> "he", "l"+"o" -> "lo"
        ("hel", -3.0),         # merges ("he", "l") before ("l", "o") if score beats "lo"
        ("hello", -1.0),
        (SP + "hello", -0.5),
        ("wo", -5.8),
        (SP + "wo", -5.5),
        ("rld", -6.5),
        ("rl", -4.5),
        (SP + "world", -0.8),
        ("ab", -2.0),
        ("bc", -2.0),          # same score as "ab" -> leftmost tie-break on "abc" picks "ab" + "c"
        ("cd", -1.5),          # higher score than "bc" -> on "abcd", merges "cd" first, then "ab"
        ("us", -4.0),
        ("er", -4.0),
        ("user", -1.5),
        (SP + "user", -1.0),
        ("as", -4.0),
        ("si", -4.0),
        ("st", -4.0),
        ("an", -4.0),
        ("assistant", -1.5),
        (SP + "assistant", -1.0),
        ("sy", -4.0),
        ("em", -4.0),
        ("syst", -3.0),
        ("system", -1.5),
        (SP + "system", -1.0),
        ("to", -4.0),
        ("ol", -4.0),
        ("tool", -2.0),
        ("ca", -4.0),
        ("call", -2.0),
        ("fu", -4.0),
        ("nc", -4.0),
        ("ti", -4.0),
        ("on", -4.0),
        ("pa", -4.0),
        ("ra", -4.0),
        ("me", -4.0),
        ("te", -4.0),
        ("Hi", -2.0),
        (SP + "Hi", -1.0),
        (SP + "a", -3.0),
        (SP + "b", -3.0),
    ]
    for tok, sc in merges_with_scores:
        tokens.append(tok)
        scores.append(sc)
        types.append(1)

    # Special tokens: BOS, EOS (<|im_end|>), <|im_start|>, <think>, </think>
    bos_id = len(tokens)
    tokens.append("<|begin_of_text|>")
    scores.append(0.0)
    types.append(3)  # CONTROL

    eos_id = len(tokens)
    tokens.append("<|im_end|>")
    scores.append(0.0)
    types.append(3)  # CONTROL

    im_start_id = len(tokens)
    tokens.append("<|im_start|>")
    scores.append(0.0)
    types.append(3)  # CONTROL

    think_open_id = len(tokens)
    tokens.append("<think>")
    scores.append(0.0)
    types.append(4)  # USER_DEFINED

    think_close_id = len(tokens)
    tokens.append("</think>")
    scores.append(0.0)
    types.append(4)  # USER_DEFINED

    tool_call_open_id = len(tokens)
    tokens.append("<tool_call>")
    scores.append(0.0)
    types.append(4)  # USER_DEFINED

    tool_call_close_id = len(tokens)
    tokens.append("</tool_call>")
    scores.append(0.0)
    types.append(4)  # USER_DEFINED

    special_ids = {
        "tokenizer.ggml.unk_token_id": 0,
        "tokenizer.ggml.bos_token_id": bos_id,
        "tokenizer.ggml.eos_token_id": eos_id,
    }
    return tokens, scores, types, special_ids, {
        "bos": bos_id, "eos": eos_id, "im_start": im_start_id,
        "think_open": think_open_id, "think_close": think_close_id,
        "tool_call_open": tool_call_open_id, "tool_call_close": tool_call_close_id,
    }


class SentencePieceTokenizer(unittest.TestCase):
    def setUp(self):
        self.tokens, self.scores, self.types, self.special_ids, self.sp = build_nanbeige_vocab()
        self.tok = ST.Tokenizer(
            self.tokens, None, self.types,
            pre="default", special_ids=self.special_ids,
            model="llama", scores=self.scores,
            add_bos_token=True, add_space_prefix=True, prepend_scheme="first",
        )

    def piece_texts(self, ids):
        return [self.tokens[i] for i in ids]

    def test_score_ordered_bigram_merging_and_cascades(self):
        # "hello": h+e (-5.0) -> "he", he+l (-3.0) -> "hel", l+o (-4.0) is lower than -3.0 so "hel" forms first!
        # Wait: initial bigrams are ("h","e":-5), ("l","o":-4). ("l","o") has HIGHER score (-4 > -5),
        # so "lo" merges first -> ["▁", "h", "e", "l", "lo"], then "he" (-5) -> ["▁", "he", "l", "lo"],
        # then "hel" (-3) -> ["▁", "hel", "lo"], then "hello" (-1) -> ["▁", "hello"], then "▁hello" (-0.5)!
        ids = self.tok.encode("hello")
        self.assertEqual(self.piece_texts(ids), [SP + "hello"])
        self.assertEqual(self.tok.decode(ids), " hello")

        # Multi-word: spaces become ▁ and merge into ▁hello, ▁world
        ids2 = self.tok.encode("hello world")
        self.assertEqual(self.piece_texts(ids2), [SP + "hello", SP + "world"])
        self.assertEqual(self.tok.decode(ids2), " hello world")

    def test_tie_breaking_prefers_leftmost_bigram(self):
        # Without space prefix: "abc" has candidates ("a","b") score -2.0 at pos 0 and ("b","c") score -2.0 at pos 1.
        # Equal score must tie-break by leftmost position: (-score, left_pos) -> ["ab", "c"], NOT ["a", "bc"].
        tok_np = ST.Tokenizer(
            self.tokens, None, self.types,
            pre="default", special_ids=self.special_ids,
            model="llama", scores=self.scores,
            add_bos_token=False, add_space_prefix=False, prepend_scheme="never",
        )
        self.assertEqual([self.tokens[i] for i in tok_np.encode("abc")], ["ab", "c"])
        # On "abcd", ("c","d") has score -1.5 > -2.0, so "cd" merges first, then ("a","b") -> ["ab", "cd"].
        self.assertEqual([self.tokens[i] for i in tok_np.encode("abcd")], ["ab", "cd"])

    def test_resegment_and_utf8_byte_fallback_chinese_and_emoji(self):
        # Empty string -> [] (never emits a stray ▁)
        self.assertEqual(self.tok.encode(""), [])
        # Chinese + 4-byte emoji + newline are absent from base_chars -> <0xXX> UTF-8 byte fallback
        text = "hi 你好\n😀🚀"
        ids = self.tok.encode(text)
        pieces = self.piece_texts(ids)
        # Verify exact UTF-8 byte tokens for "你" (E4 BD A0) and "😀" (F0 9F 98 80)
        self.assertIn("<0xE4>", pieces)
        self.assertIn("<0xBD>", pieces)
        self.assertIn("<0xA0>", pieces)
        self.assertIn("<0xF0>", pieces)
        self.assertIn("<0x9F>", pieces)
        self.assertIn("<0x98>", pieces)
        self.assertIn("<0x80>", pieces)
        self.assertIn("<0x0A>", pieces)
        # Decode restores exact UTF-8 string (plus the single add_space_prefix leading space)
        self.assertEqual(self.tok.decode(ids), " " + text)

        # Streaming incremental Detokenizer buffers incomplete multi-byte <0xXX> sequences cleanly
        detok = Detokenizer(self.tok)
        self.assertIsNotNone(detok.inc)
        streamed = []
        saw_pending = False
        for tid in ids:
            piece = detok.push(tid)
            if detok.pending():
                saw_pending = True
            streamed.append(piece)
        self.assertTrue(saw_pending)
        self.assertFalse(detok.pending())
        self.assertEqual("".join(streamed), " " + text)

        # Also verify resegment recursion when a merged pair's text is removed from direct emission
        # (subclass / lookup miss on the composite triggers rev_merge recursion to its children)
        tok_r = ST.Tokenizer(
            ["a", "b", "c", "ab", "abc"] + ["<0x%02X>" % x for x in range(256)],
            None, [1] * 5 + [6] * 256,
            pre="default", model="llama",
            scores=[-10.0, -10.0, -10.0, -2.0, -1.0] + [0.0] * 256,
            add_space_prefix=False, prepend_scheme="never",
        )
        self.assertEqual([tok_r.tokens[i] for i in tok_r.encode("abc")], ["abc"])
        # Verify single-token decode of ▁hello keeps its leading space (never strips mid-stream spaces)
        self.assertEqual(self.tok.decode([self.tok.ids[SP + "hello"]]), " hello")
        self.assertEqual(self.tok.decode([self.tok.ids[SP + "hello"], self.tok.ids[SP + "world"]]), " hello world")

    def test_add_space_prefix_and_prepend_scheme_around_special_tokens(self):
        # prepend_scheme="first" (llama.cpp LLAMA_METASPACE_PREPEND_SCHEME_FIRST):
        # - At index 0, "hello" prepends one ▁ -> ["▁hello"].
        # - At index 0, " hello" ALREADY starts with ▁ after escaping, so it does NOT double-prepend ▁!
        self.assertEqual(self.piece_texts(self.tok.encode("hello")), [SP + "hello"])
        self.assertEqual(self.piece_texts(self.tok.encode(" hello")), [SP + "hello"])
        self.assertEqual(self.tok.decode(self.tok.encode(" hello")), " hello")

        # - After special tokens (<|im_start|>, <|im_end|>, <tool_call>), NO ▁ is prepended under "first".
        sys_pieces = self.piece_texts(self.tok.encode("<|im_start|>system\nYou are helpful.", parse_special=True))
        self.assertEqual(sys_pieces[:3], ["<|im_start|>", "system", "<0x0A>"])
        self.assertNotIn(SP + "system", sys_pieces)

        tool_pieces = self.piece_texts(self.tok.encode("<tool_call>\n<function=bash>", parse_special=True))
        self.assertEqual(tool_pieces[:2], ["<tool_call>", "<0x0A>"])

        s = "<|im_start|>user\nhello<|im_end|>\n"
        ids_first = self.tok.encode(s, parse_special=True)
        self.assertEqual(ids_first[0], self.sp["im_start"])
        self.assertEqual(self.tokens[ids_first[1]], "user")
        eos_pos = ids_first.index(self.sp["eos"])
        self.assertEqual(self.piece_texts(ids_first[eos_pos + 1:]), ["<0x0A>"])

        # Leading text before a special token gets ▁ at index 0, while text after the special token does not.
        mid_pieces = self.piece_texts(self.tok.encode("hello<|im_end|>user", parse_special=True))
        self.assertEqual(mid_pieces, [SP + "hello", "<|im_end|>", "user"])

        # prepend_scheme="always": prepends ▁ at index 0 (even when already starting with space) AND after every special.
        tok_always = ST.Tokenizer(
            self.tokens, None, self.types,
            pre="default", special_ids=self.special_ids,
            model="llama", scores=self.scores,
            add_bos_token=True, add_space_prefix=True, prepend_scheme="always",
        )
        ids_always = tok_always.encode(s, parse_special=True)
        self.assertEqual(ids_always[0], self.sp["im_start"])
        self.assertEqual(self.tokens[ids_always[1]], SP + "user")
        eos_pos_a = ids_always.index(self.sp["eos"])
        self.assertEqual(self.piece_texts(ids_always[eos_pos_a + 1:]), [SP, "<0x0A>"])
        self.assertEqual(self.piece_texts(tok_always.encode(" hello")), [SP, SP + "hello"])
        self.assertEqual(tok_always.decode(tok_always.encode(" hello")), "  hello")

        # prepend_scheme="never" or add_space_prefix=False suppresses leading ▁ everywhere.
        for kw in ({"add_space_prefix": True, "prepend_scheme": "never"},
                   {"add_space_prefix": False, "prepend_scheme": "first"}):
            with self.subTest(**kw):
                tk = ST.Tokenizer(
                    self.tokens, None, self.types,
                    pre="default", special_ids=self.special_ids,
                    model="llama", scores=self.scores, add_bos_token=False, **kw,
                )
                self.assertEqual([self.tokens[i] for i in tk.encode("hello")], ["hello"])
                self.assertEqual(tk.decode(tk.encode("hello world")), "hello world")
                ids_sp = tk.encode("<|im_start|>user", parse_special=True)
                self.assertEqual([self.tokens[i] for i in ids_sp], ["<|im_start|>", "user"])

        # parse_special=False matches type-4 USER_DEFINED (<think>) but NOT type-3 CONTROL (<|im_start|>)
        ids_no_sp = self.tok.encode("<|im_start|><think>hello", parse_special=False)
        self.assertNotIn(self.sp["im_start"], ids_no_sp)
        self.assertIn(self.sp["think_open"], ids_no_sp)

        # Control tokens decode literally without replacing ▁
        ctrl_tok = ST.Tokenizer(
            ["<｜begin▁of▁sentence｜>", SP + "a"] + ["<0x%02X>" % x for x in range(256)],
            None, [3, 1] + [6] * 256,
            pre="default", model="llama", scores=[0.0] * 258,
        )
        self.assertEqual(ctrl_tok.decode([0, 1]), "<｜begin▁of▁sentence｜> a")

    def test_fast_bpe_is_disabled_for_spm(self):
        with mock.patch.dict(os.environ, {"STRATA_FAST_BPE": "1"}):
            tk = ST.Tokenizer(
                self.tokens, None, self.types,
                pre="default", special_ids=self.special_ids,
                model="llama", scores=self.scores,
                add_bos_token=True, add_space_prefix=True, prepend_scheme="first",
            )
            self.assertIsNone(tk._fast_bpe)
            self.assertEqual(tk.encode("hello world"), self.tok.encode("hello world"))

    def test_extract_and_from_dir_round_trip_with_scores_bin(self):
        tpl = "{{ messages[0].content }}"
        with tempfile.TemporaryDirectory() as d:
            gguf_path = _write_gguf(Path(d) / "nanbeige.gguf", {
                "general.architecture": "nanbeige",
                "tokenizer.ggml.model": "llama",
                "tokenizer.ggml.pre": "default",
                "tokenizer.ggml.tokens": self.tokens,
                "tokenizer.ggml.scores": self.scores,
                "tokenizer.ggml.token_type": self.types,
                "tokenizer.ggml.add_space_prefix": True,
                "tokenizer.ggml.add_bos_token": True,
                "tokenizer.ggml.bos_token_id": self.sp["bos"],
                "tokenizer.ggml.eos_token_id": self.sp["eos"],
                "tokenizer.ggml.unk_token_id": 0,
                "tokenizer.ggml.metaspace.prepend_scheme": "first",
                "tokenizer.ggml.clean_spaces": False,
                "tokenizer.chat_template": tpl,
            })
            cfg = ST.extract(gguf_path, Path(d) / "pack")
            tok_dir = Path(d) / "pack" / "tokenizer"
            self.assertTrue((tok_dir / "scores.bin").is_file())
            self.assertTrue((tok_dir / "vocab.json").is_file())
            self.assertFalse((tok_dir / "merges.txt").exists())
            self.assertEqual(cfg["model"], "llama")
            self.assertTrue(cfg["add_bos_token"])
            self.assertTrue(cfg["add_space_prefix"])
            self.assertEqual(cfg["prepend_scheme"], "first")
            self.assertEqual(cfg["n_merges"], 0)
            # Verify scores.bin exact little-endian float32 layout
            raw = (tok_dir / "scores.bin").read_bytes()
            self.assertEqual(len(raw), len(self.scores) * 4)
            arr = array.array("f")
            arr.frombytes(raw)
            if sys.byteorder != "little":
                arr.byteswap()
            self.assertEqual(list(arr), list(array.array("f", self.scores)))

            reloaded = ST.Tokenizer.from_dir(tok_dir)
            self.assertTrue(reloaded.spm)
            self.assertTrue(reloaded.add_bos_token)
            self.assertTrue(reloaded.add_space_prefix)
            self.assertEqual(reloaded.prepend_scheme, "first")
            self.assertEqual(reloaded.special_ids, self.special_ids)
            for sample in ("hello world", "abc abcd", "你好😀", "<|im_start|>user\nhello<|im_end|>\n"):
                self.assertEqual(reloaded.encode(sample, parse_special=True),
                                 self.tok.encode(sample, parse_special=True))
                self.assertEqual(reloaded.decode(reloaded.encode(sample, parse_special=True)),
                                 self.tok.decode(self.tok.encode(sample, parse_special=True)))

    def test_prompt_encoder_incremental_parity_with_full_encode(self):
        specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
        pieces = specials + ["user\n", "assistant\n", "system\n", "hello world ", " hello ", "abc ",
                             "你好😀 ", "\n", "<|im_sta", "</thi"]
        spec_re = re.compile("|".join(re.escape(s) for s in specials))
        for scheme in ("first", "always"):
            with self.subTest(prepend_scheme=scheme):
                tk = ST.Tokenizer(
                    self.tokens, None, self.types,
                    pre="default", special_ids=self.special_ids,
                    model="llama", scores=self.scores,
                    add_bos_token=True, add_space_prefix=True, prepend_scheme=scheme,
                )
                enc = ST.PromptEncoder(tk)
                # Explicit deterministic multi-turn resume right after special tokens (also tests encode_known_prefix)
                t1 = "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n"
                t2 = t1 + "<|im_start|>assistant\n<think>\nplan</think>\n<tool_call>\n<function=bash></tool_call><|im_end|>\n"
                self.assertEqual(enc.encode(t1), tk.encode(t1, parse_special=True))
                self.assertEqual(enc.encode(t2), tk.encode(t2, parse_special=True))
                self.assertGreater(enc.last_reused, 0)
                t3 = t2 + "<|im_start|>user\nhello world<|im_end|>\n"
                self.assertEqual(enc.encode_known_prefix(t3, len(t2)), tk.encode(t3, parse_special=True))
                self.assertGreater(enc.last_reused, len(t1))

                # Randomized stress with plain spans and edits
                rng = random.Random(43)
                reused = 0
                for _ in range(100):
                    text = ""
                    plain = ()
                    for turn in range(6):
                        text += "".join(rng.choice(pieces) for _ in range(rng.randint(2, 10)))
                        if rng.random() < 0.5:
                            plain = tuple((m.start(), m.end()) for m in spec_re.finditer(text) if rng.random() < 0.4)
                        got = enc.encode(text, plain)
                        want = tk.encode(text, parse_special=True, plain=plain)
                        self.assertEqual(got, want)
                        if turn > 0 and enc.last_reused > 0:
                            reused += 1
                        if rng.random() < 0.25 and len(text) > 12:
                            cut = rng.randrange(len(text))
                            text = text[:cut]
                            plain = tuple((a, b) for a, b in plain if b <= cut)
                self.assertGreater(reused, 50)


# Nanbeige4.3-3B ChatML template: no literal bos_token (BOS prepended via add_bos_token=True),
# <|im_start|>/<|im_end|>, <think>\n...\n</think>\n\n, XML <tool_call><function=...>.
NANBEIGE_TEMPLATE = """{%- set thinking = enable_thinking | default(true) -%}
{%- if tools -%}
<|im_start|>system
You have tools:
{%- for tool in tools %}
{{ tool | tojson }}
{%- endfor %}<|im_end|>
{% endif -%}
{%- for m in messages -%}
<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{%- if thinking %}<think>
{% else %}<think>

</think>

{% endif -%}
{%- endif -%}"""


class ServiceForNanbeige(unittest.TestCase):
    def setUp(self):
        self.tokens, self.scores, self.types, self.special_ids, self.sp = build_nanbeige_vocab()
        self.tok = ST.Tokenizer(
            self.tokens, None, self.types,
            pre="default", special_ids=self.special_ids,
            model="llama", scores=self.scores,
            add_bos_token=True, add_space_prefix=True, prepend_scheme="first",
        )
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tpl_path = Path(self.dir.name) / "chat_template.jinja"
        self.tpl_path.write_text(NANBEIGE_TEMPLATE, encoding="utf-8")
        self.svc = Service(MockEngine(self.tok, "hi"), self.tok, ChatTemplate(self.tpl_path))

    def test_function_call_format_stops_turns_and_single_bos_prepend(self):
        self.assertEqual(self.svc.call_format, "function")
        # stop_ids must contain ONLY <|im_end|> (eos_token_id), NEVER subword pieces of missing <|endoftext|>
        self.assertEqual(self.svc.stop_ids, {self.sp["eos"]})
        self.assertEqual(self.svc.turn_ids, frozenset({self.sp["im_start"]}))

        msgs = [{"role": "user", "content": "hello world"}]
        ids = self.svc.encode_prompt(msgs, None, {})
        self.assertEqual(ids[0], self.sp["bos"])
        self.assertEqual(ids.count(self.sp["bos"]), 1)
        self.assertEqual(ids[1], self.sp["im_start"])

        # Multi-turn PromptEncoder reuse still prepends BOS exactly once and matches full encode
        msgs2 = msgs + [{"role": "assistant", "content": "Hi"}, {"role": "user", "content": "hello"}]
        ids2 = self.svc.encode_prompt(msgs2, None, {})
        full = Service(MockEngine(self.tok, "hi"), self.tok, ChatTemplate(self.tpl_path))
        full.prompts = None
        self.assertEqual(ids2, full.encode_prompt(msgs2, None, {}))
        self.assertEqual(ids2[0], self.sp["bos"])
        self.assertEqual(ids2.count(self.sp["bos"]), 1)
        self.assertGreater(self.svc.prompts.last_reused, 0)

        # _head_prefix_ids also prepends BOS so prefix matching aligns at index 0
        head_ids = self.svc._head_prefix_ids(msgs, None, {})
        self.assertEqual(head_ids[0], self.sp["bos"])
        self.assertEqual(ids2[:len(head_ids)], head_ids)

        # forget_prompt evicts entries even though BOS was prepended outside PromptEncoder
        self.svc.forget_prompt(ids2)
        self.assertNotIn(ids2[1:], [e[2] for e in self.svc.prompts.entries])

    def test_bos_is_not_doubled_when_template_already_writes_bos(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bos.jinja"
            p.write_text("{{- bos_token -}}<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n"
                         "<|im_start|>assistant\n<think>\n", encoding="utf-8")
            svc = Service(MockEngine(self.tok, "hi"), self.tok, ChatTemplate(p))
            ids = svc.encode_prompt([{"role": "user", "content": "hello"}], None, {})
            self.assertEqual(ids[0], self.sp["bos"])
            self.assertEqual(ids.count(self.sp["bos"]), 1)

    def test_thinking_xml_tool_call_and_enable_thinking_false(self):
        tools = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}]
        msgs = [{"role": "user", "content": "hello"}]

        # Thinking ON: reasoning before </think>, content + XML tool call after </think>
        ids_on = self.svc.encode_prompt(msgs, tools, {})
        # Build token stream explicitly with no leading space after </think>
        reply_on = (
            "plan\n</think>\n\nChecking.\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>"
        )
        self.svc.engine = MockEngine(self.tok, reply_on)
        evs_on = [e for kind, e in self.svc.run(ids_on, True, tools, 256, {}, threading.Event()) if kind == "event"]
        self.assertEqual("".join(e.text for e in evs_on if e.kind == "reasoning").strip(), "plan")
        self.assertEqual("".join(e.text for e in evs_on if e.kind == "content").strip(), "Checking.")
        calls = [(e.call.name, e.call.arguments) for e in evs_on if e.kind == "tool_call"]
        self.assertEqual(calls, [("get_weather", {"city": "Paris"})])

        # Thinking OFF: prompt closes think block; reply is content directly (and XML tool calls still parse)
        rendered_off = self.svc.render_prompt(msgs, tools, {"enable_thinking": False})
        self.assertTrue(rendered_off.endswith("<think>\n\n</think>\n\n"), rendered_off)
        ids_off = self.svc.encode_prompt(msgs, tools, {"enable_thinking": False})
        self.assertEqual(ids_off[0], self.sp["bos"])
        reply_off = "hello world"
        self.svc.engine = MockEngine(self.tok, reply_off)
        evs_off = [e for kind, e in self.svc.run(ids_off, False, tools, 64, {}, threading.Event()) if kind == "event"]
        self.assertEqual("".join(e.text for e in evs_off if e.kind == "reasoning"), "")
        self.assertEqual("".join(e.text for e in evs_off if e.kind == "content").strip(), "hello world")

    def test_mid_generation_continuation_does_not_prepend_leading_space(self):
        # Under prepend_scheme="first", "always", and None (with add_space_prefix=True), mid-generation
        # continuations must NEVER prepend a spurious leading ▁ on the initial raw-text fragment, while
        # at_start=False and PromptEncoder still preserve post-special prepend_scheme behavior.
        for scheme, expect_cont, expect_at_start_false in (
            ("first", ["<0x0A>", "</think>", "<0x0A>"], ["<0x0A>", "</think>", "<0x0A>"]),
            ("always", ["<0x0A>", "</think>", SP, "<0x0A>"], [SP, "<0x0A>", "</think>", SP, "<0x0A>"]),
            (None, ["<0x0A>", "</think>", SP, "<0x0A>"], [SP, "<0x0A>", "</think>", SP, "<0x0A>"]),
        ):
            with self.subTest(prepend_scheme=scheme):
                tok = ST.Tokenizer(
                    self.tokens, None, self.types,
                    pre="default", special_ids=self.special_ids,
                    model="llama", scores=self.scores,
                    add_bos_token=True, add_space_prefix=True, prepend_scheme=scheme,
                )
                svc = Service(MockEngine(tok, "hi"), tok, ChatTemplate(self.tpl_path))
                cont = svc._encode_continuation("\n</think>\n")
                self.assertEqual([self.tokens[i] for i in cont], expect_cont)
                self.assertEqual(cont, tok.encode("\n</think>\n", parse_special=True, prepend_space=False))

                # Plain-text continuation (no special tokens in fragment) also omits leading ▁.
                plain_cont = svc._encode_continuation("hello")
                self.assertEqual([self.tokens[i] for i in plain_cont], ["hello"])

                # Post-special at_start=False still honors prepend_scheme ("always"/None prepend ▁).
                post_special = tok.encode("\n</think>\n", parse_special=True, at_start=False)
                self.assertEqual([self.tokens[i] for i in post_special], expect_at_start_false)

                # PromptEncoder incremental reuse matches full encode across all prepend schemes.
                pe = ST.PromptEncoder(tok)
                p1 = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
                p2 = p1 + "hello world<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
                self.assertEqual(pe.encode(p1), tok.encode(p1, parse_special=True))
                self.assertEqual(pe.encode(p2), tok.encode(p2, parse_special=True))
                self.assertGreater(pe.last_reused, 0)

        # Non-SPM / mock tokenizers without prepend_space kwarg must still work without TypeError.
        class _MinimalTok:
            def encode(self, text, parse_special=False):
                return [99] if parse_special else [0]

        saved_tok = self.svc.tok
        try:
            self.svc.tok = _MinimalTok()
            self.assertEqual(self.svc._encode_continuation("\n</think>\n"), [99])
        finally:
            self.svc.tok = saved_tok

    def test_native_think_budget_spec_does_not_prepend_space_on_spm(self):
        for scheme in ("first", "always", None):
            with self.subTest(prepend_scheme=scheme):
                tok = ST.Tokenizer(
                    self.tokens, None, self.types,
                    pre="default", special_ids=self.special_ids,
                    model="llama", scores=self.scores,
                    add_bos_token=True, add_space_prefix=True, prepend_scheme=scheme,
                )
                svc = Service(MockEngine(tok, "hi"), tok, ChatTemplate(self.tpl_path))
                parser = OutputParser(thinking=True, tools=None, call_format="function", opened=True)
                spec = svc._native_think_budget_spec(parser, 64)
                self.assertIsNotNone(spec)
                self.assertEqual(spec["end_ids"], (self.sp["think_close"],))
                inject_pieces = [self.tokens[i] for i in spec["inject_ids"]]
                self.assertGreaterEqual(len(inject_pieces), 3)
                self.assertEqual(inject_pieces[0], "<0x0A>")
                self.assertEqual(inject_pieces[1], "<0x0A>")
                self.assertEqual(inject_pieces[2], "</think>")
                self.assertNotEqual(inject_pieces[0], SP)

                # Non-special think_end text must also never pick up a leading ▁ mid-generation.
                class _PlainEndParser:
                    state = "reasoning"
                    think_end = "</thought>"
                    quotes_end = False

                plain_spec = svc._native_think_budget_spec(_PlainEndParser(), 64)
                self.assertIsNotNone(plain_spec)
                self.assertNotEqual(self.tokens[plain_spec["end_ids"][0]], SP)
                self.assertEqual(
                    plain_spec["end_ids"],
                    tuple(tok.encode("</thought>", parse_special=True, prepend_space=False)),
                )

    def test_sync_tail_effort_ids_matches_post_im_start_tokens_on_spm(self):
        for scheme in ("first", "always", None):
            with self.subTest(prepend_scheme=scheme):
                tok = ST.Tokenizer(
                    self.tokens, None, self.types,
                    pre="default", special_ids=self.special_ids,
                    model="llama", scores=self.scores,
                    add_bos_token=True, add_space_prefix=True, prepend_scheme=scheme,
                )
                svc = Service(MockEngine(tok, "hi"), tok, ChatTemplate(self.tpl_path))
                svc.effort_end = True
                full = tok.encode("<|im_start|>system\nReasoning effort is set to", parse_special=True)
                self.assertEqual(full[0], self.sp["im_start"])
                self.assertEqual(svc._effort_tail_ids, tuple(full[1:]))
                self.assertEqual(svc.engine.effort_tail_ids, tuple(full[1:]))
                # Sanity check: under "first", post-<|im_start|> starts with "system" (no ▁);
                # under "always"/None, it starts with "▁system" (matching rendered prompt).
                first_piece = self.tokens[svc._effort_tail_ids[0]]
                if scheme == "first":
                    self.assertEqual(first_piece, "system")
                else:
                    self.assertEqual(first_piece, SP + "system")


if __name__ == "__main__":
    unittest.main()
