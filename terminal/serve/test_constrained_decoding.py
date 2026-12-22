"""Constrained decoding (grammar-guided JSON output) protocol, incremental SSE streaming, /v1/status,
thinking-mode trigger handoffs, Inkling 2 / Flint / Qwen4 support, /v1/responses, ReplicaEngine, and
StrataEngine subprocess wire-protocol tests."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_REAL_POPEN = subprocess.Popen


@contextlib.contextmanager
def _fake_engine_dir(tc: unittest.TestCase):
    """TemporaryDirectory cleaned up via addCleanup (LIFO) so engines registered later close first on Windows."""
    td = tempfile.TemporaryDirectory()
    tc.addCleanup(td.cleanup)
    yield td.name

from serve import frontend, structured  # noqa: E402
from serve.frontend import (  # noqa: E402
    INK_END,
    INK_MSG,
    INK_STOP,
    INK_TEXT_OPEN,
    ChatTemplate,
    InklingOutputParser,
    JsonOutputParser,
    OutputParser,
)
from serve.replicas import ReplicaEngine  # noqa: E402
from serve.server import (  # noqa: E402
    GRAMMAR_BAN_KEY,
    GRAMMAR_KEY,
    GRAMMAR_REPLAY_KEY,
    GRAMMAR_SPEC_KEY,
    GRAMMAR_TOOL_KEY,
    GRAMMAR_TRIG_KEY,
    REASONING_WRAP_UP,
    ByteTokenizer,
    ClientGone,
    EngineDied,
    EngineSilent,
    GpuBusy,
    QueueWaitExpired,
    Service,
    StrataEngine,
    serve,
)
from serve.test_inkling import FullInklingTokens, model_template as inkling_template  # noqa: E402
from serve.test_thinking_hold import ThinkTokenizer  # noqa: E402

SCHEMA_SIMPLE = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "count": {"type": "integer"},
    },
    "required": ["answer", "count"],
    "additionalProperties": False,
}
FORMAT_SIMPLE = {
    "type": "json_schema",
    "json_schema": {"name": "simple", "strict": True, "schema": SCHEMA_SIMPLE},
}
EXEC_TOOL = [{
    "type": "function",
    "function": {
        "name": "exec_command",
        "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    },
}]


class GrammarMockEngine:
    """In-process engine stub advertising `grammar=1` and recording GSTOP / GCOMP / GEN sampling keys."""

    def __init__(self, tok, script: str | list[str], *, max_context: int = 16384, grammar: int = 1,
                 grammar_tool: int | None = None, fail_reason: str | None = None, compile_ms: float = 4.2,
                 stop_token: str = "<|im_end|>", multi_pass_fn=None):
        self.tok = tok
        self.max_context = max_context
        self.info = {"grammar": grammar, "engine": "0.1.66"} if grammar is not None else {"engine": "0.1.66"}
        if grammar_tool is not None:
            self.info["grammar_tool"] = grammar_tool
        self.gen = 1
        self.fail_reason = fail_reason
        self.compile_ms = compile_ms
        self.multi_pass_fn = multi_pass_fn
        end = tok.encode(stop_token, parse_special=True)
        self.end_ids = end
        self.scripts = [tok.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str) else script)]
        self.turns = 0
        self.gstop_calls: list[tuple[int, ...]] = []
        self.gcomp_calls: list[tuple[str, str, bool, str]] = []
        self.compiled: dict[str, str] = {}
        self.synced_stops: tuple[int, ...] = ()
        self.gen_calls: list[dict] = []
        self.last: dict = {}

    def alive(self) -> bool:
        return True

    def is_grammar_compiled(self, gid: str, stop_ids=None) -> bool:
        if stop_ids:
            norm = tuple(sorted({int(i) for i in stop_ids}))
            if self.synced_stops != norm:
                return False
        return gid in self.compiled

    def touch_compiled_grammar(self, gid: str) -> None:
        pass

    def sync_grammar_stops(self, stop_ids) -> bool:
        ids = tuple(sorted({int(i) for i in stop_ids}))
        if self.synced_stops and self.synced_stops != ids:
            self.compiled.clear()
        self.synced_stops = ids
        self.gstop_calls.append(ids)
        return True

    def compile_grammar(self, gid: str, kind: str, strict: bool | int, schema_json: str, stop_ids=None):
        if (self.info or {}).get("grammar") != 1:
            return False, "grammar disabled", 0.0
        if stop_ids:
            self.sync_grammar_stops(stop_ids)
        if gid in self.compiled:
            return True, None, 0.0
        self.gcomp_calls.append((gid, kind, bool(strict), schema_json))
        if self.fail_reason is not None:
            return False, self.fail_reason, 0.0
        self.compiled[gid] = schema_json
        return True, None, self.compile_ms

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        s = dict(sampling or {})
        self.gen_calls.append({
            "ids": list(ids),
            "max_new": int(max_new),
            "sampling": s,
            "grammar": s.get(GRAMMAR_KEY),
            "gtrig": s.get(GRAMMAR_TRIG_KEY),
            "gban": s.get(GRAMMAR_BAN_KEY),
            "gtool": s.get(GRAMMAR_TOOL_KEY),
            "greplay": s.get(GRAMMAR_REPLAY_KEY),
            "spec": s.get(GRAMMAR_SPEC_KEY),
            "keys": StrataEngine.sampling_keys(s),
        })
        if self.multi_pass_fn is not None:
            seq = self.multi_pass_fn(list(ids), s, len(self.gen_calls) - 1)
        else:
            seq = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        sent = 0
        finish = "length"
        for t in seq[:max_new]:
            if cancel.is_set():
                finish = "cancel"
                break
            sent += 1
            if t in self.end_ids:
                finish = "stop"
                yield t
                break
            yield t
        self.last = {"generated": sent, "prompt_tokens": len(ids), "prompt_ms": 1.0, "decode_ms": 2.0, "finish": finish}


def _http_request(base: str, path: str, body=None, headers=None):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8") if body is not None else None,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=15)
    except urllib.error.HTTPError as err:
        resp = err
    with resp:
        raw = resp.read().decode("utf-8")
        ctype = resp.headers.get("Content-Type", "")
        return resp.status, raw if "event-stream" in ctype else json.loads(raw)


def _parse_openai_sse(raw: str) -> list[dict]:
    out = []
    for line in raw.splitlines():
        if line.startswith("data: ") and line[6:] != "[DONE]":
            out.append(json.loads(line[6:]))
    return out


def _parse_responses_sse(raw: str) -> list[dict]:
    out = []
    for line in raw.splitlines():
        if line.startswith("data: {"):
            out.append(json.loads(line[6:]))
    return out


# ---------------------------------------------------------------------------------------------- fake engine script
FAKE_GRAMMAR_ENGINE = r"""
import json, os, sys, threading, time

args = sys.argv[1:]
log_path = args[args.index("--log") + 1]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
miss_once_file = args[args.index("--miss-once") + 1] if "--miss-once" in args else ""
hang_gstop = "--hang-gstop" in args
hang_gcomp = "--hang-gcomp" in args
replay_fail_on_greplay = "--replay-fail-on-greplay" in args
step_s = float(args[args.index("--step") + 1]) if "--step" in args else 0.0
reply_text = args[args.index("--reply") + 1] if "--reply" in args else '{"ok":true}'
reply_toks = list(reply_text.encode("utf-8")) + [257]

log = open(log_path, "a", encoding="utf-8")
wlock = threading.Lock()
stdin = sys.stdin.buffer

def emit(line):
    with wlock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

def note(msg):
    log.write(msg + "\n")
    log.flush()

info = (
    "INFO engine=0.1.66 grammar=1"
    + (" grammar_tool=1" if "--grammar-tool" in args else "")
    + (" slot_cache=1" if "--slot-cache" in args else "")
    + (f" batch_slots={slots}" if slots else "")
)
emit(info)
emit("READY 4096 stop")

grammars = {}
stop_tokens = None
miss_done = set()
active = {}
active_lock = threading.Lock()
stop_ev = threading.Event()
slot_stopped = set()

def check_miss_once(gid):
    if not miss_once_file or not os.path.exists(miss_once_file):
        return False
    want = open(miss_once_file, "r", encoding="utf-8").read().strip()
    if want == gid and gid not in miss_done:
        miss_done.add(gid)
        grammars.pop(gid, None)
        return True
    return False

def parse_kv(parts):
    kv = {}
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            kv[k] = v
    return kv

def solo_reply(max_new):
    # Leave stdin to the command loop so STOP interrupts a slow GEN on Windows pipes too.
    out = 0
    fin = "length"
    for t in reply_toks[:max_new]:
        if stop_ev.is_set():
            fin = "cancel"
            break
        emit(f"T {t}")
        out += 1
        if t == 257:
            fin = "stop"
            break
        if step_s and stop_ev.wait(step_s):
            fin = "cancel"
            break
    emit(f"DONE {out} 4 1.0 2.0 {fin} 0 0 0")

def batch_loop():
    while True:
        time.sleep(max(0.005, step_s))
        with active_lock:
            keys = list(active.keys())
        for b in keys:
            with active_lock:
                st = active.get(b)
                if st is None:
                    continue
                if b in slot_stopped:
                    slot_stopped.discard(b)
                    del active[b]
                    emit(f"BDONE {b} {st['out']} cancel 1 1 0 0")
                    continue
                rem = st["rem"]
                if not rem or st["out"] >= st["max_new"]:
                    del active[b]
                    emit(f"BDONE {b} {st['out']} length 1 1 0 0")
                    continue
                t = rem.pop(0)
                st["out"] += 1
                emit(f"BT {b} {t}")
                if t == 257 or st["out"] >= st["max_new"]:
                    fin = "stop" if t == 257 else "length"
                    del active[b]
                    emit(f"BDONE {b} {st['out']} {fin} 1 1 0 0")

if slots:
    threading.Thread(target=batch_loop, daemon=True).start()

while True:
    raw_line = stdin.readline()
    if not raw_line:
        break
    line = raw_line.decode("utf-8", "replace").strip()
    if not line:
        continue
    parts = line.split()
    cmd = parts[0]
    if cmd == "GSTOP":
        raw_stops = parts[1] if len(parts) > 1 else ""
        if stop_tokens is not None and stop_tokens != raw_stops:
            grammars.clear()
        stop_tokens = raw_stops
        note(f"GSTOP {raw_stops}")
        if hang_gstop:
            time.sleep(60)
        emit("GSTOP_OK")
    elif cmd == "GCOMP":
        gid, kind, strict, blen = parts[1], parts[2], parts[3], int(parts[4])
        payload = bytearray()
        while len(payload) < blen:
            chunk = stdin.read(blen - len(payload))
            if not chunk:
                break
            payload.extend(chunk)
        text = bytes(payload).decode("utf-8")
        obj = json.loads(text)
        note(f"GCOMP {gid} {kind} {strict} {len(payload)} {text}")
        if hang_gcomp:
            time.sleep(60)
        if "patternProperties" in obj:
            emit(f"GCOMP_ERR {gid} unsupported patternProperties")
        else:
            grammars[gid] = text
            emit(f"GCOMP_OK {gid} 2.5")
    elif cmd == "STOP":
        stop_ev.set()
    elif cmd == "BSTOP":
        with active_lock:
            slot_stopped.add(int(parts[1]))
    elif cmd == "GEN":
        max_new = int(parts[1])
        kv = parse_kv(parts[2:-1])
        gid = kv.get("grammar")
        extra_kv = (f" gtool={kv['gtool']}" if "gtool" in kv else "") + (f" greplay={kv['greplay']}" if "greplay" in kv else "")
        note(f"GEN grammar={gid} gtrig={kv.get('gtrig')} gban={kv.get('gban')}{extra_kv}")
        if gid and (check_miss_once(gid) or gid not in grammars):
            emit(f"ERR grammar_miss {gid}")
            continue
        if gid and replay_fail_on_greplay and "greplay" in kv:
            emit("ERR grammar_replay_failed invalid replay")
            continue
        stop_ev.clear()
        if step_s:
            threading.Thread(target=solo_reply, args=(max_new,), daemon=True).start()
        else:
            solo_reply(max_new)
    elif cmd == "BGEN":
        slot = int(parts[1])
        max_new = int(parts[2])
        kv = parse_kv(parts[3:-1])
        gid = kv.get("grammar")
        extra_kv = (f" gtool={kv['gtool']}" if "gtool" in kv else "") + (f" greplay={kv['greplay']}" if "greplay" in kv else "")
        note(f"BGEN slot={slot} grammar={gid} gtrig={kv.get('gtrig')} gban={kv.get('gban')}{extra_kv}")
        if gid and (check_miss_once(gid) or gid not in grammars):
            emit(f"ERR grammar_miss {gid}")
            continue
        if gid and replay_fail_on_greplay and "greplay" in kv:
            emit("ERR grammar_replay_failed invalid replay")
            continue
        toks = list(reply_toks[:max_new])
        if not toks:
            emit("DONE 0 4 1.0 1.0 length 0 0 0")
            emit(f"BADM {slot} 0")
            continue
        first = toks.pop(0)
        emit(f"T {first}")
        cont = 1 if (first != 257 and max_new > 1 and toks) else 0
        fin = "stop" if first == 257 else ("length" if not cont else "admit")
        if cont:
            with active_lock:
                active[slot] = {"rem": toks, "max_new": max_new, "out": 1}
        emit(f"DONE 1 4 1.0 1.0 {fin} 0 0 0")
        emit(f"BADM {slot} {cont}")
"""


# ---------------------------------------------------------------------------------------------- 1. structured.py
class StructuredMetadataTests(unittest.TestCase):
    def test_json_object_and_schema_metadata_and_repairing_propagation(self):
        msgs = [{"role": "user", "content": "hi"}]
        _, v_obj = structured.prepare_format({"type": "json_object"}, msgs)
        want_obj_json = '{"type":"object"}'
        want_obj_gid = hashlib.sha256(f"json_object:0:{want_obj_json}".encode("utf-8")).hexdigest()[:16]
        self.assertEqual(v_obj.grammar_kind, "json_object")
        self.assertEqual(v_obj.grammar_schema, {"type": "object"})
        self.assertEqual(v_obj.grammar_schema_json, want_obj_json)
        self.assertFalse(v_obj.grammar_strict)
        self.assertEqual(v_obj.grammar_gid, want_obj_gid)
        self.assertFalse(v_obj.repair_escapes)

        uni_schema = {
            "type": "object",
            "properties": {"label": {"type": "string", "description": "温度℃"}},
            "required": ["label"],
            "additionalProperties": False,
        }
        fmt_strict = {"type": "json_schema", "json_schema": {"name": "u", "strict": True, "schema": uni_schema}}
        fmt_loose = {"type": "json_schema", "json_schema": {"name": "u", "strict": False, "schema": uni_schema}}
        _, v_strict = structured.prepare_format(fmt_strict, msgs)
        _, v_loose = structured.prepare_format(fmt_loose, msgs)
        want_json = json.dumps(uni_schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self.assertEqual(v_strict.grammar_schema_json, want_json)
        self.assertIn("温度℃", v_strict.grammar_schema_json)
        self.assertTrue(v_strict.grammar_strict)
        self.assertFalse(v_loose.grammar_strict)
        self.assertNotEqual(v_strict.grammar_gid, v_loose.grammar_gid)
        self.assertEqual(
            v_strict.grammar_gid,
            hashlib.sha256(f"json_schema:1:{want_json}".encode("utf-8")).hexdigest()[:16],
        )

        # _Repairing wrapper propagates every grammar_* attribute cleanly
        _, v_rep = structured.prepare_format({**fmt_strict, "repair_latex_escapes": True}, msgs)
        self.assertTrue(v_rep.repair_escapes)
        self.assertEqual(v_rep.grammar_kind, "json_schema")
        self.assertEqual(v_rep.grammar_strict, True)
        self.assertEqual(v_rep.grammar_schema_json, want_json)
        self.assertEqual(v_rep.grammar_gid, v_strict.grammar_gid)

        # Works identically when jsonschema is unavailable (_ObjectOnly fallback)
        with mock.patch.object(structured, "_jsonschema", False):
            _, v_no_js = structured.prepare_format(fmt_strict, msgs)
            self.assertEqual(v_no_js.grammar_gid, v_strict.grammar_gid)
            self.assertEqual(v_no_js.grammar_kind, "json_schema")
            self.assertTrue(v_no_js.grammar_strict)

        # Slotted third-party jsonschema validator object is wrapped cleanly without monkey-patching
        class _SlottedValidator:
            __slots__ = ("schema",)

            def __init__(self, schema, registry=None):
                self.schema = schema

            @staticmethod
            def check_schema(schema):
                pass

            def iter_errors(self, value):
                return iter(())

        class _FakeValidators:
            @staticmethod
            def validator_for(schema):
                return _SlottedValidator

        fake_modules = (_FakeValidators, ValueError, lambda retrieve=None: None, KeyError)
        with mock.patch.object(structured, "_jsonschema", fake_modules):
            _, v_slotted = structured.prepare_format(fmt_strict, msgs)
            self.assertEqual(v_slotted.grammar_gid, v_strict.grammar_gid)
            self.assertEqual(list(v_slotted.iter_errors({"label": "ok"})), [])
            self.assertFalse(hasattr(v_slotted.inner, "grammar_gid"))


# ---------------------------------------------------------------------------------------------- 2. OutputParser(plain_content)
class PlainContentParserTests(unittest.TestCase):
    def test_emits_tool_and_think_tags_verbatim_with_zero_holdback(self):
        payload = '{"html":"<tool_call><function=x></think><invoke name=\\"a\\">","nl":"a\\nb"}\n'
        p = OutputParser(thinking=False, tools=None, plain_content=True)
        emitted = []
        for ch in payload:
            evs = p.feed(ch)
            # Zero holdback: every character after leading-newline state clears emits immediately
            self.assertEqual(len(evs), 1, f"held back on {ch!r}")
            self.assertEqual(evs[0].kind, "content")
            self.assertEqual(evs[0].text, ch)
            emitted.append(evs[0].text)
        self.assertEqual(p.finish(), [])
        self.assertEqual("".join(emitted), payload)

    def test_still_processes_opening_and_leading_newlines_after_think_end(self):
        # Thinking -> </think>\n\n -> JSON containing literal </think> and <tool_call>
        p = OutputParser(thinking=True, plain_content=True)
        stream = 'plan</think>\n\n{"tag":"</think><tool_call>"}'
        got_r, got_c = [], []
        for ch in stream:
            for ev in p.feed(ch):
                (got_r if ev.kind == "reasoning" else got_c).append(ev.text)
        for ev in p.finish():
            (got_r if ev.kind == "reasoning" else got_c).append(ev.text)
        self.assertEqual("".join(got_r), "plan")
        self.assertEqual("".join(got_c), '{"tag":"</think><tool_call>"}')

        # Flint opening <think>...</think> + JSON
        pf = OutputParser(thinking=True, call_format="glm", opened=False, plain_content=True)
        got_r, got_c = [], []
        for ch in '<think>thought</think>\n{"k":"<tool_call>"}':
            for ev in pf.feed(ch):
                (got_r if ev.kind == "reasoning" else got_c).append(ev.text)
        for ev in pf.finish():
            (got_r if ev.kind == "reasoning" else got_c).append(ev.text)
        self.assertEqual("".join(got_r), "thought")
        self.assertEqual("".join(got_c), '{"k":"<tool_call>"}')

        # Flint direct JSON (model skips <think>)
        pf2 = OutputParser(thinking=True, call_format="glm", opened=False, plain_content=True)
        evs = [ev for ch in '{"direct":true}' for ev in pf2.feed(ch)] + pf2.finish()
        self.assertEqual("".join(ev.text for ev in evs if ev.kind == "content"), '{"direct":true}')

    def test_fast_path_ok_and_subclass_init_accepts_plain_content(self):
        p = OutputParser(thinking=False, tools=[{"name": "x"}], recover=True, plain_content=True)
        self.assertFalse(p.fast_path_ok("content"))  # self.lead is True initially
        p.feed("{")
        self.assertTrue(p.fast_path_ok("content"))   # fast_path_ok even with recover+schemas

        jp = JsonOutputParser(thinking=False, plain_content=True)
        self.assertTrue(jp.plain_content)
        evs = jp.feed('{"x":"<tool_call>"}') + jp.finish()
        self.assertEqual("".join(e.text for e in evs), '{"x":"<tool_call>"}')

        ip = InklingOutputParser(thinking=False, opened=True, plain_content=True)
        self.assertTrue(ip.plain_content)
        self.assertEqual(ip.state, "text")

    def test_plain_content_disables_quotes_end_so_unclosed_quote_or_backtick_never_swallows_json(self):
        # Finding 2: non-compact function models (Qwen3.5/3.6) with unclosed quote or odd backtick before
        # `</think>{"answer":"ok"}` must transition cleanly to content under constrained decoding.
        for stream, want_r in (
            ('say "hello</think>{"answer":"ok"}', 'say "hello'),
            ('use `x</think>{"answer":"ok"}', 'use `x'),
            ('check `code\n</think>{"answer":"ok"}', 'check `code\n'),
        ):
            for step in (1, 5, len(stream)):
                with self.subTest(stream=stream, step=step):
                    p = OutputParser(thinking=True, call_format="function", compact_think=False, plain_content=True)
                    self.assertFalse(p.quotes_end)
                    evs = [e for i in range(0, len(stream), step) for e in p.feed(stream[i:i + step])] + p.finish()
                    got_r = "".join(e.text for e in evs if e.kind == "reasoning")
                    got_c = "".join(e.text for e in evs if e.kind == "content")
                    self.assertEqual(got_r, want_r)
                    self.assertEqual(got_c, '{"answer":"ok"}')

    def test_inkling_plain_content_preserves_literal_control_tags_with_zero_holdback(self):
        # Finding 3: literal Inkling tags inside JSON strings are never stripped or split into reasoning
        payload = '{"doc":"uses <|end_message|> and <|message_model|><|content_thinking|>oops"}'
        # 1) opened=True (thinking OFF): char-by-char zero holdback (even on '<')
        p_off = InklingOutputParser(thinking=False, opened=True, plain_content=True)
        emitted = []
        for ch in payload:
            evs = p_off.feed(ch)
            self.assertEqual(len(evs), 1, f"held back on {ch!r}")
            self.assertEqual(evs[0].kind, "content")
            self.assertEqual(evs[0].text, ch)
            emitted.append(evs[0].text)
        self.assertEqual(p_off.finish(), [])
        self.assertEqual("".join(emitted), payload)

        # 2) opened=False (thinking ON): transitions from reasoning -> <|content_text|> -> verbatim JSON
        full = f"{INK_MSG}<|content_thinking|>plan{INK_END}{INK_MSG}<|content_text|>{payload}"
        for step in (1, 7, len(full)):
            with self.subTest(step=step):
                p_on = InklingOutputParser(thinking=True, opened=False, plain_content=True)
                evs = [e for i in range(0, len(full), step) for e in p_on.feed(full[i:i + step])] + p_on.finish()
                got_r = "".join(e.text for e in evs if e.kind == "reasoning")
                got_c = "".join(e.text for e in evs if e.kind == "content")
                self.assertEqual(got_r, "plan")
                self.assertEqual(got_c, payload)


# ---------------------------------------------------------------------------------------------- 3. HTTP / Service integration
class ConstrainedDecodingHTTPTests(unittest.TestCase):
    def start_server(self, engine, tok=None, template_path=None):
        tok = tok or ThinkTokenizer()
        tpl = template_path or (Path(__file__).parent / "chat_template.jinja")
        tpl_obj = tpl if isinstance(tpl, ChatTemplate) else ChatTemplate(tpl)
        svc = Service(engine, tok, tpl_obj)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return svc, f"http://127.0.0.1:{httpd.server_address[1]}"

    def test_v1_status_and_kill_switch_and_split_hy4_guards(self):
        tok = ThinkTokenizer()
        eng_on = GrammarMockEngine(tok, '{"answer":"ok","count":1}', grammar=1)
        svc, base = self.start_server(eng_on, tok)
        code, st = _http_request(base, "/v1/status")
        self.assertEqual(code, 200)
        self.assertEqual(st["structured_output"], {
            "formats": ["json_object", "json_schema"],
            "method": "constrained_decoding",
            "constrained_decoding": True,
            "stream_buffered": False,
            "tool_call_grammar": False,
        })

        # Env kill switch disables constrained decoding immediately (0 / false / off / no)
        for off_val in ("0", "false", "FALSE", " off ", "no"):
            with self.subTest(env=off_val), mock.patch.dict(os.environ, {"STRATA_CONSTRAINED_DECODING": off_val}):
                _, st_off = _http_request(base, "/v1/status")
                self.assertEqual(st_off["structured_output"], {
                    "formats": ["json_object", "json_schema"],
                    "method": "prompt_and_validate",
                    "constrained_decoding": False,
                    "stream_buffered": True,
                    "tool_call_grammar": False,
                })

        # grammar=0 and absent grammar report prompt_and_validate
        for gval in (0, None):
            eng = GrammarMockEngine(tok, '{"answer":"ok","count":1}', grammar=gval)
            svc.engine = eng
            _, st_g = _http_request(base, "/v1/status")
            self.assertEqual(st_g["structured_output"]["method"], "prompt_and_validate")
            self.assertFalse(st_g["structured_output"]["constrained_decoding"])
            self.assertTrue(st_g["structured_output"]["stream_buffered"])

        # split_engine / hy4_engine NEVER enable constrained decoding or emit grammar keys
        for flag in ("split_engine", "hy4_engine"):
            eng = GrammarMockEngine(tok, '{"answer":"ok","count":1}', grammar=1)
            setattr(eng, flag, True)
            svc.engine = eng
            self.assertFalse(svc.supports_constrained_decoding())
            _, st_f = _http_request(base, "/v1/status")
            self.assertFalse(st_f["structured_output"]["constrained_decoding"])

        sample = {GRAMMAR_KEY: "0123456789abcdef", GRAMMAR_TRIG_KEY: "258", GRAMMAR_BAN_KEY: "259"}
        self.assertIn("grammar=0123456789abcdef", StrataEngine.sampling_keys(sample))
        self.assertIn("gtrig=258", StrataEngine.sampling_keys(sample))
        self.assertIn("gban=259", StrataEngine.sampling_keys(sample))
        self.assertNotIn("grammar=", StrataEngine.sampling_keys(sample, hy4=True))
        self.assertNotIn("grammar=", StrataEngine.sampling_keys(sample, split=True))
        self.assertNotIn("gtrig=", StrataEngine.sampling_keys(sample, split=True))
        self.assertNotIn("gban=", StrataEngine.sampling_keys(sample, split=True))

    def test_true_incremental_sse_streaming_usage_and_max_tokens_truncation(self):
        tok = ThinkTokenizer()
        payload = '{"answer":"streaming works token by token","count":42}'
        eng = GrammarMockEngine(tok, payload, grammar=1)
        svc, base = self.start_server(eng, tok)

        # 1) Streaming with stream_options.include_usage: true -> multiple incremental delta.content chunks!
        req = {
            "messages": [{"role": "user", "content": "Give JSON"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        code, raw = _http_request(base, "/v1/chat/completions", req)
        self.assertEqual(code, 200)
        self.assertIn("data: [DONE]", raw)
        chunks = _parse_openai_sse(raw)
        content_chunks = [c["choices"][0]["delta"]["content"] for c in chunks
                          if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        self.assertGreater(len(content_chunks), 5, f"expected incremental deltas, got {content_chunks!r}")
        self.assertEqual("".join(content_chunks), payload)
        # Separate final usage chunk with choices: []
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertIn("usage", chunks[-1])
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("usage", chunks[-2])
        # Wire check: GCOMP once, no gtrig when thinking=False
        self.assertEqual(len(eng.gcomp_calls), 1)
        self.assertEqual(len(eng.gen_calls), 1)
        self.assertIsNotNone(eng.gen_calls[0]["grammar"])
        self.assertIsNone(eng.gen_calls[0]["gtrig"])

        # 2) Second identical schema hits cache (no second GCOMP)
        code2, reply2 = _http_request(base, "/v1/chat/completions", {**req, "stream": False})
        self.assertEqual(code2, 200)
        self.assertEqual(json.loads(reply2["choices"][0]["message"]["content"]), json.loads(payload))
        self.assertEqual(reply2["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(eng.gcomp_calls), 1)

        # Streaming reports length after live deltas. Buffered replies must pass final validation.
        code_s, raw_trunc = _http_request(base, "/v1/chat/completions", {**req, "max_tokens": 8})
        self.assertEqual(code_s, 200)
        tchunks = _parse_openai_sse(raw_trunc)
        self.assertNotIn("structured_output_failed", raw_trunc)
        t_content = "".join(c["choices"][0]["delta"].get("content", "") for c in tchunks if c.get("choices"))
        self.assertEqual(t_content, payload[:8])
        self.assertEqual(tchunks[-2]["choices"][0]["finish_reason"], "length")
        self.assertEqual(tchunks[-1]["choices"], [])
        self.assertIn("usage", tchunks[-1])

        code_ns, reply_trunc = _http_request(base, "/v1/chat/completions", {**req, "stream": False, "max_tokens": 8})
        self.assertEqual(code_ns, 502)
        self.assertEqual(reply_trunc["error"]["code"], "structured_output_failed")
        self.assertIn("finish_reason=length", reply_trunc["error"]["message"])

    def test_client_receives_content_while_generation_is_paused(self):
        tok = ThinkTokenizer()
        eng = GrammarMockEngine(tok, '{"answer":"hello","count":1}')
        _, base = self.start_server(eng, tok)
        received = threading.Event()
        timed_out = threading.Event()
        generate = eng.generate

        def paused(*args, **kwargs):
            for index, token in enumerate(generate(*args, **kwargs)):
                yield token
                if index == 5 and not received.wait(timeout=5):
                    timed_out.set()

        eng.generate = paused
        req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({
                                         "messages": [{"role": "user", "content": "Give JSON"}],
                                         "response_format": FORMAT_SIMPLE,
                                         "reasoning_effort": "none", "stream": True,
                                     }).encode())
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                for line in response:
                    if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                        chunk = json.loads(line[6:])
                        if chunk["choices"][0]["delta"].get("content"):
                            received.set()
                            break
                self.assertTrue(received.is_set())
                self.assertIn(b"data: [DONE]", response.read())
        finally:
            received.set()
        self.assertFalse(timed_out.is_set(), "content was buffered until generation finished")

    def test_nonstreaming_constrained_json_rejects_length_truncation(self):
        tok = ThinkTokenizer()
        eng = GrammarMockEngine(tok, '{"answer":"unfinished","count":3}')
        _, base = self.start_server(eng, tok)
        cases = [
            ("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Give JSON"}],
                "reasoning_effort": "none", "response_format": FORMAT_SIMPLE, "max_tokens": 10,
            }),
            ("/v1/responses", {
                "model": "x", "input": "Give JSON", "reasoning": {"effort": "none"},
                "text": {"format": {"type": "json_schema", "name": "simple", "schema": SCHEMA_SIMPLE}},
                "max_output_tokens": 10,
            }),
        ]
        for path, body in cases:
            with self.subTest(path=path):
                status, result = _http_request(base, path, {**body, "stream": False})
                self.assertIsNotNone(eng.gen_calls[-1]["grammar"])
                self.assertEqual(eng.last["finish"], "length")
                self.assertEqual(status, 502, result)
                self.assertEqual(result["error"]["code"], "structured_output_failed")
                self.assertIn("finish_reason=length", result["error"]["message"])

    def test_nonstreaming_constrained_json_checks_schema_after_generation(self):
        if structured.jsonschema_modules() is None:
            self.skipTest("jsonschema unavailable")
        tok = ThinkTokenizer()
        eng = GrammarMockEngine(tok, '{"items":[1,1]}')
        _, base = self.start_server(eng, tok)
        schema = {"type": "object", "properties": {"items": {"type": "array", "uniqueItems": True}}}
        cases = [
            ("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Give JSON"}], "reasoning_effort": "none",
                "response_format": {"type": "json_schema", "json_schema": {"name": "items", "schema": schema}},
            }),
            ("/v1/responses", {
                "model": "x", "input": "Give JSON", "reasoning": {"effort": "none"},
                "text": {"format": {"type": "json_schema", "name": "items", "schema": schema}},
            }),
        ]
        for path, body in cases:
            with self.subTest(path=path):
                status, result = _http_request(base, path, body)
                self.assertIsNotNone(eng.gen_calls[-1]["grammar"])
                self.assertEqual(status, 502, result)
                self.assertEqual(result["error"]["code"], "structured_output_failed")
                self.assertIn("JSON Schema", result["error"]["message"])

    def test_gcomp_err_degrades_safely_to_prompt_and_validate_per_request(self):
        tok = ThinkTokenizer()
        # First request fails GCOMP -> falls back to prompt_and_validate (invalid text -> 502, valid JSON -> 200)
        eng = GrammarMockEngine(tok, "not json at all", grammar=1, fail_reason="unsupported patternProperties")
        svc, base = self.start_server(eng, tok)
        req = {
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
        }
        code, body = _http_request(base, "/v1/chat/completions", req)
        self.assertEqual(code, 502)
        self.assertEqual(body["error"]["code"], "structured_output_failed")
        self.assertIsNone(eng.gen_calls[-1]["grammar"])

        code_s, raw_s = _http_request(base, "/v1/chat/completions", {**req, "stream": True})
        self.assertEqual(code_s, 200)
        self.assertIn('"structured_output_failed"', raw_s)
        self.assertNotIn('"delta"', raw_s)

        # Valid JSON still succeeds through prompt_and_validate fallback
        eng.scripts = [tok.encode('{"answer":"ok","count":2}', parse_special=True) + eng.end_ids]
        eng.turns = 0
        code_ok, body_ok = _http_request(base, "/v1/chat/completions", req)
        self.assertEqual(code_ok, 200)
        self.assertEqual(json.loads(body_ok["choices"][0]["message"]["content"]), {"answer": "ok", "count": 2})

        # Next request with GCOMP succeeding runs constrained decoding again
        eng.fail_reason = None
        code_cd, raw_cd = _http_request(base, "/v1/chat/completions", {**req, "stream": True})
        self.assertEqual(code_cd, 200)
        self.assertIsNotNone(eng.gen_calls[-1]["grammar"])
        deltas = [c["choices"][0]["delta"]["content"] for c in _parse_openai_sse(raw_cd)
                  if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        self.assertGreater(len(deltas), 3)

    def test_qwen_thinking_trigger_and_wrap_up_pass2_drops_gtrig(self):
        tok = ThinkTokenizer()
        think_end_id = tok.encode("</think>", parse_special=True)[0]
        json_ans = '{"answer":"Paris","count":1}'

        # 1) Single-pass thinking -> gtrig=<think_end_id>, streams reasoning then incremental JSON content
        eng1 = GrammarMockEngine(tok, "Let me think.</think>\n" + json_ans, grammar=1)
        _, base1 = self.start_server(eng1, tok)
        code, raw = _http_request(base1, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "low",
            "stream": True,
        })
        self.assertEqual(code, 200)
        chunks = _parse_openai_sse(raw)
        r_parts = [c["choices"][0]["delta"]["reasoning_content"] for c in chunks
                   if c.get("choices") and c["choices"][0].get("delta", {}).get("reasoning_content")]
        c_parts = [c["choices"][0]["delta"]["content"] for c in chunks
                   if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        self.assertEqual("".join(r_parts), "Let me think.")
        self.assertEqual("".join(c_parts), json_ans)
        self.assertGreater(len(c_parts), 5)
        self.assertEqual(eng1.gen_calls[0]["gtrig"], str(think_end_id))

        # 2) Forced wrap-up via reasoning_budget_tokens: Pass 1 has gtrig, Pass 2 has grammar WITHOUT gtrig!
        wrap_ids = tok.encode(REASONING_WRAP_UP, parse_special=True)
        end_ids = tok.encode("<|im_end|>", parse_special=True)

        def two_pass(ids, sampling, pass_idx):
            if ids[-len(wrap_ids):] == wrap_ids:
                return tok.encode(json_ans, parse_special=True) + end_ids
            return tok.encode("Long thought " * 20 + "</think>\n" + json_ans, parse_special=True) + end_ids

        eng2 = GrammarMockEngine(tok, "", grammar=1, multi_pass_fn=two_pass)
        _, base2 = self.start_server(eng2, tok)
        code2, reply2 = _http_request(base2, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "high",
            "reasoning_budget_tokens": 12,
            "max_tokens": 256,
        })
        self.assertEqual(code2, 200)
        self.assertEqual(len(eng2.gen_calls), 2)
        self.assertIsNotNone(eng2.gen_calls[0]["grammar"])
        self.assertEqual(eng2.gen_calls[0]["gtrig"], str(think_end_id))
        self.assertEqual(eng2.gen_calls[1]["grammar"], eng2.gen_calls[0]["grammar"])
        self.assertIsNone(eng2.gen_calls[1]["gtrig"])
        self.assertEqual(json.loads(reply2["choices"][0]["message"]["content"]), json.loads(json_ans))

        # 3) Multi-token </think> tokenizer falls back safely to prompt_and_validate BEFORE SSE headers
        plain_tok = ByteTokenizer()  # "</think>" is 8 byte tokens, not 1
        eng3 = GrammarMockEngine(plain_tok, "thought</think>\n" + json_ans, grammar=1)
        _, base3 = self.start_server(eng3, plain_tok)
        code3, raw3 = _http_request(base3, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "low",
            "stream": True,
        })
        self.assertEqual(code3, 200)
        self.assertIsNone(eng3.gen_calls[0]["grammar"])
        self.assertEqual(eng3.gcomp_calls, [])

        # 4) reasoning_close_retry: Pass 1 ends on stop token inside <think> -> Pass 2 has grammar WITHOUT gtrig
        def close_retry_fn(ids, sampling, pass_idx):
            if pass_idx == 0:
                return tok.encode("Unfinished thought", parse_special=True) + end_ids
            return tok.encode(json_ans, parse_special=True) + end_ids

        eng4 = GrammarMockEngine(tok, "", grammar=1, multi_pass_fn=close_retry_fn)
        svc4, base4 = self.start_server(eng4, tok)
        svc4.reasoning_close_retry = True
        code4, reply4 = _http_request(base4, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "low",
            "max_tokens": 256,
        })
        self.assertEqual(code4, 200)
        self.assertEqual(len(eng4.gen_calls), 2)
        self.assertEqual(eng4.gen_calls[0]["gtrig"], str(think_end_id))
        self.assertEqual(eng4.gen_calls[1]["grammar"], eng4.gen_calls[0]["grammar"])
        self.assertIsNone(eng4.gen_calls[1]["gtrig"])
        self.assertEqual(json.loads(reply4["choices"][0]["message"]["content"]), json.loads(json_ans))

    def test_flint_open_end_gtrig_and_thinking_off_immediate_active(self):
        class FlintThinkTokenizer(ByteTokenizer):
            SPECIALS = [
                "<|end_of_text|>", "<|system|>", "<|user|>", "<|assistant|>",
                "<|observation|>", "<|developer|>", "<think>", "</think>",
            ]
            ALWAYS = ("<think>", "</think>")
            pre = "flint"
            special_ids = {"tokenizer.ggml.eos_token_id": 256, "tokenizer.ggml.bos_token_id": 256}

        tok = FlintThinkTokenizer()
        open_id = tok.encode("<think>", parse_special=True)[0]
        end_id = tok.encode("</think>", parse_special=True)[0]
        json_ans = '{"answer":"Flint","count":5}'
        with tempfile.TemporaryDirectory() as d:
            tpl_path = Path(d) / "chat_template.jinja"
            tpl_path.write_text("<|assistant|>", encoding="utf-8")
            eng = GrammarMockEngine(tok, "<think>hmm</think>\n" + json_ans, grammar=1, stop_token="<|end_of_text|>")
            _, base = self.start_server(eng, tok, tpl_path)
            # Thinking ON: prompt does not open <think> -> gtrig=<open_id>:<end_id>
            code, reply = _http_request(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "go"}],
                "response_format": FORMAT_SIMPLE,
                "reasoning_effort": "low",
            })
            self.assertEqual(code, 200)
            self.assertEqual(eng.gen_calls[0]["gtrig"], f"{open_id}:{end_id}")
            self.assertEqual(json.loads(reply["choices"][0]["message"]["content"]), json.loads(json_ans))
            # Thinking OFF: immediate ACTIVE (no gtrig!) even though parser.opening is True
            eng.scripts = [tok.encode(json_ans, parse_special=True) + eng.end_ids]
            eng.turns = 0
            code_off, reply_off = _http_request(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "go"}],
                "response_format": FORMAT_SIMPLE,
                "reasoning_effort": "none",
            })
            self.assertEqual(code_off, 200)
            self.assertIsNotNone(eng.gen_calls[1]["grammar"])
            self.assertIsNone(eng.gen_calls[1]["gtrig"])
            self.assertEqual(json.loads(reply_off["choices"][0]["message"]["content"]), json.loads(json_ans))

    def test_inkling2_thinking_gtrig_gban_and_wrap_up_pass2(self):
        self.addCleanup(frontend.use_family, None)
        tok = FullInklingTokens()
        ct_id = tok.encode("<|content_text|>", parse_special=True)[0]
        ban_id = tok.encode("<|content_invoke_tool_json|>", parse_special=True)[0]
        json_ans = '{"answer":"Rome","count":3}'

        # 1) Thinking ON: Pass 1 receives gtrig=<content_text> and gban=<invoke_tool_json>
        # Constrained Inkling JSON ends directly on INK_STOP (non-stop INK_END is masked by grammar)
        reply = f"{INK_MSG}<|content_thinking|>checking{INK_END}{INK_MSG}<|content_text|>{json_ans}"
        eng = GrammarMockEngine(tok, reply, grammar=1, stop_token=INK_STOP)
        _, base = self.start_server(eng, tok, inkling_template())
        code, raw = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "low",
            "stream": True,
        })
        self.assertEqual(code, 200)
        self.assertEqual(eng.gen_calls[0]["gtrig"], str(ct_id))
        self.assertEqual(eng.gen_calls[0]["gban"], str(ban_id))
        chunks = _parse_openai_sse(raw)
        c_parts = [c["choices"][0]["delta"]["content"] for c in chunks
                   if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        r_parts = [c["choices"][0]["delta"]["reasoning_content"] for c in chunks
                   if c.get("choices") and c["choices"][0].get("delta", {}).get("reasoning_content")]
        self.assertEqual("".join(r_parts), "checking")
        self.assertEqual("".join(c_parts), json_ans)
        self.assertGreater(len(c_parts), 5)

        # 2) Thinking OFF: prompt ends with INK_TEXT_OPEN -> immediate ACTIVE (no gtrig, no gban)
        eng_off = GrammarMockEngine(tok, json_ans, grammar=1, stop_token=INK_STOP)
        _, base_off = self.start_server(eng_off, tok, inkling_template())
        code_off, reply_off = _http_request(base_off, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
        })
        self.assertEqual(code_off, 200)
        self.assertIsNotNone(eng_off.gen_calls[0]["grammar"])
        self.assertIsNone(eng_off.gen_calls[0]["gtrig"])
        self.assertIsNone(eng_off.gen_calls[0]["gban"])
        self.assertEqual(json.loads(reply_off["choices"][0]["message"]["content"]), json.loads(json_ans))

        # 3) Thinking budget wrap-up on Inkling 2 -> appends INK_END + INK_TEXT_OPEN -> Pass 2 has no gtrig/gban!
        text_open_ids = tok.encode(INK_TEXT_OPEN, parse_special=True)
        stop_ids = tok.encode(INK_STOP, parse_special=True)

        def ink_two_pass(ids, sampling, pass_idx):
            if ids[-len(text_open_ids):] == text_open_ids:
                return tok.encode(json_ans, parse_special=True) + stop_ids
            return tok.encode(f"{INK_MSG}<|content_thinking|>" + ("step " * 25) + INK_END, parse_special=True) + stop_ids

        eng_w = GrammarMockEngine(tok, "", grammar=1, stop_token=INK_STOP, multi_pass_fn=ink_two_pass)
        _, base_w = self.start_server(eng_w, tok, inkling_template())
        code_w, reply_w = _http_request(base_w, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "capital"}],
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "high",
            "reasoning_budget_tokens": 12,
            "max_tokens": 256,
        })
        self.assertEqual(code_w, 200)
        self.assertEqual(len(eng_w.gen_calls), 2)
        self.assertEqual(eng_w.gen_calls[0]["gtrig"], str(ct_id))
        self.assertEqual(eng_w.gen_calls[0]["gban"], str(ban_id))
        self.assertEqual(eng_w.gen_calls[1]["grammar"], eng_w.gen_calls[0]["grammar"])
        self.assertIsNone(eng_w.gen_calls[1]["gtrig"])
        self.assertIsNone(eng_w.gen_calls[1]["gban"])
        self.assertEqual(json.loads(reply_w["choices"][0]["message"]["content"]), json.loads(json_ans))

    def test_tools_keeps_legacy_buffered_contract_and_tool_choice_none_uses_constrained_decoding(self):
        tok = ThinkTokenizer()
        call_script = (
            "Checking.\n\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\n"
            "ls\n</parameter>\n</function>\n</tool_call>"
        )
        eng = GrammarMockEngine(tok, call_script, grammar=1)
        svc, base = self.start_server(eng, tok)

        # 1) tools + response_format -> tool_calls pass through, NO grammar sent
        code, body = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "list files"}],
            "tools": EXEC_TOOL,
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
        })
        self.assertEqual(code, 200)
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertIsNone(eng.gen_calls[-1]["grammar"])

        # 2) tools + response_format + invalid final answer -> 502 structured_output_failed
        eng.scripts = [tok.encode('{"answer":"missing count"}', parse_special=True) + eng.end_ids]
        eng.turns = 0
        code_bad, body_bad = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "done"}],
            "tools": EXEC_TOOL,
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
        })
        if structured.jsonschema_modules() is not None:
            self.assertEqual(code_bad, 502)
            self.assertEqual(body_bad["error"]["code"], "structured_output_failed")

        # 3) tools + tool_choice: "none" + response_format -> constrained decoding activates!
        eng.scripts = [tok.encode('{"answer":"ok","count":7}', parse_special=True) + eng.end_ids]
        eng.turns = 0
        code_none, raw_none = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "done"}],
            "tools": EXEC_TOOL,
            "tool_choice": "none",
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
            "stream": True,
        })
        self.assertEqual(code_none, 200)
        self.assertIsNotNone(eng.gen_calls[-1]["grammar"])
        deltas = [c["choices"][0]["delta"]["content"] for c in _parse_openai_sse(raw_none)
                  if c.get("choices") and c["choices"][0].get("delta", {}).get("content")]
        self.assertGreater(len(deltas), 5)

        # 4) Client-spoofed internal grammar keys are stripped when no response_format is requested
        code_sp, _ = _http_request(base, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            GRAMMAR_KEY: "deadbeefdeadbeef",
            GRAMMAR_TRIG_KEY: "258",
            GRAMMAR_BAN_KEY: "259",
            GRAMMAR_SPEC_KEY: ["deadbeefdeadbeef", "json_object", 0, '{"type":"object"}'],
        })
        self.assertEqual(code_sp, 200)
        self.assertIsNone(eng.gen_calls[-1]["grammar"])

    def test_responses_endpoint_streams_output_text_deltas_incrementally(self):
        tok = ThinkTokenizer()
        payload = '{"answer":"responses streaming","count":9}'
        eng = GrammarMockEngine(tok, payload, grammar=1)
        _, base = self.start_server(eng, tok)

        fmt = {"type": "json_schema", "name": "simple", "strict": True, "schema": SCHEMA_SIMPLE}
        code, raw = _http_request(base, "/v1/responses", {
            "model": "m",
            "input": "Give JSON",
            "reasoning": {"effort": "none"},
            "text": {"format": fmt},
            "stream": True,
        })
        self.assertEqual(code, 200)
        events = _parse_responses_sse(raw)
        deltas = [e["delta"] for e in events if e.get("type") == "response.output_text.delta"]
        self.assertGreater(len(deltas), 5, f"expected incremental output_text deltas, got {deltas!r}")
        self.assertEqual("".join(deltas), payload)
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertIsNotNone(eng.gen_calls[0]["grammar"])

        # max_output_tokens truncation ends cleanly as response.incomplete
        code_t, raw_t = _http_request(base, "/v1/responses", {
            "model": "m",
            "input": "Give JSON",
            "reasoning": {"effort": "none"},
            "text": {"format": fmt},
            "max_output_tokens": 10,
            "stream": True,
        })
        self.assertEqual(code_t, 200)
        tevents = _parse_responses_sse(raw_t)
        self.assertEqual(tevents[-1]["type"], "response.incomplete")
        self.assertEqual(tevents[-1]["response"]["incomplete_details"], {"reason": "max_output_tokens"})

        # tools + text.format stays buffered; tool_choice: "none" enables constrained decoding
        resp_tools = [{"type": "function", "name": "exec_command", "parameters": {"type": "object", "properties": {}}}]
        code_tl, _ = _http_request(base, "/v1/responses", {
            "model": "m",
            "input": "Give JSON",
            "reasoning": {"effort": "none"},
            "tools": resp_tools,
            "text": {"format": fmt},
        })
        self.assertEqual(code_tl, 200)
        self.assertIsNone(eng.gen_calls[-1]["grammar"])

        code_tn, _ = _http_request(base, "/v1/responses", {
            "model": "m",
            "input": "Give JSON",
            "reasoning": {"effort": "none"},
            "tools": resp_tools,
            "tool_choice": "none",
            "text": {"format": fmt},
        })
        self.assertEqual(code_tn, 200)
        self.assertIsNotNone(eng.gen_calls[-1]["grammar"])

    def test_solo_prepare_constrained_grammar_honors_queue_timeout_and_ensure_loaded(self):
        # Finding 6: solo prepare_constrained_grammar respects queue_timeout_s and calls ensure_loaded()
        tok = ThinkTokenizer()
        eng = GrammarMockEngine(tok, '{"answer":"ok","count":1}', grammar=1)
        svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])

        # 1) Holding self.fifo expires queue_timeout_s -> raises QueueWaitExpired and increments queue_timeouts
        svc.queue_timeout_s = 0.08
        svc.fifo.acquire()
        try:
            with self.assertRaises(QueueWaitExpired):
                svc.prepare_constrained_grammar(validator)
            self.assertEqual(svc.queue_timeouts, 1)
        finally:
            svc.fifo.release()

        # 2) Once fifo is acquired, ensure_loaded() is called before compiling
        with mock.patch.object(svc, "ensure_loaded", wraps=svc.ensure_loaded) as ensure_spy:
            spec = svc.prepare_constrained_grammar(validator)
            self.assertIsNotNone(spec)
            ensure_spy.assert_called_once()

    def test_service_run_fails_closed_when_constrained_spec_cannot_be_enforced(self):
        # Fix 1: once constrained_spec is committed (structured_chunks skipped), Service._run() MUST fail closed
        # with EngineDied instead of silently streaming unconstrained non-JSON text as HTTP 200.
        tok = ThinkTokenizer()
        eng = GrammarMockEngine(tok, "NOT VALID JSON AT ALL", grammar=1)
        svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        spec = svc.prepare_constrained_grammar(validator)
        self.assertIsNotNone(spec)
        ids = tok.encode("hi", parse_special=True)

        # (a) Engine loses grammar capability between preflight and Service.run() -> EngineDied, 0 gen calls
        eng.info["grammar"] = 0
        with self.assertRaises(EngineDied):
            list(svc.run(ids, False, None, 64, {GRAMMAR_SPEC_KEY: spec}, threading.Event()))
        self.assertEqual(len(eng.gen_calls), 0)

        # HTTP /v1/chat/completions: simulate capability loss right after prepare_constrained_grammar() commits
        eng.info["grammar"] = 1
        eng_http = GrammarMockEngine(tok, "NOT VALID JSON AT ALL", grammar=1)
        svc_http, base = self.start_server(eng_http, tok)
        orig_prep = svc_http.prepare_constrained_grammar

        def _prep_then_downgrade(*args, **kwargs):
            res = orig_prep(*args, **kwargs)
            eng_http.info["grammar"] = 0
            return res

        with mock.patch.object(svc_http, "prepare_constrained_grammar", side_effect=_prep_then_downgrade):
            code, raw = _http_request(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Give JSON"}],
                "response_format": FORMAT_SIMPLE,
                "reasoning_effort": "none",
                "stream": False,
            })
        self.assertEqual(code, 503)
        self.assertEqual(len(eng_http.gen_calls), 0)

        # (b) _compute_grammar_trigger() returning "UNSUPPORTED" inside Service._run() -> EngineDied, 0 gen calls
        eng.info["grammar"] = 1
        with mock.patch.object(svc, "_compute_grammar_trigger", return_value="UNSUPPORTED"):
            with self.assertRaises(EngineDied):
                list(svc.run(ids, True, None, 64, {GRAMMAR_SPEC_KEY: spec}, threading.Event()))
        self.assertEqual(len(eng.gen_calls), 0)

        # (c) Malformed/non-4-tuple value in GRAMMAR_SPEC_KEY still degrades to grammar_spec = None cleanly
        events = list(svc.run(ids, False, None, 64, {GRAMMAR_SPEC_KEY: "not-a-4-tuple"}, threading.Event()))
        self.assertTrue(any(k == "done" for k, _ in events))
        self.assertIsNone(eng.gen_calls[-1]["grammar"])


# ---------------------------------------------------------------------------------------------- 4. ReplicaEngine
class ReplicaConstrainedDecodingTests(unittest.TestCase):
    def test_replica_info_and_per_replica_compilation(self):
        tok = ThinkTokenizer()
        r0 = GrammarMockEngine(tok, '{"answer":"r0","count":0}', grammar=1)
        r1 = GrammarMockEngine(tok, '{"answer":"r1","count":1}', grammar=1)
        rep = ReplicaEngine([r0, r1])
        self.assertEqual(rep.info.get("grammar"), 1)

        svc = Service(rep, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertTrue(svc.supports_constrained_decoding())
        self.assertTrue(svc.v1_status()["structured_output"]["constrained_decoding"])

        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        spec = svc.prepare_constrained_grammar(validator)
        self.assertIsNotNone(spec)
        self.assertEqual(len(r0.gcomp_calls), 1)
        self.assertEqual(len(r1.gcomp_calls), 0)

        # Two sequential requests with different prompts spread across replica 0 and replica 1;
        # replica 1 automatically compiles the grammar before generating!
        ids1 = tok.encode("first prompt", parse_special=True)
        ids2 = tok.encode("second prompt", parse_special=True)
        sampling = {GRAMMAR_KEY: spec[0], GRAMMAR_SPEC_KEY: spec}
        list(rep.generate(ids1, 64, sampling, threading.Event()))
        list(rep.generate(ids2, 64, sampling, threading.Event()))
        self.assertEqual(len(r0.gen_calls) + len(r1.gen_calls), 2)
        self.assertEqual(len(r1.gcomp_calls), 1)
        self.assertEqual(len(r1.gstop_calls), 1)

        # If one alive replica lacks grammar=1, ReplicaEngine.info reflects grammar=0
        r1.info["grammar"] = 0
        self.assertEqual(rep.info.get("grammar"), 0)
        self.assertFalse(svc.supports_constrained_decoding())

    def test_replica_compile_skips_busy_replica0_uses_warm_cache_and_honors_cancel(self):
        # Finding 4: ReplicaEngine.compile_grammar never stalls on busy Replica 0 for warm hits or idle Replica 1
        tok = ThinkTokenizer()
        r0 = GrammarMockEngine(tok, '{"answer":"r0","count":0}', grammar=1)
        r1 = GrammarMockEngine(tok, '{"answer":"r1","count":1}', grammar=1)
        rep = ReplicaEngine([r0, r1])
        _, v1 = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        stops = {256, 257}

        # Pre-warm schema 1 on Replica 0
        ok, _, _ = rep.compile_grammar(v1.grammar_gid, v1.grammar_kind, v1.grammar_strict, v1.grammar_schema_json, stop_ids=stops)
        self.assertTrue(ok)
        self.assertEqual(len(r0.gcomp_calls), 1)

        # Hold Replica 0's run_lock (simulating a long request on Replica 0)
        rep.run_locks[0].acquire()
        try:
            # 1) Warm cache hit returns immediately without blocking on Replica 0
            t0 = time.monotonic()
            ok_warm, err_warm, ms_warm = rep.compile_grammar(
                v1.grammar_gid, v1.grammar_kind, v1.grammar_strict, v1.grammar_schema_json, stop_ids=stops,
            )
            self.assertTrue(ok_warm, err_warm)
            self.assertEqual(ms_warm, 0.0)
            self.assertLess(time.monotonic() - t0, 1.0)

            # 2) Cold compile for a new schema picks idle Replica 1 instead of stalling on Replica 0
            _, v2 = structured.prepare_format({"type": "json_object"}, [{"role": "user", "content": "hi"}])
            ok_cold, err_cold, _ = rep.compile_grammar(
                v2.grammar_gid, v2.grammar_kind, v2.grammar_strict, v2.grammar_schema_json, stop_ids=stops,
            )
            self.assertTrue(ok_cold, err_cold)
            self.assertEqual(len(r1.gcomp_calls), 1)
            self.assertEqual(len(r0.gcomp_calls), 1)

            # 3) If ALL replicas are busy, cancelling while waiting raises ClientGone
            rep.run_locks[1].acquire()
            try:
                cancel = threading.Event()
                threading.Timer(0.1, cancel.set).start()
                _, v3 = structured.prepare_format(
                    {"type": "json_schema", "json_schema": {"name": "s3", "schema": {"type": "object", "properties": {"z": {"type": "integer"}}}}},
                    [{"role": "user", "content": "hi"}],
                )
                with self.assertRaises(ClientGone):
                    rep.compile_grammar(
                        v3.grammar_gid, v3.grammar_kind, v3.grammar_strict, v3.grammar_schema_json,
                        stop_ids=stops, cancel=cancel,
                    )
            finally:
                rep.run_locks[1].release()
        finally:
            rep.run_locks[0].release()

    def test_replica_non_grammar_child_or_compile_failure_raises_engine_died_not_400(self):
        # Finding 7: routing a constrained request to a replica without grammar=1 or failing compile raises EngineDied (503)
        tok = ThinkTokenizer()
        r0 = GrammarMockEngine(tok, '{"answer":"r0","count":0}', grammar=1)
        r1 = GrammarMockEngine(tok, '{"answer":"r1","count":1}', grammar=1)
        rep = ReplicaEngine([r0, r1])
        _, v = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        spec = (v.grammar_gid, v.grammar_kind, v.grammar_strict, v.grammar_schema_json)
        sampling = {GRAMMAR_KEY: v.grammar_gid, GRAMMAR_SPEC_KEY: spec}

        # Case A: routed child lacks grammar=1 -> raises EngineDied and never calls child.generate()
        r0.info["grammar"] = 0
        r1.info["grammar"] = 0
        with self.assertRaises(EngineDied):
            list(rep.generate(tok.encode("hi", parse_special=True), 32, sampling, threading.Event()))
        self.assertEqual(len(r0.gen_calls), 0)
        self.assertEqual(len(r1.gen_calls), 0)

        # Case B: child has grammar=1 but compile_grammar fails at runtime -> raises EngineDied (not ValueError)
        r0.info["grammar"] = 1
        r1.info["grammar"] = 1
        r0.fail_reason = "oom"
        r1.fail_reason = "oom"
        with self.assertRaises(EngineDied):
            list(rep.generate(tok.encode("hi", parse_special=True), 32, sampling, threading.Event()))
        self.assertEqual(len(r0.gen_calls), 0)
        self.assertEqual(len(r1.gen_calls), 0)

        # Verify HTTP /v1/chat/completions maps runtime EngineDied to 503 (never 400)
        r0.fail_reason = None
        r1.fail_reason = "runtime compile failure"
        svc = Service(rep, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        # Preflight succeeds on idle r0; then force routing to r1 where compile fails -> HTTP 503
        with mock.patch.object(rep, "route", return_value=1):
            code, body = _http_request(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": FORMAT_SIMPLE,
                "reasoning_effort": "none",
            })
        self.assertEqual(code, 503, body)


# ---------------------------------------------------------------------------------------------- 5. StrataEngine subprocess IPC
class StrataEngineSubprocessProtocolTests(unittest.TestCase):
    def _write_fake_engine(self, tmpdir: Path) -> Path:
        script = tmpdir / "fake_engine.py"
        script.write_text(FAKE_GRAMMAR_ENGINE, encoding="utf-8")
        return script

    def _start_engine(self, script: Path, log_file: Path, *, batch: int = 0,
                      miss_once: Path | None = None, step: float = 0.0, reply: str = '{"ok":true}',
                      extra_args: list[str] | None = None) -> StrataEngine:
        import serve.server as server
        args = ["--log", str(log_file), "--reply", reply]
        if batch:
            args += ["--batch", str(batch)]
        if miss_once is not None:
            args += ["--miss-once", str(miss_once)]
        if step:
            args += ["--step", str(step)]
        if extra_args:
            args += list(extra_args)
        patcher = mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: _REAL_POPEN([sys.executable, str(script), *cmd[1:]], **kw),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        eng = StrataEngine("strata-poly", args)
        self.addCleanup(eng.close)
        return eng

    def test_solo_wire_protocol_gstop_gcomp_utf8_cache_restart_and_grammar_miss_retry(self):
        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "wire.log"
            miss_file = tmp / "miss.txt"
            eng = self._start_engine(script, log_file, miss_once=miss_file, reply='{"temp":"20℃"}')
            self.assertEqual(eng.info.get("grammar"), 1)

            # UTF-8 schema (multi-byte char verifies byte_len != char_len!)
            schema = {"type": "object", "properties": {"temp": {"type": "string", "description": "温度℃"}}}
            schema_json = json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            self.assertGreater(len(schema_json.encode("utf-8")), len(schema_json))
            gid = hashlib.sha256(f"json_schema:1:{schema_json}".encode("utf-8")).hexdigest()[:16]

            # 1) Cold compile sends GSTOP once + GCOMP once
            ok, err, ms = eng.compile_grammar(gid, "json_schema", True, schema_json, stop_ids={257, 256})
            self.assertTrue(ok, err)
            self.assertIsNone(err)
            self.assertGreater(ms, 0.0)

            # 2) Second compile is a local cache hit (no extra GSTOP / GCOMP on the wire)
            ok2, err2, ms2 = eng.compile_grammar(gid, "json_schema", True, schema_json, stop_ids={257, 256})
            self.assertTrue(ok2)
            self.assertEqual(ms2, 0.0)
            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual([ln for ln in lines if ln.startswith("GSTOP ")], ["GSTOP 256,257"])
            self.assertEqual(len([ln for ln in lines if ln.startswith("GCOMP ")]), 1)
            self.assertIn(f" {len(schema_json.encode('utf-8'))} {schema_json}", lines[1])

            # 3) GCOMP_ERR returns (False, reason, 0.0) without caching
            bad_schema = '{"type":"object","patternProperties":{"^a":{"type":"string"}}}'
            bad_gid = hashlib.sha256(f"json_schema:1:{bad_schema}".encode("utf-8")).hexdigest()[:16]
            ok_bad, reason_bad, _ = eng.compile_grammar(bad_gid, "json_schema", True, bad_schema)
            self.assertFalse(ok_bad)
            self.assertIn("patternProperties", reason_bad or "")

            # 4) ERR grammar_miss on GEN triggers transparent local eviction + re-GCOMP + single GEN retry!
            miss_file.write_text(gid, encoding="utf-8")
            spec = (gid, "json_schema", True, schema_json)
            sampling = {GRAMMAR_KEY: gid, GRAMMAR_TRIG_KEY: "258", GRAMMAR_SPEC_KEY: spec}
            out = [t for t in eng.generate([65, 66], 64, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(out[:-1]).decode("utf-8"), '{"temp":"20℃"}')
            self.assertEqual(out[-1], 257)
            lines_after = log_file.read_text(encoding="utf-8").splitlines()
            gen_lines = [ln for ln in lines_after if ln.startswith("GEN ")]
            self.assertEqual(len(gen_lines), 2)
            self.assertEqual(gen_lines[0], f"GEN grammar={gid} gtrig=258 gban=None")
            self.assertEqual(len([ln for ln in lines_after if ln.startswith(f"GCOMP {gid} ")]), 2)

            # 5) Engine restart bumps gen -> invalidates _gstop_gen & _compiled_grammars, re-sends both!
            gen_before = eng.gen
            eng.restart()
            self.assertGreater(eng.gen, gen_before)
            miss_file.write_text("", encoding="utf-8")
            out2 = [t for t in eng.generate([65, 66], 64, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(out2[:-1]).decode("utf-8"), '{"temp":"20℃"}')
            lines_restart = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len([ln for ln in lines_restart if ln.startswith("GSTOP ")]), 2)
            self.assertEqual(len([ln for ln in lines_restart if ln.startswith(f"GCOMP {gid} ")]), 3)

            # 6) Local LRU cache is bounded at 64 entries
            for i in range(70):
                s_i = json.dumps({"type": "object", "properties": {f"k{i}": {"type": "integer"}}}, separators=(",", ":"))
                g_i = hashlib.sha256(f"json_schema:0:{s_i}".encode("utf-8")).hexdigest()[:16]
                ok_i, err_i, _ = eng.compile_grammar(g_i, "json_schema", False, s_i)
                self.assertTrue(ok_i, err_i)
            self.assertLessEqual(len(eng._compiled_grammars), 64)

    def test_parallel_batch_slots_bgen_and_grammar_miss_retry(self):
        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "batch_wire.log"
            miss_file = tmp / "miss.txt"
            eng = self._start_engine(script, log_file, batch=2, miss_once=miss_file, step=0.01,
                                     reply='{"slot":"parallel"}')
            self.assertEqual(eng.batch, 2)
            self.assertEqual(eng.info.get("grammar"), 1)

            schema_json = '{"type":"object"}'
            gid = hashlib.sha256(f"json_object:0:{schema_json}".encode("utf-8")).hexdigest()[:16]
            ok, err, _ = eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={257})
            self.assertTrue(ok, err)

            # 1) BGEN ERR grammar_miss recovers transparently
            miss_file.write_text(gid, encoding="utf-8")
            spec = (gid, "json_object", False, schema_json)
            sampling = {GRAMMAR_KEY: gid, GRAMMAR_SPEC_KEY: spec}
            out = [t for t in eng.generate([65, 66], 64, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(out[:-1]).decode("utf-8"), '{"slot":"parallel"}')
            self.assertEqual(out[-1], 257)
            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len([ln for ln in lines if ln.startswith("BGEN ")]), 2)
            self.assertEqual(len([ln for ln in lines if ln.startswith(f"GCOMP {gid} ")]), 2)

            # 2) Two concurrent constrained requests run in parallel via BGEN on slots 0 and 1
            miss_file.write_text("", encoding="utf-8")
            results = [None, None]
            errors = []

            def worker(idx):
                try:
                    toks = [t for t in eng.generate([65 + idx, 66], 64, sampling, threading.Event()) if t is not None]
                    results[idx] = bytes(toks[:-1]).decode("utf-8")
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t0 = threading.Thread(target=worker, args=(0,))
            t1 = threading.Thread(target=worker, args=(1,))
            t0.start()
            t1.start()
            t0.join(timeout=15)
            t1.join(timeout=15)
            self.assertEqual(errors, [])
            self.assertEqual(results, ['{"slot":"parallel"}', '{"slot":"parallel"}'])

    def test_stop_ids_change_same_gen_resyncs_gstop_and_invalidates_grammar_cache(self):
        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "stops_wire.log"
            eng = self._start_engine(script, log_file, reply='{"ok":true}')
            gen0 = eng.gen

            schema_json = '{"type":"object"}'
            gid = hashlib.sha256(f"json_object:0:{schema_json}".encode("utf-8")).hexdigest()[:16]

            # Initial sync + compile with stop_ids={256, 257}
            ok1, err1, ms1 = eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={257, 256})
            self.assertTrue(ok1, err1)
            self.assertGreater(ms1, 0.0)
            self.assertTrue(eng.is_grammar_compiled(gid, stop_ids={256, 257}))
            self.assertEqual(eng._gstop_gen, gen0)
            self.assertEqual(eng._gstop_ids, (256, 257))

            # Same stop_ids -> cache hit (no new GSTOP or GCOMP)
            ok2, _, ms2 = eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={256, 257})
            self.assertTrue(ok2)
            self.assertEqual(ms2, 0.0)

            # Different stop_ids on the SAME engine generation -> is_grammar_compiled is False,
            # sync_grammar_stops sends a new GSTOP, clears _compiled_grammars, and forces GCOMP!
            self.assertFalse(eng.is_grammar_compiled(gid, stop_ids={256, 257, 258}))
            self.assertTrue(eng.sync_grammar_stops({258, 256, 257}))
            self.assertEqual(eng.gen, gen0)
            self.assertEqual(eng._gstop_ids, (256, 257, 258))
            self.assertEqual(len(eng._compiled_grammars), 0)
            self.assertFalse(eng.is_grammar_compiled(gid, stop_ids={256, 257, 258}))

            ok3, err3, ms3 = eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={256, 257, 258})
            self.assertTrue(ok3, err3)
            self.assertGreater(ms3, 0.0)
            self.assertTrue(eng.is_grammar_compiled(gid, stop_ids={256, 257, 258}))

            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual([ln for ln in lines if ln.startswith("GSTOP ")], ["GSTOP 256,257", "GSTOP 256,257,258"])
            self.assertEqual(len([ln for ln in lines if ln.startswith(f"GCOMP {gid} ")]), 2)

    def test_oversized_schema_rejected_before_stdin_and_degrades_to_prompt_and_validate(self):
        # Finding 1: schema > 512 KiB is rejected in Python before touching stdin and never kills the engine
        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "oversize_wire.log"
            eng = self._start_engine(script, log_file, reply='{"ok":true}')
            huge_schema = '{"type":"object","description":"' + ("x" * (512 * 1024 + 64)) + '"}'
            gid = hashlib.sha256(f"json_schema:1:{huge_schema}".encode("utf-8")).hexdigest()[:16]
            ok, reason, ms = eng.compile_grammar(gid, "json_schema", True, huge_schema, stop_ids={257})
            self.assertFalse(ok)
            self.assertIn("512 KiB", reason or "")
            self.assertEqual(ms, 0.0)
            self.assertTrue(eng.alive())
            self.assertEqual(log_file.read_text(encoding="utf-8"), "")

            # Engine stays healthy and serves normal schemas right afterwards
            small = '{"type":"object"}'
            sgid = hashlib.sha256(f"json_object:0:{small}".encode("utf-8")).hexdigest()[:16]
            ok2, err2, _ = eng.compile_grammar(sgid, "json_object", False, small, stop_ids={257})
            self.assertTrue(ok2, err2)

    def test_gstop_and_gcomp_timeout_kills_desynced_engine_via_silent(self):
        # Finding 5: timeout on GSTOP or GCOMP kills the engine process via _silent() -> EngineSilent (EngineDied)
        for flag, mode in (("--hang-gstop", "gstop"), ("--hang-gcomp", "gcomp")):
            with self.subTest(mode=mode), _fake_engine_dir(self) as d:
                tmp = Path(d)
                script = self._write_fake_engine(tmp)
                log_file = tmp / f"{mode}.log"
                eng = self._start_engine(script, log_file, extra_args=[flag])
                proc = eng.proc
                schema_json = '{"type":"object"}'
                gid = hashlib.sha256(f"json_object:0:{schema_json}".encode("utf-8")).hexdigest()[:16]
                with self.assertRaises(EngineSilent):
                    if mode == "gstop":
                        eng.sync_grammar_stops({257}, timeout=0.2)
                    else:
                        eng.compile_grammar(gid, "json_object", False, schema_json, stop_ids={257}, timeout=0.2)
                self.assertTrue(eng.ended)
                self.assertFalse(eng.alive())
                self.assertIsNotNone(proc.poll())

    def test_cancel_and_deadline_during_grammar_reply_retire_pipe(self):
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        for command in ("GSTOP", "GCOMP"):
            for abort in ("cancel", "deadline"):
                with self.subTest(command=command, abort=abort), _fake_engine_dir(self) as d:
                    tmp = Path(d)
                    log = tmp / "grammar.log"
                    eng = self._start_engine(self._write_fake_engine(tmp), log, batch=2,
                                             extra_args=["--hang-" + command.lower()])
                    proc = eng.proc
                    svc = Service(eng, ThinkTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
                    if command == "GCOMP":
                        self.assertTrue(eng.sync_grammar_stops(svc.stop_ids))
                    cancel = threading.Event()
                    svc.queue_timeout_s = 0.3 if abort == "deadline" else 2.0
                    read = eng.lines.get

                    def while_waiting(*, timeout):
                        self.assertLessEqual(timeout, 0.1)
                        if abort == "cancel":
                            cancel.set()  # First poll, after the write and before the reply.
                        return read(timeout=timeout)

                    with mock.patch.object(eng.lines, "get", side_effect=while_waiting) as poll, \
                            mock.patch.object(eng, "_send", wraps=eng._send) as send:
                        with self.assertRaises(ClientGone if abort == "cancel" else QueueWaitExpired):
                            svc.prepare_constrained_grammar(validator, cancel=cancel)
                        self.assertTrue(poll.called)
                        send.assert_any_call("STOP", proc0=proc)
                    self.assertIn(command + " ", log.read_text(encoding="utf-8"))
                    self.assertFalse(eng.alive())
                    self.assertIsNotNone(proc.poll())
                    self.assertFalse(eng.ctl.locked())
                    self.assertFalse(svc.pin_preempt.is_set())
                    self.assertEqual(svc.real_requests_pending, 0)
                    self.assertFalse(eng.is_grammar_compiled(validator.grammar_gid))

    def test_exclusive_control_busy_and_runtime_compile_failure_raise_503_errors(self):
        # Finding 7: ctl contention during grammar IPC raises GpuBusy (503), runtime compile failure raises EngineDied (503)
        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "err503.log"
            eng = self._start_engine(script, log_file, batch=2, reply='{"ok":true}')
            eng.CONTROL_WAIT_S = 0.05
            eng.ctl.acquire()
            try:
                with self.assertRaises(GpuBusy) as ctx:
                    eng.sync_grammar_stops({257})
                self.assertEqual(ctx.exception.retry_after, 5)
            finally:
                eng.ctl.release()

            # Runtime compile_grammar failure inside generate() raises EngineDied (503), not ValueError (400)
            bad_schema = '{"type":"object","patternProperties":{"^a":{"type":"string"}}}'
            bad_gid = hashlib.sha256(f"json_schema:1:{bad_schema}".encode("utf-8")).hexdigest()[:16]
            bad_spec = (bad_gid, "json_schema", True, bad_schema)
            with self.assertRaises(EngineDied):
                list(eng.generate([65, 66], 16, {GRAMMAR_KEY: bad_gid, GRAMMAR_SPEC_KEY: bad_spec}, threading.Event()))

    def test_single_exclusive_control_for_gstop_and_gcomp_across_restart(self):
        # Fix 2: cold compile_grammar acquires _exclusive_control ONCE for both GSTOP and GCOMP, and if
        # the engine restarts right before compile_grammar acquires ctl, GSTOP+GCOMP run atomically on the new gen.
        import contextlib

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "atomic_ctl.log"
            eng = self._start_engine(script, log_file, batch=2, reply='{"ok":true}')

            ctl_entries = 0
            orig_excl = eng._exclusive_control

            @contextlib.contextmanager
            def _counting_excl(*args, **kwargs):
                nonlocal ctl_entries
                with orig_excl(*args, **kwargs):
                    ctl_entries += 1
                    yield

            eng._exclusive_control = _counting_excl

            s1 = '{"type":"object","properties":{"a":{"type":"integer"}}}'
            g1 = hashlib.sha256(f"json_schema:1:{s1}".encode("utf-8")).hexdigest()[:16]
            s2 = '{"type":"object","properties":{"b":{"type":"string"}}}'
            g2 = hashlib.sha256(f"json_schema:1:{s2}".encode("utf-8")).hexdigest()[:16]

            # 1) Cold compile with stop_ids acquires _exclusive_control ONCE for GSTOP + GCOMP
            ok1, err1, ms1 = eng.compile_grammar(g1, "json_schema", True, s1, stop_ids={257, 256})
            self.assertTrue(ok1, err1)
            self.assertGreater(ms1, 0.0)
            self.assertEqual(ctl_entries, 1)

            # 2) Changing stop_ids directly via compile_grammar acquires _exclusive_control ONCE for GSTOP + GCOMP
            ok2, err2, ms2 = eng.compile_grammar(g1, "json_schema", True, s1, stop_ids={256, 257, 258})
            self.assertTrue(ok2, err2)
            self.assertGreater(ms2, 0.0)
            self.assertEqual(ctl_entries, 2)

            # 3) Hold ctl while a second thread enters compile_grammar(g2), restart engine while ctl is held,
            # then release ctl -> thread acquires ctl ONCE and atomically sends GSTOP + GCOMP on the new gen!
            gen_before = eng.gen
            eng.ctl.acquire()
            res_box: list = []
            err_box: list = []

            def _waiter():
                try:
                    res_box.append(eng.compile_grammar(g2, "json_schema", True, s2, stop_ids={256, 257, 258}))
                except BaseException as exc:  # noqa: BLE001
                    err_box.append(exc)

            th = threading.Thread(target=_waiter)
            th.start()
            time.sleep(0.05)
            eng.restart()
            self.assertGreater(eng.gen, gen_before)
            eng.ctl.release()
            th.join(timeout=15)

            self.assertEqual(err_box, [])
            self.assertEqual(len(res_box), 1)
            self.assertTrue(res_box[0][0], res_box[0][1])
            self.assertEqual(ctl_entries, 3)
            self.assertEqual(eng._gstop_gen, eng.gen)
            self.assertEqual(eng._gstop_ids, (256, 257, 258))
            lines = log_file.read_text(encoding="utf-8").splitlines()
            # Exactly 3 GSTOPs (initial, stop-ID change, post-restart) and 3 GCOMPs in strict GSTOP->GCOMP pairs
            self.assertEqual([ln for ln in lines if ln.startswith("GSTOP ")],
                             ["GSTOP 256,257", "GSTOP 256,257,258", "GSTOP 256,257,258"])
            gstop_idx = [i for i, ln in enumerate(lines) if ln.startswith("GSTOP ")]
            gcomp_idx = [i for i, ln in enumerate(lines) if ln.startswith("GCOMP ")]
            self.assertEqual(len(gcomp_idx), 3)
            self.assertTrue(all(gs + 1 == gc for gs, gc in zip(gstop_idx, gcomp_idx)), lines)

    def test_batch_and_replica_compile_grammar_honor_cancel_and_queue_timeout(self):
        # Fix 2: --batch StrataEngine and ReplicaEngine forwarding to a batched child honor cancel (ClientGone)
        # and queue_timeout_s (QueueWaitExpired) while ctl is held by a long prefill.
        tok = ThinkTokenizer()
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "cancel_timeout.log"
            eng = self._start_engine(script, log_file, batch=2, reply='{"ok":true}')
            eng.CONTROL_WAIT_S = 30.0  # must NOT wait 30s when cancel or queue_timeout_s fires!

            eng.ctl.acquire()
            try:
                # 1) Batched StrataEngine: cancel fires while waiting on ctl -> ClientGone promptly
                ev = threading.Event()
                threading.Timer(0.08, ev.set).start()
                t0 = time.monotonic()
                with self.assertRaises(ClientGone):
                    eng.compile_grammar(validator.grammar_gid, validator.grammar_kind,
                                        validator.grammar_strict, validator.grammar_schema_json,
                                        stop_ids={257}, cancel=ev)
                self.assertLess(time.monotonic() - t0, 2.0)
                self.assertTrue(eng.ctl.locked())

                # 2) Batched StrataEngine via Service.prepare_constrained_grammar: honors queue_timeout_s
                svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
                svc.queue_timeout_s = 0.12
                t0 = time.monotonic()
                with self.assertRaises(QueueWaitExpired):
                    svc.prepare_constrained_grammar(validator)
                self.assertLess(time.monotonic() - t0, 2.0)
                self.assertEqual(svc.queue_timeouts, 1)
                self.assertTrue(eng.ctl.locked())

                # 3) ReplicaEngine wrapping two batched children: forwards cancel and deadline to child compile_grammar
                log_file2 = tmp / "cancel_timeout_r1.log"
                eng2 = self._start_engine(script, log_file2, batch=2, reply='{"ok":true}')
                eng2.CONTROL_WAIT_S = 30.0
                eng2.ctl.acquire()
                try:
                    rep = ReplicaEngine([eng, eng2])
                    ev2 = threading.Event()
                    threading.Timer(0.08, ev2.set).start()
                    t0 = time.monotonic()
                    with self.assertRaises(ClientGone):
                        rep.compile_grammar(validator.grammar_gid, validator.grammar_kind,
                                            validator.grammar_strict, validator.grammar_schema_json,
                                            stop_ids={257}, cancel=ev2)
                    self.assertLess(time.monotonic() - t0, 2.0)

                    svc_rep = Service(rep, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
                    svc_rep.queue_timeout_s = 0.12
                    t0 = time.monotonic()
                    with self.assertRaises(QueueWaitExpired):
                        svc_rep.prepare_constrained_grammar(validator)
                    self.assertLess(time.monotonic() - t0, 2.0)
                    self.assertEqual(svc_rep.queue_timeouts, 1)
                finally:
                    eng2.ctl.release()
            finally:
                eng.ctl.release()

        # 4) Solo ReplicaEngine with all run_locks held also honors queue_timeout_s (QueueWaitExpired)
        r0 = GrammarMockEngine(tok, '{"answer":"r0","count":0}', grammar=1)
        r1 = GrammarMockEngine(tok, '{"answer":"r1","count":1}', grammar=1)
        rep_solo = ReplicaEngine([r0, r1])
        svc_solo = Service(rep_solo, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        svc_solo.queue_timeout_s = 0.12
        rep_solo.run_locks[0].acquire()
        rep_solo.run_locks[1].acquire()
        try:
            t0 = time.monotonic()
            with self.assertRaises(QueueWaitExpired):
                svc_solo.prepare_constrained_grammar(validator)
            self.assertLess(time.monotonic() - t0, 2.0)
            self.assertEqual(svc_solo.queue_timeouts, 1)
        finally:
            rep_solo.run_locks[1].release()
            rep_solo.run_locks[0].release()


class _PreemptableGrammarEngine(GrammarMockEngine):
    """GrammarMockEngine supporting `prefill_only=True` polling `cancel` and optional batch `ctl` locking."""

    def __init__(self, tok, *, batch: int = 0, prefill_wait_s: float = 5.0):
        super().__init__(tok, '{"answer":"ok","count":1}', grammar=1)
        self.batch = batch
        self.prefill_wait_s = prefill_wait_s
        self.prefill_started = threading.Event()
        self.prefill_cancelled = threading.Event()
        if batch:
            self.ctl = threading.Lock()
            self._ctl_held = False
            self.slot_cv = threading.Condition()
            self.slot_busy = [False] * batch
        else:
            self.ctl = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        if prefill_only:
            if self.prefill_cancelled.is_set():
                self.last = {"generated": 0, "prompt_read": len(ids), "finish": "stop"}
                return
            self.prefill_started.set()
            deadline = time.monotonic() + self.prefill_wait_s
            while time.monotonic() < deadline:
                if cancel is not None and cancel.is_set():
                    self.prefill_cancelled.set()
                    return
                time.sleep(0.005)
            self.last = {"generated": 0, "prompt_tokens": len(ids), "reused": 0, "prompt_ms": 10.0, "finish": "stop"}
            return
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)

    def compile_grammar(self, gid: str, kind: str, strict: bool | int, schema_json: str, stop_ids=None):
        if self.ctl is not None:
            if not self.ctl.acquire(timeout=3.0):
                raise TimeoutError("compile_grammar blocked on ctl held by pin_prefix")
            try:
                return super().compile_grammar(gid, kind, strict, schema_json, stop_ids=stop_ids)
            finally:
                self.ctl.release()
        return super().compile_grammar(gid, kind, strict, schema_json, stop_ids=stop_ids)


class GrammarPinPreemptionTests(unittest.TestCase):
    """Cold grammar compilation preempts background `strata_pin` warm-ups without deadlock or refcount leaks."""

    def _run_preempt_case(self, *, batch: int, resident: str):
        tok = ThinkTokenizer()
        eng = _PreemptableGrammarEngine(tok, batch=batch)
        svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        svc.pin_dir = "mock"  # No filesystem pins in these tests.
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])

        pin_out: dict = {}
        compile_out: dict = {}

        def run_pin():
            try:
                with mock.patch.object(svc, "_send_pin_cur", return_value={"tokens": 4}):
                    pin_out["res"] = svc.pin_prefix("room-warm", [11, 22, 33, 44], resident=resident)
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                pin_out["err"] = exc

        def run_compile():
            try:
                compile_out["spec"] = svc.prepare_constrained_grammar(validator)
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                compile_out["err"] = exc

        t_pin = threading.Thread(target=run_pin, daemon=True)
        t_pin.start()
        self.assertTrue(eng.prefill_started.wait(timeout=3.0), "pin_prefix did not enter prefill_only generate")
        self.assertTrue(svc.fifo.locked())
        if batch:
            self.assertTrue(eng.ctl.locked())

        t_comp = threading.Thread(target=run_compile, daemon=True)
        t_comp.start()
        t_comp.join(timeout=5.0)
        t_pin.join(timeout=5.0)

        self.assertFalse(t_comp.is_alive(), "cold grammar compile hung behind pin_prefix warm-up")
        self.assertFalse(t_pin.is_alive(), "pin_prefix warm-up did not yield to cold grammar compile")
        self.assertNotIn("err", compile_out)
        self.assertNotIn("err", pin_out)
        self.assertTrue(eng.prefill_cancelled.is_set())
        self.assertEqual(pin_out["res"]["resident"], "ram" if resident == "ram" else "disk")
        self.assertEqual(pin_out["res"]["status"], "pinned")
        self.assertEqual(pin_out["res"]["preempted"], 1)
        self.assertIsNotNone(compile_out["spec"])
        self.assertEqual(len(eng.gcomp_calls), 1)
        self.assertEqual(svc.real_requests_pending, 0)
        self.assertFalse(svc.pin_preempt.is_set())
        self.assertFalse(svc.fifo.locked())
        if batch:
            self.assertFalse(eng.ctl.locked())

    def test_cold_grammar_compile_preempts_pin_warmup(self):
        for batch in (0, 2):
            for resident in ("ram", "disk", "spill"):
                with self.subTest(batch=batch, resident=resident):
                    self._run_preempt_case(batch=batch, resident=resident)

    def test_compile_grammar_preempt_cancel_exception_rollback_and_refcounting(self):
        tok = ThinkTokenizer()
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])

        for batch in (0, 2):
            with self.subTest(batch=batch):
                eng = _PreemptableGrammarEngine(tok, batch=batch)
                svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
                svc.pin_dir = "mock"  # No filesystem pins in these tests.

                # 1) Already-cancelled cancel raises ClientGone without setting pin_preempt
                cancel = threading.Event()
                cancel.set()
                with mock.patch.object(svc.pin_preempt, "set", wraps=svc.pin_preempt.set) as set_spy:
                    with self.assertRaises(ClientGone):
                        svc.prepare_constrained_grammar(validator, cancel=cancel)
                set_spy.assert_not_called()
                self.assertEqual(svc.real_requests_pending, 0)
                self.assertFalse(svc.pin_preempt.is_set())
                self.assertEqual(eng.gcomp_calls, [])

                # 2) Exception rollback on QueueWaitExpired and RuntimeError
                if batch == 0:
                    before_timeouts = svc.queue_timeouts
                    svc.queue_timeout_s = 0.05
                    svc.fifo.acquire()
                    try:
                        with mock.patch.object(svc.pin_preempt, "set", wraps=svc.pin_preempt.set) as wait_set_spy:
                            with self.assertRaises(QueueWaitExpired):
                                svc.prepare_constrained_grammar(validator)
                        wait_set_spy.assert_called_once()
                    finally:
                        svc.fifo.release()
                        svc.queue_timeout_s = None
                    self.assertEqual(svc.real_requests_pending, 0)
                    self.assertFalse(svc.pin_preempt.is_set())
                    self.assertEqual(svc.queue_timeouts, before_timeouts + 1)
                    compile_exc_cases = ((RuntimeError, 0),)
                else:
                    compile_exc_cases = ((QueueWaitExpired, 1), (RuntimeError, 0))

                for exc_cls, expect_timeout_delta in compile_exc_cases:
                    before_timeouts = svc.queue_timeouts
                    seen: dict = {}

                    def _boom(*args, _exc_cls=exc_cls, _seen=seen, **kwargs):
                        _seen["pending"] = svc.real_requests_pending
                        _seen["preempt"] = svc.pin_preempt.is_set()
                        raise _exc_cls("compile failure")

                    with mock.patch.object(eng, "compile_grammar", side_effect=_boom):
                        with self.assertRaises(exc_cls):
                            svc.prepare_constrained_grammar(validator)
                    self.assertEqual(seen, {"pending": 1, "preempt": True})
                    self.assertEqual(svc.real_requests_pending, 0)
                    self.assertFalse(svc.pin_preempt.is_set())
                    self.assertEqual(svc.queue_timeouts, before_timeouts + expect_timeout_delta)

                # 3) Concurrent ref-counting: another interactive request holds real_requests_pending == 1
                with svc.status_lock:
                    svc.real_requests_pending = 1
                    svc.pin_preempt.set()
                try:
                    seen_during: list[tuple[int, bool]] = []
                    orig_compile = eng.compile_grammar

                    def _spy_compile(*args, **kwargs):
                        seen_during.append((svc.real_requests_pending, svc.pin_preempt.is_set()))
                        return orig_compile(*args, **kwargs)

                    with mock.patch.object(eng, "compile_grammar", side_effect=_spy_compile):
                        spec = svc.prepare_constrained_grammar(validator)
                    self.assertIsNotNone(spec)
                    self.assertEqual(seen_during, [(2, True)])
                    self.assertEqual(svc.real_requests_pending, 1)
                    self.assertTrue(svc.pin_preempt.is_set())

                    # Failure while another interactive request is active also preserves refcount=1 and pin_preempt=True
                    eng.compiled.clear()
                    with mock.patch.object(eng, "compile_grammar", side_effect=RuntimeError("boom")):
                        with self.assertRaises(RuntimeError):
                            svc.prepare_constrained_grammar(validator)
                    self.assertEqual(svc.real_requests_pending, 1)
                    self.assertTrue(svc.pin_preempt.is_set())
                finally:
                    with svc.status_lock:
                        svc.real_requests_pending = 0
                        svc.pin_preempt.clear()

                # 4) Solo warm hit skips _interactive_preempt(); batch still enters it to avoid warm->cold TOCTOU
                spec_cold = svc.prepare_constrained_grammar(validator)
                self.assertIsNotNone(spec_cold)
                with mock.patch.object(svc.pin_preempt, "set", wraps=svc.pin_preempt.set) as warm_spy:
                    spec_warm = svc.prepare_constrained_grammar(validator)
                self.assertIsNotNone(spec_warm)
                if batch == 0:
                    warm_spy.assert_not_called()
                else:
                    warm_spy.assert_called_once()
                self.assertEqual(svc.real_requests_pending, 0)
                self.assertFalse(svc.pin_preempt.is_set())

        # 5) Defensive no-op on bare Service.__new__(Service) without status_lock/pin_preempt
        bare = Service.__new__(Service)
        ran = False
        with bare._interactive_preempt():
            ran = True
        self.assertTrue(ran)

    def test_pin_prefix_ram_preempted_when_flag_clears_during_stop_drain(self):
        tok = ThinkTokenizer()
        prefix_ids = [11, 22, 33, 44]

        for batch in (0, 2):
            with self.subTest(batch=batch):
                eng = _PreemptableGrammarEngine(tok, batch=batch)
                svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
                svc.pin_dir = "mock"  # No filesystem pins in these tests.
                passes = 0

                def _drain_race_generate(ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                    nonlocal passes
                    self.assertTrue(prefill_only)
                    passes += 1
                    if passes == 1:
                        # Simulate pin_preempt triggering during prefill, then clearing before STOP/DONE drain ends
                        svc.pin_preempt.set()
                        self.assertTrue(cancel.is_set())
                        svc.pin_preempt.clear()
                        return
                    self.assertFalse(cancel.is_set())
                    eng.last = {"generated": 0, "prompt_tokens": len(ids), "reused": 0, "prompt_ms": 5.0, "finish": "stop"}
                    yield from ()

                eng.generate = _drain_race_generate
                pin_cur_passes: list[int] = []

                def _fake_pin_cur(name, resident="ram", path=None):
                    pin_cur_passes.append(passes)
                    return {"tokens": len(prefix_ids), "bytes": 1024, "ms": 1.0}

                with mock.patch.object(svc, "_send_pin_cur", side_effect=_fake_pin_cur):
                    res = svc.pin_prefix("ram-drain", prefix_ids, resident="ram")

                self.assertEqual(passes, 2)
                self.assertEqual(pin_cur_passes, [2])
                self.assertEqual(res["status"], "pinned")
                self.assertEqual(res["resident"], "ram")
                self.assertEqual(res["preempted"], 1)
                self.assertFalse(svc.fifo.locked())
                if batch:
                    self.assertFalse(eng.ctl.locked())

    def test_streaming_http_routes_hold_preempt_continuously_no_double_preempt_gap(self):
        tok = ThinkTokenizer()

        def _wait_idle(s, timeout: float = 2.0):
            end = time.monotonic() + timeout
            while (s.real_requests_pending > 0 or s.pin_preempt.is_set()) and time.monotonic() < end:
                time.sleep(0.005)

        def _start_http(eng):
            svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
            svc.pin_dir = "mock"  # No filesystem pins in these tests.
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            return svc, f"http://127.0.0.1:{httpd.server_address[1]}"

        # 1) /v1/chat/completions stream=True with a cold schema while pin_prefix(resident="ram") waits on pin_idle_cond
        eng = _PreemptableGrammarEngine(tok, batch=2)
        svc, base = _start_http(eng)
        trace: list[tuple[str, int, bool]] = []
        prefill_passes = 0
        pass1_started = threading.Event()
        orig_clear = svc.pin_preempt.clear
        orig_compile = eng.compile_grammar
        orig_super_generate = GrammarMockEngine.generate

        def _traced_clear():
            trace.append(("clear", svc.real_requests_pending, svc.pin_preempt.is_set()))
            orig_clear()

        def _traced_compile(*args, **kwargs):
            trace.append(("compile", svc.real_requests_pending, svc.pin_preempt.is_set()))
            return orig_compile(*args, **kwargs)

        def _traced_generate(ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
            nonlocal prefill_passes
            if prefill_only:
                prefill_passes += 1
                if prefill_passes == 1:
                    pass1_started.set()
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if cancel is not None and cancel.is_set():
                            return
                        time.sleep(0.005)
                    return
                trace.append(("pin_pass2", svc.real_requests_pending, svc.pin_preempt.is_set()))
                eng.last = {"generated": 0, "prompt_tokens": len(ids), "reused": 0, "prompt_ms": 4.0, "finish": "stop"}
                return
            trace.append(("generate_start", svc.real_requests_pending, svc.pin_preempt.is_set()))
            time.sleep(0.03)
            try:
                yield from orig_super_generate(eng, ids, max_new, sampling, cancel, embeddings=embeddings)
            finally:
                trace.append(("generate_end", svc.real_requests_pending, svc.pin_preempt.is_set()))

        svc.pin_preempt.clear = _traced_clear
        eng.compile_grammar = _traced_compile
        eng.generate = _traced_generate

        pin_out: dict = {}

        def _run_ram_pin():
            try:
                with mock.patch.object(svc, "_send_pin_cur", return_value={"tokens": 4, "bytes": 512, "ms": 0.5}):
                    pin_out["res"] = svc.pin_prefix("room-ram", [11, 22, 33, 44], resident="ram")
            except BaseException as exc:  # pragma: no cover
                pin_out["err"] = exc

        t_pin = threading.Thread(target=_run_ram_pin, daemon=True)
        t_pin.start()
        self.assertTrue(pass1_started.wait(timeout=3.0))

        st, _ = _http_request(base, "/v1/chat/completions", {
            "model": "x",
            "max_tokens": 32,
            "stream": True,
            "response_format": FORMAT_SIMPLE,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "run"}],
        })
        t_pin.join(timeout=5.0)
        self.assertEqual(st, 200)
        self.assertFalse(t_pin.is_alive())
        self.assertNotIn("err", pin_out)
        self.assertEqual(prefill_passes, 2)
        self.assertEqual(pin_out["res"]["status"], "pinned")
        self.assertEqual(pin_out["res"]["preempted"], 1)  # preempted once; no double-preemption gap!

        events = [ev for ev, _, _ in trace]
        comp_idx = events.index("compile")
        gen_start_idx = events.index("generate_start")
        gen_end_idx = events.index("generate_end")
        clear_idxs = [i for i, ev in enumerate(events) if ev == "clear"]
        pin_pass2_idx = events.index("pin_pass2")
        self.assertGreaterEqual(trace[comp_idx][1], 2)
        self.assertTrue(trace[comp_idx][2])
        self.assertGreaterEqual(trace[gen_start_idx][1], 2)
        self.assertTrue(trace[gen_start_idx][2])
        self.assertFalse(any(comp_idx < i < gen_end_idx for i in clear_idxs), trace)
        self.assertTrue(any(gen_end_idx < i < pin_pass2_idx for i in clear_idxs), trace)
        self.assertEqual(svc.real_requests_pending, 0)
        self.assertFalse(svc.pin_preempt.is_set())

        # 2) /v1/responses and /v1/messages streaming routes also keep pin_preempt continuous without clearing mid-route
        route_cases = (
            (
                "/v1/responses",
                {
                    "model": "x",
                    "input": "run",
                    "max_output_tokens": 32,
                    "stream": True,
                    "text": {"format": {"type": "json_schema", "name": "simple", "schema": SCHEMA_SIMPLE}},
                    "reasoning": {"effort": "none"},
                },
            ),
            (
                "/v1/messages",
                {
                    "model": "x",
                    "max_tokens": 32,
                    "stream": True,
                    "messages": [{"role": "user", "content": "run"}],
                },
            ),
        )
        for path, payload in route_cases:
            with self.subTest(route=path):
                eng_r = _PreemptableGrammarEngine(tok, batch=2)
                svc_r, base_r = _start_http(eng_r)
                r_trace: list[tuple[str, int, bool]] = []
                orig_r_clear = svc_r.pin_preempt.clear
                orig_r_compile = eng_r.compile_grammar

                def _r_clear(_t=r_trace, _s=svc_r, _oc=orig_r_clear):
                    _t.append(("clear", _s.real_requests_pending, _s.pin_preempt.is_set()))
                    _oc()

                def _r_compile(*args, _t=r_trace, _s=svc_r, _oc=orig_r_compile, **kwargs):
                    _t.append(("compile", _s.real_requests_pending, _s.pin_preempt.is_set()))
                    return _oc(*args, **kwargs)

                def _r_gen(ids, max_new, sampling, cancel, embeddings=None, prefill_only=False,
                           _t=r_trace, _s=svc_r, _e=eng_r):
                    _t.append(("generate_start", _s.real_requests_pending, _s.pin_preempt.is_set()))
                    try:
                        yield from GrammarMockEngine.generate(_e, ids, max_new, sampling, cancel, embeddings=embeddings)
                    finally:
                        _t.append(("generate_end", _s.real_requests_pending, _s.pin_preempt.is_set()))

                svc_r.pin_preempt.clear = _r_clear
                eng_r.compile_grammar = _r_compile
                eng_r.generate = _r_gen

                code_r, _ = _http_request(base_r, path, payload)
                self.assertEqual(code_r, 200)
                _wait_idle(svc_r)
                r_evs = [ev for ev, _, _ in r_trace]
                gsi, gei = r_evs.index("generate_start"), r_evs.index("generate_end")
                ci = 0
                if path == "/v1/responses":
                    ci = r_evs.index("compile")
                    self.assertGreaterEqual(r_trace[ci][1], 2)
                self.assertGreaterEqual(r_trace[gsi][1], 2)
                self.assertFalse(any(ci < i < gei for i, ev in enumerate(r_evs) if ev == "clear"), r_trace)
                self.assertTrue(any(i > gei for i, ev in enumerate(r_evs) if ev == "clear"), r_trace)
                self.assertEqual(svc_r.real_requests_pending, 0)
                self.assertFalse(svc_r.pin_preempt.is_set())

        # 3) /v1/chat/completions with strata_pin(prefill_only=False) does not self-preempt
        eng_p = _PreemptableGrammarEngine(tok, batch=2)
        svc_p, base_p = _start_http(eng_p)
        def _fast_pin_gen(ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
            if prefill_only:
                self.assertFalse(cancel.is_set())
                eng_p.last = {"generated": 0, "prompt_tokens": len(ids), "reused": 0, "prompt_ms": 2.0, "finish": "stop"}
                return
            yield from GrammarMockEngine.generate(eng_p, ids, max_new, sampling, cancel, embeddings=embeddings)

        eng_p.generate = _fast_pin_gen
        with mock.patch.object(svc_p, "_send_pin_cur", return_value={"tokens": 8, "bytes": 512, "ms": 0.5}):
            code_p, body_p = _http_request(base_p, "/v1/chat/completions", {
                "model": "x",
                "max_tokens": 32,
                "messages": [{"role": "system", "content": "Shared system prefix."}, {"role": "user", "content": "hi"}],
                "strata_pin": {"name": "inline-ram", "resident": "ram", "prefill_only": False},
            })
        self.assertEqual(code_p, 200, body_p)
        _wait_idle(svc_p)
        self.assertEqual(body_p["strata_pin"]["status"], "pinned")
        self.assertEqual(body_p["strata_pin"]["preempted"], 0)
        self.assertEqual(svc_p.real_requests_pending, 0)
        self.assertFalse(svc_p.pin_preempt.is_set())

    def test_strata_engine_exclusive_control_and_batch_warm_to_cold_eviction_preempts_pin(self):
        import serve.server as server

        tok = ThinkTokenizer()
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = tmp / "fake_engine.py"
            script.write_text(FAKE_GRAMMAR_ENGINE, encoding="utf-8")
            log_file = tmp / "toctou_ctl.log"

            with mock.patch.object(
                server.subprocess,
                "Popen",
                lambda cmd, **kw: _REAL_POPEN([sys.executable, str(script), *cmd[1:]], **kw),
            ):
                eng = StrataEngine("strata-poly", ["--log", str(log_file), "--batch", "2", "--reply", '{"answer":"ok","count":1}'])
                self.addCleanup(eng.close)

            eng.CONTROL_WAIT_S = 5.0
            svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
            svc.pin_dir = "mock"  # No filesystem pins in these tests.

            # Pre-warm so is_grammar_compiled() returns True right before the TOCTOU eviction
            spec0 = svc.prepare_constrained_grammar(validator)
            self.assertIsNotNone(spec0)
            self.assertTrue(eng.is_grammar_compiled(validator.grammar_gid, svc.stop_ids))

            prefill_started = threading.Event()
            observed: dict = {}
            orig_generate = eng.generate
            orig_compile = eng.compile_grammar

            def _prefill_aware_generate(ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                if prefill_only:
                    if observed.get("pin_cancelled"):
                        eng.last = {"prompt_read": len(ids), "finish": "stop"}
                        return
                    observed["pin_thread_ctl_held"] = bool(eng._ctl_held)
                    prefill_started.set()
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if cancel is not None and cancel.is_set():
                            observed["pin_cancelled"] = True
                            return
                        time.sleep(0.005)
                    return
                yield from orig_generate(ids, max_new, sampling, cancel, embeddings=embeddings)

            def _evict_then_real_compile(*args, **kwargs):
                # Simulate LRU eviction / grammar_miss happening after an external is_warm check,
                # forcing real StrataEngine.compile_grammar -> real _exclusive_control() -> ctl wait.
                observed["compile_thread_ctl_held"] = bool(eng._ctl_held)
                with eng._grammar_lock:
                    eng._compiled_grammars.clear()
                return orig_compile(*args, **kwargs)

            eng.generate = _prefill_aware_generate
            eng.compile_grammar = _evict_then_real_compile

            pin_out: dict = {}
            comp_out: dict = {}

            def _run_pin():
                try:
                    with mock.patch.object(svc, "_send_pin_cur", return_value={"tokens": 4}):
                        pin_out["res"] = svc.pin_prefix("room-warm", [11, 22, 33, 44], resident="ram")
                except BaseException as exc:  # pragma: no cover
                    pin_out["err"] = exc

            def _run_compile():
                try:
                    comp_out["spec"] = svc.prepare_constrained_grammar(validator)
                except BaseException as exc:  # pragma: no cover
                    comp_out["err"] = exc

            t_pin = threading.Thread(target=_run_pin, daemon=True)
            t_pin.start()
            self.assertTrue(prefill_started.wait(timeout=3.0))
            self.assertTrue(eng.ctl.locked())
            self.assertTrue(observed.get("pin_thread_ctl_held"))
            # _RequestOwned is thread-local: main/compile thread must NOT see pin_prefix's _ctl_held=True
            self.assertFalse(bool(eng._ctl_held))

            t_comp = threading.Thread(target=_run_compile, daemon=True)
            t_comp.start()
            t_comp.join(timeout=5.0)
            t_pin.join(timeout=5.0)

            self.assertFalse(t_comp.is_alive())
            self.assertFalse(t_pin.is_alive())
            self.assertNotIn("err", comp_out)
            self.assertNotIn("err", pin_out)
            self.assertTrue(observed.get("pin_cancelled"))
            self.assertFalse(observed.get("compile_thread_ctl_held"))
            self.assertEqual(pin_out["res"]["status"], "pinned")
            self.assertEqual(pin_out["res"]["preempted"], 1)
            self.assertIsNotNone(comp_out["spec"])
            self.assertFalse(eng.ctl.locked())
            self.assertFalse(svc.fifo.locked())
            self.assertEqual(svc.real_requests_pending, 0)
            self.assertFalse(svc.pin_preempt.is_set())

            lines = log_file.read_text(encoding="utf-8").splitlines()
            gcomp_lines = [ln for ln in lines if ln.startswith(f"GCOMP {validator.grammar_gid} ")]
            self.assertEqual(len(gcomp_lines), 2, lines)

    def test_replica_engine_is_grammar_compiled_and_touch_skip_dead_replica0(self):
        tok = ThinkTokenizer()
        r0 = GrammarMockEngine(tok, '{"answer":"r0","count":0}', grammar=1)
        r1 = GrammarMockEngine(tok, '{"answer":"r1","count":1}', grammar=1)
        _, validator = structured.prepare_format(FORMAT_SIMPLE, [{"role": "user", "content": "hi"}])
        stops = {257}

        rep = ReplicaEngine([r0, r1])
        ok, err, _ = rep.compile_grammar(
            validator.grammar_gid, validator.grammar_kind, validator.grammar_strict,
            validator.grammar_schema_json, stop_ids=stops,
        )
        self.assertTrue(ok, err)
        self.assertTrue(r0.is_grammar_compiled(validator.grammar_gid, stops))
        self.assertFalse(r1.is_grammar_compiled(validator.grammar_gid, stops))
        self.assertTrue(rep.is_grammar_compiled(validator.grammar_gid))

        # Kill replica 0 (which still has stale cache in memory): must NOT delegate via __getattr__ to dead engines[0]
        r0.alive = lambda: False
        self.assertFalse(rep.is_grammar_compiled(validator.grammar_gid))

        r0_touches: list[str] = []
        r1_touches: list[str] = []
        r0.touch_compiled_grammar = r0_touches.append
        r1.touch_compiled_grammar = r1_touches.append
        rep.touch_compiled_grammar(validator.grammar_gid)
        self.assertEqual(r0_touches, [])
        self.assertEqual(r1_touches, [validator.grammar_gid])

        # Warm replica 1 while replica 0 remains dead -> True, and touch skips dead replica 0
        ok1, err1, _ = r1.compile_grammar(
            validator.grammar_gid, validator.grammar_kind, validator.grammar_strict,
            validator.grammar_schema_json, stop_ids=stops,
        )
        self.assertTrue(ok1, err1)
        self.assertTrue(rep.is_grammar_compiled(validator.grammar_gid))
        rep.touch_compiled_grammar(validator.grammar_gid)
        self.assertEqual(r0_touches, [])
        self.assertEqual(r1_touches, [validator.grammar_gid, validator.grammar_gid])


class ToolGrammarTokenizer(ThinkTokenizer):
    """ByteTokenizer with <think>, </think>, <tool_call>, and </tool_call> as distinct single tokens."""
    SPECIALS = ThinkTokenizer.SPECIALS + ["<tool_call>", "</tool_call>"]
    ALWAYS = ThinkTokenizer.ALWAYS + ("<tool_call>", "</tool_call>")


class ToolCallGrammarTests(unittest.TestCase):
    """Step 2: token-triggered Qwen XML tool-call structural_tag grammar, solo GEN, promotion greplay, and fallbacks."""

    def _start_http(self, eng, tok=None):
        tok = tok or ToolGrammarTokenizer()
        svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return svc, f"http://127.0.0.1:{httpd.server_address[1]}"

    def _write_fake_engine(self, tmp: Path) -> Path:
        script = tmp / "fake_grammar_engine.py"
        script.write_text(FAKE_GRAMMAR_ENGINE, encoding="utf-8")
        return script

    def _start_subproc_engine(self, script: Path, log_file: Path, *, batch: int = 0,
                              miss_once: Path | None = None, step: float = 0.0, reply: str = "hello",
                              extra_args: list[str] | None = None) -> StrataEngine:
        import serve.server as server
        args = ["--log", str(log_file), "--reply", reply]
        if batch:
            args += ["--batch", str(batch)]
        if miss_once is not None:
            args += ["--miss-once", str(miss_once)]
        if step:
            args += ["--step", str(step)]
        if extra_args:
            args += list(extra_args)
        patcher = mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: _REAL_POPEN([sys.executable, str(script), *cmd[1:]], **kw),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        eng = StrataEngine("strata-poly", args)
        self.addCleanup(eng.close)
        return eng

    def test_build_qwen_tool_call_structural_tag_sanitization_and_shapes(self):
        tools = [
            {
                "name": "bash",
                "parameters": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "title": "BashArgs",
                    "description": "Run a shell command",
                    "type": "object",
                    "minProperties": 3,
                    "maxProperties": 5,
                    "properties": {
                        "command": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 65536,
                            "format": "uri",
                            "pattern": "^[a-z]+$",
                            "description": "Command line",
                            "default": "ls",
                            "examples": ["ls -la"],
                        },
                        "timeout": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 600,
                            "multipleOf": 1,
                        },
                        "tags": {
                            "type": "array",
                            "items": {"type": "string", "maxLength": 128},
                            "minItems": 1,
                            "maxItems": 10,
                            "uniqueItems": True,
                        },
                    },
                    "required": ["command", "ghost_missing_prop"],
                },
            },
            # Property names that match stripped JSON Schema metadata keywords MUST be preserved!
            {
                "name": "create_issue",
                "parameters": {
                    "properties": {
                        "title": {"type": "string", "title": "Issue title", "description": "Short title"},
                        "description": {"type": "string", "description": "Body markdown", "maxLength": 10000},
                        "format": {"type": "string", "format": "hostname", "default": "md"},
                        "default": {"type": "boolean", "readOnly": False, "deprecated": True},
                        "pattern": {"type": "string", "pattern": "^\\w+$"},
                        "minProperties": {"type": "integer", "minimum": 0},
                        "maxProperties": {"type": "integer", "maximum": 10},
                    },
                    "required": ["title", "description"],
                },
            },
            # 0-arg tools -> regex whitespace format
            {"name": "noop_empty", "parameters": {}},
            {"name": "noop_obj", "parameters": {"type": "object", "properties": {}}},
            # Explicit additionalProperties: True must be preserved
            {
                "name": "flex",
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "additionalProperties": True,
                },
            },
            # Duplicate tool name -> deduplicated (first wins)
            {"name": "bash", "parameters": {"type": "object", "properties": {"other": {"type": "string"}}}},
        ]
        built = structured.build_qwen_tool_call_structural_tag(tools)
        self.assertIsNotNone(built)
        gid, payload = built
        self.assertEqual(gid, hashlib.sha256(f"structural_tag:0:{payload}".encode("utf-8")).hexdigest()[:16])
        self.assertEqual(structured.build_qwen_tool_call_structural_tag(tools), built)

        doc = json.loads(payload)
        self.assertEqual(doc["type"], "structural_tag")
        seq = doc["format"]
        self.assertEqual(seq["type"], "sequence")
        self.assertEqual(seq["elements"][0], {"type": "regex", "pattern": "[ \\t\\r\\n]{0,8}"})
        self.assertEqual(seq["elements"][2], {"type": "regex", "pattern": "[ \\t\\r\\n]{0,8}"})
        or_node = seq["elements"][1]
        self.assertEqual(or_node["type"], "or")
        by_begin = {el["begin"]: el for el in or_node["elements"]}
        self.assertEqual(len(or_node["elements"]), 5)  # duplicate bash dropped

        # bash: stripped keywords, additionalProperties=False added, required filtered
        bash_tag = by_begin["<function=bash>"]
        self.assertEqual(bash_tag["end"], "</function>")
        bash_fmt = bash_tag["content"]
        self.assertEqual(bash_fmt["type"], "qwen_xml_parameter")
        self.assertIs(bash_fmt["any_order"], True)
        self.assertEqual(bash_fmt["max_whitespace_cnt"], 16)
        bash_schema = bash_fmt["json_schema"]
        self.assertIs(bash_schema["additionalProperties"], False)
        self.assertEqual(bash_schema["required"], ["command"])
        for stripped in ("$schema", "title", "description", "minProperties", "maxProperties"):
            self.assertNotIn(stripped, bash_schema)
        self.assertEqual(bash_schema["properties"]["command"], {"type": "string"})
        self.assertEqual(bash_schema["properties"]["timeout"], {"type": "integer"})
        self.assertEqual(bash_schema["properties"]["tags"], {"type": "array", "items": {"type": "string"}})

        # create_issue: property names matching stripped keywords are preserved while inner metadata is stripped
        issue_schema = by_begin["<function=create_issue>"]["content"]["json_schema"]
        self.assertEqual(issue_schema["type"], "object")
        self.assertIs(issue_schema["additionalProperties"], False)
        self.assertEqual(
            set(issue_schema["properties"]),
            {"title", "description", "format", "default", "pattern", "minProperties", "maxProperties"},
        )
        self.assertEqual(issue_schema["properties"]["title"], {"type": "string"})
        self.assertEqual(issue_schema["properties"]["description"], {"type": "string"})
        self.assertEqual(issue_schema["properties"]["format"], {"type": "string"})
        self.assertEqual(issue_schema["properties"]["default"], {"type": "boolean"})
        self.assertEqual(issue_schema["properties"]["pattern"], {"type": "string"})
        self.assertEqual(issue_schema["properties"]["minProperties"], {"type": "integer"})
        self.assertEqual(issue_schema["properties"]["maxProperties"], {"type": "integer"})

        # 0-arg tools use regex whitespace
        self.assertEqual(by_begin["<function=noop_empty>"]["content"], {"type": "regex", "pattern": "[ \\t\\r\\n]{0,8}"})
        self.assertEqual(by_begin["<function=noop_obj>"]["content"], {"type": "regex", "pattern": "[ \\t\\r\\n]{0,8}"})

        # flex preserves explicit additionalProperties: True
        self.assertIs(by_begin["<function=flex>"]["content"]["json_schema"]["additionalProperties"], True)

        # Invalid inputs return None cleanly
        for bad in (
            None, [], {}, ["not-a-dict"],
            [{"name": ""}],
            [{"name": "bad<name"}],
            [{"name": "bad>name"}],
            [{"name": "bad\nname"}],
            [{"name": "remote", "parameters": {"type": "object", "properties": {"a": {"$ref": "https://example.com/a.json"}}}}],
        ):
            self.assertIsNone(structured.build_qwen_tool_call_structural_tag(bad), bad)

    def test_replica_engine_info_downgrades_grammar_tool_and_falls_back_gracefully(self):
        tok = ToolGrammarTokenizer()
        r0 = GrammarMockEngine(tok, "hello", grammar=1, grammar_tool=1)
        r1 = GrammarMockEngine(tok, "hello", grammar=1, grammar_tool=0)
        rep_mixed = ReplicaEngine([r0, r1])
        self.assertEqual(rep_mixed.info.get("grammar"), 1)
        self.assertEqual(rep_mixed.info.get("grammar_tool"), 0)

        r1_ok = GrammarMockEngine(tok, "hello", grammar=1, grammar_tool=1)
        rep_all = ReplicaEngine([r0, r1_ok])
        self.assertEqual(rep_all.info.get("grammar_tool"), 1)

        # Direct ReplicaEngine.generate on a structural_tag spec falls back gracefully if replica lacks grammar_tool
        r_no_tool = GrammarMockEngine(tok, "hello", grammar=1, grammar_tool=0)
        r_no_tool2 = GrammarMockEngine(tok, "hello", grammar=1, grammar_tool=0)
        rep_fb = ReplicaEngine([r_no_tool, r_no_tool2])
        gid, payload = structured.build_qwen_tool_call_structural_tag([
            {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
        ])
        sampling = {
            GRAMMAR_KEY: gid,
            GRAMMAR_SPEC_KEY: (gid, "structural_tag", False, payload),
            GRAMMAR_TOOL_KEY: "260:261",
            GRAMMAR_REPLAY_KEY: 2,
        }
        out = list(rep_fb.generate([1, 2, 3], 16, sampling, threading.Event()))
        self.assertTrue(out)
        used = r_no_tool if r_no_tool.gen_calls else r_no_tool2
        self.assertIsNone(used.gen_calls[0]["grammar"])
        self.assertIsNone(used.gen_calls[0]["gtool"])
        self.assertIsNone(used.gen_calls[0]["greplay"])

    def test_cold_tool_compile_holds_preemption_through_engine_call(self):
        for batch in (0, 2):
            with self.subTest(batch=batch):
                tok = ToolGrammarTokenizer()
                eng = _PreemptableGrammarEngine(tok, batch=batch)
                eng.info["grammar_tool"] = 1
                svc = Service(eng, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
                compile_grammar = eng.compile_grammar

                def check_preempt(*args, **kwargs):
                    self.assertTrue(svc.pin_preempt.is_set())
                    self.assertEqual(svc.real_requests_pending, 1)
                    if not batch:
                        self.assertTrue(svc.fifo.locked())
                    return compile_grammar(*args, **kwargs)

                with mock.patch.object(eng, "compile_grammar", side_effect=check_preempt):
                    spec = svc.prepare_tool_call_grammar([{"name": "list_files"}])
                self.assertEqual(spec[1], "structural_tag")
                self.assertEqual(len(eng.gcomp_calls), 1)
                self.assertFalse(svc.pin_preempt.is_set())
                self.assertEqual(svc.real_requests_pending, 0)
                self.assertFalse(svc.fifo.locked())

    def test_responses_length_with_tool_grammar_skips_json_validation(self):
        tok = ToolGrammarTokenizer()
        eng = GrammarMockEngine(tok, "plain text " * 10, grammar=1, grammar_tool=1)
        _, base = self._start_http(eng, tok)
        status, body = _http_request(base, "/v1/responses", {
            "model": "x", "input": "hi", "max_output_tokens": 16, "stream": False,
            "reasoning": {"effort": "none"},
            "tools": [{"type": "function", "name": "list_files", "parameters": {"type": "object"}}],
        })
        self.assertEqual(status, 200, body)
        self.assertEqual(eng.gcomp_calls[0][1], "structural_tag")
        self.assertEqual(body["status"], "incomplete")
        self.assertEqual(body["incomplete_details"], {"reason": "max_output_tokens"})

    def test_supports_tool_call_grammar_and_v1_status_and_kill_switch(self):
        tok = ToolGrammarTokenizer()
        eng = GrammarMockEngine(tok, "hi", grammar=1, grammar_tool=1)
        svc, base = self._start_http(eng, tok)
        self.assertTrue(svc.supports_tool_call_grammar())
        st, body = _http_request(base, "/v1/status")
        self.assertEqual(st, 200)
        self.assertIs(body["structured_output"]["tool_call_grammar"], True)

        with mock.patch.dict(os.environ, {"STRATA_TOOL_CALL_GRAMMAR": "0"}):
            self.assertFalse(svc.supports_tool_call_grammar())
            st, body = _http_request(base, "/v1/status")
            self.assertEqual(st, 200)
            self.assertIs(body["structured_output"]["tool_call_grammar"], False)

        # Missing grammar_tool=1 -> False
        eng_no = GrammarMockEngine(tok, "hi", grammar=1)
        svc_no = Service(eng_no, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertFalse(svc_no.supports_tool_call_grammar())

        # Multi-token <tool_call> (ThinkTokenizer without <tool_call> special) -> False
        svc_mt = Service(eng, ThinkTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertFalse(svc_mt.supports_tool_call_grammar())

        # Non-function format (Inkling) -> False
        ink_tok = FullInklingTokens()
        svc_ink = Service(GrammarMockEngine(ink_tok, "hi", grammar=1, grammar_tool=1), ink_tok, inkling_template())
        self.assertFalse(svc_ink.supports_tool_call_grammar())

    def test_openai_responses_anthropic_compile_structural_tag_and_parse_tool_calls(self):
        tok = ToolGrammarTokenizer()
        open_id = tok.encode("<tool_call>", parse_special=True)[0]
        close_id = tok.encode("</tool_call>", parse_special=True)[0]
        think_end = tok.encode("</think>", parse_special=True)[0]
        want_gtool = f"{open_id}:{close_id}"
        tool_reply = (
            "plan</think>\n\n"
            "<tool_call>\n"
            "<function=exec_command>\n"
            "<parameter=cmd>\necho hi\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )

        # 1) OpenAI /v1/chat/completions (with history-only tool to verify #4663 inclusion)
        eng = GrammarMockEngine(tok, tool_reply, grammar=1, grammar_tool=1)
        _, base = self._start_http(eng, tok)
        st, body = _http_request(base, "/v1/chat/completions", {
            "model": "x",
            "max_tokens": 128,
            "tools": EXEC_TOOL,
            "messages": [
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "legacy_tool", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                {"role": "user", "content": "run echo hi"},
            ],
        })
        self.assertEqual(st, 200, body)
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        tc = body["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "exec_command")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"cmd": "echo hi"})
        self.assertEqual(len(eng.gcomp_calls), 1)
        gid, kind, strict, payload = eng.gcomp_calls[0]
        self.assertEqual(kind, "structural_tag")
        self.assertFalse(strict)
        compiled_doc = json.loads(payload)
        compiled_tools = {el["begin"]: el for el in compiled_doc["format"]["elements"][1]["elements"]}
        self.assertIn("<function=exec_command>", compiled_tools)
        self.assertIn("<function=legacy_tool>", compiled_tools)
        self.assertIs(compiled_tools["<function=legacy_tool>"]["content"]["json_schema"]["additionalProperties"], True)
        self.assertEqual(eng.gen_calls[0]["grammar"], gid)
        self.assertEqual(eng.gen_calls[0]["gtool"], want_gtool)
        self.assertEqual(eng.gen_calls[0]["gtrig"], str(think_end))
        self.assertIn(f"gtool={want_gtool}", eng.gen_calls[0]["keys"])

        # 2) OpenAI /v1/responses
        eng_r = GrammarMockEngine(tok, tool_reply, grammar=1, grammar_tool=1)
        _, base_r = self._start_http(eng_r, tok)
        st_r, body_r = _http_request(base_r, "/v1/responses", {
            "model": "x",
            "max_output_tokens": 128,
            "tools": [{"type": "function", "name": "exec_command", "description": "Run.",
                       "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}],
            "input": "run echo hi",
        })
        self.assertEqual(st_r, 200, body_r)
        fn_items = [it for it in body_r["output"] if it.get("type") == "function_call"]
        self.assertEqual(len(fn_items), 1, body_r)
        self.assertEqual(fn_items[0]["name"], "exec_command")
        self.assertEqual(json.loads(fn_items[0]["arguments"]), {"cmd": "echo hi"})
        self.assertEqual(eng_r.gcomp_calls[0][1], "structural_tag")
        self.assertEqual(eng_r.gen_calls[0]["gtool"], want_gtool)

        # 3) Anthropic /v1/messages
        eng_a = GrammarMockEngine(tok, tool_reply, grammar=1, grammar_tool=1)
        _, base_a = self._start_http(eng_a, tok)
        st_a, body_a = _http_request(base_a, "/v1/messages", {
            "model": "x",
            "max_tokens": 128,
            "tools": [{"name": "exec_command", "description": "Run.",
                       "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}],
            "messages": [{"role": "user", "content": "run echo hi"}],
        })
        self.assertEqual(st_a, 200, body_a)
        tool_blocks = [b for b in body_a["content"] if b.get("type") == "tool_use"]
        self.assertEqual(len(tool_blocks), 1, body_a)
        self.assertEqual(tool_blocks[0]["name"], "exec_command")
        self.assertEqual(tool_blocks[0]["input"], {"cmd": "echo hi"})
        self.assertEqual(eng_a.gcomp_calls[0][1], "structural_tag")
        self.assertEqual(eng_a.gen_calls[0]["gtool"], want_gtool)

    def test_forced_tool_choice_sends_greplay_for_required_and_named(self):
        tok = ToolGrammarTokenizer()
        two_tools = EXEC_TOOL + [{
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }]

        # 1) thinking=False + tool_choice="required" (multi-tool -> "<tool_call>\n")
        eng1 = GrammarMockEngine(
            tok, "<function=exec_command>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>",
            grammar=1, grammar_tool=1,
        )
        _, base1 = self._start_http(eng1, tok)
        st1, b1 = _http_request(base1, "/v1/chat/completions", {
            "model": "x", "max_tokens": 128, "reasoning_effort": "none",
            "tools": two_tools, "tool_choice": "required",
            "messages": [{"role": "user", "content": "list files"}],
        })
        self.assertEqual(st1, 200, b1)
        self.assertEqual(b1["choices"][0]["finish_reason"], "tool_calls")
        want_req_replay = len(tok.encode("<tool_call>\n", parse_special=True))
        self.assertIsNone(eng1.gen_calls[0]["gtrig"])
        self.assertEqual(eng1.gen_calls[0]["greplay"], want_req_replay)
        self.assertIn(f"greplay={want_req_replay}", eng1.gen_calls[0]["keys"])

        # 2) thinking=False + named tool_choice -> "<tool_call>\n<function=exec_command>\n"
        eng2 = GrammarMockEngine(
            tok, "<parameter=cmd>\npwd\n</parameter>\n</function>\n</tool_call>",
            grammar=1, grammar_tool=1,
        )
        _, base2 = self._start_http(eng2, tok)
        st2, b2 = _http_request(base2, "/v1/chat/completions", {
            "model": "x", "max_tokens": 128, "reasoning_effort": "none",
            "tools": two_tools, "tool_choice": {"type": "function", "function": {"name": "exec_command"}},
            "messages": [{"role": "user", "content": "pwd"}],
        })
        self.assertEqual(st2, 200, b2)
        self.assertEqual(json.loads(b2["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"cmd": "pwd"})
        want_named_replay = len(tok.encode("<tool_call>\n<function=exec_command>\n", parse_special=True))
        self.assertIsNone(eng2.gen_calls[0]["gtrig"])
        self.assertEqual(eng2.gen_calls[0]["greplay"], want_named_replay)

        # 3) thinking=True + named tool_choice -> Pass 1 has gtrig (no greplay); Pass 2 has gtrig=None + greplay!
        eng3 = GrammarMockEngine(
            tok,
            ["thinking...</think>", "<parameter=cmd>\nwhoami\n</parameter>\n</function>\n</tool_call>"],
            grammar=1, grammar_tool=1,
        )
        _, base3 = self._start_http(eng3, tok)
        st3, b3 = _http_request(base3, "/v1/chat/completions", {
            "model": "x", "max_tokens": 128,
            "tools": two_tools, "tool_choice": {"type": "function", "function": {"name": "exec_command"}},
            "messages": [{"role": "user", "content": "whoami"}],
        })
        self.assertEqual(st3, 200, b3)
        self.assertEqual(json.loads(b3["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"cmd": "whoami"})
        self.assertEqual(len(eng3.gen_calls), 2)
        self.assertIsNotNone(eng3.gen_calls[0]["gtrig"])
        self.assertIsNone(eng3.gen_calls[0]["greplay"])
        self.assertIsNone(eng3.gen_calls[1]["gtrig"])
        self.assertEqual(eng3.gen_calls[1]["greplay"], want_named_replay)

    def test_compile_failure_deferred_undeclared_and_untrusted_client_keys(self):
        tok = ToolGrammarTokenizer()
        tool_reply = "</think>\n\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\nok\n</parameter>\n</function>\n</tool_call>"

        # 1) Compile failure (GCOMP_ERR) gracefully falls back to unconstrained HTTP 200
        eng_fail = GrammarMockEngine(tok, tool_reply, grammar=1, grammar_tool=1, fail_reason="unsupported schema")
        _, base_fail = self._start_http(eng_fail, tok)
        st, body = _http_request(base_fail, "/v1/chat/completions", {
            "model": "x", "max_tokens": 128, "tools": EXEC_TOOL,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(st, 200, body)
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertIsNone(eng_fail.gen_calls[0]["grammar"])
        self.assertIsNone(eng_fail.gen_calls[0]["gtool"])

        # 2) Anthropic deferred tool skips tool-call grammar cleanly
        eng_def = GrammarMockEngine(tok, tool_reply, grammar=1, grammar_tool=1)
        _, base_def = self._start_http(eng_def, tok)
        st_d, body_d = _http_request(base_def, "/v1/messages", {
            "model": "x", "max_tokens": 128,
            "tools": [{"name": "exec_command", "defer_loading": True,
                       "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(st_d, 200, body_d)
        self.assertEqual(eng_def.gcomp_calls, [])
        self.assertIsNone(eng_def.gen_calls[0]["grammar"])

        # 3) undeclared_tool_calls="call" skips tool-call grammar cleanly
        eng_und = GrammarMockEngine(tok, tool_reply, grammar=1, grammar_tool=1)
        svc_und, base_und = self._start_http(eng_und, tok)
        svc_und.undeclared_tool_calls = "call"
        st_u, body_u = _http_request(base_und, "/v1/chat/completions", {
            "model": "x", "max_tokens": 128, "tools": EXEC_TOOL,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(st_u, 200, body_u)
        self.assertEqual(eng_und.gcomp_calls, [])
        self.assertIsNone(eng_und.gen_calls[0]["grammar"])

        # 4) Untrusted client _strata_gtool / _strata_greplay stripped at all 3 HTTP boundaries
        eng_s = GrammarMockEngine(tok, "</think>\n\nhello", grammar=1, grammar_tool=1)
        _, base_s = self._start_http(eng_s, tok)
        spoof = {GRAMMAR_TOOL_KEY: "99:100", GRAMMAR_REPLAY_KEY: 5, GRAMMAR_KEY: "deadbeef"}
        for path, payload in (
            ("/v1/chat/completions", {"model": "x", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}], **spoof}),
            ("/v1/responses", {"model": "x", "max_output_tokens": 32, "input": "hi", **spoof}),
            ("/v1/messages", {"model": "x", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}], **spoof}),
        ):
            st_s, b_s = _http_request(base_s, path, payload)
            self.assertEqual(st_s, 200, (path, b_s))
            last_call = eng_s.gen_calls[-1]
            self.assertIsNone(last_call["grammar"], path)
            self.assertIsNone(last_call["gtool"], path)
            self.assertIsNone(last_call["greplay"], path)

    def test_batch_engine_tool_grammar_uses_solo_gen_retries_grammar_miss_and_promotes_with_greplay(self):
        tok = ToolGrammarTokenizer()
        open_id = tok.encode("<tool_call>", parse_special=True)[0]
        close_id = tok.encode("</tool_call>", parse_special=True)[0]
        gtool = f"{open_id}:{close_id}"
        gid, payload = structured.build_qwen_tool_call_structural_tag([
            {"name": "exec_command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
        ])
        spec = (gid, "structural_tag", False, payload)

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)

            # A + B: Solo GEN on --batch 2 engine + transparent grammar_miss retry on solo GEN
            log_solo = tmp / "solo.log"
            miss_file = tmp / "miss.txt"
            eng = self._start_subproc_engine(
                script, log_solo, batch=2, miss_once=miss_file,
                reply="hello world", extra_args=["--grammar-tool"],
            )
            self.assertEqual(eng.info.get("grammar_tool"), 1)
            ok, err, _ = eng.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok, err)
            miss_file.write_text(gid, encoding="utf-8")

            sampling = {GRAMMAR_KEY: gid, GRAMMAR_SPEC_KEY: spec, GRAMMAR_TOOL_KEY: gtool}
            out = [t for t in eng.generate([1, 2, 3, 4], 32, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(t for t in out if t < 256).decode("utf-8"), "hello world")

            lines = log_solo.read_text(encoding="utf-8").splitlines()
            gen_lines = [ln for ln in lines if ln.startswith("GEN ")]
            bgen_lines = [ln for ln in lines if ln.startswith("BGEN ")]
            gcomp_lines = [ln for ln in lines if ln.startswith("GCOMP ")]
            self.assertEqual(bgen_lines, [], lines)  # tool grammar stayed on solo GEN, NOT forced to BGEN!
            self.assertEqual(len(gen_lines), 2, lines)  # 1 grammar_miss + 1 retry
            self.assertEqual(len(gcomp_lines), 2, lines)  # initial compile + recompile on miss
            self.assertIn(f"gtool={gtool}", gen_lines[0])
            self.assertNotIn("greplay=", gen_lines[0])

            # C: Concurrent request interrupts slow solo GEN -> promotes to BGEN with greplay=<len(out)>!
            log_prom = tmp / "promote.log"
            eng2 = self._start_subproc_engine(
                script, log_prom, batch=2, step=0.04,
                reply="0123456789abcdefghij", extra_args=["--grammar-tool"],
            )
            ok2, err2, _ = eng2.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok2, err2)

            res = {}

            def run_first():
                res["first"] = [t for t in eng2.generate([1, 2, 3, 4], 32, sampling, threading.Event()) if t is not None]

            def run_second():
                res["second"] = [t for t in eng2.generate([5, 6, 7, 8], 32, {}, threading.Event()) if t is not None]

            t1 = threading.Thread(target=run_first, daemon=True)
            t1.start()
            # Wait until first request is actively streaming tokens in solo GEN
            deadline = time.monotonic() + 5.0
            while not log_prom.exists() or "GEN " not in log_prom.read_text(encoding="utf-8"):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            time.sleep(0.12)  # let solo GEN emit >= 1 token before second request arrives
            t2 = threading.Thread(target=run_second, daemon=True)
            t2.start()
            t1.join(timeout=15)
            t2.join(timeout=15)
            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertTrue(res.get("first"))
            self.assertTrue(res.get("second"))

            prom_lines = log_prom.read_text(encoding="utf-8").splitlines()
            prom_gen = [ln for ln in prom_lines if ln.startswith("GEN ") and f"grammar={gid}" in ln]
            prom_bgen = [ln for ln in prom_lines if ln.startswith("BGEN ") and f"grammar={gid}" in ln]
            self.assertGreaterEqual(len(prom_gen), 1, prom_lines)
            self.assertGreaterEqual(len(prom_bgen), 1, prom_lines)
            self.assertIn(f"gtool={gtool}", prom_bgen[0], prom_lines)
            self.assertIn("greplay=", prom_bgen[0], prom_lines)
            greplay_val = int(prom_bgen[0].split("greplay=")[1].split()[0])
            self.assertGreater(greplay_val, 0, prom_lines)

    def test_compile_grammar_wakes_solo_gen_without_starvation(self):
        tok = ToolGrammarTokenizer()
        open_id = tok.encode("<tool_call>", parse_special=True)[0]
        close_id = tok.encode("</tool_call>", parse_special=True)[0]
        gtool = f"{open_id}:{close_id}"
        gid1, payload1 = structured.build_qwen_tool_call_structural_tag([
            {"name": "tool_one", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}},
        ])
        gid2, payload2 = structured.build_qwen_tool_call_structural_tag([
            {"name": "tool_two", "parameters": {"type": "object", "properties": {"b": {"type": "string"}}}},
        ])
        spec1 = (gid1, "structural_tag", False, payload1)
        spec2 = (gid2, "structural_tag", False, payload2)

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "wake_solo.log"
            # 35 chars * 0.08s = ~2.8s if solo GEN were never woken; compile_grammar deadline is 1.5s!
            eng = self._start_subproc_engine(
                script, log_file, batch=2, step=0.08,
                reply="abcdefghijklmnopqrstuvwxyz012345678", extra_args=["--grammar-tool"],
            )
            ok1, err1, _ = eng.compile_grammar(*spec1, stop_ids={257})
            self.assertTrue(ok1, err1)

            res = {}
            s1 = {GRAMMAR_KEY: gid1, GRAMMAR_SPEC_KEY: spec1, GRAMMAR_TOOL_KEY: gtool}

            def run_req1():
                res["r1"] = [t for t in eng.generate([1, 2, 3, 4], 40, s1, threading.Event()) if t is not None]

            t1 = threading.Thread(target=run_req1, daemon=True)
            t1.start()
            deadline = time.monotonic() + 5.0
            while not log_file.exists() or "GEN " not in log_file.read_text(encoding="utf-8"):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            time.sleep(0.12)  # req1 is actively streaming on solo GEN holding ctl

            t_comp0 = time.monotonic()
            ok2, err2, _ = eng.compile_grammar(*spec2, stop_ids={257}, deadline=t_comp0 + 1.5)
            comp_elapsed = time.monotonic() - t_comp0
            self.assertTrue(ok2, err2)
            self.assertLess(comp_elapsed, 1.5)
            self.assertEqual(eng.ctl_waiters, 0)

            s2 = {GRAMMAR_KEY: gid2, GRAMMAR_SPEC_KEY: spec2, GRAMMAR_TOOL_KEY: gtool}
            res["r2"] = [t for t in eng.generate([5, 6, 7, 8], 40, s2, threading.Event()) if t is not None]
            t1.join(timeout=15)
            self.assertFalse(t1.is_alive())
            self.assertTrue(res.get("r1"))
            self.assertTrue(res.get("r2"))
            self.assertEqual(eng.ctl_waiters, 0)

            lines = log_file.read_text(encoding="utf-8").splitlines()
            r1_bgen = [ln for ln in lines if ln.startswith("BGEN ") and f"grammar={gid1}" in ln]
            r2_gcomp = [ln for ln in lines if ln.startswith(f"GCOMP {gid2} ")]
            self.assertGreaterEqual(len(r1_bgen), 1, lines)
            self.assertIn("greplay=", r1_bgen[0], lines)
            self.assertEqual(len(r2_gcomp), 1, lines)

    def test_solo_grammar_miss_followed_by_replay_failed_falls_back_unconstrained(self):
        tok = ToolGrammarTokenizer()
        open_id = tok.encode("<tool_call>", parse_special=True)[0]
        close_id = tok.encode("</tool_call>", parse_special=True)[0]
        gtool = f"{open_id}:{close_id}"
        gid, payload = structured.build_qwen_tool_call_structural_tag([
            {"name": "exec_command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
        ])
        spec = (gid, "structural_tag", False, payload)

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "solo_miss_replay.log"
            miss_file = tmp / "miss.txt"
            eng = self._start_subproc_engine(
                script, log_file, batch=0, miss_once=miss_file,
                reply="recovered ok", extra_args=["--grammar-tool", "--replay-fail-on-greplay"],
            )
            ok, err, _ = eng.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok, err)
            miss_file.write_text(gid, encoding="utf-8")

            sampling = {GRAMMAR_KEY: gid, GRAMMAR_SPEC_KEY: spec, GRAMMAR_TOOL_KEY: gtool, GRAMMAR_REPLAY_KEY: 2}
            out = [t for t in eng.generate([1, 2, 3, 4], 32, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(t for t in out if t < 256).decode("utf-8"), "recovered ok")

            lines = log_file.read_text(encoding="utf-8").splitlines()
            gen_lines = [ln for ln in lines if ln.startswith("GEN ")]
            gcomp_lines = [ln for ln in lines if ln.startswith(f"GCOMP {gid} ")]
            self.assertEqual(len(gcomp_lines), 2, lines)  # initial + recompile after grammar_miss
            # Attempt 1: grammar_miss -> Attempt 2: grammar_replay_failed -> Attempt 3: unconstrained (grammar=None)
            self.assertEqual(len(gen_lines), 3, lines)
            self.assertIn(f"grammar={gid}", gen_lines[0])
            self.assertIn("greplay=2", gen_lines[0])
            self.assertIn(f"grammar={gid}", gen_lines[1])
            self.assertIn("greplay=2", gen_lines[1])
            self.assertIn("grammar=None", gen_lines[2])
            self.assertNotIn("greplay=", gen_lines[2])

    def test_batched_bgen_to_solo_handback_recovers_grammar_miss_and_replay_failed(self):
        tok = ToolGrammarTokenizer()
        open_id = tok.encode("<tool_call>", parse_special=True)[0]
        close_id = tok.encode("</tool_call>", parse_special=True)[0]
        gtool = f"{open_id}:{close_id}"
        gid, payload = structured.build_qwen_tool_call_structural_tag([
            {"name": "exec_command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
        ])
        spec = (gid, "structural_tag", False, payload)

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "handback.log"
            miss_file = tmp / "miss.txt"
            eng = self._start_subproc_engine(
                script, log_file, batch=2, miss_once=miss_file, step=0.02,
                reply="0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMN",
                extra_args=["--grammar-tool", "--slot-cache", "--replay-fail-on-greplay"],
            )
            ok, err, _ = eng.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok, err)

            # Force Request A onto BGEN first by holding slot 1 busy until Request A has admitted and emitted tokens,
            # then free slot 1 so _may_go_solo() hands Request A back to solo GEN with len(out) > 0 and greplay > 0.
            # Prime miss_file BEFORE solo hand-back so the hand-back leg hits grammar_miss AND THEN grammar_replay_failed!
            with eng.slot_cv:
                eng.slot_busy[1] = True

            res = {}
            sampling = {GRAMMAR_KEY: gid, GRAMMAR_SPEC_KEY: spec, GRAMMAR_TOOL_KEY: gtool}

            def run_req_a():
                res["a"] = [t for t in eng.generate([1, 2, 3, 4], 64, sampling, threading.Event()) if t is not None]

            ta = threading.Thread(target=run_req_a, daemon=True)
            ta.start()
            deadline = time.monotonic() + 5.0
            while not log_file.exists() or f"BGEN slot=0 grammar={gid}" not in log_file.read_text(encoding="utf-8"):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            time.sleep(0.06)  # let slot 0 emit >1 token so len(out) > 0 before solo hand-back
            miss_file.write_text(gid, encoding="utf-8")
            with eng.slot_cv:
                eng.slot_busy[1] = False
                eng.slot_cv.notify_all()

            ta.join(timeout=15)
            self.assertFalse(ta.is_alive())
            self.assertTrue(res.get("a"))

            lines = log_file.read_text(encoding="utf-8").splitlines()
            bgen_lines = [ln for ln in lines if ln.startswith("BGEN ") and f"grammar={gid}" in ln]
            gen_lines = [ln for ln in lines if ln.startswith("GEN ")]
            gcomp_lines = [ln for ln in lines if ln.startswith(f"GCOMP {gid} ")]
            self.assertEqual(len(bgen_lines), 1, lines)
            self.assertEqual(len(gcomp_lines), 2, lines)  # initial + recompile on hand-back grammar_miss
            # Hand-back solo leg (len(out) == solo_from > 0):
            # 1) grammar_miss -> recompile, 2) grammar_replay_failed -> unconstrained fallback, 3) unconstrained GEN completes!
            self.assertEqual(len(gen_lines), 3, lines)
            self.assertIn(f"grammar={gid}", gen_lines[0])
            self.assertIn("greplay=", gen_lines[0])
            self.assertIn(f"grammar={gid}", gen_lines[1])
            self.assertIn("greplay=", gen_lines[1])
            self.assertIn("grammar=None", gen_lines[2])
            self.assertNotIn("greplay=", gen_lines[2])

    def test_batch_engine_json_grammar_uses_solo_gen_and_promotes_with_greplay(self):
        schema_json = json.dumps(SCHEMA_SIMPLE, separators=(",", ":"))
        gid = hashlib.sha256(f"json_schema:1:{schema_json}".encode("utf-8")).hexdigest()[:16]
        spec = (gid, "json_schema", True, schema_json)

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)

            # A: Alone json_schema request on --batch 2 engine with grammar_tool=1 uses Solo GEN (zero BGEN, no greplay)
            log_solo = tmp / "json_solo.log"
            eng = self._start_subproc_engine(
                script, log_solo, batch=2, reply='{"answer":"ok","count":1}', extra_args=["--grammar-tool"],
            )
            ok, err, _ = eng.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok, err)

            sampling = {GRAMMAR_KEY: gid, GRAMMAR_SPEC_KEY: spec}
            out = [t for t in eng.generate([1, 2, 3, 4], 64, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(t for t in out if t < 256).decode("utf-8"), '{"answer":"ok","count":1}')
            lines = log_solo.read_text(encoding="utf-8").splitlines()
            gen_lines = [ln for ln in lines if ln.startswith("GEN ") and f"grammar={gid}" in ln]
            bgen_lines = [ln for ln in lines if ln.startswith("BGEN ")]
            self.assertEqual(len(gen_lines), 1, lines)
            self.assertEqual(bgen_lines, [], lines)
            self.assertNotIn("greplay=", gen_lines[0], lines)

            # B: Solo GEN interrupted by concurrent request promotes to BGEN with greplay=<len(out)>
            #    (tested both without gtrig and with thinking gtrig)
            for tag, extra_sampling in (("plain", {}), ("gtrig", {GRAMMAR_TRIG_KEY: "256"})):
                log_prom = tmp / f"json_prom_{tag}.log"
                eng2 = self._start_subproc_engine(
                    script, log_prom, batch=2, step=0.04,
                    reply='{"answer":"0123456789abcdefghij","count":7}', extra_args=["--grammar-tool"],
                )
                ok2, err2, _ = eng2.compile_grammar(*spec, stop_ids={257})
                self.assertTrue(ok2, err2)

                res = {}
                s1 = {**sampling, **extra_sampling}

                def run_first():
                    res["first"] = [t for t in eng2.generate([1, 2, 3, 4], 64, s1, threading.Event()) if t is not None]

                def run_second():
                    res["second"] = [t for t in eng2.generate([5, 6, 7, 8], 64, {}, threading.Event()) if t is not None]

                t1 = threading.Thread(target=run_first, daemon=True)
                t1.start()
                deadline = time.monotonic() + 5.0
                while not log_prom.exists() or "GEN " not in log_prom.read_text(encoding="utf-8"):
                    if time.monotonic() > deadline:
                        break
                    time.sleep(0.01)
                time.sleep(0.12)
                t2 = threading.Thread(target=run_second, daemon=True)
                t2.start()
                t1.join(timeout=15)
                t2.join(timeout=15)
                self.assertFalse(t1.is_alive())
                self.assertFalse(t2.is_alive())
                self.assertTrue(res.get("first"))
                self.assertTrue(res.get("second"))

                prom_lines = log_prom.read_text(encoding="utf-8").splitlines()
                prom_gen = [ln for ln in prom_lines if ln.startswith("GEN ") and f"grammar={gid}" in ln]
                prom_bgen = [ln for ln in prom_lines if ln.startswith("BGEN ") and f"grammar={gid}" in ln]
                self.assertGreaterEqual(len(prom_gen), 1, (tag, prom_lines))
                self.assertGreaterEqual(len(prom_bgen), 1, (tag, prom_lines))
                self.assertNotIn("greplay=", prom_gen[0], (tag, prom_lines))
                self.assertIn("greplay=", prom_bgen[0], (tag, prom_lines))
                self.assertGreater(int(prom_bgen[0].split("greplay=")[1].split()[0]), 0, (tag, prom_lines))
                if tag == "gtrig":
                    self.assertIn("gtrig=256", prom_gen[0], prom_lines)
                    self.assertIn("gtrig=256", prom_bgen[0], prom_lines)

            # C: BGEN request left alone (slot_busy[1] freed) promotes back to Solo GEN with greplay=<len(out)>
            log_hb = tmp / "json_handback.log"
            eng3 = self._start_subproc_engine(
                script, log_hb, batch=2, step=0.02,
                reply='{"answer":"0123456789abcdefghijklmnopqrstuvwxyz","count":9}',
                extra_args=["--grammar-tool", "--slot-cache"],
            )
            ok3, err3, _ = eng3.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok3, err3)
            with eng3.slot_cv:
                eng3.slot_busy[1] = True

            hb_res = {}

            def run_hb():
                hb_res["a"] = [t for t in eng3.generate([1, 2, 3, 4], 80, sampling, threading.Event()) if t is not None]

            ta = threading.Thread(target=run_hb, daemon=True)
            ta.start()
            deadline = time.monotonic() + 5.0
            while not log_hb.exists() or f"BGEN slot=0 grammar={gid}" not in log_hb.read_text(encoding="utf-8"):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            time.sleep(0.06)
            with eng3.slot_cv:
                eng3.slot_busy[1] = False
                eng3.slot_cv.notify_all()
            ta.join(timeout=15)
            self.assertFalse(ta.is_alive())
            self.assertTrue(hb_res.get("a"))

            hb_lines = log_hb.read_text(encoding="utf-8").splitlines()
            hb_bgen = [ln for ln in hb_lines if ln.startswith("BGEN ") and f"grammar={gid}" in ln]
            hb_gen = [ln for ln in hb_lines if ln.startswith("GEN ") and f"grammar={gid}" in ln]
            self.assertEqual(len(hb_bgen), 1, hb_lines)
            self.assertGreaterEqual(len(hb_gen), 1, hb_lines)
            self.assertIn("greplay=", hb_gen[0], hb_lines)
            self.assertGreater(int(hb_gen[0].split("greplay=")[1].split()[0]), 0, hb_lines)

    def test_batch_engine_json_grammar_replay_failed_raises_without_unconstrained_fallback(self):
        schema_json = json.dumps(SCHEMA_SIMPLE, separators=(",", ":"))
        gid = hashlib.sha256(f"json_schema:1:{schema_json}".encode("utf-8")).hexdigest()[:16]
        spec = (gid, "json_schema", True, schema_json)
        sampling = {GRAMMAR_KEY: gid, GRAMMAR_SPEC_KEY: spec}

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "json_replay_fail.log"
            eng = self._start_subproc_engine(
                script, log_file, batch=2, step=0.02,
                reply='{"answer":"0123456789abcdefghijklmnopqrstuvwxyz","count":9}',
                extra_args=["--grammar-tool", "--slot-cache", "--replay-fail-on-greplay"],
            )
            ok, err, _ = eng.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok, err)

            # Hold slot 1 busy so request starts on BGEN, then release slot 1 to trigger hand-back with greplay > 0.
            with eng.slot_cv:
                eng.slot_busy[1] = True

            caught = []

            def run_req():
                try:
                    for _ in eng.generate([1, 2, 3, 4], 80, sampling, threading.Event()):
                        pass
                except BaseException as exc:  # noqa: BLE001
                    caught.append(exc)

            ta = threading.Thread(target=run_req, daemon=True)
            ta.start()
            deadline = time.monotonic() + 5.0
            while not log_file.exists() or f"BGEN slot=0 grammar={gid}" not in log_file.read_text(encoding="utf-8"):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            time.sleep(0.06)
            with eng.slot_cv:
                eng.slot_busy[1] = False
                eng.slot_cv.notify_all()
            ta.join(timeout=15)
            self.assertFalse(ta.is_alive())

            # Strict JSON response_format must propagate ValueError, NEVER silently fall back to unconstrained!
            self.assertEqual(len(caught), 1, caught)
            self.assertIsInstance(caught[0], ValueError)
            self.assertIn("grammar_replay_failed", str(caught[0]))

            lines = log_file.read_text(encoding="utf-8").splitlines()
            gen_lines = [ln for ln in lines if ln.startswith("GEN ")]
            self.assertEqual(len(gen_lines), 1, lines)
            self.assertIn(f"grammar={gid}", gen_lines[0], lines)
            self.assertIn("greplay=", gen_lines[0], lines)
            self.assertFalse(any("grammar=None" in ln for ln in lines), lines)

            # Also verify Solo -> BGEN promotion path (server.py BGEN replay_failed handler) raises ValueError
            # on strict JSON response_format without falling back to unconstrained BGEN.
            log_prom = tmp / "json_prom_replay_fail.log"
            eng2 = self._start_subproc_engine(
                script, log_prom, batch=2, step=0.04,
                reply='{"answer":"0123456789abcdefghij","count":7}',
                extra_args=["--grammar-tool", "--replay-fail-on-greplay"],
            )
            ok2, err2, _ = eng2.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok2, err2)

            prom_caught = []
            prom_res = {}

            def run_first():
                try:
                    for _ in eng2.generate([1, 2, 3, 4], 64, sampling, threading.Event()):
                        pass
                except BaseException as exc:  # noqa: BLE001
                    prom_caught.append(exc)

            def run_second():
                prom_res["second"] = [t for t in eng2.generate([5, 6, 7, 8], 64, {}, threading.Event()) if t is not None]

            t1 = threading.Thread(target=run_first, daemon=True)
            t1.start()
            deadline = time.monotonic() + 5.0
            while not log_prom.exists() or "GEN " not in log_prom.read_text(encoding="utf-8"):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            time.sleep(0.12)
            t2 = threading.Thread(target=run_second, daemon=True)
            t2.start()
            t1.join(timeout=15)
            t2.join(timeout=15)
            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertTrue(prom_res.get("second"))

            self.assertEqual(len(prom_caught), 1, prom_caught)
            self.assertIsInstance(prom_caught[0], ValueError)
            self.assertIn("grammar_replay_failed", str(prom_caught[0]))

            prom_lines = log_prom.read_text(encoding="utf-8").splitlines()
            r1_bgen = [ln for ln in prom_lines if ln.startswith("BGEN ") and f"grammar={gid}" in ln]
            unconstrained_reqs = [
                ln for ln in prom_lines
                if (ln.startswith("GEN ") or ln.startswith("BGEN ")) and "grammar=None" in ln
            ]
            self.assertEqual(len(r1_bgen), 1, prom_lines)
            self.assertIn("greplay=", r1_bgen[0], prom_lines)
            # Only request 2 ran unconstrained (either Solo GEN after req 1 aborted or BGEN); req 1 never fell back.
            self.assertEqual(len(unconstrained_reqs), 1, prom_lines)
            self.assertFalse(any(ln.startswith("BGEN slot=0 ") and "grammar=None" in ln for ln in prom_lines), prom_lines)

    def test_batch_engine_json_grammar_decode_quantum_yield_carries_greplay(self):
        schema_json = json.dumps(SCHEMA_SIMPLE, separators=(",", ":"))
        gid = hashlib.sha256(f"json_schema:1:{schema_json}".encode("utf-8")).hexdigest()[:16]
        spec = (gid, "json_schema", True, schema_json)
        sampling = {GRAMMAR_KEY: gid, GRAMMAR_SPEC_KEY: spec}

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "json_quantum.log"
            eng = self._start_subproc_engine(
                script, log_file, batch=2, step=0.015,
                reply='{"answer":"0123456789abcdefghijklmnopqrstuvwxyz","count":9}',
                extra_args=["--grammar-tool", "--slot-cache"],
            )
            eng.max_active_decode = 1
            eng.decode_quantum = 8
            ok, err, _ = eng.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok, err)

            res = {}
            errors = []

            def run_r1():
                try:
                    res["r1"] = [t for t in eng.generate([1, 2, 3, 4], 80, sampling, threading.Event()) if t is not None]
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            def run_r2():
                try:
                    res["r2"] = [t for t in eng.generate([5, 6, 7, 8], 80, {}, threading.Event()) if t is not None]
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t1 = threading.Thread(target=run_r1, daemon=True)
            t2 = threading.Thread(target=run_r2, daemon=True)
            t1.start()
            # Wait for Request 1 to start, then start Request 2 so both compete for the single decode permit
            deadline = time.monotonic() + 5.0
            while not log_file.exists() or ("GEN " not in log_file.read_text(encoding="utf-8") and "BGEN " not in log_file.read_text(encoding="utf-8")):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            time.sleep(0.03)
            t2.start()
            t1.join(timeout=15)
            t2.join(timeout=15)
            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(res.get("r1"))
            self.assertTrue(res.get("r2"))

            lines = log_file.read_text(encoding="utf-8").splitlines()
            r1_bgens = [ln for ln in lines if ln.startswith("BGEN ") and f"grammar={gid}" in ln]
            # Request 1 ran multiple BGEN legs across decode-quantum yield, each resumption carrying greplay > 0.
            self.assertGreaterEqual(len(r1_bgens), 2, lines)
            greplays = [int(ln.split("greplay=")[1].split()[0]) for ln in r1_bgens if "greplay=" in ln]
            self.assertGreaterEqual(len(greplays), 2, lines)
            self.assertTrue(all(g > 0 for g in greplays), lines)
            self.assertGreater(greplays[-1], greplays[0], lines)

    def test_legacy_batch_engine_without_grammar_tool_keeps_json_grammar_on_bgen(self):
        schema_json = '{"type":"object"}'
        gid = hashlib.sha256(f"json_object:0:{schema_json}".encode("utf-8")).hexdigest()[:16]
        spec = (gid, "json_object", False, schema_json)

        with _fake_engine_dir(self) as d:
            tmp = Path(d)
            script = self._write_fake_engine(tmp)
            log_file = tmp / "legacy_json.log"
            # Legacy Step-1 engine: grammar=1 without --grammar-tool
            eng = self._start_subproc_engine(script, log_file, batch=2, reply='{"legacy":true}')
            self.assertEqual(eng.info.get("grammar"), 1)
            self.assertNotIn("grammar_tool", eng.info)
            ok, err, _ = eng.compile_grammar(*spec, stop_ids={257})
            self.assertTrue(ok, err)

            sampling = {GRAMMAR_KEY: gid, GRAMMAR_SPEC_KEY: spec}
            out = [t for t in eng.generate([65, 66], 64, sampling, threading.Event()) if t is not None]
            self.assertEqual(bytes(t for t in out if t < 256).decode("utf-8"), '{"legacy":true}')

            lines = log_file.read_text(encoding="utf-8").splitlines()
            gen_lines = [ln for ln in lines if ln.startswith("GEN ")]
            bgen_lines = [ln for ln in lines if ln.startswith("BGEN ")]
            self.assertEqual(gen_lines, [], lines)
            self.assertEqual(len(bgen_lines), 1, lines)
            self.assertNotIn("greplay=", bgen_lines[0], lines)


if __name__ == "__main__":
    unittest.main()
