"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the head part. `serve.server` imports these names back,
so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

import collections
import os
import re
import sys
from pathlib import Path


PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")   # the picture formats a request may send (Pillow decodes them)


IM_END = "<|im_end|>"


IMAGE_PAD = "<|image_pad|>"


def rttime_limit_note() -> str:
    """#3238: Linux only. A hard RLIMIT_RTTIME that is not unlimited (PipeWire's client module sets it to 0 when rtkit is
    missing; every program started from that desktop inherits it) makes the kernel SIGKILL a process as soon as it
    checks a thread with an armed CPU timer, with no OOM kill and no message. Returns one sentence naming the cause and
    the fix, or "" when the limit is unlimited, the platform has no such limit or it cannot be read."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_RTTIME)
    except (ImportError, AttributeError, OSError, ValueError):
        return ""
    if hard == resource.RLIM_INFINITY:
        return ""
    return (f"This session has a real-time CPU limit (RLIMIT_RTTIME hard limit {hard}; the desktop's audio system sets "
            "it to 0 when rtkit is not installed). Linux can then end a program with signal 9 for no visible reason. "
            "Install rtkit, or start PolyStrata outside the desktop session's limits, for example: "
            "systemd-run --user --collect -p LimitRTTIME=infinity -- strata serve ...")


LEFTOVER_SETTLE_S = 120.0       # #4051: how long an engine ended at a start is waited for to give its memory back


def listen_problem(host: str, port: int, e: OSError) -> str:
    """#769: why the server cannot listen.  Only an address that is taken says "already in use"; anything else (a port
    Windows keeps reserved, an address this PC does not have, no permission) says what the OS said."""
    import errno
    code = getattr(e, "winerror", None) or e.errno
    if code in (errno.EADDRINUSE, 10048):
        return (f"port {port} is already in use - is PolyStrata (or another server) already running? "
                f"Close it, or start this one with a different --port")
    what = e.strerror or str(e)
    if code in (10013, errno.EACCES):
        if sys.platform == "win32":
            hint = ("Windows may keep this port for itself (see `netsh int ipv4 show excludedportrange protocol=tcp`) "
                    "or a firewall rule forbids it: start this one with a different --port")
        else:
            hint = ("This system does not allow it (on Linux and macOS, ports below 1024 need administrator rights): "
                    "start this one with a different --port")
    elif code in (10049, errno.EADDRNOTAVAIL):
        hint = f"{host} is not an address of this PC: check \"host\" in the model's strata-<model>.json or --host"
    else:
        hint = "check --host and --port"
    return f"cannot listen on {host}:{port}: {what} [{code}]. {hint}"


def write_temporary(path: Path, parts: list) -> None:
    """#874: write `parts` (files) one after the other into `path`; on Windows with FILE_ATTRIBUTE_TEMPORARY
    (os.O_SHORT_LIVED), so the file normally never reaches the drive before it is deleted."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_SHORT_LIVED", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
        for part in parts:
            f.write(Path(part).read_bytes())


# #458: the trailing effort turn ("effort_position": "end"); low is the template's own sentence, medium (which the
# template says nothing for: no xhigh sentence is medium there) says it, since the xhigh one stays at the top
EFFORT_TURN = "<|im_start|>system\n{}<|im_end|>\n"


EFFORT_TEXT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                      "conclusion without unnecessary elaboration.",
               "medium": "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary "
                         "elaboration.",
               # the template's own xhigh sentence (chat_template.jinja), which #728's recovery swaps for the low one
               "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
                        "clarity in the final answer."}


VISION_START = "<|vision_start|>"


# #606: a reply that repeats one token this many times in a row is ended there ("length"): a model in a loop, or a
# broken state that answers one token forever (an issue saw 36,689 tokens of "!"). The config's "repeat_stop_tokens"
# sets it; 0 turns it off.
REPEAT_STOP_TOKENS = 256


ANSWER_ROOM_MIN_CAP = 1024    # 0.1.45: from this max_tokens on, thinking without a budget is closed early enough to leave room to answer


ANSWER_RESERVE_MIN = 512     # #984: the tokens kept for the answer when a thinking budget is cut down to fit max_tokens


FIT_MIN_ROOM = 1024          # #5924: fit_max_tokens never shortens max_tokens below this (a 400 instead; see fit_floor)


def fit_floor(ctx: int) -> int:
    """#5924: the least room fit_max_tokens shortens a max_tokens to: FIT_MIN_ROOM (thinking plus an answer or a tool
    call), at most a quarter of a small context (test and tiny contexts keep their shortening)."""
    return max(1, min(FIT_MIN_ROOM, (ctx - CTX_SLACK) // 4))


# #123: what closes the thinking when it reaches reasoning_budget_tokens (the model's own end-of-thinking tag after it)
# #1053 (opt-in "reasoning_close_retry": true): a reply that ends on its stop token still inside <think>, with no answer
# and no call, is continued once with the thinking closed (the same way the budget's wrap-up closes it)
REASONING_CLOSE = "\n</think>\n\n"


REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"


# The budget's pass to an engine that says "hold" in READY carries GEN hold=N:ID (N: the reasoning tokens left, ID: the one
# token of </think>): the engine stops there with its session at exactly the tokens it sent, so the next pass (+ the wrap-up)
# continues from the live session.  Without it the engine ran a window or two past the cut, and the next pass read the
# whole reasoning again from the checkpoint before it.  The server's own key in `sampling`, never a client's.
HOLD_KEY = "_strata_hold"

# Static system/tools prefix boundary (`GEN` / `BGEN` `prefix_at=POS`) for engines that advertise `prefix_at=1`
# and `shared_prefix_mib > 0` in INFO.  The server's own key in `sampling`, never a client's.
PREFIX_AT_KEY = "_strata_prefix_at"

# Extra explicit KV cache breakpoint positions (`GEN` / `BGEN` `extra_marks=p1,p2,...`) for engines that advertise
# `radix_prefix=1` in INFO.  The server's own key in `sampling`, never a client's.
EXTRA_MARKS_KEY = "_strata_extra_marks"

# Constrained decoding (grammar-guided JSON output and token-triggered tool-call grammar) keys for engines
# that advertise `grammar=1` / `grammar_tool=1` in INFO. Server-internal keys in `sampling`, never accepted from a client.
GRAMMAR_KEY = "_strata_grammar"
GRAMMAR_TRIG_KEY = "_strata_gtrig"
GRAMMAR_BAN_KEY = "_strata_gban"
GRAMMAR_SPEC_KEY = "_strata_grammar_spec"
GRAMMAR_TOOL_KEY = "_strata_gtool"
GRAMMAR_REPLAY_KEY = "_strata_greplay"


# #728: opt-in handling of reasoning that loops (which the single-token guard above cannot see).
# "stop" ends the reply; "recover" (or true) swaps the xhigh instruction for low and keeps going.
# "wrap" also detects repeated short lines and closes the thinking without changing sampling. Default: false.
HIGH_EFFORT = EFFORT_TEXT["xhigh"]


LOW_EFFORT = EFFORT_TEXT["low"]


LOOP_CHECK_EVERY = 512           # output tokens between two looks at the reasoning (at a clean parser boundary)


LOOP_WRAP_CHECK_EVERY = 128      # faster cadence in opt-in "wrap" mode so short hesitation loops wrap early


LOOP_COVERAGE = 0.25             # the share of the last 2,000 words inside 12-word passages seen three times


LOOP_HESITATION_THRESHOLD = 0.65  # hesitation score threshold for short-line action-stub loops in <think>


LOOP_HISTORY_WORDS = 30000       # how far back the passages are counted (bounds the cost of a look)


LOOP_TAIL_CHARS = 2048           # chars at the end of the reasoning also checked for a short period (#1753)


LOOP_TAIL_PERIOD = 64            # a period at most this long in that tail reads as a fully repeated window


DEGENERATE_ORPHAN_TAG_LIMIT = 8     # consecutive orphan/malformed structural tags in answering/tool-call phase
DEGENERATE_LOOP_WINDOW = 128        # minimum repeating token span for short periods (p <= 42)
DEGENERATE_LOOP_MAX_PERIOD = 128    # max repeating period (covers 68..78-tok 3-bit prose+tag loops)
DEGENERATE_LOOP_MIN_CYCLES = 3      # require >= 3 exact verbatim cycles (span = max(128, 3 * p) <= 384)
DEGENERATE_NESTED_TAG_LIMIT = 4     # nested </reasoning> + <tool_call> pairs inside an open call after malformed markup
_DEGENERATE_LOOP_KEEP = DEGENERATE_LOOP_MAX_PERIOD * DEGENERATE_LOOP_MIN_CYCLES

_ORPHAN_STRUCT_TAG_RE = re.compile(
    r"</?(?:think|reasoning|thought|tool_call)>|</(?:function|parameter|invoke)>|<tool_call>[ \t]*[^\s<>]{1,40}>",
    re.IGNORECASE,
)
_MALFORMED_TOOL_OPEN_RE = re.compile(
    r"<tool_call>[ \t]*(?!<function=|</?invoke\b|<parameter=|\{)[^\s<>]{1,40}>",
    re.IGNORECASE,
)
_LOOP_STRUCT_TAG_RE = re.compile(
    r"</?(?:think|reasoning|thought|tool_call|function|parameter|invoke)\b|<function=|<parameter=",
    re.IGNORECASE,
)
_NESTED_THINK_CLOSE_RE = re.compile(r"</(?:think|reasoning|thought)>", re.IGNORECASE)
_NESTED_TOOL_OPEN_RE = re.compile(r"<tool_call>", re.IGNORECASE)
_TRIVIAL_LOOP_UNIT_RE = re.compile(r"[\s{}\[\](),:;|_\-=*#`\"'.+/\\<>]+")


def trailing_orphan_structural_tags(text: str, limit: int = DEGENERATE_ORPHAN_TAG_LIMIT) -> int:
    """Count consecutive trailing orphan/malformed LLM structural tags separated only by whitespace.
    Linear O(len(tail)) backwards scan with zero backtracking."""
    s = text[-512:].rstrip()
    pos = len(s)
    count = 0
    while pos > 0 and s[pos - 1] == ">":
        lt = s.rfind("<", 0, pos)
        if lt < 0:
            break
        if not _ORPHAN_STRUCT_TAG_RE.fullmatch(s[lt:pos]):
            break
        count += 1
        if count >= limit:
            return count
        pos = lt
        while pos > 0 and s[pos - 1].isspace():
            pos -= 1
    return count


class DegenerateLoopGuard:
    """Conservative circuit breaker for 3-bit malformed tool-call / orphan structural-tag loops during
    answering (`content`) and tool-call (`call`/`json`/`invoke`) phases.

    Triggers only on:
      (a) >= 8 consecutive orphan/malformed structural tags (</think>, </reasoning>, <tool_call>,
          </tool_call>, <tool_call>bash>, </function>, </parameter>, </invoke>),
      (b) exact verbatim repeating token n-gram (period 1..128, span = max(128, 3 * period)) whose
          repeating unit carries an LLM structural/tool tag (including across the cycle boundary),
          or repeats non-trivial content after malformed `<tool_call>` markup, or
      (c) after malformed `<tool_call>` markup, >= 4 `</reasoning>`/`</think>` closers AND >= 4 nested
          `<tool_call>` tags inside the same unclosed tool call (catches non-verbatim alternating loops).

    Designed for zero false positives on valid code, nested braces, indentation, JSON arrays,
    markdown tables (including valid `write` tool calls with repetitive JSON/markdown rows),
    repeated test assertions, HTML/JSX tags, and Chinese/English prose."""

    def __init__(self, tok):
        self._tok = tok
        self._ids: list[int] = []
        self._text: str = ""
        self.has_malformed_tool: bool = False
        self._in_call: bool = False
        self._call_tail: str = ""
        self._nested_think_closers: int = 0
        self._nested_tool_opens: int = 0

    def fast_path_ok(self) -> bool:
        """True when plain-text tokens without '<', '>', or '[' cannot trigger loop termination."""
        return (
            not self.has_malformed_tool
            and not self._in_call
            and "<" not in self._text
            and "[|" not in self._text
        )

    def record_plain_batch(self, token_ids, text: str) -> None:
        """Mirror per-token _ids and _text tracking for a plain content burst."""
        self._ids.extend(token_ids)
        if len(self._ids) > _DEGENERATE_LOOP_KEEP * 2:
            del self._ids[:-_DEGENERATE_LOOP_KEEP]
        if text:
            self._text = (self._text + text)[-1024:]

    def reset(self) -> None:
        self._ids.clear()
        self._text = ""
        self.has_malformed_tool = False
        self._in_call = False
        self._call_tail = ""
        self._nested_think_closers = 0
        self._nested_tool_opens = 0

    def feed(self, token_id: int, piece: str, *, state: str, malformed_tool: bool = False) -> str | None:
        if state not in ("content", "call", "json", "invoke"):
            return None
        self._ids.append(token_id)
        if len(self._ids) > _DEGENERATE_LOOP_KEEP * 2:
            del self._ids[:-_DEGENERATE_LOOP_KEEP]
        if piece:
            self._text = (self._text + piece)[-1024:]
        if malformed_tool:
            self.has_malformed_tool = True
        elif ">" in piece and "<tool_call>" in self._text[-96:].lower():
            if _MALFORMED_TOOL_OPEN_RE.search(self._text[-96:]):
                self.has_malformed_tool = True

        # Track nested structural-tag storms inside an unclosed tool call after malformed markup
        if state in ("call", "json", "invoke"):
            if not self._in_call:
                self._in_call = True
                self._call_tail = ""
                self._nested_think_closers = 0
                self._nested_tool_opens = 0
            elif piece:
                prev_tail = self._call_tail
                combined = prev_tail + piece
                if self.has_malformed_tool and ">" in piece:
                    cut = len(prev_tail)
                    for m in _NESTED_THINK_CLOSE_RE.finditer(combined):
                        if m.end() > cut:
                            self._nested_think_closers += 1
                    for m in _NESTED_TOOL_OPEN_RE.finditer(combined):
                        if m.end() > cut:
                            self._nested_tool_opens += 1
                    if (self._nested_think_closers >= DEGENERATE_NESTED_TAG_LIMIT
                            and self._nested_tool_opens >= DEGENERATE_NESTED_TAG_LIMIT):
                        return (f"nested_malformed_tool_loop("
                                f"thinks={self._nested_think_closers},calls={self._nested_tool_opens})")
                self._call_tail = combined[-32:]
        elif self._in_call:
            self._in_call = False
            self._call_tail = ""
            self._nested_think_closers = 0
            self._nested_tool_opens = 0

        # (a) Consecutive orphan / malformed structural tags (only check when a tag closes)
        if ">" in piece:
            tag_run = trailing_orphan_structural_tags(self._text, DEGENERATE_ORPHAN_TAG_LIMIT)
            if tag_run >= DEGENERATE_ORPHAN_TAG_LIMIT:
                return f"orphan_structural_tags({tag_run})"

        # (b) Exact repeating token n-gram loop (period 1..128, span = max(128, 3 * period))
        n_ids = len(self._ids)
        if n_ids >= DEGENERATE_LOOP_WINDOW:
            ids = self._ids
            last_tok = ids[-1]
            max_p = min(DEGENERATE_LOOP_MAX_PERIOD, n_ids // DEGENERATE_LOOP_MIN_CYCLES)
            for p in range(1, max_p + 1):
                if ids[-1 - p] != last_tok or ids[-1 - 2 * p] != last_tok:
                    continue
                span = p * DEGENERATE_LOOP_MIN_CYCLES
                if span < DEGENERATE_LOOP_WINDOW:
                    span = DEGENERATE_LOOP_WINDOW
                if n_ids < span:
                    continue
                start = n_ids - span
                if ids[start + p:] == ids[start:n_ids - p]:
                    unit = self._tok.decode(ids[-p:])
                    if _LOOP_STRUCT_TAG_RE.search(unit + unit):
                        return f"repeating_tag_loop(period={p},tokens={span})"
                    if self.has_malformed_tool and unit.strip() and not _TRIVIAL_LOOP_UNIT_RE.fullmatch(unit):
                        return f"repeating_tool_loop(period={p},tokens={span})"
                    break
        return None


_HESITATION_FENCE_RE = re.compile(r"`{3,}|~{3,}")
_HESITATION_NON_PROSE_RE = re.compile(
    r'[{}\[\]=<>|;:/\\`()"#$]|^[-*+•](?:\s|$)|^\d+[.)]|^(?:true|false|null|none),?$', re.IGNORECASE
)
_HESITATION_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def reasoning_hesitation_score(text: str) -> float:
    """Score short prose loops like repeated 'Wait.' or 'Let me check.' in the last 16 non-empty lines.

    At least 15 lines in that window must be short prose. Earlier lines only establish whether a code fence is open.
    The score is between 0 and 1; compare it with LOOP_HESITATION_THRESHOLD.
    """
    window_lines = 16
    recent: collections.deque[str | None] = collections.deque(maxlen=window_lines)
    fence = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if fence:
            recent.append(None)
            if stripped.startswith(fence) and not stripped.strip(fence[0]):
                fence = ""
        elif marker := _HESITATION_FENCE_RE.match(stripped):
            fence = marker[0]
            recent.append(None)
        else:
            recent.append(line)
    if len(recent) < window_lines:
        return 0.0

    prose = []
    for line in recent:
        if line is None or line.expandtabs(4).startswith("    "):
            continue
        line = " ".join(line.split())
        if len(line) > 56 or _HESITATION_NON_PROSE_RE.search(line) or not any(c.isalpha() for c in line):
            continue
        words = tuple(_HESITATION_WORD_RE.findall(line.casefold().replace("’", "'")))
        if 1 <= len(words) <= 9:
            prose.append(words)
    if len(prose) < window_lines - 1:
        return 0.0
    counts = collections.Counter(prose)
    repeated_line_fraction = sum(count for count in counts.values() if count >= 2) / len(prose)
    words = [word for line in prose for word in line]
    distinct_word_fraction = len(set(words)) / len(words)
    if repeated_line_fraction >= 0.75 and distinct_word_fraction <= 0.42:
        return repeated_line_fraction
    if repeated_line_fraction >= 0.50 and distinct_word_fraction <= 0.35:
        return round(1.0 - distinct_word_fraction, 3)
    return 0.0


def reasoning_repeat_coverage(text):
    """Coverage of recent words by 12-word passages seen at least three times.

    Only reasoning is supplied. The history (the last LOOP_HISTORY_WORDS words) detects repeated verification passes
    separated by long code drafts; the recent window excludes old repetitions.  #1753: a loop can also be one long
    word (a 24k-digit string cycling an 11-digit pattern): the word split makes it a single word and no word count
    grows, and #606's token run never grows either (the tokenizer has no multi-digit tokens), so before the word
    count the last LOOP_TAIL_CHARS chars are checked for a period of at most LOOP_TAIL_PERIOD, and a periodic tail
    reads as full coverage: it is all of the recent output, repeated.
    """
    tail = text[-LOOP_TAIL_CHARS:].lower()
    if len(tail) == LOOP_TAIL_CHARS and any(tail[p:] == tail[:-p] for p in range(1, LOOP_TAIL_PERIOD + 1)):
        return 1.0
    words = re.findall(r"\w+|[^\w\s]", text.lower())[-LOOP_HISTORY_WORDS:]
    width, window = 12, 2000
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    counts = collections.Counter(grams)
    start = max(0, len(words) - window)
    covered = set()
    for i in range(start, len(grams)):
        if counts[grams[i]] >= 3:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)


_IM_START = "<|im_start|>"
_QWEN4_HIGH_EFFORTS = (
    "Reasoning effort is set to xhigh.",
    "Reasoning effort is set to high.",
)
_QWEN4_LOW_EFFORT = "Reasoning effort is set to low."
_QWEN4_LOW_OR_OFF = (
    _QWEN4_LOW_EFFORT,
    "Reasoning effort is set to off.",
)


def _encode_plain_safe(tok, text: str) -> list[int] | None:
    try:
        return tok.encode(text, parse_special=False)
    except KeyError:
        return None


def _encode_special_safe(tok, text: str) -> list[int] | None:
    try:
        return tok.encode(text, parse_special=True)
    except KeyError:
        return None


def _has_qwen4_header(head_text: str, sys_prefix: str, bodies: tuple[str, ...]) -> bool:
    for body in bodies:
        full = sys_prefix + body
        if head_text.startswith(full):
            after = len(full)
            if after == len(head_text) or head_text[after] == "\n":
                return True
    return False


def _find_subseq(seq, sub) -> int:
    n = len(sub)
    if n == 0 or n > len(seq):
        return -1
    first = sub[0]
    for i in range(len(seq) - n + 1):
        if seq[i] == first and seq[i:i + n] == sub:
            return i
    return -1


def focused_recovery_prompt(tok, ids, generated):
    """The prompt's ids with the high/xhigh/medium effort instruction replaced by the low one, then every token
    generated so far.  A splice of token ids: the prompt is never decoded and encoded again, so a literal `</think>`
    or vision marker in it (#537, #554) stays what it was.  Checks (1) Turn-0 already-low/off early exit, (2) #458's
    trailing real special-token `<|im_start|>system\\n` effort turn right before the final assistant turn (handling
    `low` -> None, `medium`/`xhigh` -> `low`), and (3) Turn-0 Qwen3.8 `HIGH_EFFORT` or Qwen4 native effort line right
    after `<|im_start|>system\\n` (requiring real special `<|im_start|>`/`<|im_end|>` token ids, so user text never
    counts).  None when already low or no native effort instruction is found.  No answer or end-of-thinking is
    inserted."""
    end = _encode_special_safe(tok, IM_END)
    if not end or len(end) != 1 or end[0] not in ids:
        return None
    end_id = end[0]
    first_end = ids.index(end_id)
    head = ids[:first_end]
    head_text = tok.decode(head)
    start = _encode_special_safe(tok, _IM_START)
    start_id = start[0] if start and len(start) == 1 else None
    sys_no_nl = _IM_START + "system"
    sys_prefix = sys_no_nl + "\n"
    real_turn0_sys = head_text.startswith(sys_prefix) and (start_id is None or (head and head[0] == start_id))
    if real_turn0_sys:
        # Turn-0 is already low/off (Qwen4 native line or Qwen3.8 LOW_EFFORT): never rewrite anything.
        if _has_qwen4_header(head_text, sys_prefix, _QWEN4_LOW_OR_OFF) or head_text.startswith(sys_prefix + LOW_EFFORT):
            return None
    is_qwen4_high = real_turn0_sys and _has_qwen4_header(head_text, sys_prefix, _QWEN4_HIGH_EFFORTS)

    # 1. #458 Qwen3.8 opt-in effort_position="end": check trailing real special-token `<|im_start|>system\n...<|im_end|>`
    # BEFORE Turn-0 so a trailing `low` turn blocks Turn-0 rewrite and a trailing `medium`/`xhigh` turn is spliced in place.
    if start_id is not None and not is_qwen4_high:
        last_end = len(ids) - 1
        while last_end > first_end and ids[last_end] != end_id:
            last_end -= 1
        if last_end > first_end:
            last_start = last_end - 1
            while last_start > first_end and ids[last_start] != start_id:
                last_start -= 1
            if last_start > first_end and end_id not in ids[last_start + 1:last_end]:
                tail_after = ids[last_end + 1:]
                after_start = None
                for idx, t in enumerate(tail_after):
                    if t == start_id:
                        after_start = idx
                        break
                if after_start is None:
                    tail_ok = not tok.decode(tail_after).strip()
                else:
                    gap = tail_after[:after_start]
                    rest = tail_after[after_start:]
                    tail_ok = (
                        not tok.decode(gap).strip()
                        and tok.decode(rest[:16]).startswith(_IM_START + "assistant")
                        and start_id not in rest[1:]
                    )
                if tail_ok:
                    turn = ids[last_start:last_end]
                    medium_effort = EFFORT_TEXT["medium"]
                    max_turn_len = len(sys_prefix) + max(len(HIGH_EFFORT), len(LOW_EFFORT), len(medium_effort)) + 16
                    if len(turn) <= max_turn_len:
                        turn_text = tok.decode(turn)
                        if turn_text == sys_prefix + LOW_EFFORT:
                            return None
                        if turn_text in (sys_prefix + medium_effort, sys_prefix + HIGH_EFFORT):
                            src_effort = medium_effort if turn_text == sys_prefix + medium_effort else HIGH_EFFORT
                            for pre in ("", "\n"):
                                old = _encode_plain_safe(tok, pre + src_effort)
                                if not old:
                                    continue
                                pos = _find_subseq(turn, old)
                                if pos >= 0 and pos + len(old) == len(turn):
                                    new = _encode_plain_safe(tok, pre + LOW_EFFORT)
                                    if new is not None:
                                        abs_pos = last_start + pos
                                        return ids[:abs_pos] + new + ids[abs_pos + len(old):] + list(generated)
                            return None

    # 2. Turn-0 system message (Qwen3.8 full sentence, then Qwen4 native effort line).
    if real_turn0_sys:
        if HIGH_EFFORT in head_text:
            old = _encode_plain_safe(tok, HIGH_EFFORT)
            new = _encode_plain_safe(tok, LOW_EFFORT)
            if old and new is not None:
                pos = _find_subseq(head, old)
                if pos >= 0:
                    return ids[:pos] + new + ids[pos + len(old):] + list(generated)
        if is_qwen4_high:
            i_no_nl = i_with_nl = None
            for idx in range(1, min(len(head), len(sys_prefix) + 1) + 1):
                piece = tok.decode(head[:idx])
                if piece == sys_no_nl:
                    i_no_nl = idx
                elif piece == sys_prefix:
                    i_with_nl = idx
                    break
                elif len(piece) >= len(sys_prefix):
                    break
            for body in _QWEN4_HIGH_EFFORTS:
                if not head_text.startswith(sys_prefix + body):
                    continue
                after_pos = len(sys_prefix) + len(body)
                if after_pos < len(head_text) and head_text[after_pos] != "\n":
                    continue
                for pre, start_idx in (("\n", i_no_nl), ("", i_with_nl)):
                    if start_idx is None:
                        continue
                    for suf in ("\n\n", "\n", ""):
                        if suf and not head_text.startswith(suf, after_pos):
                            continue
                        old = _encode_plain_safe(tok, pre + body + suf)
                        if not old:
                            continue
                        end_idx = start_idx + len(old)
                        if head[start_idx:end_idx] == old:
                            if suf or end_idx == len(head) or tok.decode(head[end_idx:end_idx + 1]).startswith("\n"):
                                new = _encode_plain_safe(tok, pre + _QWEN4_LOW_EFFORT + suf)
                                if new is not None:
                                    return ids[:start_idx] + new + ids[end_idx:] + list(generated)
    return None


LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")


KEEPALIVE_S = 10.0          # a held-back tool argument leaves the stream quiet: ping at least this often


# Anthropic clients add /v1/messages to their base URL themselves. A base URL that already ends in /v1 (copied from an OpenAI-style
# setup) makes them post /v1/v1/messages; these two paths mean the same as the real ones. Nothing else is aliased.
V1_V1_ALIASES = {"/v1/v1/messages": "/v1/messages", "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens"}


CTX_SLACK = 8               # `strata --serve` rejects prompt + max_new + 8 > context: keep the same margin here


class ContextOverflow(ValueError):
    """A request that does not fit the context (a 400 on every API). It keeps the numbers, so /v1/messages can also say it the way Anthropic's API
    does: a client that decides from the wording (Claude Code compacts on "prompt is too long", and shortens max_tokens on "input length and
    `max_tokens` exceed context limit") then does what it does for Anthropic's own error (#4838)."""

    def __init__(self, text, *, prompt, context, max_new=None, min_room=None):
        super().__init__(text)
        self.prompt, self.context, self.max_new, self.min_room = prompt, context, max_new, min_room

    def anthropic_text(self) -> str:
        if self.min_room:              # #5924: room left, but less than an answer needs: the client should compact
            return f"prompt is too long: {self.prompt} tokens > {self.context - CTX_SLACK - self.min_room} maximum; {self}"
        if self.max_new is None or self.prompt > self.context - CTX_SLACK - 1:     # the prompt alone leaves no room: the largest one that still leaves a token
            return f"prompt is too long: {self.prompt} tokens > {self.context - CTX_SLACK - 1} maximum; {self}"
        return f"input length and `max_tokens` exceed context limit: {self.prompt} + {self.max_new} > {self.context - CTX_SLACK}; {self}"


# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
RATE_WINDOW_S = 2.0


RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here


# #481: a running request whose engine prints nothing (no T, PP or any other line) for this long has lost step with the
# server (the engine's main thread waits, untimed, for its next command): the engine is ended and the request fails;
# the next request starts it again.  The config's "engine_silence_s" sets it (0: wait forever, as before).
ENGINE_SILENCE_S = 300.0


# Disk sessions: the longest allowance an engine may announce (`SWAIT <phase> <s>`) for one step that blocks in a
# single call (a file flush, the host->device transfer); the engine's own bound is the same (session_phase_limit_s).
SESSION_WAIT_MAX_S = 3600


# ... except while a prompt is read: a PP line comes once per chunk (up to 32768 tokens with --prefill auto, issue
# #282), and the slowest PCs read ~100 tok/s, so a first chunk can take minutes before the first line.  Until the first
# PP the wait adds the chunk's tokens at PP_FLOOR_TOK_S; after one, a chunk may take PP_SLACK x the last one's time.
PP_CHUNK_MAX = 32768


PP_FLOOR_TOK_S = 50.0


PP_SLACK = 3.0


def _timeout_env(name: str, default: float) -> float | None:
    try:
        v = float(os.environ.get(name, default))
    except ValueError:
        v = default
    return None if v <= 0 else v


PAR_COUNTERS = os.environ.get("STRATA_PAR_COUNTERS") == "1"   # research counters (queue wait for a slot), shown in /v1/status


# STRATA_COALESCE_PREFILL=N (research, PAR-H; needs the engine's BCO / BCOK lines): a request that takes the control lines
# for its admission also sends the prompts of up to N-1 requests still waiting for them (BCO <slot> <ids>, into free slots
# it reserves for them); the engine reads all the prompts in ONE layer-major pass, so the experts a layer streams are
# read once for all of them, and each waiting request then finds its prompt in its slot.  0: off.  Unset: on for an
# engine whose INFO says co_read=1 (strata-poly with --batch), up to its batch slots (_co_n() in server.py).
COALESCE_PREFILL = max(0, int(os.environ.get("STRATA_COALESCE_PREFILL") or 0))


COALESCE_TOKENS = max(256, int(os.environ.get("STRATA_COALESCE_TOKENS") or 16384))   # prompt tokens read together at most


COALESCE_WAIT_MS = max(0, int(os.environ.get("STRATA_COALESCE_WAIT_MS") or 0))       # a burst's later requests register within this long


# Adaptive: a read is shared (and the leader waits for its followers) only when this engine has seen at least
# COALESCE_MIN_REQS requests arrive within COALESCE_BURST_MS (the leader's own included).  Fewer than that - one or two
# requests per engine, as 8 requests on 4 replicas - read plainly, with no wait: nothing to share, and the wait and the
# longer pass only cost (measured 4 x 1 replicas at 8 requests: 168 against 196 tok/s with an unconditional wait).
COALESCE_MIN_REQS = max(2, int(os.environ.get("STRATA_COALESCE_MIN_REQS") or 3))


COALESCE_BURST_MS = max(10, int(os.environ.get("STRATA_COALESCE_BURST_MS") or 250))


# Shared-prefix suffix coalescing (opt-in STRATA_COALESCE_SHARED_PREFIX=1): followers sharing >= 1024 prefix tokens
# with the leader are budgeted against COALESCE_TOKENS by uncached suffix length instead of full prompt length.
COALESCE_SHARED_PREFIX_MIN_LCP = 1024


def _nonneg_int_env(name: str, default: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return default


# Non-preemptive wave-capped shared-prefix coalescing (STRATA_COALESCE_WAVE_SIZE): 0 = disabled (unchanged);
# >= 2 caps each shared-prefix coalesce wave to at most N requests (leader + N-1 followers) when the engine
# advertises co_wave=1 and shared-prefix coalescing is enabled, emitting co_wait=1 / bounded no_preempt=1 across waves.
COALESCE_WAVE_SIZE = _nonneg_int_env("STRATA_COALESCE_WAVE_SIZE", 0)


STALL_CPU_EPS_S = 0.5       # CPU seconds the engine may use in the whole stall window and still count as frozen


STALL_IO_EPS_B = 1 << 20    # bytes read or written in that window


STALL_FAULTS_EPS = 256      # hard (major) page faults / page-ins only (soft faults never exempt a stalled engine)


def engine_frozen(base: tuple[float, ...], now: tuple[float, ...]) -> bool:
    """#1317: True when two activity samples (cpu_s, io_bytes[, hard_faults]) show no work between them."""
    if not base or not now or len(base) < 2 or len(now) < 2:
        return False
    if (now[0] - base[0]) > STALL_CPU_EPS_S or (now[1] - base[1]) > STALL_IO_EPS_B:
        return False
    if len(base) >= 3 and len(now) >= 3 and (now[2] - base[2]) > STALL_FAULTS_EPS:
        return False
    return True
