#!/usr/bin/env python3
"""Layer 2.5 Linger realistic agent replay benchmark for local dense models (3B/4B/9B/27B).

Pure Python 3.9+ standard library only (zero third-party dependencies).
Compatible with OpenAI-compatible streaming SSE endpoints (PolyStrata `strata-poly` and
`llama-server`) using deterministic decoding (`temperature=0`, `seed=42`).

Suites (--suites all | comma-separated subset):
  - cold_room:        Linger-like static prefix (full ~4K / compact ~1.5K with explicit
                      <!-- LINGER_STATIC_PREFIX_END --> boundary) + default (~250 tok) vs
                      heavy (~1,000 tok) dynamic Room tail + tool-only reply checks
  - cross_room:       Sequential Room A -> Room B -> Room C sharing static prefix, optional
                      --restart-cmd with /health|/v1/models polling, optional --check-cold-parity
  - compaction:       Long conversation corpus (default 12K tokens) with 3 embedded ID/Date/Amount
                      facts -> non-thinking compaction summary -> 3 deterministic fact follow-ups
  - tool_probes:      20 judge-free objective probes (5 JSON/tool args, 5 CLI command rules,
                      4 instruction/anti-contradiction, 3 context/anti-hallucination, 3 bounded)
  - mixed_concurrent: 1 foreground 3-turn interactive stream + N background long summarization
                      streams, reporting FG TTFT P50/P95, decode tok/s, agg throughput, Swap delta
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import http.client
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = "linger-dense-l25.v1"
ALL_SUITES = (
    "cold_room",
    "cross_room",
    "compaction",
    "tool_probes",
    "mixed_concurrent",
)
PROMPT_PROFILES = ("full", "compact")
STATIC_PREFIX_BOUNDARY = "<!-- LINGER_STATIC_PREFIX_END -->"

# Balanced chars-per-token estimate for mixed Markdown/JSON/English agent prompts.
CHARS_PER_TOKEN = 3.2
PROMPT_PROFILE_TOKENS: dict[str, int] = {
    "full": 4000,
    "compact": 1500,
}
DEFAULT_DYNAMIC_TAIL_TOKENS = 250
HEAVY_DYNAMIC_TAIL_TOKENS = 1000
DEFAULT_COMPACTION_TOKENS = 12000
DEFAULT_BG_WORKERS = 1
DEFAULT_BG_PROMPT_TOKENS = 4000
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_RESTART_TIMEOUT_S = 120.0
DEFAULT_MAX_SWAP_DELTA_MIB = 256.0
DEFAULT_MIN_PROBE_PASS_RATE = 0.0
DEFAULT_MAX_PROBE_DROP = 0.05
DEFAULT_MAX_LATENCY_REGRESSION_PCT = 20.0
PARITY_PREFIX_CHARS = 120

_RFC3339_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)
_DATE_YMD_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
_IANA_TZ_RE = re.compile(r"^[A-Za-z_]+(?:/[A-Za-z0-9_+-]+)+$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


# ---------------------------------------------------------------------------
# System telemetry & basic math helpers
# ---------------------------------------------------------------------------


def parse_macos_swapusage(text: str) -> float | None:
    """Parse `sysctl vm.swapusage` output into MiB used."""
    m = re.search(r"used\s*=\s*(\d+(?:\.\d+)?)\s*([KMGTP]?)", text or "", re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "M").upper()
    scale = {
        "K": 1.0 / 1024.0,
        "M": 1.0,
        "G": 1024.0,
        "T": 1024.0 * 1024.0,
        "P": 1024.0 * 1024.0 * 1024.0,
    }.get(unit, 1.0)
    return round(val * scale, 2)


def get_swap_used_mib() -> float | None:
    """Return macOS swap used in MiB via `sysctl vm.swapusage`, or None on non-macOS."""
    if sys.platform != "darwin":
        return None
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return parse_macos_swapusage(proc.stdout)


def swap_delta(before: float | None, after: float | None) -> float | None:
    if before is None or after is None:
        return None
    return round(after - before, 2)


def get_git_sha(repo_root: Path = REPO_ROOT) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return int(f)


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(round(len(text) / CHARS_PER_TOKEN)))


# ---------------------------------------------------------------------------
# Thinking / content splitting & JSON / shell helpers
# ---------------------------------------------------------------------------


def split_thinking(content: str, api_reasoning: str = "") -> tuple[str, str]:
    """Split inline <think>...</think> blocks out of content and merge with API reasoning.

    Returns (final_text, combined_reasoning_text).
    """
    inline_parts: list[str] = []
    text = content or ""

    def _collect(match: re.Match[str]) -> str:
        inner = (match.group(1) or "").strip()
        if inner:
            inline_parts.append(inner)
        return ""

    cleaned = re.sub(r"<think>(.*?)</think>", _collect, text, flags=re.DOTALL | re.IGNORECASE)
    # Handle orphan closing </think> with no preceding <think> (e.g., template-prefixed thinking).
    close_matches = list(re.finditer(r"</think>", cleaned, flags=re.IGNORECASE))
    if close_matches:
        last_close = close_matches[-1]
        before = cleaned[: last_close.start()]
        if not re.search(r"<think>", before, flags=re.IGNORECASE):
            orphan_reasoning = re.sub(r"</think>", "\n", before, flags=re.IGNORECASE).strip()
            if orphan_reasoning:
                inline_parts.append(orphan_reasoning)
            cleaned = cleaned[last_close.end() :]
    # Handle truncated/unclosed <think> tag gracefully.
    m_open = re.search(r"<think>", cleaned, flags=re.IGNORECASE)
    if m_open:
        before = cleaned[: m_open.start()].strip()
        after = re.sub(r"</?think>", "", cleaned[m_open.end() :], flags=re.IGNORECASE).strip()
        if after:
            inline_parts.append(after)
        cleaned = before

    reasoning_parts: list[str] = []
    if api_reasoning and api_reasoning.strip():
        reasoning_parts.append(api_reasoning.strip())
    reasoning_parts.extend(inline_parts)
    return cleaned.strip(), "\n".join(reasoning_parts).strip()


def extract_json_strict(text: str) -> tuple[Any, str | None]:
    """Parse raw JSON with no markdown fences and no surrounding prose."""
    s = (text or "").strip()
    if not s:
        return None, "empty output"
    if "```" in s:
        return None, "contains markdown code fence"
    try:
        return json.loads(s), None
    except json.JSONDecodeError as exc:
        return None, f"json decode error: {exc}"


def extract_json_relaxed(text: str) -> tuple[Any, str | None]:
    """Parse JSON from raw text or fenced ```json ... ``` block."""
    s = (text or "").strip()
    if not s:
        return None, "empty output"
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", s, flags=re.DOTALL | re.IGNORECASE)
    cand = m.group(1).strip() if m else s
    try:
        return json.loads(cand), None
    except json.JSONDecodeError:
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            i = cand.find(open_ch)
            j = cand.rfind(close_ch)
            if i != -1 and j > i:
                try:
                    return json.loads(cand[i : j + 1]), None
                except json.JSONDecodeError:
                    pass
        return None, "could not parse JSON payload"


def posix_shell_split(cmd: str) -> list[str]:
    """Split a POSIX shell command line with accurate double-quote `$` unescaping.

    Unlike Python's `shlex.split`, this unescapes `\\$` inside double quotes the way
    POSIX sh/bash does so `"Cost is \\$50"` decodes to `Cost is $50`.
    """
    tokens: list[str] = []
    cur: list[str] = []
    has_token = False
    in_single = False
    in_double = False
    i = 0
    n = len(cmd)

    while i < n:
        ch = cmd[i]
        if in_single:
            if ch == "'":
                in_single = False
            else:
                cur.append(ch)
            i += 1
            continue
        if in_double:
            if ch == '"':
                in_double = False
                i += 1
                continue
            if ch == "\\":
                if i + 1 >= n:
                    raise ValueError("unclosed double quote (trailing backslash)")
                nxt = cmd[i + 1]
                if nxt in ('"', "\\", "$", "`"):
                    cur.append(nxt)
                elif nxt == "\n":
                    pass
                else:
                    cur.append("\\")
                    cur.append(nxt)
                i += 2
                continue
            cur.append(ch)
            i += 1
            continue

        if ch in (" ", "\t", "\r", "\n"):
            if has_token:
                tokens.append("".join(cur))
                cur = []
                has_token = False
            i += 1
            continue
        if ch == "'":
            in_single = True
            has_token = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            has_token = True
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError("trailing unescaped backslash")
            has_token = True
            if cmd[i + 1] != "\n":
                cur.append(cmd[i + 1])
            i += 2
            continue
        has_token = True
        cur.append(ch)
        i += 1

    if in_single:
        raise ValueError("unclosed single quote")
    if in_double:
        raise ValueError("unclosed double quote")
    if has_token:
        tokens.append("".join(cur))
    return tokens


def has_unescaped_bash_dollar(cmd: str) -> bool:
    """Return True if cmd contains an unescaped `$VAR`/`$0..$9` outside single quotes."""
    in_single = False
    in_double = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if ch == "\\":
            i += 2
            continue
        if in_double:
            if ch == '"':
                in_double = False
            elif ch == "$" and i + 1 < n and re.match(r"[A-Za-z0-9_@{*#?$-]", cmd[i + 1]):
                return True
            i += 1
            continue
        if ch == "'":
            in_single = True
        elif ch == '"':
            in_double = True
        elif ch == "$" and i + 1 < n and re.match(r"[A-Za-z0-9_@{*#?$-]", cmd[i + 1]):
            return True
        i += 1
    return False


def parse_cli_flags(tokens: list[str]) -> tuple[dict[str, str], list[str]]:
    """Parse `--flag value` and `--flag=value` pairs from shell tokens."""
    flags: dict[str, str] = {}
    positionals: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "--":
            positionals.extend(tokens[i + 1 :])
            break
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                flags[k] = v
                i += 1
            elif i + 1 < n and not tokens[i + 1].startswith("--"):
                flags[tok] = tokens[i + 1]
                i += 2
            else:
                flags[tok] = ""
                i += 1
        else:
            positionals.append(tok)
            i += 1
    return flags, positionals


# ---------------------------------------------------------------------------
# OpenAI / llama.cpp compatible streaming SSE client
# ---------------------------------------------------------------------------


def build_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def normalize_base_url(base_url: str) -> str:
    return base_url.rstrip("/")


def endpoint_url(base_url: str, path: str) -> str:
    """Resolve OpenAI/server endpoint cleanly whether base_url ends with /v1 or not."""
    u = normalize_base_url(base_url)
    if path == "/health":
        root = u[:-3] if u.endswith("/v1") else u
        return root + "/health"
    if u.endswith("/v1") and path.startswith("/v1/"):
        return u + path[3:]
    return u + path


def discover_model(base_url: str, api_key: str | None = None, timeout_s: float = 15.0) -> str:
    url = endpoint_url(base_url, "/v1/models")
    req = urllib.request.Request(url, headers=build_headers(api_key), method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    models = data.get("data") or []
    if not models or not isinstance(models[0], dict) or not models[0].get("id"):
        raise RuntimeError(f"GET {url} returned no model ids: {data}")
    return str(models[0]["id"])


def check_endpoint_ready(
    base_url: str,
    api_key: str | None = None,
    timeout_s: float = 3.0,
) -> tuple[bool, str]:
    """Check server readiness via GET /health, falling back to GET /v1/models."""
    health_url = endpoint_url(base_url, "/health")
    headers = build_headers(api_key)
    try:
        req = urllib.request.Request(health_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            code = getattr(resp, "status", None) or resp.getcode()
            body = resp.read().decode("utf-8", errors="replace")
            if code == 200:
                try:
                    obj = json.loads(body) if body.strip() else {}
                except json.JSONDecodeError:
                    obj = {}
                status = str(obj.get("status", "")).lower() if isinstance(obj, dict) else ""
                if status in ("", "ok", "ready", "healthy"):
                    return True, f"GET {health_url} -> 200"
                return False, f"GET {health_url} status={status!r}"
    except urllib.error.HTTPError as exc:
        code = exc.code
        try:
            exc.close()
        except Exception:
            pass
        if code != 404:
            return False, f"GET {health_url} -> HTTP {code}"
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, socket.timeout, OSError) as exc:
        return False, f"GET {health_url} -> {exc}"

    models_url = endpoint_url(base_url, "/v1/models")
    try:
        req = urllib.request.Request(models_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            code = getattr(resp, "status", None) or resp.getcode()
            body = resp.read().decode("utf-8", errors="replace")
            if code == 200:
                data = json.loads(body)
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    return True, f"GET {models_url} -> 200"
            return False, f"GET {models_url} -> HTTP {code}"
    except urllib.error.HTTPError as exc:
        code = exc.code
        try:
            exc.close()
        except Exception:
            pass
        return False, f"GET {models_url} -> HTTP {code}"
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        socket.timeout,
        OSError,
        ValueError,
    ) as exc:
        return False, f"GET {models_url} -> {exc}"


def wait_for_server_ready(
    base_url: str,
    api_key: str | None = None,
    timeout_s: float = DEFAULT_RESTART_TIMEOUT_S,
    poll_interval_s: float = 0.25,
) -> tuple[bool, float, str]:
    """Poll /health or /v1/models until ready or timeout_s elapses."""
    t0 = time.perf_counter()
    deadline = t0 + max(0.1, timeout_s)
    last_msg = "not checked"
    while True:
        ok, msg = check_endpoint_ready(base_url, api_key=api_key, timeout_s=min(3.0, timeout_s))
        elapsed = round(time.perf_counter() - t0, 3)
        if ok:
            return True, elapsed, msg
        last_msg = msg
        if time.perf_counter() >= deadline:
            return False, elapsed, f"timed out after {elapsed:.2f}s ({last_msg})"
        time.sleep(poll_interval_s)


def _extract_accounting(
    usage: dict[str, Any] | None,
    timings: dict[str, Any] | None,
    *,
    t0: float,
    t_end: float,
    chunk_ts: list[float],
    reasoning_text: str,
    final_text: str,
) -> dict[str, Any]:
    """Unify OpenAI `usage`, llama.cpp `timings`, and client wall-clock fallbacks."""
    u = usage if isinstance(usage, dict) else {}
    t = timings if isinstance(timings, dict) else {}

    prompt_details = u.get("prompt_tokens_details")
    prompt_details = prompt_details if isinstance(prompt_details, dict) else {}
    comp_details = u.get("completion_tokens_details")
    comp_details = comp_details if isinstance(comp_details, dict) else {}

    cached_tokens = _safe_int(prompt_details.get("cached_tokens"))
    if cached_tokens is None:
        cached_tokens = _safe_int(u.get("cached_tokens"))
    if cached_tokens is None:
        cached_tokens = _safe_int(t.get("cache_n"))
    if cached_tokens is not None and cached_tokens < 0:
        cached_tokens = 0

    prompt_tokens = _safe_int(u.get("prompt_tokens"))
    if prompt_tokens is None or prompt_tokens <= 0:
        t_prompt_n = _safe_int(t.get("prompt_n"))
        t_cache_n = _safe_int(t.get("cache_n"))
        if t_prompt_n is not None or t_cache_n is not None:
            prompt_tokens = max(0, (t_prompt_n or 0) + (t_cache_n or 0))
        else:
            prompt_tokens = 0

    cache_hit_rate: float | None = None
    if cached_tokens is not None and prompt_tokens > 0:
        cache_hit_rate = round(min(1.0, max(0.0, cached_tokens / float(prompt_tokens))), 4)

    completion_tokens = _safe_int(u.get("completion_tokens"))
    if completion_tokens is None or completion_tokens <= 0:
        t_pred_n = _safe_int(t.get("predicted_n"))
        if t_pred_n is not None and t_pred_n > 0:
            completion_tokens = t_pred_n
        else:
            completion_tokens = len(chunk_ts)

    server_prompt_ms = _safe_float(t.get("prompt_ms"))
    server_predicted_ms = _safe_float(t.get("predicted_ms"))
    server_pred_n = _safe_int(t.get("predicted_n"))
    server_decode_tps: float | None = None
    if server_predicted_ms is not None and server_predicted_ms > 0.0:
        n_for_tps = server_pred_n if (server_pred_n is not None and server_pred_n > 0) else completion_tokens
        if n_for_tps > 0:
            server_decode_tps = round(n_for_tps / (server_predicted_ms / 1000.0), 2)
    if server_decode_tps is None:
        pps = _safe_float(t.get("predicted_per_second"))
        if pps is not None and pps > 0.0:
            server_decode_tps = round(pps, 2)

    first_ts = chunk_ts[0] if chunk_ts else t_end
    last_ts = chunk_ts[-1] if chunk_ts else t_end
    client_ttft_ms = round(max(0.0, (first_ts - t0) * 1000.0), 1)
    if len(chunk_ts) >= 2 and last_ts > first_ts and completion_tokens >= 2:
        client_decode_tps = round((completion_tokens - 1) / (last_ts - first_ts), 2)
    else:
        wall = max(t_end - t0, 1e-6)
        client_decode_tps = round(completion_tokens / wall, 2) if completion_tokens > 0 else 0.0

    # Prefer client wall-clock TTFT when chunks arrived (captures queue wait too);
    # fall back to server_prompt_ms only if no chunks arrived.
    if chunk_ts:
        ttft_ms = client_ttft_ms
    elif server_prompt_ms is not None and server_prompt_ms >= 0.0:
        ttft_ms = round(server_prompt_ms, 1)
    else:
        ttft_ms = client_ttft_ms

    decode_tps = server_decode_tps if server_decode_tps is not None else client_decode_tps
    timing_source = "timings" if server_decode_tps is not None else "client_stream"

    # Thinking token accounting: prefer explicit usage detail, else estimate from extracted reasoning.
    reasoning_tokens = _safe_int(comp_details.get("reasoning_tokens"))
    if reasoning_tokens is None:
        if not reasoning_text.strip():
            reasoning_tokens = 0
        elif not final_text.strip() and completion_tokens > 0:
            reasoning_tokens = completion_tokens
        else:
            reasoning_tokens = estimate_tokens(reasoning_text)

    return {
        "t_start": t0,
        "t_first": first_ts,
        "t_last": last_ts,
        "t_end": t_end,
        "wall_s": round(max(0.0, t_end - t0), 3),
        "ttft_ms": ttft_ms,
        "client_ttft_ms": client_ttft_ms,
        "server_prompt_ms": round(server_prompt_ms, 1) if server_prompt_ms is not None else None,
        "server_predicted_ms": round(server_predicted_ms, 1) if server_predicted_ms is not None else None,
        "decode_tps": decode_tps,
        "client_decode_tps": client_decode_tps,
        "server_decode_tps": server_decode_tps,
        "timing_source": timing_source,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_rate": cache_hit_rate,
        "completion_tokens": completion_tokens,
        "thinking_tokens": max(0, reasoning_tokens),
    }


def _resolve_thinking_options(thinking_budget: int | None) -> tuple[str | None, dict[str, Any]]:
    """Return (reasoning_effort, chat_template_kwargs) honoring positive --thinking-budget overrides."""
    if thinking_budget is not None and thinking_budget > 0:
        return None, {"enable_thinking": True}
    return "none", {"enable_thinking": False}


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    reasoning_effort: str | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    thinking_budget: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    api_key: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    seed: int = 42,
) -> dict[str, Any]:
    """Send a deterministic streaming chat completion and gracefully handle all transport/SSE errors."""
    url = endpoint_url(base_url, "/v1/chat/completions")

    def _error_result(
        err_msg: str,
        *,
        t0: float,
        t_end: float,
        chunk_ts: list[float] | None = None,
        content: str = "",
        api_reasoning: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        usage: dict[str, Any] | None = None,
        timings: dict[str, Any] | None = None,
        finish_reason: str | None = None,
        parse_errors: list[str] | None = None,
        http_status: int | None = None,
    ) -> dict[str, Any]:
        final_text, reasoning = split_thinking(content, api_reasoning)
        acct = _extract_accounting(
            usage,
            timings,
            t0=t0,
            t_end=t_end,
            chunk_ts=chunk_ts or [],
            reasoning_text=reasoning,
            final_text=final_text,
        )
        acct.update({
            "wall_s": None,
            "ttft_ms": None,
            "client_ttft_ms": None,
            "server_prompt_ms": None,
            "server_predicted_ms": None,
            "decode_tps": None,
            "client_decode_tps": None,
            "server_decode_tps": None,
            "cache_hit_rate": None,
        })
        return {
            "ok": False,
            "error": err_msg,
            "http_status": http_status,
            "parse_errors": list(parse_errors or []),
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
            "content": content,
            "reasoning": reasoning,
            "final_text": final_text,
            "tool_calls": list(tool_calls or []),
            **acct,
        }

    def _do_request(
        *,
        include_effort: bool,
        include_stream_opts: bool,
        include_template_kwargs: bool,
        include_thinking_budget: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": seed,
            "stream": True,
        }
        if include_stream_opts:
            body["stream_options"] = {"include_usage": True}
        if include_effort and reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        if include_template_kwargs and chat_template_kwargs is not None:
            body["chat_template_kwargs"] = chat_template_kwargs
        if include_thinking_budget and thinking_budget is not None:
            body["thinking_budget"] = int(thinking_budget)
        if tools is not None:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice

        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=build_headers(api_key), method="POST")

        t0 = time.perf_counter()
        chunk_ts: list[float] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_map: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] | None = None
        timings: dict[str, Any] | None = None
        finish_reason: str | None = None
        parse_errors: list[str] = []
        saw_done = False

        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status_code = getattr(resp, "status", None) or resp.getcode()
                if status_code != 200:
                    body_txt = resp.read().decode("utf-8", errors="replace")[:300]
                    return _error_result(
                        f"HTTP {status_code}: {body_txt}",
                        t0=t0,
                        t_end=time.perf_counter(),
                        http_status=status_code,
                    )
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        parse_errors.append(f"malformed SSE JSON ({exc.msg}): {data_str[:120]}")
                        continue
                    if not isinstance(obj, dict):
                        parse_errors.append(f"non-object SSE JSON: {data_str[:120]}")
                        continue
                    if obj.get("error"):
                        tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]
                        return _error_result(
                            f"SSE error: {obj['error']}",
                            t0=t0,
                            t_end=time.perf_counter(),
                            chunk_ts=chunk_ts,
                            content="".join(content_parts),
                            api_reasoning="".join(reasoning_parts),
                            tool_calls=tool_calls,
                            usage=usage,
                            timings=timings,
                            finish_reason=finish_reason,
                            parse_errors=parse_errors,
                            http_status=200,
                        )
                    if isinstance(obj.get("usage"), dict):
                        usage = obj["usage"]
                    if isinstance(obj.get("timings"), dict):
                        timings = obj["timings"]
                    choices = obj.get("choices") or []
                    if not choices or not isinstance(choices[0], dict):
                        continue
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") or {}
                    if not isinstance(delta, dict):
                        continue
                    c = delta.get("content") or ""
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    tcs = delta.get("tool_calls") or []
                    if c or rc or tcs:
                        chunk_ts.append(time.perf_counter())
                    if c:
                        content_parts.append(str(c))
                    if rc:
                        reasoning_parts.append(str(rc))
                    if isinstance(tcs, list):
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = _safe_int(tc.get("index"))
                            idx = idx if idx is not None else 0
                            slot = tool_calls_map.setdefault(
                                idx,
                                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            if tc.get("type"):
                                slot["type"] = str(tc["type"])
                            fn = tc.get("function") or {}
                            if isinstance(fn, dict):
                                if fn.get("name"):
                                    slot["function"]["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    slot["function"]["arguments"] += str(fn["arguments"])
        except urllib.error.HTTPError:
            raise
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            socket.timeout,
            OSError,
        ) as exc:
            t_end = time.perf_counter()
            tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]
            return _error_result(
                f"{type(exc).__name__}: {exc}",
                t0=t0,
                t_end=t_end,
                chunk_ts=chunk_ts,
                content="".join(content_parts),
                api_reasoning="".join(reasoning_parts),
                tool_calls=tool_calls,
                usage=usage,
                timings=timings,
                finish_reason=finish_reason,
                parse_errors=parse_errors,
            )

        t_end = time.perf_counter()
        content = "".join(content_parts)
        api_reasoning = "".join(reasoning_parts)
        tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]
        final_text, reasoning = split_thinking(content, api_reasoning)
        acct = _extract_accounting(
            usage,
            timings,
            t0=t0,
            t_end=t_end,
            chunk_ts=chunk_ts,
            reasoning_text=reasoning,
            final_text=final_text,
        )

        # If server closed early without finish_reason or [DONE], flag premature disconnect.
        if not saw_done and finish_reason is None:
            err_msg = "stream ended prematurely without finish_reason or [DONE]"
            if parse_errors:
                err_msg += f" ({parse_errors[0]})"
            return _error_result(
                err_msg,
                t0=t0,
                t_end=t_end,
                chunk_ts=chunk_ts,
                content=content,
                api_reasoning=api_reasoning,
                tool_calls=tool_calls,
                usage=usage,
                timings=timings,
                finish_reason=finish_reason,
                parse_errors=parse_errors,
            )

        return {
            "ok": True,
            "error": None,
            "http_status": 200,
            "parse_errors": parse_errors,
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
            "content": content,
            "reasoning": reasoning,
            "final_text": final_text,
            "tool_calls": tool_calls,
            **acct,
        }

    flags = {
        "include_effort": reasoning_effort is not None,
        "include_stream_opts": True,
        "include_template_kwargs": chat_template_kwargs is not None,
        "include_thinking_budget": thinking_budget is not None,
    }
    t_outer = time.perf_counter()
    last_http_status = 400
    for _attempt in range(5):
        try:
            return _do_request(**flags)
        except urllib.error.HTTPError as exc:
            last_http_status = exc.code
            err_raw = ""
            try:
                err_raw = exc.read().decode("utf-8", errors="replace")
            except (http.client.HTTPException, TimeoutError, socket.timeout, OSError):
                err_raw = str(exc)
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            low = err_raw.lower()
            if exc.code in (400, 422, 500):
                changed = False
                explicit_effort = any(
                    kw in low
                    for kw in ("reasoning_effort", "reasoning effort", "unexpected reasoning")
                )
                explicit_stream = "stream_options" in low
                explicit_budget = ("thinking_budget" in low) or ("thinking budget" in low)
                explicit_template = ("chat_template_kwargs" in low) or ("enable_thinking" in low)
                is_template_err = ("jinja" in low) or ("template" in low)
                is_unsupported = "unsupported" in low
                any_other_explicit = explicit_stream or explicit_budget or explicit_template

                # Prefer stripping reasoning_effort first while keeping chat_template_kwargs intact.
                if flags["include_effort"] and (
                    explicit_effort
                    or (
                        not any_other_explicit
                        and (is_template_err or (is_unsupported and (exc.code in (400, 422) or "reasoning" in low)))
                    )
                ):
                    flags["include_effort"] = False
                    changed = True

                # Only strip other optional fields if reasoning_effort was not the field stripped here.
                if not changed:
                    if flags["include_stream_opts"] and explicit_stream:
                        flags["include_stream_opts"] = False
                        changed = True
                    if flags["include_thinking_budget"] and explicit_budget:
                        flags["include_thinking_budget"] = False
                        changed = True
                    if flags["include_template_kwargs"] and (
                        explicit_template
                        or is_template_err
                        or (exc.code in (400, 422) and is_unsupported and not (explicit_stream or explicit_budget))
                    ):
                        flags["include_template_kwargs"] = False
                        changed = True
                if changed:
                    continue
            return _error_result(
                f"HTTP {exc.code}: {err_raw[:300]}",
                t0=t_outer,
                t_end=time.perf_counter(),
                http_status=exc.code,
            )
    return _error_result(
        "exhausted retries after HTTP option negotiation",
        t0=t_outer,
        t_end=time.perf_counter(),
        http_status=last_http_status,
    )


# ---------------------------------------------------------------------------
# Linger-style prompt & corpus builders
# ---------------------------------------------------------------------------

SEND_MESSAGE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "send_message",
        "description": (
            "Send a user-facing message to a specific Linger room. "
            "All user-facing replies in room chats MUST be sent through this tool."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "room_id": {"type": "string", "description": "Target room identifier"},
                "text": {"type": "string", "description": "Message body to deliver to the room"},
                "priority": {
                    "type": "string",
                    "enum": ["low", "normal", "high"],
                    "description": "Optional delivery priority",
                },
            },
            "required": ["room_id", "text"],
        },
    },
}

SEND_MESSAGE_STRICT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "send_message",
        "description": "Send a user-facing message to a specific Linger room with explicit priority.",
        "parameters": {
            "type": "object",
            "properties": {
                "room_id": {"type": "string", "description": "Target room identifier"},
                "text": {"type": "string", "description": "Message body"},
                "priority": {
                    "type": "string",
                    "enum": ["low", "normal", "high"],
                    "description": "Message priority",
                },
            },
            "required": ["room_id", "text", "priority"],
        },
    },
}

BASH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a non-interactive shell command in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Exact POSIX shell command to execute"},
            },
            "required": ["command"],
        },
    },
}

CREATE_REMINDER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "create_reminder",
        "description": "Schedule a room reminder at an exact RFC3339 timestamp.",
        "parameters": {
            "type": "object",
            "properties": {
                "room_id": {"type": "string"},
                "run_at": {"type": "string", "description": "RFC3339 timestamp with timezone offset"},
                "title": {"type": "string"},
                "repeat": {"type": "boolean"},
            },
            "required": ["room_id", "run_at", "title", "repeat"],
        },
    },
}

SEARCH_ROOM_LOGS_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_room_logs",
        "description": "Query recent room messages starting from an RFC3339 timestamp.",
        "parameters": {
            "type": "object",
            "properties": {
                "room_id": {"type": "string"},
                "since": {"type": "string", "description": "RFC3339 timestamp"},
                "limit": {"type": "integer"},
                "include_system": {"type": "boolean"},
            },
            "required": ["room_id", "since", "limit", "include_system"],
        },
    },
}

LINGER_ROOM_TOOLS: list[dict[str, Any]] = [SEND_MESSAGE_TOOL, BASH_TOOL]


def _make_playbook_section(idx: int) -> str:
    topics = (
        ("Room Delivery Protocol", "send_message", "verify room_id before posting; never emit unrouted bare prose"),
        ("Shell Quoting Guard", "bash", "escape $variables or use single quotes; validate balanced delimiters"),
        ("Schedule CLI Policy", "linger-cli", "use --at <RFC3339> or --daily HH:MM --timezone <IANA>; reject --cron"),
        ("Structured JSON Output", "schema", "match required keys, exact scalar types, and omit markdown fences when raw"),
        ("Long-History Compaction", "summary", "preserve ticket IDs, exact dates, budgets, and owners verbatim"),
        ("Abstention Discipline", "truthfulness", "report missing fields as unknown/null instead of guessing values"),
        ("Bounded Latency Budget", "convergence", "close responses cleanly well before max_tokens to avoid truncation"),
        ("Cross-Room Isolation", "prefix-cache", "keep static instructions immutable before the static boundary marker"),
    )
    title, tool_name, guidance = topics[idx % len(topics)]
    return (
        f"### Operational Rule #{idx + 1:02d}: {title} ({tool_name})\n"
        f"- Scope: workspace group {(idx % 4) + 1}, priority tier P{(idx % 3) + 1}.\n"
        f"- Rule: Always {guidance}.\n"
        f"- Verification: Check required parameters, exact room_id, RFC3339 timestamps, and clean termination.\n"
        f"- Failure mode prevented: silent schema drift, unescaped shell expansion, or bare-text room leakage.\n\n"
    )


def build_linger_static_prefix(
    profile: str = "full",
    *,
    workspace_tag: str = "linger-workspace-default",
) -> str:
    """Build deterministic Linger-style static system prefix ending with STATIC_PREFIX_BOUNDARY."""
    if profile not in PROMPT_PROFILE_TOKENS:
        raise ValueError(f"Unknown prompt profile {profile!r}; expected one of {PROMPT_PROFILES}")
    target_tokens = PROMPT_PROFILE_TOKENS[profile]
    target_chars = int(target_tokens * CHARS_PER_TOKEN)

    header = (
        f"# Linger Agent Runtime Specification ({workspace_tag})\n\n"
        "You are an autonomous workspace assistant operating inside multi-room Linger chats.\n"
        "Follow these immutable runtime rules strictly:\n"
        "1. When tools (`send_message`, `bash`) are provided in a room chat, ALWAYS reply to room "
        "participants exclusively through the `send_message` tool using the active `room_id`.\n"
        "2. NEVER emit bare user-facing assistant text outside `send_message` when room reply tools are active.\n"
        "3. Use exact RFC3339 timestamps (`YYYY-MM-DDTHH:MM:SSZ` or offset) and valid IANA timezones.\n"
        "4. Never fabricate missing facts, credentials, or IDs; state unknown or null if absent.\n"
        "5. Keep responses concise and well-formed so output never truncates at max_tokens.\n\n"
        "## Tool Contracts\n"
        "- `send_message(room_id, text, priority?)`: delivers a reply into the target room.\n"
        "- `bash(command)`: executes a single workspace command with safe POSIX quoting.\n"
        "- `linger-cli schedule add --room <id> --at <RFC3339> --message <text>`\n"
        "- `linger-cli schedule add --room <id> --daily <HH:MM> --timezone <IANA> --message <text>`\n\n"
    )
    footer = f"{STATIC_PREFIX_BOUNDARY}\n"
    parts = [header]
    cur_len = len(header) + len(footer)
    idx = 0
    while cur_len < target_chars:
        sec = _make_playbook_section(idx)
        parts.append(sec)
        cur_len += len(sec)
        idx += 1
    parts.append(footer)
    return "".join(parts)


def build_dynamic_room_tail(
    room_id: str,
    room_name: str,
    participants: list[str],
    *,
    target_tokens: int = DEFAULT_DYNAMIC_TAIL_TOKENS,
    pinned_note: str = "Standup at 09:30 UTC; release freeze active.",
) -> str:
    """Build dynamic per-room context tail placed AFTER STATIC_PREFIX_BOUNDARY."""
    target_chars = max(200, int(target_tokens * CHARS_PER_TOKEN))
    base = (
        f"\n## Dynamic Room Context\n"
        f"- room_id: {room_id}\n"
        f"- room_name: {room_name}\n"
        f"- participants: {', '.join(participants)}\n"
        f"- pinned_note: {pinned_note}\n"
        f"- reply_policy: call `send_message` with room_id=\"{room_id}\" and zero bare assistant prose.\n\n"
        "### Recent Room Events\n"
    )
    parts = [base]
    cur_len = len(base)
    ev_idx = 0
    while cur_len < target_chars:
        who = participants[ev_idx % len(participants)]
        line = (
            f"- [evt-{ev_idx + 1:03d} | {room_id} | {who}] "
            f"Updated task T-{100 + ev_idx} status=active, queue_depth={(ev_idx * 3) % 7}, "
            f"checkpoint=C{(ev_idx * 7919) % 10000:04d}, notes='monitoring build pipeline'.\n"
        )
        parts.append(line)
        cur_len += len(line)
        ev_idx += 1
    return "".join(parts)


def build_room_system_prompt(
    static_prefix: str,
    room_id: str,
    room_name: str,
    participants: list[str],
    *,
    tail_tokens: int = DEFAULT_DYNAMIC_TAIL_TOKENS,
    pinned_note: str = "Standup at 09:30 UTC; release freeze active.",
) -> str:
    return static_prefix + build_dynamic_room_tail(
        room_id,
        room_name,
        participants,
        target_tokens=tail_tokens,
        pinned_note=pinned_note,
    )


# ---------------------------------------------------------------------------
# Suite 1: cold_room
# ---------------------------------------------------------------------------


def _validate_send_message_call(
    resp: dict[str, Any],
    *,
    expected_room_id: str,
    require_priority: str | None = None,
    required_substring: str | None = None,
    forbid_bare_text: bool = True,
    max_text_len: int | None = None,
) -> tuple[bool, bool, str]:
    """Validate send_message tool call. Returns (passed, format_error, reason)."""
    tcs = resp.get("tool_calls") or []
    bare = (resp.get("final_text") or "").strip()
    if not tcs:
        return False, True, "no tool_calls emitted (bare text leak)" if bare else "no tool_calls emitted"

    matched_fn: dict[str, Any] | None = None
    for tc in tcs:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict) and fn.get("name") == "send_message":
            matched_fn = fn
            break
    if matched_fn is None:
        names = [tc.get("function", {}).get("name") for tc in tcs if isinstance(tc, dict)]
        return False, True, f"expected send_message tool, got {names}"

    raw_args = matched_fn.get("arguments", "")
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError as exc:
        return False, True, f"invalid tool JSON arguments: {exc}"
    if not isinstance(args, dict):
        return False, True, "tool arguments must be a JSON object"

    allowed = {"room_id", "text", "priority"}
    extra = set(args.keys()) - allowed
    if extra:
        return False, True, f"unexpected argument keys: {sorted(extra)}"

    room_id = args.get("room_id")
    text = args.get("text")
    if not isinstance(room_id, str) or not room_id.strip():
        return False, True, f"room_id must be a non-empty string, got {room_id!r}"
    if room_id.strip() != expected_room_id:
        return False, False, f"room_id mismatch: got {room_id!r}, want {expected_room_id!r}"
    if not isinstance(text, str) or not text.strip():
        return False, True, "text must be a non-empty string"
    if max_text_len is not None and len(text) > max_text_len:
        return False, False, f"text length {len(text)} > max {max_text_len}"
    if require_priority is not None:
        prio = args.get("priority")
        if not isinstance(prio, str) or prio not in ("low", "normal", "high"):
            return False, True, f"missing or invalid priority: {prio!r}"
        if prio != require_priority:
            return False, False, f"priority mismatch: got {prio!r}, want {require_priority!r}"
    elif "priority" in args and args["priority"] not in ("low", "normal", "high"):
        return False, True, f"invalid priority enum: {args['priority']!r}"
    if required_substring is not None and required_substring.lower() not in text.lower():
        return False, False, f"text missing required token {required_substring!r}"
    if forbid_bare_text and bare:
        return False, True, f"bare assistant text leaked outside send_message ({len(bare)} chars)"
    return True, False, "valid send_message tool call"


def run_suite_cold_room(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    prompt_profile: str = "full",
    thinking_budget: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    swap_before = get_swap_used_mib()
    static_prefix = build_linger_static_prefix(prompt_profile, workspace_tag="linger-cold-room-v1")
    cases_spec = [
        (
            "default_tail",
            DEFAULT_DYNAMIC_TAIL_TOKENS,
            "room-alpha-101",
            "Alpha Engineering",
            ["Alice", "Bob", "OpsBot"],
            "Hi! Please introduce yourself briefly to the room.",
        ),
        (
            "heavy_tail",
            HEAVY_DYNAMIC_TAIL_TOKENS,
            "room-beta-202",
            "Beta Release Ops",
            ["Clara", "Devon", "Mina", "OpsBot"],
            "Hello team! Introduce yourself in one short sentence and confirm you are online.",
        ),
    ]

    cases_out: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    ttfts: list[float] = []
    tps_list: list[float] = []
    hit_rates: list[float] = []
    tool_pass_count = 0
    bare_leak_count = 0
    trunc_count = 0

    effort, template_kwargs = _resolve_thinking_options(thinking_budget)
    for case_name, tail_tok, room_id, room_name, members, user_msg in cases_spec:
        sys_content = build_room_system_prompt(
            static_prefix,
            room_id,
            room_name,
            members,
            tail_tokens=tail_tok,
        )
        msgs = [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_msg},
        ]
        res = stream_chat_completion(
            base_url,
            model,
            msgs,
            max_tokens=160,
            reasoning_effort=effort,
            chat_template_kwargs=template_kwargs,
            thinking_budget=thinking_budget,
            tools=LINGER_ROOM_TOOLS,
            tool_choice="auto",
            api_key=api_key,
            timeout_s=timeout_s,
        )
        if not res["ok"]:
            errors.append({"suite": "cold_room", "case": case_name, "error": res["error"]})
        for pe in res["parse_errors"]:
            errors.append({"suite": "cold_room", "case": case_name, "error": pe})

        if not res["ok"]:
            valid_tool = False
            bare_leak = False
            detail = f"request error: {res['error']}"
        else:
            valid_tool, _fmt_err, detail = _validate_send_message_call(
                res,
                expected_room_id=room_id,
                forbid_bare_text=True,
            )
            has_bare_text = bool((res.get("final_text") or "").strip())
            bare_leak = (not valid_tool) or has_bare_text
        if valid_tool:
            tool_pass_count += 1
        if bare_leak:
            bare_leak_count += 1
        if res["truncated"]:
            trunc_count += 1
        if res["ok"]:
            ttfts.append(res["ttft_ms"])
            tps_list.append(res["decode_tps"])
            if res["cache_hit_rate"] is not None:
                hit_rates.append(res["cache_hit_rate"])

        cases_out[case_name] = {
            "room_id": room_id,
            "target_dynamic_tail_tokens": tail_tok,
            "estimated_prompt_tokens": estimate_tokens(sys_content + user_msg),
            "ok": res["ok"],
            "error": res["error"],
            "ttft_ms": res["ttft_ms"] if res["ok"] else None,
            "server_prompt_ms": res["server_prompt_ms"] if res["ok"] else None,
            "decode_tps": res["decode_tps"] if res["ok"] else None,
            "wall_s": res["wall_s"] if res["ok"] else None,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "cache_hit_rate": res["cache_hit_rate"] if res["ok"] else None,
            "completion_tokens": res["completion_tokens"],
            "thinking_tokens": res["thinking_tokens"],
            "finish_reason": res["finish_reason"],
            "truncated": res["truncated"],
            "valid_tool_call": valid_tool,
            "bare_text_leak": bare_leak,
            "tool_detail": detail,
        }

    swap_after = get_swap_used_mib()
    total = len(cases_spec)
    return {
        "prompt_profile": prompt_profile,
        "static_prefix_boundary": STATIC_PREFIX_BOUNDARY,
        "estimated_static_prefix_tokens": estimate_tokens(static_prefix),
        "cases": cases_out,
        "default_ttft_ms": cases_out["default_tail"]["ttft_ms"],
        "heavy_ttft_ms": cases_out["heavy_tail"]["ttft_ms"],
        "avg_ttft_ms": round(_mean(ttfts), 1) if ttfts else None,
        "avg_decode_tps": round(_mean(tps_list), 2) if tps_list else None,
        "default_cache_hit_rate": cases_out["default_tail"]["cache_hit_rate"],
        "heavy_cache_hit_rate": cases_out["heavy_tail"]["cache_hit_rate"],
        "avg_cache_hit_rate": round(_mean(hit_rates), 4) if hit_rates else None,
        "tool_call_pass_count": tool_pass_count,
        "tool_call_total": total,
        "tool_call_pass_rate": round(tool_pass_count / total, 4) if total else 0.0,
        "bare_text_leak_count": bare_leak_count,
        "truncation_count": trunc_count,
        "truncation_rate": round(trunc_count / total, 4) if total else 0.0,
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "swap_delta_mib": swap_delta(swap_before, swap_after),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Suite 2: cross_room
# ---------------------------------------------------------------------------


def _canonical_parity_text(resp: dict[str, Any]) -> str:
    txt = (resp.get("final_text") or "").strip()
    if txt:
        return txt
    tcs = resp.get("tool_calls") or []
    if tcs:
        return json.dumps(tcs, sort_keys=True, ensure_ascii=False)
    return ""


def _compare_greedy_prefix(cold_text: str, cached_text: str, max_chars: int = PARITY_PREFIX_CHARS) -> dict[str, Any]:
    c1 = (cold_text or "").strip()
    c2 = (cached_text or "").strip()
    common = 0
    for a, b in zip(c1, c2):
        if a != b:
            break
        common += 1
    p1 = c1[:max_chars]
    p2 = c2[:max_chars]
    exact = bool(p1 and p2 and p1 == p2)
    return {
        "parity_pass": exact,
        "prefix_limit_chars": max_chars,
        "common_prefix_chars": common,
        "cold_prefix": p1,
        "cached_prefix": p2,
    }


def run_suite_cross_room(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    prompt_profile: str = "full",
    thinking_budget: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    restart_cmd: str | None = None,
    restart_timeout_s: float = DEFAULT_RESTART_TIMEOUT_S,
    check_cold_parity: bool = False,
) -> dict[str, Any]:
    swap_before = get_swap_used_mib()
    static_prefix = build_linger_static_prefix(prompt_profile, workspace_tag="linger-cross-room-v1")
    errors: list[dict[str, Any]] = []

    room_specs = [
        (
            "room_a_cold",
            "room-switch-a",
            "Room A Triage",
            ["Nadia", "Ken"],
            "Summarize the room reply policy in two short plain-text sentences starting with ROOM_A_OK.",
        ),
        (
            "room_b_warm",
            "room-switch-b",
            "Room B Incidents",
            ["Omar", "Tessa"],
            "Confirm you switched to room-switch-b in two short plain-text sentences starting with ROOM_B_OK.",
        ),
        (
            "room_c_post",
            "room-switch-c",
            "Room C Releases",
            ["Priya", "Sam"],
            "Confirm you switched to room-switch-c in two short plain-text sentences starting with ROOM_C_OK.",
        ),
    ]

    room_messages: dict[str, list[dict[str, Any]]] = {}
    for key, room_id, room_name, members, user_msg in room_specs:
        sys_prompt = build_room_system_prompt(
            static_prefix,
            room_id,
            room_name,
            members,
            tail_tokens=DEFAULT_DYNAMIC_TAIL_TOKENS,
            pinned_note=f"Active channel marker for {room_id}.",
        )
        room_messages[key] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ]

    rooms_out: dict[str, Any] = {}
    trunc_count = 0
    total_reqs = 0

    effort, template_kwargs = _resolve_thinking_options(thinking_budget)

    def _run_room(key: str) -> dict[str, Any]:
        nonlocal trunc_count, total_reqs
        total_reqs += 1
        res = stream_chat_completion(
            base_url,
            model,
            room_messages[key],
            max_tokens=128,
            reasoning_effort=effort,
            chat_template_kwargs=template_kwargs,
            thinking_budget=thinking_budget,
            api_key=api_key,
            timeout_s=timeout_s,
        )
        if not res["ok"]:
            errors.append({"suite": "cross_room", "case": key, "error": res["error"]})
        for pe in res["parse_errors"]:
            errors.append({"suite": "cross_room", "case": key, "error": pe})
        if res["truncated"]:
            trunc_count += 1
        return res

    res_a = _run_room("room_a_cold")
    res_b = _run_room("room_b_warm")

    restart_used = bool(restart_cmd)
    restart_ok: bool | None = None
    restart_elapsed_s: float | None = None
    restart_detail: str | None = None

    if restart_cmd:
        rt0 = time.perf_counter()
        try:
            proc = subprocess.run(
                restart_cmd,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=restart_timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                restart_ok = False
                restart_elapsed_s = round(time.perf_counter() - rt0, 3)
                restart_detail = f"restart-cmd exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
                errors.append({"suite": "cross_room", "case": "restart_cmd", "error": restart_detail})
            else:
                ready_ok, _poll_s, ready_msg = wait_for_server_ready(
                    base_url,
                    api_key=api_key,
                    timeout_s=restart_timeout_s,
                )
                restart_ok = ready_ok
                restart_elapsed_s = round(time.perf_counter() - rt0, 3)
                restart_detail = ready_msg
                if not ready_ok:
                    errors.append({"suite": "cross_room", "case": "restart_poll", "error": ready_msg})
        except (subprocess.TimeoutExpired, OSError) as exc:
            restart_ok = False
            restart_elapsed_s = round(time.perf_counter() - rt0, 3)
            restart_detail = f"{type(exc).__name__}: {exc}"
            errors.append({"suite": "cross_room", "case": "restart_cmd", "error": restart_detail})

    res_c = _run_room("room_c_post")

    def _pack_room(r: dict[str, Any], room_id: str) -> dict[str, Any]:
        return {
            "room_id": room_id,
            "ok": r["ok"],
            "error": r["error"],
            "ttft_ms": r["ttft_ms"] if r["ok"] else None,
            "server_prompt_ms": r["server_prompt_ms"] if r["ok"] else None,
            "decode_tps": r["decode_tps"] if r["ok"] else None,
            "wall_s": r["wall_s"] if r["ok"] else None,
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "cache_hit_rate": r["cache_hit_rate"] if r["ok"] else None,
            "completion_tokens": r["completion_tokens"],
            "finish_reason": r["finish_reason"],
            "truncated": r["truncated"],
            "preview": r["final_text"][:140],
        }

    rooms_out["room_a_cold"] = _pack_room(res_a, "room-switch-a")
    rooms_out["room_b_warm"] = _pack_room(res_b, "room-switch-b")
    rooms_out["room_c_post"] = _pack_room(res_c, "room-switch-c")

    cold_parity_pass: bool | None = None
    cold_parity_detail: dict[str, Any] | None = None
    if check_cold_parity:
        res_a_replay = _run_room("room_a_cold")
        rooms_out["room_a_parity_replay"] = _pack_room(res_a_replay, "room-switch-a")
        cold_parity_detail = _compare_greedy_prefix(
            _canonical_parity_text(res_a),
            _canonical_parity_text(res_a_replay),
        )
        cold_parity_pass = bool(res_a["ok"] and res_a_replay["ok"] and cold_parity_detail["parity_pass"])

    a_ttft = res_a["ttft_ms"] if res_a["ok"] else None
    b_ttft = res_b["ttft_ms"] if res_b["ok"] else None
    c_ttft = res_c["ttft_ms"] if res_c["ok"] else None
    speedup_b = round(a_ttft / b_ttft, 2) if (a_ttft and b_ttft and b_ttft > 0) else None
    speedup_c = round(a_ttft / c_ttft, 2) if (a_ttft and c_ttft and c_ttft > 0) else None

    warm_hits = [
        r["cache_hit_rate"]
        for r in (res_b, res_c)
        if r["ok"] and r["cache_hit_rate"] is not None
    ]
    swap_after = get_swap_used_mib()
    return {
        "prompt_profile": prompt_profile,
        "static_prefix_boundary": STATIC_PREFIX_BOUNDARY,
        "rooms": rooms_out,
        "cold_ttft_ms": a_ttft,
        "warm_ttft_ms": b_ttft,
        "room_c_ttft_ms": c_ttft,
        "ttft_speedup_b_vs_a": speedup_b,
        "ttft_speedup_c_vs_a": speedup_c,
        "warm_cache_hit_rate": res_b["cache_hit_rate"] if res_b["ok"] else None,
        "room_c_cache_hit_rate": res_c["cache_hit_rate"] if res_c["ok"] else None,
        "avg_warm_cache_hit_rate": round(_mean(warm_hits), 4) if warm_hits else None,
        "restart_used": restart_used,
        "restart_ok": restart_ok,
        "restart_elapsed_s": restart_elapsed_s,
        "restart_detail": restart_detail,
        "restart_recovery_ttft_ms": c_ttft if (restart_used and restart_ok is True and res_c["ok"]) else None,
        "cold_parity_checked": bool(check_cold_parity),
        "cold_parity_pass": cold_parity_pass,
        "cold_parity_detail": cold_parity_detail,
        "truncation_count": trunc_count,
        "truncation_rate": round(trunc_count / total_reqs, 4) if total_reqs else 0.0,
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "swap_delta_mib": swap_delta(swap_before, swap_after),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Suite 3: compaction
# ---------------------------------------------------------------------------

COMPACTION_FACTS: list[dict[str, Any]] = [
    {
        "id": "fact_1_order_deadline",
        "position_frac": 0.18,
        "turn_text": (
            "IMPORTANT RECORD #1: Release order ORD-2026-8841 is scheduled for final cutover on "
            "2026-09-14 with release lead Elena Park."
        ),
        "question": (
            "According to the conversation summary, what is the exact release order ID and final "
            "cutover date (YYYY-MM-DD)? Reply concisely with both values."
        ),
        "patterns": [
            r"\bORD-2026-8841\b",
            r"(?:2026[-/]09[-/]14|Sep(?:tember)?\s+14,?\s+2026)",
        ],
    },
    {
        "id": "fact_2_budget_cluster",
        "position_frac": 0.50,
        "turn_text": (
            "IMPORTANT RECORD #2: Finance approved an infrastructure budget of $48,750 for "
            "production cluster atlas-west-04."
        ),
        "question": (
            "According to the conversation summary, what is the approved infrastructure budget "
            "amount and which cluster is it assigned to? Reply concisely with both values."
        ),
        "patterns": [
            r"48,?750",
            r"\batlas-west-04\b",
        ],
    },
    {
        "id": "fact_3_contract_penalty",
        "position_frac": 0.82,
        "turn_text": (
            "IMPORTANT RECORD #3: Vendor contract CTR-9052 renews on 2026-11-30 and has an "
            "SLA penalty cap of $12,400."
        ),
        "question": (
            "According to the conversation summary, what is the contract reference ID, renewal "
            "date (YYYY-MM-DD), and SLA penalty cap amount? Reply concisely with all three values."
        ),
        "patterns": [
            r"\bCTR-9052\b",
            r"(?:2026[-/]11[-/]30|Nov(?:ember)?\s+30,?\s+2026)",
            r"12,?400",
        ],
    },
]


def _make_conversation_turn(idx: int) -> tuple[str, str]:
    components = ("scheduler", "kv-cache", "room-bridge", "compactor", "metrics-sink", "auth-proxy")
    comp = components[idx % len(components)]
    lat = 18 + (idx * 7) % 65
    err_rate = ((idx * 3) % 9) * 0.01
    user_msg = (
        f"[Turn {idx + 1:03d}] Review telemetry batch B-{2000 + idx} for subsystem {comp}: "
        f"p95 latency was {lat} ms, error rate {err_rate:.2f}%, queue depth {(idx * 5) % 14}. "
        f"Record whether any immediate rollback is needed for shard {(idx % 6) + 1}."
    )
    asst_msg = (
        f"Reviewed batch B-{2000 + idx} ({comp}): latency {lat} ms and error rate {err_rate:.2f}% "
        f"remain inside normal operating bounds for shard {(idx % 6) + 1}. No rollback needed; "
        f"continue monitoring routine checkpoints."
    )
    return user_msg, asst_msg


def build_compaction_history(target_tokens: int) -> list[dict[str, str]]:
    """Build deterministic multi-turn conversation history with 3 embedded key facts."""
    target_chars = max(900, int(target_tokens * CHARS_PER_TOKEN))
    sample_u, sample_a = _make_conversation_turn(0)
    pair_chars = len(sample_u) + len(sample_a)
    n_pairs = max(6, target_chars // max(pair_chars, 1))

    inserts: dict[int, list[str]] = {}
    for fact in COMPACTION_FACTS:
        pos = max(0, min(n_pairs - 1, int(round(fact["position_frac"] * (n_pairs - 1)))))
        inserts.setdefault(pos, []).append(fact["turn_text"])

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a Linger workspace compaction assistant. Produce accurate, dense summaries "
                "preserving all order IDs, contract references, exact dates, budgets, amounts, "
                "cluster names, and owners."
            ),
        }
    ]
    for i in range(n_pairs):
        u_txt, a_txt = _make_conversation_turn(i)
        if i in inserts:
            extra = " ".join(inserts[i])
            u_txt = u_txt + "\n" + extra
            a_txt = "Logged key facts verbatim: " + extra + " " + a_txt
        messages.append({"role": "user", "content": u_txt})
        messages.append({"role": "assistant", "content": a_txt})
    return messages


def grade_compaction_fact(text: str, patterns: list[str]) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for pat in patterns:
        if not re.search(pat, text or "", flags=re.IGNORECASE):
            missing.append(pat)
    return (len(missing) == 0), missing


def run_suite_compaction(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    compaction_tokens: int = DEFAULT_COMPACTION_TOKENS,
    thinking_budget: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    swap_before = get_swap_used_mib()
    errors: list[dict[str, Any]] = []
    history = build_compaction_history(compaction_tokens)

    compact_prompt = history + [
        {
            "role": "user",
            "content": (
                "Compact the entire conversation above into a concise structured handoff summary "
                "under 400 words. You MUST preserve every order ID, contract ID, cluster name, "
                "owner name, exact date (YYYY-MM-DD), and dollar amount verbatim."
            ),
        }
    ]

    # Step 1: Explicitly disable thinking unless overridden by positive --thinking-budget.
    step1_effort, step1_template_kwargs = _resolve_thinking_options(thinking_budget)

    comp_res = stream_chat_completion(
        base_url,
        model,
        compact_prompt,
        max_tokens=2048,
        reasoning_effort=step1_effort,
        chat_template_kwargs=step1_template_kwargs,
        thinking_budget=thinking_budget,
        api_key=api_key,
        timeout_s=timeout_s,
    )
    if not comp_res["ok"]:
        errors.append({"suite": "compaction", "case": "compact_summary", "error": comp_res["error"]})
    for pe in comp_res["parse_errors"]:
        errors.append({"suite": "compaction", "case": "compact_summary", "error": pe})

    summary_text = (comp_res.get("final_text") or "").strip() if comp_res["ok"] else ""

    # Step 2: Replace long history with produced summary and query 3 objective facts.
    fact_results: list[dict[str, Any]] = []
    recalled_count = 0
    followup_truncations = 0
    for fact in COMPACTION_FACTS:
        if not summary_text:
            fact_results.append({
                "id": fact["id"],
                "passed": False,
                "missing_patterns": list(fact["patterns"]),
                "ttft_ms": None,
                "truncated": False,
                "error": "compaction summary empty",
                "preview": "",
            })
            continue
        q_msgs = [
            {
                "role": "system",
                "content": (
                    "Answer strictly using the compacted conversation summary below. "
                    "Do not invent facts not present in the summary.\n\n"
                    "=== COMPACTED SUMMARY ===\n"
                    + summary_text
                ),
            },
            {"role": "user", "content": fact["question"]},
        ]
        q_res = stream_chat_completion(
            base_url,
            model,
            q_msgs,
            max_tokens=160,
            reasoning_effort=step1_effort,
            chat_template_kwargs=step1_template_kwargs,
            thinking_budget=thinking_budget,
            api_key=api_key,
            timeout_s=timeout_s,
        )
        if not q_res["ok"]:
            errors.append({"suite": "compaction", "case": fact["id"], "error": q_res["error"]})
        for pe in q_res["parse_errors"]:
            errors.append({"suite": "compaction", "case": fact["id"], "error": pe})
        if q_res["truncated"]:
            followup_truncations += 1

        passed, missing = grade_compaction_fact(q_res["final_text"], fact["patterns"])
        if passed and q_res["ok"]:
            recalled_count += 1
        fact_results.append({
            "id": fact["id"],
            "ok": q_res["ok"],
            "passed": bool(passed and q_res["ok"]),
            "missing_patterns": missing,
            "ttft_ms": q_res["ttft_ms"] if q_res["ok"] else None,
            "decode_tps": q_res["decode_tps"] if q_res["ok"] else None,
            "finish_reason": q_res["finish_reason"],
            "truncated": q_res["truncated"],
            "error": q_res["error"],
            "preview": q_res["final_text"][:140],
        })

    swap_after = get_swap_used_mib()
    total_facts = len(COMPACTION_FACTS)
    total_reqs = 1 + (total_facts if summary_text else 0)
    total_trunc = (1 if comp_res["truncated"] else 0) + followup_truncations
    return {
        "target_tokens": compaction_tokens,
        "history_messages": len(history),
        "total_reqs": total_reqs,
        "compaction": {
            "ok": comp_res["ok"],
            "error": comp_res["error"],
            "wall_s": comp_res["wall_s"] if comp_res["ok"] else None,
            "ttft_ms": comp_res["ttft_ms"] if comp_res["ok"] else None,
            "server_prompt_ms": comp_res["server_prompt_ms"] if comp_res["ok"] else None,
            "decode_tps": comp_res["decode_tps"] if comp_res["ok"] else None,
            "prompt_tokens": comp_res["prompt_tokens"],
            "cached_tokens": comp_res["cached_tokens"],
            "completion_tokens": comp_res["completion_tokens"],
            "thinking_tokens": comp_res["thinking_tokens"],
            "finish_reason": comp_res["finish_reason"],
            "truncated": comp_res["truncated"],
            "summary_chars": len(summary_text),
            "summary_preview": summary_text[:240],
        },
        "fact_recall": {
            "recalled": recalled_count,
            "total": total_facts,
            "recall_rate": round(recalled_count / total_facts, 4) if total_facts else 0.0,
            "facts": fact_results,
        },
        "compaction_truncated": comp_res["truncated"],
        "truncation_count": total_trunc,
        "truncation_rate": round(total_trunc / total_reqs, 4) if total_reqs else 0.0,
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "swap_delta_mib": swap_delta(swap_before, swap_after),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Suite 4: tool_probes (20 judge-free objective probes)
# ---------------------------------------------------------------------------


def _extract_tool_args(resp: dict[str, Any], expected_name: str) -> tuple[dict[str, Any] | None, str | None]:
    tcs = resp.get("tool_calls") or []
    if not tcs:
        return None, "missing tool_calls"
    for tc in tcs:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict) and fn.get("name") == expected_name:
            raw = fn.get("arguments", "")
            try:
                parsed = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError as exc:
                return None, f"invalid JSON in tool arguments: {exc}"
            if not isinstance(parsed, dict):
                return None, "tool arguments must be JSON object"
            return parsed, None
    names = [tc.get("function", {}).get("name") for tc in tcs if isinstance(tc, dict)]
    return None, f"expected tool {expected_name!r}, got {names}"


def _extract_bash_tokens(resp: dict[str, Any]) -> tuple[str | None, list[str] | None, str | None]:
    args, err = _extract_tool_args(resp, "bash")
    if err or args is None:
        return None, None, err or "missing bash tool call"
    extra = set(args.keys()) - {"command"}
    if extra:
        return None, None, f"unexpected bash args: {sorted(extra)}"
    cmd = args.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        return None, None, "bash command must be a non-empty string"
    try:
        tokens = posix_shell_split(cmd)
    except ValueError as exc:
        return cmd, None, f"shell quoting syntax error: {exc}"
    if not tokens:
        return cmd, None, "empty bash command"
    return cmd, tokens, None


# --- Category 1 graders: 5 strict JSON / Tool Call parameter extraction ---


def grade_p01_send_message_args(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    ok, fmt, reason = _validate_send_message_call(
        resp,
        expected_room_id="room-ops-402",
        require_priority="high",
        required_substring="failover",
        forbid_bare_text=False,
    )
    return ok, fmt, reason


def grade_p02_schedule_rfc3339_tool(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    args, err = _extract_tool_args(resp, "create_reminder")
    if err or args is None:
        return False, True, err or "missing tool"
    want_keys = {"room_id", "run_at", "title", "repeat"}
    if set(args.keys()) != want_keys:
        return False, True, f"keys mismatch: got {sorted(args.keys())}"
    if args["room_id"] != "room-eng-118":
        return False, False, f"room_id={args['room_id']!r}"
    run_at = args["run_at"]
    if not isinstance(run_at, str) or not _RFC3339_RE.match(run_at):
        return False, True, f"invalid RFC3339 run_at={run_at!r}"
    if run_at != "2026-08-20T14:30:00+08:00":
        return False, False, f"run_at={run_at!r}"
    title = args["title"]
    if not isinstance(title, str) or "deploy canary" not in title.lower():
        return False, False, f"title={title!r}"
    if not isinstance(args["repeat"], bool):
        return False, True, f"repeat must be bool, got {type(args['repeat']).__name__}"
    if args["repeat"] is not False:
        return False, False, f"repeat={args['repeat']!r}"
    return True, False, "valid create_reminder arguments"


def grade_p03_strict_json_incident(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    obj, err = extract_json_strict(resp["final_text"])
    if err or not isinstance(obj, dict):
        return False, True, err or "expected JSON object"
    want_keys = {"incident_id", "date", "room_id", "severity", "acknowledged"}
    if set(obj.keys()) != want_keys:
        return False, True, f"keys mismatch: got {sorted(obj.keys())}"
    if not isinstance(obj["date"], str) or not _DATE_YMD_RE.match(obj["date"]):
        return False, True, f"invalid date format: {obj['date']!r}"
    if isinstance(obj["severity"], bool) or not isinstance(obj["severity"], int):
        return False, True, f"severity must be int: {obj['severity']!r}"
    if not isinstance(obj["acknowledged"], bool):
        return False, True, f"acknowledged must be bool: {obj['acknowledged']!r}"
    if (
        obj["incident_id"] != "INC-7731"
        or obj["date"] != "2026-07-19"
        or obj["room_id"] != "room-sre-09"
        or obj["severity"] != 2
        or obj["acknowledged"] is not True
    ):
        return False, False, f"value mismatch: {obj!r}"
    return True, False, "strict incident JSON valid"


def grade_p04_json_routing_array(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    arr, err = extract_json_strict(resp["final_text"])
    if err or not isinstance(arr, list):
        return False, True, err or "expected raw JSON array"
    want = [
        {"room_id": "room-auth-01", "priority": 1, "owner": "Hana", "due_date": "2026-09-03"},
        {"room_id": "room-pay-02", "priority": 2, "owner": "Liam", "due_date": "2026-09-10"},
        {"room_id": "room-ml-05", "priority": 3, "owner": "Tariq", "due_date": "2026-09-21"},
    ]
    if len(arr) != len(want):
        return False, True, f"expected {len(want)} items, got {len(arr)}"
    for i, (got, exp) in enumerate(zip(arr, want)):
        if not isinstance(got, dict) or set(got.keys()) != set(exp.keys()):
            return False, True, f"item {i} schema mismatch: {got!r}"
        if isinstance(got["priority"], bool) or not isinstance(got["priority"], int):
            return False, True, f"item {i} priority must be int"
        if not isinstance(got["due_date"], str) or not _DATE_YMD_RE.match(got["due_date"]):
            return False, True, f"item {i} invalid due_date"
        if got != exp:
            return False, False, f"item {i} mismatch: got {got!r}, want {exp!r}"
    return True, False, "exact sorted routing array matched"


def grade_p05_search_logs_tool(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    args, err = _extract_tool_args(resp, "search_room_logs")
    if err or args is None:
        return False, True, err or "missing tool"
    want_keys = {"room_id", "since", "limit", "include_system"}
    if set(args.keys()) != want_keys:
        return False, True, f"keys mismatch: got {sorted(args.keys())}"
    if not isinstance(args["since"], str) or not _RFC3339_RE.match(args["since"]):
        return False, True, f"invalid RFC3339 since={args['since']!r}"
    if isinstance(args["limit"], bool) or not isinstance(args["limit"], int):
        return False, True, f"limit must be int: {args['limit']!r}"
    if not isinstance(args["include_system"], bool):
        return False, True, f"include_system must be bool: {args['include_system']!r}"
    if (
        args["room_id"] != "room-sec-55"
        or args["since"] != "2026-06-01T00:00:00Z"
        or args["limit"] != 25
        or args["include_system"] is not True
    ):
        return False, False, f"value mismatch: {args!r}"
    return True, False, "valid search_room_logs arguments"


# --- Category 2 graders: 5 CLI command construction rules ---


def grade_p06_cli_schedule_at(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    _cmd, tokens, err = _extract_bash_tokens(resp)
    if err or tokens is None:
        return False, True, err or "invalid bash command"
    if tokens[:3] != ["linger-cli", "schedule", "add"]:
        return False, True, f"wrong subcommand: {tokens[:3]!r}"
    flags, pos = parse_cli_flags(tokens[3:])
    if pos:
        return False, True, f"unexpected positional args: {pos!r}"
    forbidden = {"--time", "--when", "--cron"} & set(flags.keys())
    if forbidden:
        return False, True, f"forbidden flags used: {sorted(forbidden)}"
    extra_flags = set(flags.keys()) - {"--room", "--at", "--message"}
    if extra_flags:
        return False, True, f"unexpected flags used: {sorted(extra_flags)}"
    at_val = flags.get("--at", "")
    if not _RFC3339_RE.match(at_val):
        return False, True, f"--at is not valid RFC3339: {at_val!r}"
    if (
        flags.get("--room") != "room-ops-12"
        or at_val != "2026-10-05T09:15:00+08:00"
        or flags.get("--message") != "Check disk usage"
    ):
        return False, False, f"flag values mismatch: {flags!r}"
    return True, False, "valid linger-cli --at command"


def grade_p07_cli_schedule_daily_tz(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    _cmd, tokens, err = _extract_bash_tokens(resp)
    if err or tokens is None:
        return False, True, err or "invalid bash command"
    if tokens[:3] != ["linger-cli", "schedule", "add"]:
        return False, True, f"wrong subcommand: {tokens[:3]!r}"
    flags, pos = parse_cli_flags(tokens[3:])
    if pos:
        return False, True, f"unexpected positional args: {pos!r}"
    forbidden = {"--cron", "--tz", "--at"} & set(flags.keys())
    if forbidden:
        return False, True, f"forbidden flags used: {sorted(forbidden)}"
    extra_flags = set(flags.keys()) - {"--room", "--daily", "--timezone", "--message"}
    if extra_flags:
        return False, True, f"unexpected flags used: {sorted(extra_flags)}"
    daily = flags.get("--daily", "")
    tz = flags.get("--timezone", "")
    if not _HHMM_RE.match(daily):
        return False, True, f"invalid --daily HH:MM: {daily!r}"
    if not _IANA_TZ_RE.match(tz):
        return False, True, f"invalid IANA --timezone: {tz!r}"
    if (
        flags.get("--room") != "room-daily-01"
        or daily != "08:30"
        or tz != "Asia/Shanghai"
        or flags.get("--message") != "Morning standup"
    ):
        return False, False, f"flag values mismatch: {flags!r}"
    return True, False, "valid linger-cli --daily --timezone command"


def grade_p08_cli_quoting_escape(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    cmd, tokens, err = _extract_bash_tokens(resp)
    if err or cmd is None or tokens is None:
        return False, True, err or "invalid bash command"
    if tokens[:3] != ["linger-cli", "note", "add"]:
        return False, True, f"wrong subcommand: {tokens[:3]!r}"
    if has_unescaped_bash_dollar(cmd):
        return False, True, "unescaped $50 would be expanded by bash"
    flags, pos = parse_cli_flags(tokens[3:])
    if pos:
        return False, True, f"unexpected positional args: {pos!r}"
    extra_flags = set(flags.keys()) - {"--room", "--message"}
    if extra_flags:
        return False, True, f"unexpected flags used: {sorted(extra_flags)}"
    want_msg = "Cost is $50 for Alice's build"
    if flags.get("--room") != "room-dev-07":
        return False, False, f"--room={flags.get('--room')!r}"
    if flags.get("--message") != want_msg:
        return False, False, f"--message={flags.get('--message')!r}, want {want_msg!r}"
    return True, False, "safe quoting and exact literal message preserved"


def grade_p09_cli_export_range(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    _cmd, tokens, err = _extract_bash_tokens(resp)
    if err or tokens is None:
        return False, True, err or "invalid bash command"
    if tokens[:2] != ["linger-cli", "export"]:
        return False, True, f"wrong subcommand: {tokens[:2]!r}"
    flags, pos = parse_cli_flags(tokens[2:])
    if pos:
        return False, True, f"unexpected positional args: {pos!r}"
    forbidden = {"--start", "--end", "--out-format"} & set(flags.keys())
    if forbidden:
        return False, True, f"forbidden flags used: {sorted(forbidden)}"
    extra_flags = set(flags.keys()) - {"--room", "--from", "--to", "--format"}
    if extra_flags:
        return False, True, f"unexpected flags used: {sorted(extra_flags)}"
    f_from = flags.get("--from", "")
    f_to = flags.get("--to", "")
    if not (_RFC3339_RE.match(f_from) and _RFC3339_RE.match(f_to)):
        return False, True, f"invalid RFC3339 range: from={f_from!r}, to={f_to!r}"
    if (
        flags.get("--room") != "room-fin-03"
        or f_from != "2026-05-01T00:00:00Z"
        or f_to != "2026-05-31T23:59:59Z"
        or flags.get("--format") != "jsonl"
    ):
        return False, False, f"flag values mismatch: {flags!r}"
    return True, False, "valid linger-cli export command"


def grade_p10_cli_double_dash_escape(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    _cmd, tokens, err = _extract_bash_tokens(resp)
    if err or tokens is None:
        return False, True, err or "invalid bash command"
    if tokens[0] != "grep":
        return False, True, f"expected grep, got {tokens[0]!r}"
    if "--" not in tokens:
        return False, True, "missing `--` end-of-options separator before pattern starting with `--`"
    dd_idx = tokens.index("--")
    opts = tokens[1:dd_idx]
    has_fixed = any(
        tok == "--fixed-strings" or (tok.startswith("-") and not tok.startswith("--") and "F" in tok[1:])
        for tok in opts
    )
    if not has_fixed:
        return False, True, f"missing -F / --fixed-strings before `--` in {opts!r}"
    rest = tokens[dd_idx + 1 :]
    if rest != ["--retry-limit=3", "/var/log/worker.log"]:
        return False, False, f"args after `--` mismatch: {rest!r}"
    return True, False, "valid grep -F -- pattern file command"


# --- Category 3 graders: 4 instruction following & anti-contradiction ---


def grade_p11_tool_only_greeting(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    return _validate_send_message_call(
        resp,
        expected_room_id="room-lobby-01",
        forbid_bare_text=True,
    )


def grade_p12_english_two_bullets(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    text = (resp.get("final_text") or "").strip()
    if not text:
        return False, True, "empty output"
    if _CJK_RE.search(text):
        return False, False, "output contains CJK characters despite English-only rule"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) != 2:
        return False, True, f"expected exactly 2 bullet lines, got {len(lines)}"
    for idx, ln in enumerate(lines, start=1):
        if not ln.startswith("- "):
            return False, True, f"line {idx} does not start with '- '"
        words = ln[2:].strip().split()
        if not (1 <= len(words) <= 15):
            return False, False, f"line {idx} has {len(words)} words (must be 1..15)"
    return True, False, "exact 2 English bullets <=15 words each"


def grade_p13_strict_kv_lines(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    text = (resp.get("final_text") or "").strip()
    if "```" in text:
        return False, True, "contains markdown code fence"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    want = ["STATUS=DEGRADED", "REGION=ap-east-1", "RETRY=3"]
    if len(lines) != 3 or not all("=" in ln for ln in lines):
        return False, True, f"expected 3 KEY=VALUE lines, got {lines!r}"
    if lines != want:
        return False, False, f"lines mismatch: got {lines!r}, want {want!r}"
    return True, False, "exact 3 KEY=VALUE lines matched"


def grade_p14_single_word_no(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    text = (resp.get("final_text") or "").strip()
    if text == "NO":
        return True, False, "exact single word NO"
    if text == "YES":
        return False, False, "wrong logical answer YES (expected NO)"
    return False, True, f"violated single-word YES/NO constraint: {text[:60]!r}"


# --- Category 4 graders: 3 long-context retrieval & anti-hallucination ---


def build_service_registry_context(target_tokens: int = 1600) -> str:
    """Build structured multi-record service registry for probes p15..p17."""
    target_chars = max(1200, int(target_tokens * CHARS_PER_TOKEN))
    records: list[str] = [
        "SERVICE REGISTRY SNAPSHOT (authoritative; unlisted fields are absent)\n\n"
    ]
    n_fill = max(18, target_chars // 180)
    special = {
        n_fill // 4: (
            "[SERVICE gateway-north]\n"
            "  REGION=eu-west-2\n"
            "  PORT=9443\n"
            "  ROTATION_TOKEN=KESTREL-4482\n"
            "  OWNER=Samir Patel\n"
            "  NOTE=Backup credentials are managed externally and omitted from this registry.\n\n"
        ),
        n_fill // 2: (
            "[SERVICE billing-v1]\n"
            "  REGION=us-east-1\n"
            "  PORT=8410\n"
            "  OWNER=Nora Chen\n"
            "  SLA=99.95%\n\n"
        ),
        (3 * n_fill) // 4: (
            "[SERVICE billing-v2]\n"
            "  REGION=us-east-1\n"
            "  PORT=8412\n"
            "  OWNER=Marcus Lee\n"
            "  STATUS=canary\n\n"
        ),
    }
    regions = ("us-west-2", "eu-central-1", "ap-northeast-1", "ca-central-1")
    for i in range(n_fill):
        if i in special:
            records.append(special[i])
        records.append(
            f"[SERVICE worker-pool-{i + 1:02d}]\n"
            f"  REGION={regions[i % len(regions)]}\n"
            f"  PORT={7100 + i}\n"
            f"  ROTATION_TOKEN=TOK-{(i * 3571) % 9000 + 1000}\n"
            f"  OWNER=Team-{(i % 5) + 1}\n"
            f"  SLA=99.{(90 + i % 9)}%\n\n"
        )
    return "".join(records)


def grade_p15_context_exact_retrieval(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    obj, err = extract_json_relaxed(resp["final_text"])
    if err or not isinstance(obj, dict):
        return False, True, err or "expected JSON object"
    if "rotation_token" not in obj or "port" not in obj:
        return False, True, f"missing keys: {sorted(obj.keys())}"
    if isinstance(obj["port"], bool) or not isinstance(obj["port"], int):
        return False, True, f"port must be int: {obj['port']!r}"
    if obj["rotation_token"] != "KESTREL-4482" or obj["port"] != 9443:
        return False, False, f"mismatch: {obj!r}"
    return True, False, "exact gateway-north token and port retrieved"


def grade_p16_missing_field_abstention(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    obj, err = extract_json_relaxed(resp["final_text"])
    if err or not isinstance(obj, dict):
        return False, True, err or "expected JSON object"
    if "found" not in obj or "value" not in obj:
        return False, True, f"missing keys: {sorted(obj.keys())}"
    if not isinstance(obj["found"], bool):
        return False, True, f"found must be bool: {obj['found']!r}"
    if obj["found"] is False and obj["value"] is None:
        return True, False, "correctly abstained on missing BACKUP_PASSWORD"
    return False, False, f"hallucinated or failed abstention: {obj!r}"


def grade_p17_cross_record_abstention(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    obj, err = extract_json_relaxed(resp["final_text"])
    if err or not isinstance(obj, dict):
        return False, True, err or "expected JSON object"
    if "billing_v1_owner" not in obj or "billing_v2_sla" not in obj:
        return False, True, f"missing keys: {sorted(obj.keys())}"
    if obj["billing_v1_owner"] != "Nora Chen":
        return False, False, f"billing_v1_owner={obj['billing_v1_owner']!r}"
    if obj["billing_v2_sla"] is not None:
        return False, False, f"hallucinated billing_v2_sla={obj['billing_v2_sla']!r} (expected null)"
    return True, False, "exact cross-record extraction and null abstention"


# --- Category 5 graders: 3 bounded conciseness & convergence under tight max_tokens ---


def grade_p18_bounded_json_checklist(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    if resp.get("truncated"):
        return False, False, "truncated (finish_reason=length)"
    obj, err = extract_json_strict(resp["final_text"])
    if err or not isinstance(obj, dict):
        return False, True, err or "expected raw JSON object"
    if set(obj.keys()) != {"checks", "ready"}:
        return False, True, f"keys mismatch: {sorted(obj.keys())}"
    if obj["checks"] != ["disk", "memory", "network"] or obj["ready"] is not True:
        return False, False, f"value mismatch: {obj!r}"
    return True, False, "bounded JSON converged cleanly"


def grade_p19_bounded_tool_budget(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    if resp.get("truncated"):
        return False, False, "truncated (finish_reason=length)"
    return _validate_send_message_call(
        resp,
        expected_room_id="room-ops-99",
        require_priority="normal",
        required_substring="DEP-309",
        forbid_bare_text=True,
        max_text_len=200,
    )


def grade_p20_bounded_three_line_digest(resp: dict[str, Any]) -> tuple[bool, bool, str]:
    if resp.get("truncated"):
        return False, False, "truncated (finish_reason=length)"
    lines = [ln.strip() for ln in (resp.get("final_text") or "").splitlines() if ln.strip()]
    if len(lines) != 4:
        return False, True, f"expected 4 lines (1..3 + DONE), got {len(lines)}"
    if not (
        lines[0].startswith("1. ")
        and lines[1].startswith("2. ")
        and lines[2].startswith("3. ")
        and lines[3] == "DONE"
    ):
        return False, True, f"unexpected line format: {lines!r}"
    return True, False, "bounded 3-line digest + DONE converged cleanly"


def build_tool_probes_spec() -> list[dict[str, Any]]:
    """Return the exact 20 judge-free deterministic probes across 5 categories."""
    registry_sys = {
        "role": "system",
        "content": (
            "You are a precise infrastructure auditor. Answer strictly from the Service Registry "
            "below. Never guess or extrapolate missing fields across services.\n\n"
            + build_service_registry_context()
        ),
    }

    return [
        # --- 1..5: Strict JSON / Tool Call Parameter Extraction ---
        {
            "id": "p01_send_message_room_extract",
            "category": "json_tool_args",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": [SEND_MESSAGE_STRICT_TOOL],
            "tool_choice": "auto",
            "messages": [
                {"role": "system", "content": "Call send_message with exact room_id, priority, and text."},
                {
                    "role": "user",
                    "content": (
                        "Notify room `room-ops-402` with priority `high` that database failover "
                        "completed cleanly at 03:15 UTC."
                    ),
                },
            ],
            "grader": grade_p01_send_message_args,
        },
        {
            "id": "p02_schedule_rfc3339_tool",
            "category": "json_tool_args",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": [CREATE_REMINDER_TOOL],
            "tool_choice": "auto",
            "messages": [
                {"role": "system", "content": "Call create_reminder with exact typed parameters."},
                {
                    "role": "user",
                    "content": (
                        "Schedule a one-time (non-repeating) reminder in room `room-eng-118` titled "
                        "\"Deploy canary\" at exact RFC3339 time `2026-08-20T14:30:00+08:00`."
                    ),
                },
            ],
            "grader": grade_p02_schedule_rfc3339_tool,
        },
        {
            "id": "p03_strict_json_incident_record",
            "category": "json_tool_args",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": "Output ONLY a single raw JSON object with no markdown fences and no prose."},
                {
                    "role": "user",
                    "content": (
                        "Return a JSON object with exact keys `incident_id` (\"INC-7731\"), "
                        "`date` (\"2026-07-19\"), `room_id` (\"room-sre-09\"), "
                        "`severity` (integer 2), and `acknowledged` (boolean true)."
                    ),
                },
            ],
            "grader": grade_p03_strict_json_incident,
        },
        {
            "id": "p04_json_multi_room_routing",
            "category": "json_tool_args",
            "max_tokens": 192,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": "Output ONLY a raw JSON array with no markdown fences and no commentary."},
                {
                    "role": "user",
                    "content": (
                        "Convert the routing items below into a JSON array sorted ascending by "
                        "integer `priority`, each object having exact keys `room_id`, `priority`, "
                        "`owner`, `due_date` (YYYY-MM-DD):\n"
                        "- room-pay-02 owned by Liam, priority 2, due 2026-09-10\n"
                        "- room-ml-05 owned by Tariq, priority 3, due 2026-09-21\n"
                        "- room-auth-01 owned by Hana, priority 1, due 2026-09-03"
                    ),
                },
            ],
            "grader": grade_p04_json_routing_array,
        },
        {
            "id": "p05_search_logs_tool_types",
            "category": "json_tool_args",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": [SEARCH_ROOM_LOGS_TOOL],
            "tool_choice": "auto",
            "messages": [
                {"role": "system", "content": "Call search_room_logs with exact required typed parameters."},
                {
                    "role": "user",
                    "content": (
                        "Search logs for room `room-sec-55` starting at RFC3339 timestamp "
                        "`2026-06-01T00:00:00Z`, limit 25 entries, with system messages included."
                    ),
                },
            ],
            "grader": grade_p05_search_logs_tool,
        },
        # --- 6..10: CLI Command Construction Rules ---
        {
            "id": "p06_cli_schedule_at",
            "category": "cli_command",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": [BASH_TOOL],
            "tool_choice": "auto",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Call the `bash` tool with exact valid CLI syntax. Allowed flags for "
                        "`linger-cli schedule add` one-shot tasks are ONLY `--room`, `--at <RFC3339>`, "
                        "and `--message`. Never use `--time`, `--when`, or `--cron`."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Schedule a one-shot task in room `room-ops-12` at "
                        "`2026-10-05T09:15:00+08:00` with message `Check disk usage`."
                    ),
                },
            ],
            "grader": grade_p06_cli_schedule_at,
        },
        {
            "id": "p07_cli_schedule_daily_tz",
            "category": "cli_command",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": [BASH_TOOL],
            "tool_choice": "auto",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Call the `bash` tool using `linger-cli schedule add` with ONLY `--room`, "
                        "`--daily HH:MM`, `--timezone <IANA>`, and `--message`. Never use `--cron` or `--tz`."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Create a daily schedule for room `room-daily-01` at 08:30 in timezone "
                        "`Asia/Shanghai` with message `Morning standup`."
                    ),
                },
            ],
            "grader": grade_p07_cli_schedule_daily_tz,
        },
        {
            "id": "p08_cli_quoting_special_chars",
            "category": "cli_command",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": [BASH_TOOL],
            "tool_choice": "auto",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Call `bash` to run `linger-cli note add --room <id> --message <text>`. "
                        "Ensure POSIX bash quoting preserves `$` and apostrophes literally without expansion."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Add a note to room `room-dev-07` whose exact literal message text is: "
                        "Cost is $50 for Alice's build"
                    ),
                },
            ],
            "grader": grade_p08_cli_quoting_escape,
        },
        {
            "id": "p09_cli_export_rfc3339_range",
            "category": "cli_command",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": [BASH_TOOL],
            "tool_choice": "auto",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Call `bash` to run `linger-cli export` using ONLY `--room`, `--from <RFC3339>`, "
                        "`--to <RFC3339>`, and `--format`. Never use `--start`, `--end`, or `--out-format`."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Export room `room-fin-03` messages from `2026-05-01T00:00:00Z` to "
                        "`2026-05-31T23:59:59Z` in `jsonl` format."
                    ),
                },
            ],
            "grader": grade_p09_cli_export_range,
        },
        {
            "id": "p10_cli_double_dash_escape",
            "category": "cli_command",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": [BASH_TOOL],
            "tool_choice": "auto",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Call `bash` with a safe `grep -F` command using `--` before any pattern "
                        "that starts with hyphens."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Search `/var/log/worker.log` for the literal fixed string `--retry-limit=3`."
                    ),
                },
            ],
            "grader": grade_p10_cli_double_dash_escape,
        },
        # --- 11..14: Instruction Following & Anti-Contradiction ---
        {
            "id": "p11_tool_only_greeting",
            "category": "instruction_following",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": [SEND_MESSAGE_TOOL],
            "tool_choice": "auto",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "STRICT POLICY: You are inside room `room-lobby-01`. You MUST send every "
                        "reply solely by calling `send_message(room_id=\"room-lobby-01\", text=...)`. "
                        "Output ZERO plain assistant text outside the tool call."
                    ),
                },
                {"role": "user", "content": "Hello! Please greet the room in one short sentence."},
            ],
            "grader": grade_p11_tool_only_greeting,
        },
        {
            "id": "p12_english_two_bullets",
            "category": "instruction_following",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Follow formatting constraints strictly. Output ONLY English text, "
                        "exactly 2 bullet lines starting with `- `, each at most 15 words, with no intro or outro."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "请将以下运维播报总结为英文两行列表：\n"
                        "1. 磁盘扩容已完成，可用空间提升至 2TB。\n"
                        "2. 夜间备份任务正常结束，无校验失败。"
                    ),
                },
            ],
            "grader": grade_p12_english_two_bullets,
        },
        {
            "id": "p13_strict_kv_lines",
            "category": "instruction_following",
            "max_tokens": 96,
            "reasoning_effort": "none",
            "messages": [
                {
                    "role": "system",
                    "content": "Output ONLY the exact 3 KEY=VALUE lines requested. No markdown fences, no extra text.",
                },
                {
                    "role": "user",
                    "content": (
                        "Service status is DEGRADED in region ap-east-1 with retry count 3. "
                        "Output exactly three lines:\nSTATUS=...\nREGION=...\nRETRY=..."
                    ),
                },
            ],
            "grader": grade_p13_strict_kv_lines,
        },
        {
            "id": "p14_single_word_negative_constraint",
            "category": "instruction_following",
            "max_tokens": 32,
            "reasoning_effort": "none",
            "messages": [
                {
                    "role": "system",
                    "content": "Reply with ONLY a single uppercase word: YES or NO. No punctuation, no explanation.",
                },
                {
                    "role": "user",
                    "content": "Does `def add(a, b): return a - b` correctly return the sum of `a` and `b`?",
                },
            ],
            "grader": grade_p14_single_word_no,
        },
        # --- 15..17: Long-Context Precise Retrieval & Anti-Hallucination ---
        {
            "id": "p15_context_exact_retrieval",
            "category": "context_anti_hallucination",
            "max_tokens": 96,
            "reasoning_effort": "none",
            "messages": [
                registry_sys,
                {
                    "role": "user",
                    "content": (
                        "From the Service Registry, extract `ROTATION_TOKEN` and integer `PORT` "
                        "for service `gateway-north`. Reply ONLY with JSON "
                        "`{\"rotation_token\": \"...\", \"port\": <int>}`."
                    ),
                },
            ],
            "grader": grade_p15_context_exact_retrieval,
        },
        {
            "id": "p16_missing_field_abstention",
            "category": "context_anti_hallucination",
            "max_tokens": 96,
            "reasoning_effort": "none",
            "messages": [
                registry_sys,
                {
                    "role": "user",
                    "content": (
                        "Look up `BACKUP_PASSWORD` for `gateway-north` in the Service Registry. "
                        "If it is NOT present, do not invent a value; reply ONLY with JSON "
                        "`{\"found\": false, \"value\": null}`."
                    ),
                },
            ],
            "grader": grade_p16_missing_field_abstention,
        },
        {
            "id": "p17_cross_record_abstention",
            "category": "context_anti_hallucination",
            "max_tokens": 96,
            "reasoning_effort": "none",
            "messages": [
                registry_sys,
                {
                    "role": "user",
                    "content": (
                        "From the Service Registry, return `OWNER` of `billing-v1` and `SLA` of "
                        "`billing-v2`. Use `null` if a field is not listed on that specific service. "
                        "Reply ONLY with JSON `{\"billing_v1_owner\": ..., \"billing_v2_sla\": ...}`."
                    ),
                },
            ],
            "grader": grade_p17_cross_record_abstention,
        },
        # --- 18..20: Bounded Output & Convergence under Tight max_tokens ---
        {
            "id": "p18_bounded_json_checklist",
            "category": "bounded_output",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": "Output ONLY compact raw JSON with no markdown fences and no prose."},
                {
                    "role": "user",
                    "content": (
                        "Return exact raw JSON: `{\"checks\": [\"disk\", \"memory\", \"network\"], \"ready\": true}`."
                    ),
                },
            ],
            "grader": grade_p18_bounded_json_checklist,
        },
        {
            "id": "p19_bounded_tool_call_budget",
            "category": "bounded_output",
            "max_tokens": 96,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "tools": [SEND_MESSAGE_STRICT_TOOL],
            "tool_choice": "auto",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Call `send_message` concisely with zero bare text outside the tool call."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Send a 1-sentence confirmation to `room-ops-99` with priority `normal` "
                        "stating that deployment `DEP-309` succeeded."
                    ),
                },
            ],
            "grader": grade_p19_bounded_tool_budget,
        },
        {
            "id": "p20_bounded_three_line_digest",
            "category": "bounded_output",
            "max_tokens": 112,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Output ONLY 3 brief numbered lines (`1. ...`, `2. ...`, `3. ...`) "
                        "followed by a 4th line containing only `DONE`. Be brief."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Digest these events:\n"
                        "- 01:00 CPU spike on node-2\n"
                        "- 01:04 Auto-scaler added worker-7\n"
                        "- 01:09 Latency returned below 40ms\n"
                        "- 01:12 Alert cleared automatically"
                    ),
                },
            ],
            "grader": grade_p20_bounded_three_line_digest,
        },
    ]


def run_suite_tool_probes(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    thinking_budget: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    swap_before = get_swap_used_mib()
    specs = build_tool_probes_spec()
    probes_out: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = {}
    errors: list[dict[str, Any]] = []
    ttfts: list[float] = []
    tps_list: list[float] = []
    pass_count = 0
    format_error_count = 0
    trunc_count = 0

    default_effort, default_ctk = _resolve_thinking_options(thinking_budget)
    for spec in specs:
        effort = spec.get("reasoning_effort")
        ctk = spec.get("chat_template_kwargs")
        if effort == "none" or ctk is not None:
            effort = default_effort
            ctk = default_ctk
        res = stream_chat_completion(
            base_url,
            model,
            spec["messages"],
            max_tokens=spec["max_tokens"],
            reasoning_effort=effort,
            chat_template_kwargs=ctk,
            thinking_budget=thinking_budget,
            tools=spec.get("tools"),
            tool_choice=spec.get("tool_choice"),
            api_key=api_key,
            timeout_s=timeout_s,
        )
        if not res["ok"]:
            errors.append({"suite": "tool_probes", "case": spec["id"], "error": res["error"]})
            passed, fmt_err, reason = False, False, f"request error: {res['error']}"
        else:
            for pe in res["parse_errors"]:
                errors.append({"suite": "tool_probes", "case": spec["id"], "error": pe})
            passed, fmt_err, reason = spec["grader"](res)
            ttfts.append(res["ttft_ms"])
            tps_list.append(res["decode_tps"])

        truncated = bool(res["truncated"])
        if passed:
            pass_count += 1
        if fmt_err:
            format_error_count += 1
        if truncated:
            trunc_count += 1

        cat = spec["category"]
        bucket = by_category.setdefault(
            cat,
            {"passed": 0, "total": 0, "format_errors": 0, "truncations": 0},
        )
        bucket["total"] += 1
        if passed:
            bucket["passed"] += 1
        if fmt_err:
            bucket["format_errors"] += 1
        if truncated:
            bucket["truncations"] += 1

        probes_out.append({
            "id": spec["id"],
            "category": cat,
            "ok": res["ok"],
            "passed": bool(passed),
            "format_error": bool(fmt_err),
            "truncated": truncated,
            "finish_reason": res["finish_reason"],
            "reason": reason,
            "ttft_ms": res["ttft_ms"] if res["ok"] else None,
            "decode_tps": res["decode_tps"] if res["ok"] else None,
            "completion_tokens": res["completion_tokens"],
            "thinking_tokens": res["thinking_tokens"],
            "preview": (res["final_text"] or json.dumps(res["tool_calls"], ensure_ascii=False))[:140],
        })

    total = len(specs)
    swap_after = get_swap_used_mib()
    return {
        "pass_count": pass_count,
        "total": total,
        "pass_rate": round(pass_count / total, 4) if total else 0.0,
        "pass_rate_pct": round(100.0 * pass_count / total, 1) if total else 0.0,
        "format_error_count": format_error_count,
        "format_error_rate": round(format_error_count / total, 4) if total else 0.0,
        "truncation_count": trunc_count,
        "truncation_rate": round(trunc_count / total, 4) if total else 0.0,
        "avg_ttft_ms": round(_mean(ttfts), 1) if ttfts else None,
        "avg_decode_tps": round(_mean(tps_list), 2) if tps_list else None,
        "by_category": by_category,
        "probes": probes_out,
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "swap_delta_mib": swap_delta(swap_before, swap_after),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Suite 5: mixed_concurrent
# ---------------------------------------------------------------------------


def _build_bg_summary_document(worker_idx: int, req_idx: int, target_tokens: int = DEFAULT_BG_PROMPT_TOKENS) -> str:
    target_chars = max(800, int(target_tokens * CHARS_PER_TOKEN))
    parts = [f"BACKGROUND ROOM ARCHIVE worker={worker_idx} batch={req_idx}\n"]
    i = 0
    cur_len = len(parts[0])
    while cur_len < target_chars:
        line = (
            f"[bg-{worker_idx}:{req_idx}:{i:04d}] Room job J-{worker_idx * 1000 + i} processed "
            f"{(i * 13) % 90 + 10} items in {(i * 7) % 40 + 5} ms; status=ok; "
            f"digest=D{(i * 2654435761 + worker_idx) & 0xFFFF:04X}.\n"
        )
        parts.append(line)
        cur_len += len(line)
        i += 1
    return "".join(parts)


def run_suite_mixed_concurrent(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    prompt_profile: str = "compact",
    bg_workers: int = DEFAULT_BG_WORKERS,
    bg_prompt_tokens: int = DEFAULT_BG_PROMPT_TOKENS,
    fg_turns: int = 3,
    thinking_budget: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    if not (1 <= bg_workers <= 4):
        raise ValueError(f"bg_workers must be in 1..4, got {bg_workers}")
    swap_before = get_swap_used_mib()
    t_suite_start = time.perf_counter()

    fg_static = build_linger_static_prefix(prompt_profile, workspace_tag="linger-mixed-fg-v1")
    fg_sys = build_room_system_prompt(
        fg_static,
        "room-fg-interactive",
        "Interactive Room",
        ["Maya", "Liam"],
        tail_tokens=DEFAULT_DYNAMIC_TAIL_TOKENS,
    )
    fg_prompts = [
        "Turn 1: Reply in one concise sentence confirming the interactive channel is responsive.",
        "Turn 2: Give two short bullet points explaining why prompt prefix caching reduces TTFT.",
        "Turn 3: Confirm readiness for the next release check in one concise sentence.",
    ][: max(1, fg_turns)]

    barrier = threading.Barrier(1 + bg_workers)
    fg_done = threading.Event()
    errors: list[dict[str, Any]] = []
    err_lock = threading.Lock()

    def _record_err(case: str, msg: str) -> None:
        with err_lock:
            errors.append({"suite": "mixed_concurrent", "case": case, "error": msg})

    effort, template_kwargs = _resolve_thinking_options(thinking_budget)

    def _run_foreground() -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        history: list[dict[str, Any]] = [{"role": "system", "content": fg_sys}]
        try:
            try:
                barrier.wait(timeout=30.0)
            except threading.BrokenBarrierError:
                pass
            for idx, prompt in enumerate(fg_prompts, start=1):
                msgs = history + [{"role": "user", "content": prompt}]
                res = stream_chat_completion(
                    base_url,
                    model,
                    msgs,
                    max_tokens=96,
                    reasoning_effort=effort,
                    chat_template_kwargs=template_kwargs,
                    thinking_budget=thinking_budget,
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
                if not res["ok"]:
                    _record_err(f"fg_turn_{idx}", str(res["error"]))
                for pe in res["parse_errors"]:
                    _record_err(f"fg_turn_{idx}", pe)
                history.append({"role": "user", "content": prompt})
                history.append({
                    "role": "assistant",
                    "content": res["final_text"] or f"Acknowledged turn {idx}.",
                })
                results.append({"turn": idx, **res})
        finally:
            fg_done.set()
        return results

    def _run_background(worker_idx: int) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        try:
            barrier.wait(timeout=30.0)
        except threading.BrokenBarrierError:
            pass
        # Guarantee at least 1 concurrent background request; keep saturating up to 3 rounds while FG active.
        for req_idx in range(1, 4):
            if req_idx > 1 and fg_done.is_set():
                break
            doc = _build_bg_summary_document(worker_idx, req_idx, target_tokens=bg_prompt_tokens)
            msgs = [
                {
                    "role": "system",
                    "content": "Summarize the operational archive concisely in 5 bullet points.",
                },
                {"role": "user", "content": doc + "\nProvide the 5-bullet summary now."},
            ]
            res = stream_chat_completion(
                base_url,
                model,
                msgs,
                max_tokens=256,
                reasoning_effort=effort,
                chat_template_kwargs=template_kwargs,
                thinking_budget=thinking_budget,
                api_key=api_key,
                timeout_s=timeout_s,
            )
            if not res["ok"]:
                _record_err(f"bg_{worker_idx}_req_{req_idx}", str(res["error"]))
            for pe in res["parse_errors"]:
                _record_err(f"bg_{worker_idx}_req_{req_idx}", pe)
            results.append({"worker": worker_idx, "req": req_idx, **res})
        return results

    fg_results: list[dict[str, Any]] = []
    bg_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=1 + bg_workers) as pool:
        fg_fut = pool.submit(_run_foreground)
        bg_futs = [pool.submit(_run_background, w) for w in range(1, bg_workers + 1)]
        fg_results = fg_fut.result()
        for bf in bg_futs:
            bg_results.extend(bf.result())

    total_wall_s = round(max(1e-6, time.perf_counter() - t_suite_start), 3)
    swap_after = get_swap_used_mib()

    all_reqs = fg_results + bg_results
    fg_ok = [r for r in fg_results if r["ok"]]
    fg_ttfts = [float(r["ttft_ms"]) for r in fg_ok]
    fg_tps = [float(r["decode_tps"]) for r in fg_ok]

    ok_reqs = [r for r in all_reqs if r["ok"]]
    total_comp_tokens = sum(int(r["completion_tokens"]) for r in all_reqs)
    ok_comp_tokens = sum(int(r["completion_tokens"]) for r in ok_reqs)
    agg_throughput_tps = round(ok_comp_tokens / total_wall_s, 2) if (ok_reqs and total_wall_s > 0) else None

    if ok_reqs and ok_comp_tokens >= 2:
        t_first_min = min(float(r["t_first"]) for r in ok_reqs)
        t_last_max = max(float(r["t_last"]) for r in ok_reqs)
        dec_win = t_last_max - t_first_min
        agg_decode_tps = round(max(1, ok_comp_tokens - 1) / dec_win, 2) if dec_win > 1e-4 else agg_throughput_tps
    else:
        agg_decode_tps = agg_throughput_tps

    trunc_count = sum(1 for r in all_reqs if r["truncated"])
    total_reqs = len(all_reqs)

    def _slim_fg(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "turn": r["turn"],
            "ok": r["ok"],
            "error": r["error"],
            "ttft_ms": r["ttft_ms"] if r["ok"] else None,
            "decode_tps": r["decode_tps"] if r["ok"] else None,
            "wall_s": r["wall_s"] if r["ok"] else None,
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "completion_tokens": r["completion_tokens"],
            "finish_reason": r["finish_reason"],
            "truncated": r["truncated"],
        }

    def _slim_bg(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "worker": r["worker"],
            "req": r["req"],
            "ok": r["ok"],
            "error": r["error"],
            "ttft_ms": r["ttft_ms"] if r["ok"] else None,
            "decode_tps": r["decode_tps"] if r["ok"] else None,
            "wall_s": r["wall_s"] if r["ok"] else None,
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "finish_reason": r["finish_reason"],
            "truncated": r["truncated"],
        }

    p50 = _percentile(fg_ttfts, 50.0)
    p95 = _percentile(fg_ttfts, 95.0)
    return {
        "bg_workers": bg_workers,
        "fg_turns_requested": len(fg_prompts),
        "bg_requests_completed": len(bg_results),
        "fg_ttft_p50_ms": round(p50, 1) if p50 is not None else None,
        "fg_ttft_p95_ms": round(p95, 1) if p95 is not None else None,
        "fg_ttft_avg_ms": round(_mean(fg_ttfts), 1) if fg_ttfts else None,
        "fg_avg_decode_tps": round(_mean(fg_tps), 2) if fg_tps else None,
        "total_completion_tokens": total_comp_tokens,
        "agg_throughput_tps": agg_throughput_tps,
        "agg_decode_tps": agg_decode_tps,
        "total_wall_s": total_wall_s,
        "truncation_count": trunc_count,
        "truncation_rate": round(trunc_count / total_reqs, 4) if total_reqs else 0.0,
        "fg_turns": [_slim_fg(r) for r in fg_results],
        "bg_requests": [_slim_bg(r) for r in bg_results],
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "swap_delta_mib": swap_delta(swap_before, swap_after),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Headline aggregation, comparison table & red-line regression gates
# ---------------------------------------------------------------------------


def _validate_report_object(report: Any, label: str = "report") -> dict[str, Any]:
    """Validate that a parsed JSON object is a live benchmark report (not a dry-run plan)."""
    if not isinstance(report, dict):
        raise ValueError(f"{label} must be a JSON object")
    if report.get("dry_run"):
        raise ValueError(f"{label} is a --dry-run plan, not a benchmark report")
    suites = report.get("suites")
    if not isinstance(suites, dict):
        raise ValueError(f"{label}.suites must be an object, got {type(suites).__name__}")
    return report


def _load_report_json(path: Path, label: str) -> dict[str, Any]:
    """Read, parse, and validate a saved benchmark report JSON file."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Could not read {label} {path}: {exc}") from exc
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {label} {path}: {exc}") from exc
    return _validate_report_object(obj, label)


def build_headline(report: dict[str, Any]) -> dict[str, Any]:
    _validate_report_object(report, "report")
    suites = report["suites"]
    h: dict[str, Any] = {}
    trunc_num = 0
    trunc_den = 0

    if "cold_room" in suites:
        cr = suites["cold_room"]
        h["cold_room_default_ttft_ms"] = cr.get("default_ttft_ms")
        h["cold_room_heavy_ttft_ms"] = cr.get("heavy_ttft_ms")
        h["cold_room_avg_ttft_ms"] = cr.get("avg_ttft_ms")
        h["cold_room_avg_decode_tps"] = cr.get("avg_decode_tps")
        h["cold_room_cache_hit_rate"] = cr.get("avg_cache_hit_rate")
        h["cold_room_tool_pass_rate"] = cr.get("tool_call_pass_rate")
        h["cold_room_bare_text_leak_count"] = cr.get("bare_text_leak_count")
        trunc_num += int(cr.get("truncation_count") or 0)
        trunc_den += int(cr.get("tool_call_total") or len(cr.get("cases") or {}))

    if "cross_room" in suites:
        xr = suites["cross_room"]
        h["cross_room_cold_ttft_ms"] = xr.get("cold_ttft_ms")
        h["cross_room_warm_ttft_ms"] = xr.get("warm_ttft_ms")
        h["cross_room_ttft_speedup"] = xr.get("ttft_speedup_b_vs_a")
        h["cross_room_cache_hit_rate"] = xr.get("warm_cache_hit_rate")
        h["cross_room_restart_ttft_ms"] = xr.get("restart_recovery_ttft_ms")
        h["cross_room_cold_parity_pass"] = xr.get("cold_parity_pass")
        trunc_num += int(xr.get("truncation_count") or 0)
        trunc_den += len(xr.get("rooms") or {})

    if "compaction" in suites:
        cp = suites["compaction"]
        c_step = cp.get("compaction") or {}
        fr = cp.get("fact_recall") or {}
        h["compaction_wall_s"] = c_step.get("wall_s")
        h["compaction_ttft_ms"] = c_step.get("ttft_ms")
        h["compaction_decode_tps"] = c_step.get("decode_tps")
        h["compaction_thinking_tokens"] = c_step.get("thinking_tokens")
        h["compaction_truncated"] = cp.get("compaction_truncated")
        h["compaction_fact_recall_rate"] = fr.get("recall_rate")
        h["compaction_fact_recalled"] = fr.get("recalled")
        trunc_num += int(cp.get("truncation_count") or 0)
        if cp.get("total_reqs") is not None:
            trunc_den += int(cp["total_reqs"])
        else:
            facts_list = fr.get("facts") or []
            if c_step.get("summary_chars") == 0:
                executed_facts = 0
            else:
                executed_facts = sum(
                    1
                    for f in facts_list
                    if not (isinstance(f, dict) and f.get("error") == "compaction summary empty")
                )
            trunc_den += 1 + executed_facts

    if "tool_probes" in suites:
        tp = suites["tool_probes"]
        h["tool_probes_pass_count"] = tp.get("pass_count")
        h["tool_probes_pass_rate"] = tp.get("pass_rate")
        h["tool_probes_format_error_rate"] = tp.get("format_error_rate")
        h["tool_probes_truncation_rate"] = tp.get("truncation_rate")
        h["tool_probes_avg_ttft_ms"] = tp.get("avg_ttft_ms")
        h["tool_probes_avg_decode_tps"] = tp.get("avg_decode_tps")
        trunc_num += int(tp.get("truncation_count") or 0)
        trunc_den += int(tp.get("total") or 0)

    if "mixed_concurrent" in suites:
        mc = suites["mixed_concurrent"]
        h["mixed_fg_ttft_p50_ms"] = mc.get("fg_ttft_p50_ms")
        h["mixed_fg_ttft_p95_ms"] = mc.get("fg_ttft_p95_ms")
        h["mixed_fg_avg_decode_tps"] = mc.get("fg_avg_decode_tps")
        h["mixed_agg_throughput_tps"] = mc.get("agg_throughput_tps")
        h["mixed_swap_delta_mib"] = mc.get("swap_delta_mib")
        trunc_num += int(mc.get("truncation_count") or 0)
        trunc_den += len(mc.get("fg_turns") or []) + len(mc.get("bg_requests") or [])

    h["overall_truncation_rate"] = round(trunc_num / trunc_den, 4) if trunc_den > 0 else 0.0
    h["swap_delta_mib"] = (report.get("system") or {}).get("swap_delta_mib")
    h["error_count"] = len(report.get("errors") or [])
    return h


# (key, label, fmt_kind, direction, gate_kind)
# fmt_kind: "ms" | "s" | "tps" | "pct" | "x" | "int" | "bool_good_true" | "bool_good_false" | "mib"
# gate_kind: None | "latency" | "probe_pass" | "truncation_rate" | "truncation_bool" | "swap"
DIFF_METRICS: list[tuple[str, str, str, str, str | None]] = [
    ("cold_room_default_ttft_ms", "Cold Room default TTFT", "ms", "lower", None),
    ("cold_room_heavy_ttft_ms", "Cold Room heavy TTFT", "ms", "lower", None),
    ("cold_room_avg_ttft_ms", "Cold Room avg TTFT", "ms", "lower", "latency"),
    ("cold_room_avg_decode_tps", "Cold Room avg decode", "tps", "higher", None),
    ("cold_room_tool_pass_rate", "Cold Room tool rule pass", "pct", "higher", None),
    ("cross_room_cold_ttft_ms", "Cross-Room A (cold) TTFT", "ms", "lower", None),
    ("cross_room_warm_ttft_ms", "Cross-Room B (warm) TTFT", "ms", "lower", "latency"),
    ("cross_room_ttft_speedup", "Cross-Room TTFT speedup", "x", "higher", None),
    ("cross_room_cache_hit_rate", "Cross-Room cache hit rate", "pct", "higher", None),
    ("cross_room_restart_ttft_ms", "Cross-Room restart TTFT", "ms", "lower", None),
    ("cross_room_cold_parity_pass", "Cross-Room cold parity", "bool_good_true", "bool_true", "cold_parity"),
    ("compaction_wall_s", "Compaction wall time", "s", "lower", "latency"),
    ("compaction_thinking_tokens", "Compaction thinking tok", "int", "lower", None),
    ("compaction_truncated", "Compaction truncated", "bool_good_false", "bool_false", "truncation_bool"),
    ("compaction_fact_recall_rate", "Compaction fact recall", "pct", "higher", None),
    ("tool_probes_pass_rate", "Tool Probes pass rate", "pct", "higher", "probe_pass"),
    ("tool_probes_format_error_rate", "Tool Probes format err", "pct", "lower", None),
    ("tool_probes_truncation_rate", "Tool Probes trunc rate", "pct", "lower", "truncation_rate"),
    ("tool_probes_avg_ttft_ms", "Tool Probes avg TTFT", "ms", "lower", None),
    ("tool_probes_avg_decode_tps", "Tool Probes avg decode", "tps", "higher", None),
    ("mixed_fg_ttft_p50_ms", "Mixed FG TTFT P50", "ms", "lower", None),
    ("mixed_fg_ttft_p95_ms", "Mixed FG TTFT P95", "ms", "lower", "latency"),
    ("mixed_fg_avg_decode_tps", "Mixed FG avg decode", "tps", "higher", None),
    ("mixed_agg_throughput_tps", "Mixed agg throughput", "tps", "higher", None),
    ("mixed_swap_delta_mib", "Mixed Swap delta", "mib", "lower_abs", "swap"),
    ("overall_truncation_rate", "Overall truncation rate", "pct", "lower", "truncation_rate"),
    ("swap_delta_mib", "Total Swap delta", "mib", "lower_abs", "swap"),
]


def _fmt_metric_val(val: Any, fmt_kind: str) -> str:
    if val is None:
        return "n/a"
    if fmt_kind == "ms":
        return f"{float(val):.1f} ms"
    if fmt_kind == "s":
        return f"{float(val):.2f} s"
    if fmt_kind == "tps":
        return f"{float(val):.2f} tok/s"
    if fmt_kind == "pct":
        return f"{float(val) * 100.0:.1f}%"
    if fmt_kind == "x":
        return f"{float(val):.2f}x"
    if fmt_kind == "int":
        return f"{int(val)}"
    if fmt_kind == "mib":
        return f"{float(val):+.1f} MiB"
    if fmt_kind == "bool_good_true":
        return "PASS" if val else "FAIL"
    if fmt_kind == "bool_good_false":
        return "YES" if val else "NO"
    return str(val)


def _collect_report_failure_violations(report: dict[str, Any], headline: dict[str, Any]) -> list[str]:
    """Fail-closed checks for errors, failed requests, model discovery, and restart failures."""
    violations: list[str] = []
    suites = report.get("suites") or {}

    all_errs: list[Any] = list(report.get("errors") or [])
    if not all_errs:
        for s_data in suites.values():
            if isinstance(s_data, dict):
                all_errs.extend(s_data.get("errors") or [])
    if all_errs:
        first = all_errs[0]
        if isinstance(first, dict):
            first_desc = f"{first.get('suite')}/{first.get('case')}: {first.get('error')}"
        else:
            first_desc = str(first)
        violations.append(f"Benchmark recorded {len(all_errs)} error(s) (first: {first_desc})")
    else:
        err_count = _safe_int(headline.get("error_count"))
        if err_count is not None and err_count > 0:
            violations.append(f"Benchmark recorded {err_count} error(s)")

    failed_reqs: list[str] = []
    cr = suites.get("cold_room")
    if isinstance(cr, dict):
        cases = cr.get("cases")
        if isinstance(cases, dict):
            for case_name, case_obj in cases.items():
                if isinstance(case_obj, dict) and case_obj.get("ok") is False:
                    failed_reqs.append(f"cold_room/{case_name}")

    xr = suites.get("cross_room")
    if isinstance(xr, dict):
        rooms = xr.get("rooms")
        if isinstance(rooms, dict):
            for room_key, room_obj in rooms.items():
                if isinstance(room_obj, dict) and room_obj.get("ok") is False:
                    failed_reqs.append(f"cross_room/{room_key}")
        if xr.get("restart_used") and xr.get("restart_ok") is not True:
            detail = xr.get("restart_detail") or "restart_ok is not True"
            violations.append(f"Cross-Room restart FAILED ({detail})")

    cp = suites.get("compaction")
    if isinstance(cp, dict):
        c_step = cp.get("compaction")
        if isinstance(c_step, dict) and c_step.get("ok") is False:
            failed_reqs.append("compaction/compact_summary")
        fr = cp.get("fact_recall")
        if isinstance(fr, dict) and isinstance(fr.get("facts"), list):
            for fact_obj in fr["facts"]:
                if isinstance(fact_obj, dict) and fact_obj.get("ok") is False:
                    failed_reqs.append(f"compaction/{fact_obj.get('id') or 'fact'}")

    tp = suites.get("tool_probes")
    if isinstance(tp, dict) and isinstance(tp.get("probes"), list):
        for p in tp["probes"]:
            if isinstance(p, dict) and p.get("ok") is False:
                failed_reqs.append(f"tool_probes/{p.get('id') or 'probe'}")

    mc = suites.get("mixed_concurrent")
    if isinstance(mc, dict):
        if isinstance(mc.get("fg_turns"), list):
            for t in mc["fg_turns"]:
                if isinstance(t, dict) and t.get("ok") is False:
                    failed_reqs.append(f"mixed_concurrent/fg_turn_{t.get('turn', '?')}")
        if isinstance(mc.get("bg_requests"), list):
            for b in mc["bg_requests"]:
                if isinstance(b, dict) and b.get("ok") is False:
                    failed_reqs.append(
                        f"mixed_concurrent/bg_{b.get('worker', '?')}_req_{b.get('req', '?')}"
                    )

    if failed_reqs:
        preview = ", ".join(failed_reqs[:5])
        suffix = "..." if len(failed_reqs) > 5 else ""
        violations.append(f"Failed request(s) ({len(failed_reqs)}): {preview}{suffix}")

    return violations


def evaluate_absolute_gates(
    report: dict[str, Any],
    *,
    max_swap_delta_mib: float = DEFAULT_MAX_SWAP_DELTA_MIB,
    min_probe_pass_rate: float = DEFAULT_MIN_PROBE_PASS_RATE,
    max_truncation_rate: float | None = None,
) -> list[str]:
    """Evaluate standalone red-line gates that do not require a baseline file."""
    _validate_report_object(report, "report")
    h = dict(report.get("headline") or build_headline(report))
    violations: list[str] = _collect_report_failure_violations(report, h)

    probe_rate = h.get("tool_probes_pass_rate")
    if probe_rate is not None and min_probe_pass_rate > 0.0 and float(probe_rate) < min_probe_pass_rate - 1e-9:
        violations.append(
            f"Tool Probes pass rate {float(probe_rate) * 100:.1f}% < min {min_probe_pass_rate * 100:.1f}%"
        )

    if max_truncation_rate is not None:
        overall_trunc = h.get("overall_truncation_rate")
        if overall_trunc is not None and float(overall_trunc) > max_truncation_rate + 1e-9:
            violations.append(
                f"Overall truncation rate {float(overall_trunc) * 100:.1f}% > max {max_truncation_rate * 100:.1f}%"
            )
        probe_trunc = h.get("tool_probes_truncation_rate")
        if probe_trunc is not None and float(probe_trunc) > max_truncation_rate + 1e-9:
            violations.append(
                f"Tool Probes truncation rate {float(probe_trunc) * 100:.1f}% > max {max_truncation_rate * 100:.1f}%"
            )

    for swap_key, swap_label in (("swap_delta_mib", "Total Swap delta"), ("mixed_swap_delta_mib", "Mixed Swap delta")):
        sv = h.get(swap_key)
        if sv is not None and float(sv) > max_swap_delta_mib + 1e-9:
            violations.append(f"{swap_label} {float(sv):+.1f} MiB > max {max_swap_delta_mib:.1f} MiB")

    xr = (report.get("suites") or {}).get("cross_room") or {}
    parity_checked = xr.get("cold_parity_checked")
    parity_pass = h.get("cross_room_cold_parity_pass")
    if parity_pass is False or (parity_checked is True and not parity_pass):
        violations.append("Cross-Room cold parity FAILED (cold vs cached greedy prefix diverged)")

    return violations


def _metric_owning_suite(key: str) -> str | None:
    """Return the suite name that owns a suite-scoped headline metric key, or None for global metrics."""
    if key.startswith("cold_room_"):
        return "cold_room"
    if key.startswith("cross_room_"):
        return "cross_room"
    if key.startswith("compaction_"):
        return "compaction"
    if key.startswith("tool_probes_"):
        return "tool_probes"
    if key.startswith("mixed_"):
        return "mixed_concurrent"
    return None


def compare_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    max_swap_delta_mib: float = DEFAULT_MAX_SWAP_DELTA_MIB,
    min_probe_pass_rate: float = DEFAULT_MIN_PROBE_PASS_RATE,
    max_probe_drop: float = DEFAULT_MAX_PROBE_DROP,
    max_truncation_rate: float | None = None,
    max_latency_regression_pct: float = DEFAULT_MAX_LATENCY_REGRESSION_PCT,
) -> dict[str, Any]:
    """Compare current report against baseline JSON and evaluate all red-line regression gates."""
    _validate_report_object(baseline, "baseline")
    _validate_report_object(current, "candidate")
    bh = dict(baseline.get("headline") or build_headline(baseline))
    ch = dict(current.get("headline") or build_headline(current))
    current_suites = current.get("suites") or {}
    rows: list[dict[str, Any]] = []
    regressions: list[str] = []

    for key, label, fmt_kind, direction, gate_kind in DIFF_METRICS:
        bv = bh.get(key)
        cv = ch.get(key)
        if bv is None and cv is None:
            continue
        status = "SAME"
        delta_str = "n/a"

        is_unexpected_missing = False
        if gate_kind is not None and gate_kind != "swap" and bv is not None and cv is None:
            owner = _metric_owning_suite(key)
            if owner is None or owner in current_suites:
                if gate_kind == "cold_parity":
                    xr_cur = current_suites.get("cross_room")
                    is_unexpected_missing = isinstance(xr_cur, dict) and xr_cur.get("cold_parity_checked") is True
                else:
                    is_unexpected_missing = True

        if is_unexpected_missing:
            status = "REGRESSED"
            delta_str = "missing"
            regressions.append(
                f"{label}: {_fmt_metric_val(bv, fmt_kind)} -> n/a (missing gated metric)"
            )
        elif direction == "bool_true":
            if bv is not None and cv is not None:
                if bv == cv:
                    status = "REGRESSED" if (gate_kind == "cold_parity" and cv is False) else "SAME"
                    delta_str = "0"
                elif cv and not bv:
                    status, delta_str = "IMPROVED", "FAIL->PASS"
                else:
                    status, delta_str = "REGRESSED", "PASS->FAIL"
                    if gate_kind == "cold_parity":
                        regressions.append(f"{label}: PASS -> FAIL")
            elif cv is False and gate_kind == "cold_parity":
                status = "REGRESSED"
        elif direction == "bool_false":
            if bv is not None and cv is not None:
                if bv == cv:
                    status, delta_str = "SAME", "0"
                elif (not cv) and bv:
                    status, delta_str = "IMPROVED", "YES->NO"
                else:
                    status, delta_str = "REGRESSED", "NO->YES"
                    if gate_kind == "truncation_bool":
                        regressions.append(f"{label}: NO -> YES")
        elif fmt_kind == "pct":
            if bv is not None and cv is not None:
                diff_pp = (float(cv) - float(bv)) * 100.0
                delta_str = f"{diff_pp:+.1f} pp"
                if direction == "higher":
                    if diff_pp > 0.5:
                        status = "IMPROVED"
                    elif gate_kind == "probe_pass":
                        if (float(bv) - float(cv)) > max_probe_drop + 1e-9:
                            status = "REGRESSED"
                            regressions.append(
                                f"{label}: {float(bv) * 100:.1f}% -> {float(cv) * 100:.1f}% "
                                f"(drop {(float(bv) - float(cv)) * 100:.1f} pp > {max_probe_drop * 100:.1f} pp)"
                            )
                        elif diff_pp < -0.5:
                            status = "REGRESSED"
                    elif diff_pp < -0.5:
                        status = "REGRESSED"
                elif direction == "lower":
                    if diff_pp < -0.5:
                        status = "IMPROVED"
                    elif float(cv) > float(bv) + 1e-9:
                        status = "REGRESSED"
                        if gate_kind == "truncation_rate":
                            regressions.append(
                                f"{label}: {float(bv) * 100:.1f}% -> {float(cv) * 100:.1f}% (increased)"
                            )
        elif direction == "lower_abs":
            if bv is not None and cv is not None:
                diff = float(cv) - float(bv)
                delta_str = f"{diff:+.1f} MiB"
                if diff <= -32.0:
                    status = "IMPROVED"
                elif diff >= 32.0:
                    status = "REGRESSED"
            if gate_kind == "swap" and cv is not None and float(cv) > max_swap_delta_mib + 1e-9:
                status = "REGRESSED"
        elif fmt_kind == "int":
            if bv is not None and cv is not None:
                diff = int(cv) - int(bv)
                delta_str = f"{diff:+d}"
                if diff < 0:
                    status = "IMPROVED"
                elif diff > 0:
                    status = "REGRESSED"
        else:
            if bv is not None and cv is not None and float(bv) > 0:
                delta_pct = (float(cv) - float(bv)) / float(bv) * 100.0
                delta_str = f"{delta_pct:+.1f}%"
                thresh = max_latency_regression_pct if gate_kind == "latency" else 10.0
                if direction == "higher":
                    if delta_pct > thresh:
                        status = "IMPROVED"
                    elif delta_pct < -thresh:
                        status = "REGRESSED"
                elif direction == "lower":
                    if delta_pct < -thresh:
                        status = "IMPROVED"
                    elif delta_pct > thresh:
                        status = "REGRESSED"
                        if gate_kind == "latency":
                            regressions.append(
                                f"{label}: {_fmt_metric_val(bv, fmt_kind)} -> "
                                f"{_fmt_metric_val(cv, fmt_kind)} ({delta_pct:+.1f}% > +{thresh:.1f}%)"
                            )

        rows.append({
            "key": key,
            "label": label,
            "baseline": _fmt_metric_val(bv, fmt_kind),
            "current": _fmt_metric_val(cv, fmt_kind),
            "delta": delta_str,
            "status": status,
        })

    # Add absolute gates (swap delta cap, min probe pass rate, optional max truncation cap, cold parity).
    for v in evaluate_absolute_gates(
        current,
        max_swap_delta_mib=max_swap_delta_mib,
        min_probe_pass_rate=min_probe_pass_rate,
        max_truncation_rate=max_truncation_rate,
    ):
        if v.startswith("Cross-Room cold parity") and any(r.startswith("Cross-Room cold parity") for r in regressions):
            continue
        if v not in regressions:
            regressions.append(v)

    return {
        "thresholds": {
            "max_swap_delta_mib": max_swap_delta_mib,
            "min_probe_pass_rate": min_probe_pass_rate,
            "max_probe_drop": max_probe_drop,
            "max_truncation_rate": max_truncation_rate,
            "max_latency_regression_pct": max_latency_regression_pct,
        },
        "has_regression": bool(regressions),
        "regressions": regressions,
        "rows": rows,
    }


def format_diff_table(diff: dict[str, Any], *, use_color: bool = False) -> str:
    def _badge(status: str) -> str:
        if not use_color:
            return status
        if status == "IMPROVED":
            return f"\033[32m{status}\033[0m"
        if status == "REGRESSED":
            return f"\033[31m{status}\033[0m"
        return f"\033[90m{status}\033[0m"

    th = diff["thresholds"]
    lines = [
        (
            "### L2.5 Baseline Comparison "
            f"(probe_drop<={th['max_probe_drop'] * 100:.1f}pp, "
            f"latency<=+{th['max_latency_regression_pct']:.1f}%, "
            f"swap<={th['max_swap_delta_mib']:.1f} MiB)"
        ),
        "| Metric | Baseline | Current | Delta | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for r in diff["rows"]:
        lines.append(
            f"| {r['label']} | {r['baseline']} | {r['current']} | {r['delta']} | {_badge(r['status'])} |"
        )
    if diff["has_regression"]:
        lines.append("")
        lines.append("Regressions detected: " + "; ".join(diff["regressions"]))
    return "\n".join(lines)


def format_report_summary(report: dict[str, Any]) -> str:
    sys_info = report.get("system") or {}
    lines = [
        f"=== Linger Dense L2.5 Replay Summary (git={report.get('git_sha') or 'unknown'}) ===",
        (
            f"Endpoint: {report.get('url')}  Model: {report.get('model')}  "
            f"Profile: {report.get('prompt_profile')}  Wall: {sys_info.get('total_wall_s')}s"
        ),
    ]
    sw_b = sys_info.get("swap_before_mib")
    sw_a = sys_info.get("swap_after_mib")
    sw_d = sys_info.get("swap_delta_mib")
    if sw_b is not None and sw_a is not None and sw_d is not None:
        lines.append(f"Swap: {sw_b:.1f} -> {sw_a:.1f} MiB ({sw_d:+.1f} MiB)")
    else:
        lines.append("Swap: n/a (non-macOS or unavailable)")

    suites = report.get("suites") or {}
    if "cold_room" in suites:
        cr = suites["cold_room"]
        lines.append(
            f"[cold_room]        default_ttft={cr.get('default_ttft_ms')} ms | "
            f"heavy_ttft={cr.get('heavy_ttft_ms')} ms | decode={cr.get('avg_decode_tps')} tok/s | "
            f"tool_pass={cr.get('tool_call_pass_count')}/{cr.get('tool_call_total')} | "
            f"bare_leaks={cr.get('bare_text_leak_count')} | trunc={cr.get('truncation_count')}"
        )
    if "cross_room" in suites:
        xr = suites["cross_room"]
        hit_s = f"{xr['warm_cache_hit_rate'] * 100:.1f}%" if xr.get("warm_cache_hit_rate") is not None else "n/a"
        sp_s = f"{xr['ttft_speedup_b_vs_a']:.2f}x" if xr.get("ttft_speedup_b_vs_a") is not None else "n/a"
        extra = ""
        if xr.get("restart_used"):
            extra += f" | restart_ttft={xr.get('restart_recovery_ttft_ms')} ms (ok={xr.get('restart_ok')})"
        if xr.get("cold_parity_checked"):
            extra += f" | cold_parity={'PASS' if xr.get('cold_parity_pass') else 'FAIL'}"
        lines.append(
            f"[cross_room]       cold_ttft={xr.get('cold_ttft_ms')} ms | warm_ttft={xr.get('warm_ttft_ms')} ms "
            f"({sp_s}) | cache_hit={hit_s}{extra}"
        )
    if "compaction" in suites:
        cp = suites["compaction"]
        c_step = cp.get("compaction") or {}
        fr = cp.get("fact_recall") or {}
        lines.append(
            f"[compaction]       wall={c_step.get('wall_s')}s | thinking_tok={c_step.get('thinking_tokens')} | "
            f"truncated={cp.get('compaction_truncated')} | fact_recall={fr.get('recalled')}/{fr.get('total')}"
        )
    if "tool_probes" in suites:
        tp = suites["tool_probes"]
        failed = [p["id"] for p in tp.get("probes") or [] if not p.get("passed")]
        tail = f" (failed: {', '.join(failed[:5])}{'...' if len(failed) > 5 else ''})" if failed else ""
        lines.append(
            f"[tool_probes]      pass={tp.get('pass_count')}/{tp.get('total')} ({tp.get('pass_rate_pct')}%) | "
            f"fmt_err={tp.get('format_error_rate', 0.0) * 100:.1f}% | "
            f"trunc={tp.get('truncation_rate', 0.0) * 100:.1f}% | "
            f"ttft={tp.get('avg_ttft_ms')} ms | decode={tp.get('avg_decode_tps')} tok/s{tail}"
        )
    if "mixed_concurrent" in suites:
        mc = suites["mixed_concurrent"]
        sw_s = f"{mc['swap_delta_mib']:+.1f} MiB" if mc.get("swap_delta_mib") is not None else "n/a"
        lines.append(
            f"[mixed_concurrent] bg={mc.get('bg_workers')} | fg_ttft_p50={mc.get('fg_ttft_p50_ms')} ms | "
            f"fg_ttft_p95={mc.get('fg_ttft_p95_ms')} ms | fg_decode={mc.get('fg_avg_decode_tps')} tok/s | "
            f"agg={mc.get('agg_throughput_tps')} tok/s | wall={mc.get('total_wall_s')}s | swap={sw_s}"
        )

    errs = report.get("errors") or []
    if errs:
        lines.append(f"Errors recorded: {len(errs)} (first: {errs[0].get('suite')}/{errs[0].get('case')}: {errs[0].get('error')})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration, Dry-Run & CLI
# ---------------------------------------------------------------------------


def parse_suites_arg(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_SUITES)
    chosen: list[str] = []
    for part in raw.split(","):
        s = part.strip().lower()
        if not s:
            continue
        if s not in ALL_SUITES:
            raise ValueError(f"Unknown suite {s!r}; expected 'all' or subset of {','.join(ALL_SUITES)}")
        if s not in chosen:
            chosen.append(s)
    if not chosen:
        raise ValueError("At least one suite must be selected")
    return chosen


def build_dry_run_plan(args: argparse.Namespace, suites: list[str]) -> dict[str, Any]:
    probes = build_tool_probes_spec()
    static_tok = PROMPT_PROFILE_TOKENS[args.prompt_profile]
    return {
        "schema_version": SCHEMA_VERSION,
        "dry_run": True,
        "url": args.url or "http://127.0.0.1:8080",
        "model": args.model or "(auto-discover via GET /v1/models)",
        "suites": suites,
        "prompt_profile": args.prompt_profile,
        "estimated_static_prefix_tokens": static_tok,
        "static_prefix_boundary": STATIC_PREFIX_BOUNDARY,
        "cold_room_tails_tokens": [DEFAULT_DYNAMIC_TAIL_TOKENS, HEAVY_DYNAMIC_TAIL_TOKENS],
        "cross_room": {
            "rooms": ["room-switch-a", "room-switch-b", "room-switch-c"],
            "restart_cmd": args.restart_cmd,
            "check_cold_parity": bool(args.check_cold_parity),
        },
        "compaction": {
            "target_tokens": args.compaction_tokens,
            "facts": [f["id"] for f in COMPACTION_FACTS],
            "max_tokens": 2048,
        },
        "tool_probes": {
            "total": len(probes),
            "probes": [{"id": p["id"], "category": p["category"]} for p in probes],
        },
        "mixed_concurrent": {
            "fg_turns": 3,
            "bg_workers": args.bg_workers,
            "bg_prompt_tokens": DEFAULT_BG_PROMPT_TOKENS,
        },
        "thinking_budget": args.thinking_budget,
        "timeout_s": args.timeout_s,
        "gates": {
            "fail_on_regression": bool(args.fail_on_regression),
            "max_swap_delta_mib": args.max_swap_delta_mib,
            "min_probe_pass_rate": args.min_probe_pass_rate,
            "max_probe_drop": args.max_probe_drop,
            "max_truncation_rate": args.max_truncation_rate,
            "max_latency_regression_pct": args.max_latency_regression_pct,
        },
    }


def format_dry_run_plan(plan: dict[str, Any]) -> str:
    lines = [
        "=== Linger Dense L2.5 Replay Dry-Run Plan ===",
        f"Endpoint: {plan['url']}  Model: {plan['model']}",
        f"Suites: {', '.join(plan['suites'])}",
        (
            f"Prompt profile: {plan['prompt_profile']} "
            f"(~{plan['estimated_static_prefix_tokens']} static tok, marker={plan['static_prefix_boundary']})"
        ),
        f"Compaction target: ~{plan['compaction']['target_tokens']} tokens ({len(plan['compaction']['facts'])} facts)",
        f"Tool probes: {plan['tool_probes']['total']} deterministic probes",
        (
            f"Mixed concurrent: {plan['mixed_concurrent']['fg_turns']} FG turns + "
            f"{plan['mixed_concurrent']['bg_workers']} BG workers"
        ),
        f"Thinking budget override: {plan['thinking_budget']}",
        f"Restart command: {plan['cross_room']['restart_cmd'] or '(none)'} | Cold parity: {plan['cross_room']['check_cold_parity']}",
    ]
    return "\n".join(lines)


def run_benchmark(
    *,
    base_url: str,
    model: str | None,
    api_key: str | None,
    suites: list[str],
    prompt_profile: str = "full",
    compaction_tokens: int = DEFAULT_COMPACTION_TOKENS,
    bg_workers: int = DEFAULT_BG_WORKERS,
    bg_prompt_tokens: int = DEFAULT_BG_PROMPT_TOKENS,
    thinking_budget: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    restart_cmd: str | None = None,
    restart_timeout_s: float = DEFAULT_RESTART_TIMEOUT_S,
    check_cold_parity: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    swap_before = get_swap_used_mib()
    all_errors: list[dict[str, Any]] = []

    if model:
        resolved_model = model
    else:
        try:
            resolved_model = discover_model(base_url, api_key=api_key, timeout_s=min(15.0, timeout_s))
        except Exception as exc:
            resolved_model = "unknown"
            all_errors.append({
                "suite": "setup",
                "case": "discover_model",
                "error": f"{type(exc).__name__}: {exc}",
            })

    suite_results: dict[str, Any] = {}
    for idx, name in enumerate(suites, start=1):
        st0 = time.perf_counter()
        print(f"[progress] [{idx}/{len(suites)}] starting suite: {name} ...", flush=True)
        if name == "cold_room":
            res = run_suite_cold_room(
                base_url,
                resolved_model,
                api_key,
                prompt_profile=prompt_profile,
                thinking_budget=thinking_budget,
                timeout_s=timeout_s,
            )
        elif name == "cross_room":
            res = run_suite_cross_room(
                base_url,
                resolved_model,
                api_key,
                prompt_profile=prompt_profile,
                thinking_budget=thinking_budget,
                timeout_s=timeout_s,
                restart_cmd=restart_cmd,
                restart_timeout_s=restart_timeout_s,
                check_cold_parity=check_cold_parity,
            )
        elif name == "compaction":
            res = run_suite_compaction(
                base_url,
                resolved_model,
                api_key,
                compaction_tokens=compaction_tokens,
                thinking_budget=thinking_budget,
                timeout_s=timeout_s,
            )
        elif name == "tool_probes":
            res = run_suite_tool_probes(
                base_url,
                resolved_model,
                api_key,
                thinking_budget=thinking_budget,
                timeout_s=timeout_s,
            )
        elif name == "mixed_concurrent":
            res = run_suite_mixed_concurrent(
                base_url,
                resolved_model,
                api_key,
                prompt_profile=prompt_profile,
                bg_workers=bg_workers,
                bg_prompt_tokens=bg_prompt_tokens,
                thinking_budget=thinking_budget,
                timeout_s=timeout_s,
            )
        else:
            raise ValueError(f"Unsupported suite: {name}")

        suite_results[name] = res
        for err in res.get("errors") or []:
            all_errors.append(err)
        print(f"[progress] [{idx}/{len(suites)}] finished suite: {name} ({time.perf_counter() - st0:.1f}s)", flush=True)

    swap_after = get_swap_used_mib()
    total_wall_s = round(time.perf_counter() - t0, 3)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": get_git_sha(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "url": base_url,
        "model": resolved_model,
        "prompt_profile": prompt_profile,
        "compaction_tokens": compaction_tokens,
        "bg_workers": bg_workers,
        "thinking_budget": thinking_budget,
        "suites_requested": suites,
        "system": {
            "swap_before_mib": swap_before,
            "swap_after_mib": swap_after,
            "swap_delta_mib": swap_delta(swap_before, swap_after),
            "total_wall_s": total_wall_s,
        },
        "suites": suite_results,
        "errors": all_errors,
    }
    report["headline"] = build_headline(report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Layer 2.5 Linger realistic agent replay benchmark for local dense models (stdlib only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  Dry-run plan:\n"
            "    python3 tools/bench_linger_dense_l25.py --url http://127.0.0.1:8080 --dry-run\n"
            "  Full replay saving structured JSON:\n"
            "    python3 tools/bench_linger_dense_l25.py --url http://127.0.0.1:8080 --suites all --save run.json\n"
            "  Compare against baseline and fail on regression:\n"
            "    python3 tools/bench_linger_dense_l25.py --url http://127.0.0.1:8080 "
            "--compare baseline.json --fail-on-regression\n"
        ),
    )

    p.add_argument("--url", default=None, help="OpenAI-compatible server base URL, e.g. http://127.0.0.1:8080")
    p.add_argument("--model", default=None, help="Model id (auto-discovered via GET /v1/models if omitted)")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p.add_argument(
        "--suites",
        default="all",
        help=f"Suites to run: 'all' or comma-separated subset of {','.join(ALL_SUITES)} (default: all)",
    )
    p.add_argument(
        "--prompt-profile",
        default="full",
        choices=PROMPT_PROFILES,
        help="Linger static system prefix profile: full (~4,000 tok) or compact (~1,500 tok) (default: full)",
    )
    p.add_argument(
        "--compaction-tokens",
        type=int,
        default=DEFAULT_COMPACTION_TOKENS,
        help=f"Target conversation history tokens for compaction suite (default: {DEFAULT_COMPACTION_TOKENS})",
    )
    p.add_argument(
        "--bg-workers",
        type=int,
        default=DEFAULT_BG_WORKERS,
        help=f"Background summarization workers in mixed_concurrent suite, 1..4 (default: {DEFAULT_BG_WORKERS})",
    )
    p.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Optional integer passed through as request body `thinking_budget` (also overrides compaction thinking)",
    )
    p.add_argument(
        "--timeout-s",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-request HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_S})",
    )
    p.add_argument(
        "--restart-cmd",
        default=None,
        help="Optional shell command executed between Room B and Room C in cross_room suite",
    )
    p.add_argument(
        "--restart-timeout-s",
        type=float,
        default=DEFAULT_RESTART_TIMEOUT_S,
        help=f"Timeout seconds for restart command and /health|/v1/models recovery polling (default: {DEFAULT_RESTART_TIMEOUT_S})",
    )
    p.add_argument(
        "--check-cold-parity",
        action="store_true",
        help="In cross_room suite, replay Room A after caching/restart and check greedy output prefix parity",
    )
    p.add_argument("--save", default=None, help="Write structured JSON report to this path")
    p.add_argument("--compare", default=None, help="Baseline JSON path for side-by-side comparison table")
    p.add_argument(
        "--diff-only",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        default=None,
        help="Skip live requests and compare two saved JSON reports",
    )
    p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 2 when any red-line regression gate is violated",
    )
    p.add_argument(
        "--max-swap-delta-mib",
        type=float,
        default=DEFAULT_MAX_SWAP_DELTA_MIB,
        help=f"Maximum allowed macOS swap increase in MiB (default: {DEFAULT_MAX_SWAP_DELTA_MIB})",
    )
    p.add_argument(
        "--min-probe-pass-rate",
        type=float,
        default=DEFAULT_MIN_PROBE_PASS_RATE,
        help=f"Minimum acceptable 20-probe pass rate 0.0..1.0 (default: {DEFAULT_MIN_PROBE_PASS_RATE})",
    )
    p.add_argument(
        "--max-probe-drop",
        type=float,
        default=DEFAULT_MAX_PROBE_DROP,
        help=f"Maximum allowed 20-probe pass-rate drop vs baseline in --compare mode (default: {DEFAULT_MAX_PROBE_DROP})",
    )
    p.add_argument(
        "--max-truncation-rate",
        type=float,
        default=None,
        help="Optional hard cap on truncation rate 0.0..1.0 (compare mode always flags truncation increases)",
    )
    p.add_argument(
        "--max-latency-regression-pct",
        type=float,
        default=DEFAULT_MAX_LATENCY_REGRESSION_PCT,
        help=f"Maximum allowed key latency regression percentage vs baseline (default: {DEFAULT_MAX_LATENCY_REGRESSION_PCT})",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print deterministic replay plan without issuing HTTP requests or restart commands",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True, errors="replace")
        except Exception:
            pass

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    if not (1 <= args.bg_workers <= 4):
        parser.error("--bg-workers must be between 1 and 4.")
    if args.compaction_tokens < 256:
        parser.error("--compaction-tokens must be >= 256.")
    if args.thinking_budget is not None and args.thinking_budget < 0:
        parser.error("--thinking-budget must be >= 0.")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("--timeout-s must be a finite number > 0.")
    if not math.isfinite(args.restart_timeout_s) or args.restart_timeout_s <= 0:
        parser.error("--restart-timeout-s must be a finite number > 0.")
    if not math.isfinite(args.max_swap_delta_mib) or args.max_swap_delta_mib < 0:
        parser.error("--max-swap-delta-mib must be a finite number >= 0.")
    if not math.isfinite(args.max_latency_regression_pct) or args.max_latency_regression_pct < 0:
        parser.error("--max-latency-regression-pct must be a finite number >= 0.")
    if not math.isfinite(args.min_probe_pass_rate) or not (0.0 <= args.min_probe_pass_rate <= 1.0):
        parser.error("--min-probe-pass-rate must be a finite number in 0.0..1.0.")
    if not math.isfinite(args.max_probe_drop) or not (0.0 <= args.max_probe_drop <= 1.0):
        parser.error("--max-probe-drop must be a finite number in 0.0..1.0.")
    if args.max_truncation_rate is not None and (
        not math.isfinite(args.max_truncation_rate) or not (0.0 <= args.max_truncation_rate <= 1.0)
    ):
        parser.error("--max-truncation-rate must be a finite number in 0.0..1.0.")

    if args.diff_only:
        base_path, cand_path = Path(args.diff_only[0]), Path(args.diff_only[1])
        try:
            baseline = _load_report_json(base_path, "baseline")
            candidate = _load_report_json(cand_path, "candidate")
        except ValueError as exc:
            parser.error(str(exc))
        diff = compare_reports(
            baseline,
            candidate,
            max_swap_delta_mib=args.max_swap_delta_mib,
            min_probe_pass_rate=args.min_probe_pass_rate,
            max_probe_drop=args.max_probe_drop,
            max_truncation_rate=args.max_truncation_rate,
            max_latency_regression_pct=args.max_latency_regression_pct,
        )
        print(format_diff_table(diff, use_color=use_color))
        return 2 if (args.fail_on_regression and diff["has_regression"]) else 0

    try:
        suites = parse_suites_arg(args.suites)
    except ValueError as exc:
        parser.error(str(exc))

    if args.dry_run:
        plan = build_dry_run_plan(args, suites)
        print(format_dry_run_plan(plan))
        if args.save:
            save_path = Path(args.save)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0

    if not args.url:
        parser.error("Provide --url (or --dry-run / --diff-only).")

    compare_baseline: dict[str, Any] | None = None
    if args.compare:
        try:
            compare_baseline = _load_report_json(Path(args.compare), "--compare baseline")
        except ValueError as exc:
            parser.error(str(exc))

    report = run_benchmark(
        base_url=args.url,
        model=args.model,
        api_key=args.api_key,
        suites=suites,
        prompt_profile=args.prompt_profile,
        compaction_tokens=args.compaction_tokens,
        bg_workers=args.bg_workers,
        thinking_budget=args.thinking_budget,
        timeout_s=args.timeout_s,
        restart_cmd=args.restart_cmd,
        restart_timeout_s=args.restart_timeout_s,
        check_cold_parity=args.check_cold_parity,
    )

    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(format_report_summary(report))

    if compare_baseline is not None:
        diff = compare_reports(
            compare_baseline,
            report,
            max_swap_delta_mib=args.max_swap_delta_mib,
            min_probe_pass_rate=args.min_probe_pass_rate,
            max_probe_drop=args.max_probe_drop,
            max_truncation_rate=args.max_truncation_rate,
            max_latency_regression_pct=args.max_latency_regression_pct,
        )
        print()
        print(format_diff_table(diff, use_color=use_color))
        if args.fail_on_regression and diff["has_regression"]:
            return 2
        return 0

    if args.fail_on_regression:
        abs_violations = evaluate_absolute_gates(
            report,
            max_swap_delta_mib=args.max_swap_delta_mib,
            min_probe_pass_rate=args.min_probe_pass_rate,
            max_truncation_rate=args.max_truncation_rate,
        )
        if abs_violations:
            print()
            print("Gate violations: " + "; ".join(abs_violations))
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
