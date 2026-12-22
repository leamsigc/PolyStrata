#!/usr/bin/env python3
"""5-minute deterministic daytime quick-benchmark & 10-probe quality gate for Apple M4 (and OpenAI-compatible servers).

Pure Python 3.9+ stdlib only (zero third-party dependencies). Supports:
  - Attach mode:   --url http://127.0.0.1:8080 [--api-key ...] [--model ...] [--engine-log path]
  - Managed mode:  --exe build-metal/strata-poly --model-path <gguf> [--preset m4-16gb-p3|m4-16gb-v6|m4-16gb-lossless|m4-16gb-single16k]
  - Offline diff:  --diff-only <baseline.json> <candidate.json> [--regression-pct 5.0] [--fail-on-regression]

Suites (--suites all | comma-separated subset of single,longctx,concurrent,quality):
  - single:     64-tok warmup + 3 WHI-1332 Step 2 prompts (p1_code, p2a_qa, p2b_short_think)
  - longctx:    ~12K-token deterministic corpus + needle recall (Turn 1 cold prefill, Turn 2 warm prefix)
  - concurrent: ~6K shared prefix prime + T consecutive growing-context concurrent turns (default 4, ~6K -> ~10K+) verifying zero CoW cross-bleed, TTFT drift, pure agg_decode_tps, and Swap drift
  - quality:    10 judge-free objective probes (3 JSON/tool-call, 3 ~8K multi-needle/agg, 4 code/logic)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ALL_SUITES = ("single", "longctx", "concurrent", "quality")
SCHEMA_VERSION = 1
# Empirically calibrated on Qwen4 BPE structured log entries (~2.78 chars/tok in live smoke #144).
CHARS_PER_TOKEN = 2.75
DEFAULT_LONGCTX_TOKENS = 12000
DEFAULT_SHARED_PREFIX_TOKENS = 6000
DEFAULT_CONCURRENT_TURN_TOKENS = 1000
DEFAULT_QUALITY_LONGCTX_TOKENS = 8000
TRACE_SCHEMA = "polystrata.trace/v1"
TRACE_STALL_THRESHOLD_MS = 1500.0

# ---------------------------------------------------------------------------
# Managed launch presets (aligned with WHI-1332 / WHI-1364 verified M4 flags)
# ---------------------------------------------------------------------------

_M4_16GB_P3_ARGS: list[str] = [
    "--max-context", "32768",
    "--batch", "2",
    "--batch-mtp", "auto",
    "--basinkv",
    "--basinkv-index", "sphere",
    "--basinkv-kv-quant", "wht_int4",
    "--basinkv-pool-mib", "320",
    "--basinkv-hot-quant", "q8_0",
    "--dense-requant", "q4_k",
    "--skip-weight", "0.06",
    "--tail-renorm",
    "--cache-bias", "1.0",
    "--cache-bias-from-rank", "2",
    "--prefill-cache-bias", "1.0",
    "--prefill-cache-bias-max", "2048",
    "--prefill-prefetch",
    "--consensus-bias", "0.8",
    "--snap-dtype", "fp16",
    "--ple-direct",
    "--metal-memory", "balanced",
    "--metal-optimize",
    "--defer-rank", "0",
    "--window", "2",
    "--prompt-batch", "256",
    "--conversation-cache-min-free-mib", "1024",
]

PRESETS: dict[str, dict[str, Any]] = {
    "m4-16gb-p3": {
        "description": "16 GB M4 P0-P3 concurrent 32K BasinKV + ramAuto + Metal IQ3S_K1 + NEON multi-row",
        "parallel": 2,
        "server_config": {
            "max_active_decode": 2,
            "decode_quantum": 8,
        },
        "env": {
            "STRATA_NEON_DOT_ROWS": "1",
            "STRATA_METAL_IQ3S_K1": "1",
        },
        "args": list(_M4_16GB_P3_ARGS),
    },
    "m4-16gb-v6": {
        "description": "16 GB M4 v6 opt-in (m4-16gb-p3 + --swap-adaptive + curated draft vocab + Metal stage_ring/mul_at/gr_fused)",
        "parallel": 2,
        "server_config": {
            "max_active_decode": 2,
            "decode_quantum": 8,
        },
        "env": {
            "STRATA_NEON_DOT_ROWS": "1",
            "STRATA_METAL_IQ3S_K1": "1",
            "STRATA_METAL_STAGE_RING": "1",
            "STRATA_METAL_MUL_AT": "1",
            "STRATA_METAL_GR_FUSED": "1",
        },
        "draft_vocab": "data/draft_vocab.bin",
        "args": list(_M4_16GB_P3_ARGS) + ["--swap-adaptive"],
    },
    "m4-16gb-lossless": {
        "description": "16 GB M4 100% lossless 16K single-stream (--kv q8_0, ramAuto, 0-ULP NEON/Metal)",
        "parallel": 1,
        "env": {
            "STRATA_NEON_DOT_ROWS": "1",
            "STRATA_METAL_IQ3S_K1": "1",
        },
        "args": [
            "--max-context", "16384",
            "--kv", "q8_0",
            "--batch", "0",
            "--defer-rank", "0",
            "--window", "2",
            "--ple-direct",
            "--metal-memory", "balanced",
            "--metal-optimize",
            "--prompt-batch", "256",
            "--conversation-cache-min-free-mib", "1024",
        ],
    },
    "m4-16gb-single16k": {
        "description": "16 GB M4 opt-in Tier B2 16K single-stream (ramAuto, dense-requant q4_k, tail-renorm, rank-gated bias)",
        "parallel": 1,
        "env": {
            "STRATA_NEON_DOT_ROWS": "1",
            "STRATA_METAL_IQ3S_K1": "1",
        },
        "args": [
            "--max-context", "16384",
            "--kv", "q8_0",
            "--batch", "0",
            "--defer-rank", "0",
            "--window", "2",
            "--dense-requant", "q4_k",
            "--skip-weight", "0.06",
            "--tail-renorm",
            "--cache-bias", "1.0",
            "--cache-bias-from-rank", "2",
            "--ple-direct",
            "--metal-memory", "balanced",
            "--metal-optimize",
            "--prompt-batch", "256",
            "--conversation-cache-min-free-mib", "1024",
        ],
    },
}

# ---------------------------------------------------------------------------
# System telemetry & process guards
# ---------------------------------------------------------------------------


def parse_macos_swapusage(text: str) -> float | None:
    """Parse `sysctl -n vm.swapusage` output into MiB used."""
    m = re.search(r"used\s*=\s*([\d.]+)\s*([KMGTP]?)", text, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "M").upper()
    if unit == "K":
        return val / 1024.0
    if unit == "G":
        return val * 1024.0
    if unit == "T":
        return val * 1024.0 * 1024.0
    return val


def get_swap_used_mib() -> float | None:
    """Return host swap used in MiB (macOS sysctl, Linux /proc/meminfo fallback, else None)."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, stderr=subprocess.DEVNULL)
            return parse_macos_swapusage(out)
        except (OSError, subprocess.SubprocessError):
            return None
    if sys.platform.startswith("linux"):
        try:
            total_kb = free_kb = None
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("SwapTotal:"):
                        total_kb = int(line.split()[1])
                    elif line.startswith("SwapFree:"):
                        free_kb = int(line.split()[1])
            if total_kb is not None and free_kb is not None:
                return max(0.0, (total_kb - free_kb) / 1024.0)
        except OSError:
            return None
    return None


def swap_delta(before: float | None, after: float | None) -> float | None:
    if before is None or after is None:
        return None
    return round(after - before, 1)


def get_git_sha(repo_root: Path = REPO_ROOT) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def find_competing_processes(names: tuple[str, ...] = ("strata-poly", "llama-server")) -> dict[str, list[str]]:
    """Return mapping of process name -> list of active PIDs (excluding current PID)."""
    found: dict[str, list[str]] = {}
    my_pid = str(os.getpid())
    for name in names:
        try:
            r = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
        except OSError:
            continue
        if r.returncode == 0 and r.stdout.strip():
            pids = [p.strip() for p in r.stdout.splitlines() if p.strip() and p.strip() != my_pid]
            if pids:
                found[name] = pids
    return found


def assert_no_competing_processes(allow_concurrent_proc: bool = False) -> None:
    if allow_concurrent_proc:
        return
    running = find_competing_processes()
    if running:
        detail = ", ".join(f"{name} (PIDs: {' '.join(pids)})" for name, pids in running.items())
        raise RuntimeError(
            f"Refusing to launch managed engine while competing inference process is active: {detail}. "
            "Stop it first or pass --allow-concurrent-proc."
        )


# ---------------------------------------------------------------------------
# PolyStrata engine log incremental parser
# ---------------------------------------------------------------------------


def parse_serve_line(line: str) -> dict[str, Any]:
    info: dict[str, Any] = {"raw": line.strip()}
    mp = re.search(
        r"prompt\s+(\d+)\s+tokens\s*=\s*(\d+)\s+reused\s*\+\s*(\d+)\s+read\s+in\s+([\d.]+)\s+ms\s*\(([\d.]+)\s+tok/s\)",
        line,
    )
    if mp:
        info["prompt_tokens"] = int(mp.group(1))
        info["reused_tokens"] = int(mp.group(2))
        info["read_tokens"] = int(mp.group(3))
        info["prefill_ms"] = float(mp.group(4))
        info["prefill_tps"] = float(mp.group(5))
    mg = re.search(r"(\d+)\s+generated\s+in\s+([\d.]+)\s+ms\s*\(([\d.]+)\s+tok/s\)", line)
    if mg:
        info["gen_tokens"] = int(mg.group(1))
        info["gen_ms"] = float(mg.group(2))
        info["engine_decode_tps"] = float(mg.group(3))
    md = re.search(r"drafts accepted\s+(\d+)\s+of\s+(\d+)", line)
    if md:
        acc, tot = int(md.group(1)), int(md.group(2))
        info["draft_accepted"] = acc
        info["draft_total"] = tot
        info["draft_accept_pct"] = round(100.0 * acc / tot, 1) if tot > 0 else 0.0
        gen_t = info.get("gen_tokens", 0)
        steps = max(1, gen_t - acc) if gen_t > acc else max(1, tot)
        info["tok_per_step"] = round(gen_t / steps, 2) if gen_t > 0 else 1.0
        if tot == 0:
            info["guesses_gate_status"] = "NO_DRAFTS"
        elif gen_t > 0 and tot >= max(10, int(gen_t * 0.35)):
            info["guesses_gate_status"] = "ACTIVE"
        else:
            info["guesses_gate_status"] = "SHUT_OFF_OR_THROTTLED"
    return info


def parse_engine_log_slice(text: str) -> dict[str, Any]:
    """Parse PolyStrata engine log text (full or incremental slice) into structured telemetry."""
    vram_experts: int | None = None
    total_experts: int | None = None
    vram_gib: float | None = None
    serve_lines: list[dict[str, Any]] = []
    bdone_events: list[dict[str, Any]] = []
    cow_restores: list[dict[str, Any]] = []
    pressure_lines: list[str] = []
    ovf_lines: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        m_load = re.search(r"loaded in ([\d.]+) s;\s*(\d+) of (\d+) routed experts in VRAM \(([\d.]+) GiB\)", line)
        if m_load:
            vram_experts = int(m_load.group(2))
            total_experts = int(m_load.group(3))
            vram_gib = float(m_load.group(4))
        if "strata serve:" in line:
            serve_lines.append(parse_serve_line(line))
        m_bdone = re.search(r"\bBDONE\s+(\d+)\s+(\d+)\s+(\S+)\s+([\d.]+)", line)
        if m_bdone:
            bdone_events.append({
                "slot": int(m_bdone.group(1)),
                "produced": int(m_bdone.group(2)),
                "finish": m_bdone.group(3),
                "ms": float(m_bdone.group(4)),
            })
        m_cow = re.search(
            r"restored\s+(\d+)\s+tok(?:ens)?[^\n]*?\[CoW\][^\n]*?in\s+([\d.]+)\s+ms(?:[^\n]*?evictions=(\d+))?",
            line,
        )
        if m_cow:
            ev = {
                "tokens": int(m_cow.group(1)),
                "ms": float(m_cow.group(2)),
            }
            if m_cow.group(3) is not None:
                ev["evictions"] = int(m_cow.group(3))
            cow_restores.append(ev)
        if any(k in low for k in ("host ram pressure", "soft_floor")):
            pressure_lines.append(line)
        if (
            "permanently switching to bf16" in low
            or "detected value > 65504" in low
            or re.search(r"\bovf\s*=\s*[1-9]\d*", low)
        ):
            ovf_lines.append(line)

    draft_acc = sum(s.get("draft_accepted", 0) for s in serve_lines)
    draft_tot = sum(s.get("draft_total", 0) for s in serve_lines)
    gates = [s["guesses_gate_status"] for s in serve_lines if "guesses_gate_status" in s]
    cow_avg_ms = (
        round(sum(c["ms"] for c in cow_restores) / len(cow_restores), 2) if cow_restores else None
    )
    return {
        "vram_experts": vram_experts,
        "total_experts": total_experts,
        "vram_gib": vram_gib,
        "serve_lines": serve_lines,
        "serve_lines_count": len(serve_lines),
        "draft_accepted_total": draft_acc,
        "draft_offered_total": draft_tot,
        "draft_accept_pct": round(100.0 * draft_acc / draft_tot, 1) if draft_tot > 0 else None,
        "guesses_gate_statuses": gates,
        "bdone_events": bdone_events,
        "bdone_count": len(bdone_events),
        "cow_restores": cow_restores,
        "cow_restore_count": len(cow_restores),
        "cow_restore_ms_avg": cow_avg_ms,
        "host_ram_pressure_count": len(pressure_lines),
        "host_ram_pressure_lines": pressure_lines[:10],
        "ovf_count": len(ovf_lines),
        "ovf_lines": ovf_lines[:10],
    }


class EngineLogCursor:
    """Tracks byte offsets on an engine log file for per-suite incremental parsing."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.initial_offset = self._size()

    def _size(self) -> int:
        if not self.path or not self.path.exists():
            return 0
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def mark(self) -> int:
        return self._size()

    def read_since(self, offset: int) -> dict[str, Any] | None:
        if not self.path or not self.path.exists():
            return None
        try:
            size = self.path.stat().st_size
            start = offset if size >= offset else 0
            with self.path.open("rb") as f:
                f.seek(start)
                data = f.read()
            return parse_engine_log_slice(data.decode("utf-8", errors="replace"))
        except OSError:
            return None

    def read_banner(self) -> dict[str, Any] | None:
        """Scan full log for startup VRAM expert count (often printed before attach)."""
        if not self.path or not self.path.exists():
            return None
        try:
            # Read up to first 512 KiB and last 256 KiB (handles long-running rotated logs)
            size = self.path.stat().st_size
            with self.path.open("rb") as f:
                head = f.read(min(size, 512 * 1024))
                tail = b""
                if size > 512 * 1024:
                    f.seek(max(0, size - 256 * 1024))
                    tail = f.read()
            parsed = parse_engine_log_slice((head + b"\n" + tail).decode("utf-8", errors="replace"))
            return {
                "vram_experts": parsed["vram_experts"],
                "total_experts": parsed["total_experts"],
                "vram_gib": parsed["vram_gib"],
            }
        except OSError:
            return None


# ---------------------------------------------------------------------------
# OpenAI-compatible SSE client
# ---------------------------------------------------------------------------


def build_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def discover_model(base_url: str, api_key: str | None = None, timeout_s: float = 15.0) -> str:
    url = base_url.rstrip("/") + "/v1/models"
    req = urllib.request.Request(url, headers=build_headers(api_key), method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    models = data.get("data") or []
    if not models or not isinstance(models[0], dict) or not models[0].get("id"):
        raise RuntimeError(f"GET {url} returned no model ids: {data}")
    return str(models[0]["id"])


# ---------------------------------------------------------------------------
# PolyStrata /v1/trace fetcher & micro-architectural aggregator
# ---------------------------------------------------------------------------


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    if isinstance(val, int):
        return val if val > 0 else 0
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(f) or f <= 0.0:
        return 0
    return int(f)


def _safe_nonneg_float(val: Any) -> float:
    if isinstance(val, bool) or val is None:
        return 0.0
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f) or f <= 0.0:
        return 0.0
    return f


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _trace_event_key(ev: dict[str, Any]) -> tuple[Any, ...]:
    return (
        ev.get("kind"),
        ev.get("source"),
        ev.get("ts_ms"),
        ev.get("dur_ms"),
        ev.get("tokens"),
        ev.get("total_generated"),
        ev.get("tokens_done"),
        ev.get("reused"),
        ev.get("prompt_tokens"),
        ev.get("generated"),
    )


def fetch_trace_window(
    base_url: str,
    *,
    api_key: str | None = None,
    since_ms: int | None = None,
    until_ms: int | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any] | None:
    """Query GET /v1/trace for [since_ms, until_ms]; return None cleanly on any error or foreign server."""
    params: dict[str, str] = {}
    if since_ms is not None:
        params["since_ms"] = str(int(since_ms))
    if until_ms is not None:
        params["until_ms"] = str(int(until_ms))
    url = base_url.rstrip("/") + "/v1/trace"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=build_headers(api_key), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        payload = json.loads(raw)
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or payload.get("schema") != TRACE_SCHEMA:
        return None
    if not isinstance(payload.get("events"), list):
        return None
    return payload


def summarize_trace_events(
    events: list[dict[str, Any]],
    *,
    binary_trace: bool = False,
) -> dict[str, Any]:
    """Deterministically summarize raw /v1/trace events into expert, timing, speed-tail, and stall metrics."""
    valid = [ev for ev in (events or []) if isinstance(ev, dict)]
    fallback_only = bool(valid) and all(ev.get("source") == "history_fallback" for ev in valid)

    pin_restore_count = 0
    prefill_chunk_count = 0
    decode_window_count = 0
    batch_decode_window_count = 0
    max_active_slots = 0

    pin_restore_ms = 0.0
    prefill_ms = 0.0
    decode_ms = 0.0

    gpu_experts = 0
    cpu_experts = 0
    tmac_cpu_experts = 0
    batch_cached = 0
    batch_staged = 0
    swapped_experts = 0
    htod_bytes = 0

    cpu_ms = 0.0
    route_wait_ms = 0.0
    stage_wait_ms = 0.0

    window_tps: list[float] = []
    max_window_dur_ms: float | None = None
    stall_window_count = 0
    stall_ms_total = 0.0

    batch_drafts_offered = 0
    batch_drafts_accepted = 0

    for ev in valid:
        kind = ev.get("kind")
        dur_ms = _safe_nonneg_float(ev.get("dur_ms"))
        if kind == "pin_restore":
            pin_restore_count += 1
            pin_restore_ms += dur_ms
        elif kind == "prefill_chunk":
            prefill_chunk_count += 1
            prefill_ms += dur_ms
            gpu_experts += _safe_nonneg_int(ev.get("gpu_experts"))
            cpu_experts += _safe_nonneg_int(ev.get("cpu_experts"))
            tmac_cpu_experts += _safe_nonneg_int(ev.get("tmac_cpu_experts"))
            batch_cached += _safe_nonneg_int(ev.get("batch_cached"))
            batch_staged += _safe_nonneg_int(ev.get("batch_staged"))
            swapped_experts += _safe_nonneg_int(ev.get("swapped_experts"))
            htod_bytes += _safe_nonneg_int(ev.get("htod_bytes"))
            cpu_ms += _safe_nonneg_float(ev.get("cpu_ms"))
            route_wait_ms += _safe_nonneg_float(ev.get("route_wait_ms"))
            stage_wait_ms += _safe_nonneg_float(ev.get("stage_wait_ms"))
        elif kind == "decode_window":
            decode_window_count += 1
            decode_ms += dur_ms
            is_batch = ev.get("batch") is True
            slots = _safe_nonneg_int(ev.get("active_slots"))
            if is_batch:
                batch_decode_window_count += 1
                if slots > max_active_slots:
                    max_active_slots = slots
            else:
                eff_slots = slots if slots > 0 else 1
                if eff_slots > max_active_slots:
                    max_active_slots = eff_slots
            ev_gpu = _safe_nonneg_int(ev.get("gpu_experts"))
            ev_cpu = _safe_nonneg_int(ev.get("cpu_experts"))
            ev_bc = _safe_nonneg_int(ev.get("batch_cached"))
            ev_bs = _safe_nonneg_int(ev.get("batch_staged"))
            gpu_experts += ev_gpu
            cpu_experts += ev_cpu
            tmac_cpu_experts += _safe_nonneg_int(ev.get("tmac_cpu_experts"))
            batch_cached += ev_bc
            batch_staged += ev_bs
            swapped_experts += _safe_nonneg_int(ev.get("swapped_experts"))
            htod_bytes += _safe_nonneg_int(ev.get("htod_bytes"))
            cpu_ms += _safe_nonneg_float(ev.get("cpu_ms"))
            route_wait_ms += _safe_nonneg_float(ev.get("route_wait_ms"))
            stage_wait_ms += _safe_nonneg_float(ev.get("stage_wait_ms"))
            if dur_ms > 0.0:
                if max_window_dur_ms is None or dur_ms > max_window_dur_ms:
                    max_window_dur_ms = dur_ms
                if dur_ms >= TRACE_STALL_THRESHOLD_MS:
                    stall_window_count += 1
                    stall_ms_total += dur_ms
                tokens = _safe_nonneg_int(ev.get("tokens"))
                is_zero_fwd_admission = (
                    not is_batch
                    and tokens <= 1
                    and ev_gpu == 0
                    and ev_cpu == 0
                    and ev_bc == 0
                    and ev_bs == 0
                    and dur_ms < 5.0
                )
                if tokens > 0 and not is_zero_fwd_admission:
                    window_tps.append(tokens / (dur_ms / 1000.0))
            drafts_off = _safe_nonneg_int(ev.get("drafts_offered"))
            if drafts_off > 0:
                batch_drafts_offered += drafts_off
                batch_drafts_accepted += _safe_nonneg_int(ev.get("drafts_accepted"))

    total_experts = gpu_experts + cpu_experts
    gpu_hit_pct = round(100.0 * gpu_experts / total_experts, 2) if total_experts > 0 else None
    total_phase_ms = prefill_ms + decode_ms
    cpu_share_pct = round(100.0 * cpu_ms / total_phase_ms, 1) if total_phase_ms > 0.0 else None
    route_wait_share_pct = round(100.0 * route_wait_ms / total_phase_ms, 1) if total_phase_ms > 0.0 else None

    window_tps.sort()
    p50 = _percentile(window_tps, 50.0)
    p10 = _percentile(window_tps, 10.0)
    batch_draft_accept_pct = (
        round(100.0 * batch_drafts_accepted / batch_drafts_offered, 1)
        if batch_drafts_offered > 0
        else None
    )

    return {
        "binary_trace": bool(binary_trace),
        "fallback_only": fallback_only,
        "event_count": len(valid),
        "pin_restore_count": pin_restore_count,
        "prefill_chunk_count": prefill_chunk_count,
        "decode_window_count": decode_window_count,
        "batch_decode_window_count": batch_decode_window_count,
        "max_active_slots": max_active_slots,
        "pin_restore_ms": round(pin_restore_ms, 2),
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "gpu_experts": gpu_experts,
        "cpu_experts": cpu_experts,
        "tmac_cpu_experts": tmac_cpu_experts,
        "batch_cached": batch_cached,
        "batch_staged": batch_staged,
        "swapped_experts": swapped_experts,
        "htod_bytes": htod_bytes,
        "gpu_hit_pct": gpu_hit_pct,
        "cpu_ms": round(cpu_ms, 2),
        "route_wait_ms": round(route_wait_ms, 2),
        "stage_wait_ms": round(stage_wait_ms, 2),
        "cpu_share_pct": cpu_share_pct,
        "route_wait_share_pct": route_wait_share_pct,
        "window_tps_p50": round(p50, 2) if p50 is not None else None,
        "window_tps_p10": round(p10, 2) if p10 is not None else None,
        "window_tps_min": round(window_tps[0], 2) if window_tps else None,
        "window_tps_max": round(window_tps[-1], 2) if window_tps else None,
        "max_window_dur_ms": round(max_window_dur_ms, 2) if max_window_dur_ms is not None else None,
        "stall_window_count": stall_window_count,
        "stall_ms_total": round(stall_ms_total, 2),
        "batch_drafts_offered": batch_drafts_offered,
        "batch_drafts_accepted": batch_drafts_accepted,
        "batch_draft_accept_pct": batch_draft_accept_pct,
    }


def strip_thinking(text: str) -> str:
    """Remove inline <think>...</think> reasoning blocks while preserving final answer text."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Handle truncated/unclosed <think> gracefully: keep text before <think> if non-empty
    if re.search(r"<think>", cleaned, flags=re.IGNORECASE):
        before = re.split(r"<think>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if before:
            cleaned = before
        else:
            cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    reasoning_effort: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    api_key: str | None = None,
    timeout_s: float = 300.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Send a deterministic streaming chat completion request and measure TTFT & steady decode tok/s."""
    url = base_url.rstrip("/") + "/v1/chat/completions"

    def _do_request(include_effort: bool, include_stream_opts: bool) -> dict[str, Any]:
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
        if tools is not None:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice

        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=build_headers(api_key), method="POST")
        t0 = time.monotonic()
        chunk_ts: list[float] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_map: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] | None = None
        finish_reason: str | None = None

        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tcs = delta.get("tool_calls") or []
                if c or rc or tcs:
                    chunk_ts.append(time.monotonic())
                if c:
                    content_parts.append(c)
                if rc:
                    reasoning_parts.append(rc)
                for tc in tcs:
                    idx = int(tc.get("index", 0))
                    slot = tool_calls_map.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    if tc.get("type"):
                        slot["type"] = str(tc["type"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += str(fn["arguments"])

        t_end = time.monotonic()
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]
        first_ts = chunk_ts[0] if chunk_ts else t_end
        last_ts = chunk_ts[-1] if chunk_ts else t_end
        ttft_ms = (first_ts - t0) * 1000.0
        comp_tokens = int((usage or {}).get("completion_tokens") or len(chunk_ts))
        prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
        if len(chunk_ts) >= 2 and last_ts > first_ts and comp_tokens >= 2:
            decode_s = last_ts - first_ts
            decode_tps = (comp_tokens - 1) / decode_s
        else:
            decode_s = max(t_end - t0, 1e-6)
            decode_tps = comp_tokens / decode_s if comp_tokens > 0 else 0.0

        return {
            "t_start": t0,
            "t_first": first_ts,
            "t_last": last_ts,
            "t_end": t_end,
            "wall_s": round(t_end - t0, 3),
            "ttft_ms": round(ttft_ms, 1),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "stream_decode_tps": round(decode_tps, 2),
            "finish_reason": finish_reason,
            "content": content,
            "reasoning": reasoning,
            "final_text": strip_thinking(content),
            "tool_calls": tool_calls,
        }

    try:
        return _do_request(include_effort=True, include_stream_opts=True)
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        err_body = exc.read().decode("utf-8", errors="replace").lower()
        drop_effort = "reasoning_effort" in err_body
        drop_sopts = "stream_options" in err_body
        if drop_effort or drop_sopts:
            return _do_request(include_effort=not drop_effort, include_stream_opts=not drop_sopts)
        raise


# ---------------------------------------------------------------------------
# Deterministic corpus builders (no external tokenizer dependency)
# ---------------------------------------------------------------------------


def _make_log_entry(idx: int) -> str:
    """Produce a varied, realistic ~32-token telemetry/design note entry (deterministic)."""
    subsystems = (
        "kv-pager", "moe-router", "metal-doorbell", "neon-quant",
        "cow-prefix", "swap-guard", "draft-verify", "ring-scheduler",
    )
    regions = ("us-west", "eu-central", "ap-east", "local-m4")
    sub = subsystems[idx % len(subsystems)]
    reg = regions[(idx // 3) % len(regions)]
    lat_ms = 1.2 + ((idx * 17) % 89) * 0.1
    bw = 42.0 + ((idx * 23) % 58)
    hit = 68.0 + ((idx * 13) % 31)
    return (
        f"[Entry #{idx:04d} | {reg} | {sub}] "
        f"Window batch={(idx % 4) + 1} observed latency={lat_ms:.1f}ms, "
        f"bandwidth={bw:.1f}GB/s, cache_hit={hit:.1f}%, "
        f"checksum=H{(idx * 2654435761) & 0xFFFFFF:06X}. "
        f"Notes: steady queue depth {(idx * 7) % 12} with zero eviction stalls.\n"
    )


def build_deterministic_corpus(
    target_tokens: int,
    facts: list[tuple[float, str]],
    *,
    header: str = "SYSTEM OPERATIONS ARCHIVE\n",
) -> str:
    """Build a deterministic ~target_tokens corpus with facts injected at fractional depths (0..1).

    Calibrated at CHARS_PER_TOKEN (~2.75 chars/token for structured log/telemetry lines under Qwen4 BPE).
    """
    target_chars = max(800, int(target_tokens * CHARS_PER_TOKEN))
    sample_len = len(_make_log_entry(1))
    n_entries = max(8, target_chars // max(sample_len, 1))
    inserts: dict[int, list[str]] = {}
    for frac, fact_line in facts:
        pos = max(1, min(n_entries - 1, int(round(frac * n_entries))))
        inserts.setdefault(pos, []).append(fact_line)

    parts = [header]
    for i in range(n_entries):
        if i in inserts:
            for fl in inserts[i]:
                parts.append("\n" + fl.strip() + "\n\n")
        parts.append(_make_log_entry(i))
    return "".join(parts)


def build_turn_tool_output(
    stream_name: str,
    turn_idx: int,
    stream_idx: int,
    target_tokens: int,
    *,
    extra_fact: str | None = None,
) -> str:
    """Build a deterministic ~target_tokens per-stream, per-turn tool-output/log delta."""
    target_chars = max(180, int(target_tokens * CHARS_PER_TOKEN))
    base_idx = 10000 + stream_idx * 10000 + turn_idx * 1000
    sample_entry = f"[{stream_name}:T{turn_idx}] " + _make_log_entry(base_idx)
    n_entries = max(2, target_chars // max(len(sample_entry), 1))
    header = f"=== TOOL OUTPUT DELTA | stream={stream_name} | turn={turn_idx} ===\n"
    parts = [header]
    if extra_fact:
        parts.append(extra_fact.strip() + "\n")
    for i in range(n_entries):
        parts.append(f"[{stream_name}:T{turn_idx}] " + _make_log_entry(base_idx + i))
    return "".join(parts)


# ---------------------------------------------------------------------------
# Suite 1: Single-Stream (WHI-1332 Step 2 aligned)
# ---------------------------------------------------------------------------

SINGLE_PROMPTS: list[tuple[str, str, int, list[dict[str, str]]]] = [
    (
        "warmup_64",
        "none",
        64,
        [
            {"role": "system", "content": "You are a concise systems engineering assistant."},
            {"role": "user", "content": "Explain unified memory on Apple Silicon in two sentences."},
        ],
    ),
    (
        "p1_code",
        "none",
        320,
        [
            {"role": "system", "content": "You are a precise Python 3 engineer. Output ONLY a single ```python ... ``` code block."},
            {
                "role": "user",
                "content": (
                    "用 Python 3 编写一个线程安全的 `TTLLRUCache` 类，实现 `__init__(self, capacity: int, ttl: float = 0.0)`、"
                    "`get(self, key)`（不存在或过期返回 `-1`）与 `put(self, key, value)`，要求基于 `collections.OrderedDict` "
                    "与 `threading.RLock` 实现 O(1) 读写，并附带简短中文注释与类型注解。"
                ),
            },
        ],
    ),
    (
        "p2a_qa",
        "none",
        256,
        [
            {"role": "system", "content": "You are a concise, accurate systems engineering assistant."},
            {
                "role": "user",
                "content": (
                    "Compare unified memory bandwidth bottlenecks versus GPU compute bottlenecks when running a 35B "
                    "mixture-of-experts model quantized to 2-bit with 8-bit KV cache and multi-token speculative decoding "
                    "on a 16 GB Apple M4. Give a structured 5-point technical explanation."
                ),
            },
        ],
    ),
    (
        "p2b_short_think",
        "low",
        256,
        [
            {"role": "system", "content": "You are a concise, accurate systems engineering assistant."},
            {
                "role": "user",
                "content": (
                    "A server processes 256 tokens in 12.8 seconds with 104 drafts accepted out of 130 guesses. "
                    "Explain briefly what its decode throughput and average tokens per forward step are."
                ),
            },
        ],
    ),
]


def run_suite_single(
    base_url: str,
    model: str,
    api_key: str | None,
    log_cursor: EngineLogCursor,
    timeout_s: float,
) -> dict[str, Any]:
    off = log_cursor.mark()
    swap_before = get_swap_used_mib()
    turns: dict[str, Any] = {}
    measured_tps: list[float] = []
    measured_ttft: list[float] = []

    for tag, effort, max_tok, msgs in SINGLE_PROMPTS:
        sb = get_swap_used_mib()
        res = stream_chat_completion(
            base_url, model, msgs,
            max_tokens=max_tok,
            reasoning_effort=effort,
            api_key=api_key,
            timeout_s=timeout_s,
        )
        sa = get_swap_used_mib()
        turns[tag] = {
            "wall_s": res["wall_s"],
            "ttft_ms": res["ttft_ms"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "stream_decode_tps": res["stream_decode_tps"],
            "finish_reason": res["finish_reason"],
            "swap_delta_mib": swap_delta(sb, sa),
            "preview": res["final_text"][:140],
        }
        if tag != "warmup_64":
            measured_tps.append(res["stream_decode_tps"])
            measured_ttft.append(res["ttft_ms"])

    swap_after = get_swap_used_mib()
    eng = log_cursor.read_since(off)
    return {
        "avg_decode_tps": round(sum(measured_tps) / len(measured_tps), 2) if measured_tps else 0.0,
        "avg_ttft_ms": round(sum(measured_ttft) / len(measured_ttft), 1) if measured_ttft else 0.0,
        "swap_before_mib": round(swap_before, 1) if swap_before is not None else None,
        "swap_after_mib": round(swap_after, 1) if swap_after is not None else None,
        "swap_delta_mib": swap_delta(swap_before, swap_after),
        "turns": turns,
        "engine": eng,
    }


# ---------------------------------------------------------------------------
# Suite 2: Long-Context 16K Cold + Warm Prefix Needle Recall
# ---------------------------------------------------------------------------

LONGCTX_NEEDLE_KEY = "PROJECT_CODENAME_7492"
LONGCTX_NEEDLE_VAL = "STRATA-ORBIT-918"


def run_suite_longctx(
    base_url: str,
    model: str,
    api_key: str | None,
    log_cursor: EngineLogCursor,
    timeout_s: float,
    target_tokens: int = DEFAULT_LONGCTX_TOKENS,
) -> dict[str, Any]:
    off = log_cursor.mark()
    swap_before = get_swap_used_mib()
    doc = build_deterministic_corpus(
        target_tokens,
        [(0.52, f"CRITICAL_RECORD: {LONGCTX_NEEDLE_KEY} = \"{LONGCTX_NEEDLE_VAL}\" (verified_tier=P0).")],
        header="LONG-CONTEXT ENGINEERING ARCHIVE\n",
    )
    sys_msg = {
        "role": "system",
        "content": "You are a precise archive reader. Answer directly from the provided archive.\n\n" + doc,
    }

    # Turn 1: Cold prefill + exact needle recall
    m1 = [
        sys_msg,
        {
            "role": "user",
            "content": f"What is the exact value of {LONGCTX_NEEDLE_KEY}? Reply with the exact codename only.",
        },
    ]
    r1 = stream_chat_completion(
        base_url, model, m1,
        max_tokens=64,
        reasoning_effort="none",
        api_key=api_key,
        timeout_s=timeout_s,
    )
    t1_pass = LONGCTX_NEEDLE_VAL in r1["final_text"]

    # Turn 2: Warm cached prefix follow-up at ~16K context
    m2 = m1 + [
        {"role": "assistant", "content": r1["final_text"] or LONGCTX_NEEDLE_VAL},
        {
            "role": "user",
            "content": (
                f"Repeat the exact value of {LONGCTX_NEEDLE_KEY} and write a concise 4-bullet summary of the "
                "recurring subsystem types and stability notes seen in the archive."
            ),
        },
    ]
    r2 = stream_chat_completion(
        base_url, model, m2,
        max_tokens=192,
        reasoning_effort="none",
        api_key=api_key,
        timeout_s=timeout_s,
    )
    t2_pass = LONGCTX_NEEDLE_VAL in r2["final_text"]
    swap_after = get_swap_used_mib()
    eng = log_cursor.read_since(off)

    return {
        "target_tokens": target_tokens,
        "needle_key": LONGCTX_NEEDLE_KEY,
        "needle_expected": LONGCTX_NEEDLE_VAL,
        "needle_pass": bool(t1_pass and t2_pass),
        "turn1_cold": {
            "wall_s": r1["wall_s"],
            "ttft_ms": r1["ttft_ms"],
            "prompt_tokens": r1["prompt_tokens"],
            "completion_tokens": r1["completion_tokens"],
            "stream_decode_tps": r1["stream_decode_tps"],
            "needle_pass": t1_pass,
            "preview": r1["final_text"][:140],
        },
        "turn2_warm": {
            "wall_s": r2["wall_s"],
            "ttft_ms": r2["ttft_ms"],
            "prompt_tokens": r2["prompt_tokens"],
            "completion_tokens": r2["completion_tokens"],
            "stream_decode_tps": r2["stream_decode_tps"],
            "needle_pass": t2_pass,
            "preview": r2["final_text"][:140],
        },
        "swap_before_mib": round(swap_before, 1) if swap_before is not None else None,
        "swap_after_mib": round(swap_after, 1) if swap_after is not None else None,
        "swap_delta_mib": swap_delta(swap_before, swap_after),
        "engine": eng,
    }


# ---------------------------------------------------------------------------
# Suite 3: Multi-Turn Growing-Context Concurrent Streams + CoW Isolation
# ---------------------------------------------------------------------------

SHARED_KEY_NAME = "SHARED_KEY_404"
SHARED_KEY_VAL = "COBALT-DELTA-77"
CONCURRENT_STREAM_SPECS: list[tuple[str, str, str, str]] = [
    (
        "stream_a",
        "STREAM_A_BUILD_TAG",
        "BUILD-PINE-8831",
        "explain how copy-on-write paged KV blocks avoid duplicating shared system prompts.",
    ),
    (
        "stream_b",
        "STREAM_B_BUILD_TAG",
        "BUILD-MAPLE-4419",
        "explain how fair quantum micro-batch decode scheduling prevents starvation under load.",
    ),
    (
        "stream_c",
        "STREAM_C_BUILD_TAG",
        "BUILD-CEDAR-6104",
        "explain how Q8_0 KV cache quantization reduces unified memory bandwidth.",
    ),
    (
        "stream_d",
        "STREAM_D_BUILD_TAG",
        "BUILD-BIRCH-2957",
        "explain how ARM64 NEON multi-row quantized dot products amortize weight unpacking.",
    ),
]


def run_suite_concurrent(
    base_url: str,
    model: str,
    api_key: str | None,
    log_cursor: EngineLogCursor,
    timeout_s: float,
    shared_prefix_tokens: int = DEFAULT_SHARED_PREFIX_TOKENS,
    concurrency: int = 2,
    concurrent_turns: int = 4,
    concurrent_turn_tokens: int = DEFAULT_CONCURRENT_TURN_TOKENS,
) -> dict[str, Any]:
    if not (1 <= concurrent_turns <= 8):
        raise ValueError(f"concurrent_turns must be in 1..8, got {concurrent_turns}")
    if concurrent_turn_tokens < 64:
        raise ValueError(f"concurrent_turn_tokens must be >= 64, got {concurrent_turn_tokens}")
    concurrency = max(2, min(concurrency, len(CONCURRENT_STREAM_SPECS)))
    suite_off = log_cursor.mark()
    suite_swap_before = get_swap_used_mib()
    shared_doc = build_deterministic_corpus(
        shared_prefix_tokens,
        [(0.45, f"SHARED_RELEASE_ANCHOR: {SHARED_KEY_NAME} = \"{SHARED_KEY_VAL}\" (read_only=true).")],
        header="SHARED MULTI-SERVICE SYSTEM CONTEXT\n",
    )
    sys_msg = {
        "role": "system",
        "content": (
            "You are a careful, isolated systems engineering assistant. "
            "Report only build tags and telemetry from your own service context.\n\n" + shared_doc
        ),
    }

    # Step 1: Prime shared prefix into conversation/CoW cache
    prime_res = stream_chat_completion(
        base_url,
        model,
        [sys_msg, {"role": "user", "content": "Acknowledge the shared context with the single word READY."}],
        max_tokens=16,
        reasoning_effort="none",
        api_key=api_key,
        timeout_s=timeout_s,
    )

    # Step 2: Run T consecutive growing-context concurrent rounds across heterogeneous streams
    active_specs = CONCURRENT_STREAM_SPECS[:concurrency]
    all_tags = {name: tag_val for name, _, tag_val, _ in active_specs}
    histories: dict[str, list[dict[str, str]]] = {name: [sys_msg] for name, _, _, _ in active_specs}

    swap_before_turn_1 = get_swap_used_mib()
    last_turn_swap_after = swap_before_turn_1
    turns_out: list[dict[str, Any]] = []
    all_isolated = True

    for turn_idx in range(1, concurrent_turns + 1):
        is_first = turn_idx == 1
        is_final = turn_idx == concurrent_turns
        turn_max_tokens = 256 if is_final else 128
        turn_off = log_cursor.mark()
        turn_swap_before = get_swap_used_mib()
        barrier = threading.Barrier(concurrency)

        turn_user_msgs: dict[str, str] = {}
        for stream_idx, (name, tag_key, tag_val, topic) in enumerate(active_specs):
            extra_fact = f"Service build tag: {tag_key} = \"{tag_val}\"." if is_first else None
            tool_delta = build_turn_tool_output(
                name,
                turn_idx,
                stream_idx,
                concurrent_turn_tokens,
                extra_fact=extra_fact,
            )
            if is_first and is_final:
                instruction = (
                    f"State the exact values of {SHARED_KEY_NAME} and your service build tag {tag_key} on the first line, "
                    f"then summarize this Turn {turn_idx} tool-output delta and concisely {topic}"
                )
            elif is_first:
                instruction = (
                    f"Note your service build tag {tag_key} for the final summary and summarize "
                    f"this Turn {turn_idx} tool-output delta in 3 concise bullet points."
                )
            elif is_final:
                instruction = (
                    f"FINAL SUMMARY (Turn {turn_idx}): State the exact values of {SHARED_KEY_NAME} (from the shared "
                    f"system context) and your Turn-1 service build tag {tag_key} on the first line, then summarize this "
                    f"Turn {turn_idx} tool-output delta and concisely {topic}"
                )
            else:
                instruction = (
                    f"Summarize the key telemetry trends in this Turn {turn_idx} tool-output delta "
                    f"in 3 concise bullet points."
                )
            turn_user_msgs[name] = tool_delta + "\n" + instruction

        def _run_one(spec: tuple[str, str, str, str]) -> tuple[str, dict[str, Any]]:
            name = spec[0]
            msgs = histories[name] + [{"role": "user", "content": turn_user_msgs[name]}]
            barrier.wait(timeout=30.0)
            r = stream_chat_completion(
                base_url,
                model,
                msgs,
                max_tokens=turn_max_tokens,
                reasoning_effort="none",
                api_key=api_key,
                timeout_s=timeout_s,
            )
            return name, r

        raw_results: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_run_one, spec) for spec in active_specs]
            for fut in futs:
                name, r = fut.result()
                raw_results[name] = r

        t_start_min = min(r["t_start"] for r in raw_results.values())
        t_end_max = max(r["t_end"] for r in raw_results.values())
        agg_wall_s = max(t_end_max - t_start_min, 1e-6)
        total_comp_tokens = sum(r["completion_tokens"] for r in raw_results.values())
        agg_tps = round(total_comp_tokens / agg_wall_s, 2)

        t_first_min = min(r["t_first"] for r in raw_results.values())
        t_last_max = max(r["t_last"] for r in raw_results.values())
        decode_window_s = t_last_max - t_first_min
        if decode_window_s > 1e-4 and total_comp_tokens >= 2:
            agg_decode_tps = round(max(1, total_comp_tokens - 1) / decode_window_s, 2)
        else:
            agg_decode_tps = agg_tps

        turn_streams_out: dict[str, Any] = {}
        turn_isolated = True
        for name, tag_key, tag_val, _ in active_specs:
            r = raw_results[name]
            final_text = r["final_text"]
            full_text = final_text + "\n" + r["reasoning"]
            histories[name].append({"role": "user", "content": turn_user_msgs[name]})
            histories[name].append({
                "role": "assistant",
                "content": final_text or f"Acknowledged Turn {turn_idx} tool output.",
            })
            leaked = [
                other_tag
                for other_name, other_tag in all_tags.items()
                if other_name != name and other_tag in full_text
            ]
            if is_final:
                has_shared: bool | None = SHARED_KEY_VAL in final_text
                has_own: bool | None = tag_val in final_text
                iso_ok = bool(has_shared and has_own and not leaked)
            else:
                has_shared = None
                has_own = None
                iso_ok = bool(not leaked)
            turn_isolated = turn_isolated and iso_ok
            turn_streams_out[name] = {
                "wall_s": r["wall_s"],
                "ttft_ms": r["ttft_ms"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "stream_decode_tps": r["stream_decode_tps"],
                "recalled_shared": has_shared,
                "recalled_own_tag": has_own,
                "cross_bleed_tags": leaked,
                "isolation_pass": iso_ok,
                "preview": final_text[:140],
            }

        all_isolated = all_isolated and turn_isolated
        turn_per_stream_tps = round(
            sum(s["stream_decode_tps"] for s in turn_streams_out.values()) / len(turn_streams_out), 2
        )
        turn_avg_ttft_ms = round(
            sum(s["ttft_ms"] for s in turn_streams_out.values()) / len(turn_streams_out), 1
        )
        turn_swap_after = get_swap_used_mib()
        last_turn_swap_after = turn_swap_after
        turn_eng = log_cursor.read_since(turn_off)

        turns_out.append({
            "turn": turn_idx,
            "max_tokens": turn_max_tokens,
            "agg_wall_s": round(agg_wall_s, 3),
            "agg_decode_window_s": round(max(decode_window_s, 0.0), 3),
            "total_completion_tokens": total_comp_tokens,
            "agg_tps": agg_tps,
            "agg_decode_tps": agg_decode_tps,
            "per_stream_tps": turn_per_stream_tps,
            "ttft_ms": turn_avg_ttft_ms,
            "swap_before_mib": round(turn_swap_before, 1) if turn_swap_before is not None else None,
            "swap_mib": round(turn_swap_after, 1) if turn_swap_after is not None else None,
            "swap_delta_mib": swap_delta(turn_swap_before, turn_swap_after),
            "cow_isolation_pass": turn_isolated,
            "streams": turn_streams_out,
            "engine": turn_eng,
        })

    mean_agg_tps = round(sum(t["agg_tps"] for t in turns_out) / len(turns_out), 2)
    final_turn_agg_tps = turns_out[-1]["agg_tps"]
    mean_agg_decode_tps = round(sum(t["agg_decode_tps"] for t in turns_out) / len(turns_out), 2)
    final_turn_agg_decode_tps = turns_out[-1]["agg_decode_tps"]
    per_stream_tps_avg = round(sum(t["per_stream_tps"] for t in turns_out) / len(turns_out), 2)
    avg_ttft_ms = round(sum(t["ttft_ms"] for t in turns_out) / len(turns_out), 1)
    first_ttft = turns_out[0]["ttft_ms"]
    last_ttft = turns_out[-1]["ttft_ms"]
    ttft_drift_ratio = round(last_ttft / first_ttft, 3) if first_ttft > 0 else None
    swap_drift_mib = swap_delta(swap_before_turn_1, last_turn_swap_after)
    total_wall_s = round(sum(t["agg_wall_s"] for t in turns_out), 3)
    total_comp_all = sum(t["total_completion_tokens"] for t in turns_out)
    suite_swap_after = get_swap_used_mib()
    suite_eng = log_cursor.read_since(suite_off)

    return {
        "shared_prefix_tokens": shared_prefix_tokens,
        "concurrency": concurrency,
        "concurrent_turns": concurrent_turns,
        "concurrent_turn_tokens": concurrent_turn_tokens,
        "prime_ttft_ms": prime_res["ttft_ms"],
        "prime_wall_s": prime_res["wall_s"],
        "aggregate_wall_s": total_wall_s,
        "total_completion_tokens": total_comp_all,
        "mean_agg_tps": mean_agg_tps,
        "final_turn_agg_tps": final_turn_agg_tps,
        "agg_decode_tps": mean_agg_decode_tps,
        "final_turn_agg_decode_tps": final_turn_agg_decode_tps,
        "aggregate_wall_tps": mean_agg_tps,
        "per_stream_decode_tps_avg": per_stream_tps_avg,
        "avg_ttft_ms": avg_ttft_ms,
        "ttft_drift_ratio": ttft_drift_ratio,
        "swap_before_turn_1_mib": round(swap_before_turn_1, 1) if swap_before_turn_1 is not None else None,
        "swap_after_turn_T_mib": round(last_turn_swap_after, 1) if last_turn_swap_after is not None else None,
        "swap_drift_mib": swap_drift_mib,
        "cow_isolation_pass": all_isolated,
        "cow_restore_ms_avg": suite_eng.get("cow_restore_ms_avg") if suite_eng else None,
        "host_ram_pressure_count": suite_eng.get("host_ram_pressure_count") if suite_eng else None,
        "turns": turns_out,
        "streams": turns_out[-1]["streams"],
        "swap_before_mib": round(suite_swap_before, 1) if suite_swap_before is not None else None,
        "swap_after_mib": round(suite_swap_after, 1) if suite_swap_after is not None else None,
        "swap_delta_mib": swap_delta(suite_swap_before, suite_swap_after),
        "engine": suite_eng,
    }


# ---------------------------------------------------------------------------
# Suite 4: 10 Judge-Free Objective Quality Probes
# ---------------------------------------------------------------------------


def extract_json_object_strict(text: str) -> tuple[Any, str | None]:
    """Strictly parse raw JSON text without markdown code fences."""
    s = strip_thinking(text).strip()
    if "```" in s:
        return None, "contains markdown code fence"
    try:
        return json.loads(s), None
    except json.JSONDecodeError as exc:
        return None, f"json decode error: {exc}"


def extract_json_relaxed(text: str) -> tuple[Any, str | None]:
    """Parse JSON from raw text or a fenced ```json ... ``` block."""
    s = strip_thinking(text).strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", s, flags=re.DOTALL | re.IGNORECASE)
    cand = m.group(1).strip() if m else s
    try:
        return json.loads(cand), None
    except json.JSONDecodeError:
        # Try first balanced {...} or [...] slice as fallback
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            i = cand.find(open_ch)
            j = cand.rfind(close_ch)
            if i != -1 and j > i:
                try:
                    return json.loads(cand[i : j + 1]), None
                except json.JSONDecodeError:
                    pass
        return None, "could not parse JSON payload"


def extract_python_code(text: str) -> str:
    s = strip_thinking(text).strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return s


_FINAL_ANSWER_RE = re.compile(
    r"FINAL_ANSWER\s*:\s*[*`'\"]*\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
# Match standalone numeric literals while excluding hyphenated identifiers like AMBER-19 / BASALT-73.
_STANDALONE_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_-])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_-])"
)


def extract_final_number(text: str) -> float | None:
    """Extract number following FINAL_ANSWER: (or last standalone number if tag missing)."""
    s = strip_thinking(text).strip()
    m = _FINAL_ANSWER_RE.search(s)
    if m:
        return float(m.group(1).replace(",", ""))
    nums = _STANDALONE_NUMBER_RE.findall(s)
    return float(nums[-1].replace(",", "")) if nums else None


def run_isolated_python_code(code: str, assert_block: str, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Execute model-generated Python function in isolated `python -I` subprocess."""
    script = code + "\n\n" + assert_block + "\n"
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, f"execution timed out after {timeout_s}s"
    except OSError as exc:
        return False, f"subprocess error: {exc}"
    if r.returncode == 0:
        return True, "assertions passed"
    err = (r.stderr or r.stdout or "").strip().splitlines()
    tail = err[-1] if err else f"exit code {r.returncode}"
    return False, tail[:200]


def grade_q01_json_object(resp: dict[str, Any]) -> tuple[bool, str]:
    obj, err = extract_json_object_strict(resp["final_text"])
    if err or not isinstance(obj, dict):
        return False, err or "expected JSON object"
    expected_keys = {"service", "port", "tls", "replicas", "tags"}
    if set(obj.keys()) != expected_keys:
        return False, f"keys mismatch: got {sorted(obj.keys())}"
    if not isinstance(obj["service"], str) or not obj["service"].strip():
        return False, "service must be non-empty string"
    if not isinstance(obj["port"], int) or isinstance(obj["port"], bool) or not (1024 <= obj["port"] <= 65535):
        return False, f"invalid port: {obj['port']!r}"
    if not isinstance(obj["tls"], bool):
        return False, f"tls must be bool: {obj['tls']!r}"
    if not isinstance(obj["replicas"], int) or isinstance(obj["replicas"], bool) or not (1 <= obj["replicas"] <= 16):
        return False, f"invalid replicas: {obj['replicas']!r}"
    tags = obj["tags"]
    if not isinstance(tags, list) or len(tags) != 3 or not all(isinstance(t, str) and t.strip() for t in tags):
        return False, f"tags must be 3 non-empty strings: {tags!r}"
    return True, "strict schema valid"


def grade_q02_json_array(resp: dict[str, Any]) -> tuple[bool, str]:
    arr, err = extract_json_relaxed(resp["final_text"])
    if err or not isinstance(arr, list):
        return False, err or "expected JSON array"
    want = [
        {"id": "BUG-104", "priority": 1, "owner": "Lin"},
        {"id": "BUG-209", "priority": 2, "owner": "Maya"},
        {"id": "BUG-315", "priority": 3, "owner": "Omar"},
        {"id": "BUG-402", "priority": 4, "owner": "Zoe"},
    ]
    if len(arr) != len(want):
        return False, f"expected {len(want)} items, got {len(arr)}"
    for idx, (got, exp) in enumerate(zip(arr, want)):
        if not isinstance(got, dict) or set(got.keys()) != set(exp.keys()):
            return False, f"item {idx} keys mismatch: {got!r}"
        if (
            got["id"] != exp["id"]
            or got["owner"] != exp["owner"]
            or got["priority"] != exp["priority"]
            or isinstance(got["priority"], bool)
        ):
            return False, f"item {idx} mismatch: got {got!r}, want {exp!r}"
    return True, "exact sorted array matched"


def grade_q03_tool_call(resp: dict[str, Any]) -> tuple[bool, str]:
    def _check_args(args: Any) -> tuple[bool, str]:
        if not isinstance(args, dict):
            return False, "tool args not a dict"
        if args.get("cluster") != "m4-prod-01":
            return False, f"cluster={args.get('cluster')!r}"
        wm = args.get("window_minutes")
        if not isinstance(wm, int) or isinstance(wm, bool) or wm != 15:
            return False, f"window_minutes={wm!r}"
        inc = args.get("include_swap")
        if inc is not True:
            return False, f"include_swap={inc!r}"
        return True, "valid arguments"

    tcs = resp.get("tool_calls") or []
    if tcs:
        for tc in tcs:
            fn = tc.get("function") or {}
            if fn.get("name") == "query_cluster_metrics":
                raw_args = fn.get("arguments", "")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError as exc:
                    return False, f"tool_calls invalid JSON args: {exc}"
                ok, msg = _check_args(parsed)
                return ok, f"tool_calls: {msg}"
        return False, f"tool_calls missing query_cluster_metrics: {[t.get('function', {}).get('name') for t in tcs]}"

    # Graceful fallback if server omitted OpenAI tool_calls delta
    obj, err = extract_json_relaxed(resp["final_text"])
    if not err and isinstance(obj, dict):
        name = obj.get("name") or (obj.get("function") or {}).get("name")
        args = obj.get("arguments") or (obj.get("function") or {}).get("arguments") or obj
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = None
        if name in (None, "query_cluster_metrics"):
            ok, msg = _check_args(args)
            if ok:
                return True, f"content_fallback: {msg}"
    return False, "no valid tool_calls or fallback JSON matching query_cluster_metrics"


def grade_q04_multi_needle(resp: dict[str, Any]) -> tuple[bool, str]:
    obj, err = extract_json_relaxed(resp["final_text"])
    if err or not isinstance(obj, dict):
        return False, err or "expected JSON object"
    want = {"alpha": "AMBER-19", "beta": "QUARTZ-42", "gamma": "BASALT-73"}
    norm = {str(k).lower(): str(v).strip() for k, v in obj.items()}
    for k, v in want.items():
        if norm.get(k) != v:
            return False, f"{k}: got {norm.get(k)!r}, want {v!r}"
    return True, "all 3 depth needles exact"


def grade_exact_number(resp: dict[str, Any], expected: float) -> tuple[bool, str]:
    got = extract_final_number(resp["final_text"])
    if got is None:
        return False, "no numeric answer found"
    if abs(got - expected) < 1e-6:
        return True, f"exact match ({got:g})"
    return False, f"got {got:g}, want {expected:g}"


MERGE_INTERVALS_ASSERTS = """
assert merge_intervals([]) == []
assert merge_intervals([[1, 3]]) == [[1, 3]]
assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
assert merge_intervals([[6, 8], [1, 9], [2, 4], [4, 7]]) == [[1, 9]]
assert merge_intervals([[-10, -5], [-6, -1], [0, 2]]) == [[-10, -1], [0, 2]]
"""

MAX_SLIDING_WINDOW_ASSERTS = """
assert max_sliding_window([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
assert max_sliding_window([1], 1) == [1]
assert max_sliding_window([9, 11], 2) == [11]
assert max_sliding_window([4, -2], 2) == [4]
assert max_sliding_window([7, 2, 4], 2) == [7, 4]
assert max_sliding_window([], 3) == []
big = list(range(15000, 0, -1))
out = max_sliding_window(big, 100)
assert len(out) == 14901 and out[0] == 15000 and out[-1] == 100
"""


def run_suite_quality(
    base_url: str,
    model: str,
    api_key: str | None,
    log_cursor: EngineLogCursor,
    timeout_s: float,
    longctx_tokens: int = DEFAULT_QUALITY_LONGCTX_TOKENS,
) -> dict[str, Any]:
    off = log_cursor.mark()
    swap_before = get_swap_used_mib()

    # Shared ~8K deterministic report for probes q04..q06 (reuses KV cache across q05 & q06!)
    report_doc = build_deterministic_corpus(
        longctx_tokens,
        [
            (0.10, "SECTION_ALPHA_LEDGER: ALPHA_CODE = \"AMBER-19\", ALPHA_BUDGET_MIB = 4280."),
            (0.50, "SECTION_BETA_LEDGER: BETA_CODE = \"QUARTZ-42\", BETA_BUDGET_MIB = 3150."),
            (0.90, "SECTION_GAMMA_LEDGER: GAMMA_CODE = \"BASALT-73\", GAMMA_BUDGET_MIB = 1870."),
        ],
        header="QUARTERLY CAPACITY & LEDGER REPORT\n",
    )
    report_sys = {
        "role": "system",
        "content": "You are an exact financial/systems auditor. Answer strictly from the report.\n\n" + report_doc,
    }

    tool_schema = [
        {
            "type": "function",
            "function": {
                "name": "query_cluster_metrics",
                "description": "Query live memory and throughput telemetry for a cluster.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cluster": {"type": "string", "description": "Cluster identifier"},
                        "window_minutes": {"type": "integer", "description": "Lookback window in minutes"},
                        "include_swap": {"type": "boolean", "description": "Whether to include swap metrics"},
                    },
                    "required": ["cluster", "window_minutes", "include_swap"],
                },
            },
        }
    ]

    probes_spec: list[dict[str, Any]] = [
        {
            "id": "q01_json_object",
            "category": "json_tool",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": "Output ONLY valid raw JSON with no markdown fences and no extra prose."},
                {
                    "role": "user",
                    "content": (
                        "Return a JSON object with exact keys: "
                        "\"service\" (string \"polystrata-edge\"), \"port\" (integer 8443), "
                        "\"tls\" (boolean true), \"replicas\" (integer 4), "
                        "\"tags\" (array of exactly 3 strings: [\"metal\", \"m4\", \"moe\"])."
                    ),
                },
            ],
            "grader": grade_q01_json_object,
        },
        {
            "id": "q02_json_array_extract",
            "category": "json_tool",
            "max_tokens": 200,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": "Output ONLY valid JSON with no explanation."},
                {
                    "role": "user",
                    "content": (
                        "Extract all tickets below into a JSON array sorted ascending by numeric priority, "
                        "each object having exact keys \"id\", \"priority\" (integer), and \"owner\":\n"
                        "- Ticket BUG-315 assigned to Omar (priority 3)\n"
                        "- Ticket BUG-104 owned by Lin, priority 1\n"
                        "- Ticket BUG-402: Zoe handles it at priority 4\n"
                        "- Ticket BUG-209 (priority 2) belongs to Maya"
                    ),
                },
            ],
            "grader": grade_q02_json_array,
        },
        {
            "id": "q03_tool_call",
            "category": "json_tool",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "tools": tool_schema,
            "tool_choice": "auto",
            "messages": [
                {"role": "system", "content": "Use the provided tool when asked to inspect cluster metrics."},
                {
                    "role": "user",
                    "content": (
                        "Fetch live metrics for cluster \"m4-prod-01\" over a 15-minute window "
                        "with swap metrics enabled."
                    ),
                },
            ],
            "grader": grade_q03_tool_call,
        },
        {
            "id": "q04_longctx_multi_needle",
            "category": "longctx_needle",
            "max_tokens": 96,
            "reasoning_effort": "none",
            "messages": [
                report_sys,
                {
                    "role": "user",
                    "content": (
                        "Extract ALPHA_CODE, BETA_CODE, and GAMMA_CODE from the report and reply ONLY with "
                        "a JSON object having keys \"alpha\", \"beta\", \"gamma\"."
                    ),
                },
            ],
            "grader": grade_q04_multi_needle,
        },
        {
            "id": "q05_longctx_sum",
            "category": "longctx_needle",
            "max_tokens": 192,
            "reasoning_effort": "none",
            "messages": [
                report_sys,
                {
                    "role": "user",
                    "content": (
                        "Find ALPHA_BUDGET_MIB, BETA_BUDGET_MIB, and GAMMA_BUDGET_MIB in the report and "
                        "compute their exact sum (ALPHA_BUDGET_MIB + BETA_BUDGET_MIB + GAMMA_BUDGET_MIB). "
                        "End your response with `FINAL_ANSWER: <integer>`."
                    ),
                },
            ],
            "grader": lambda r: grade_exact_number(r, 9300.0),
        },
        {
            "id": "q06_longctx_diff",
            "category": "longctx_needle",
            "max_tokens": 192,
            "reasoning_effort": "none",
            "messages": [
                report_sys,
                {
                    "role": "user",
                    "content": (
                        "Find ALPHA_BUDGET_MIB and GAMMA_BUDGET_MIB in the report and compute "
                        "ALPHA_BUDGET_MIB - GAMMA_BUDGET_MIB. End your response with `FINAL_ANSWER: <integer>`."
                    ),
                },
            ],
            "grader": lambda r: grade_exact_number(r, 2410.0),
        },
        {
            "id": "q07_code_merge_intervals",
            "category": "code_logic",
            "max_tokens": 256,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": "You are a precise Python 3 engineer. Output ONLY a single ```python ... ``` code block."},
                {
                    "role": "user",
                    "content": (
                        "Implement `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` in Python 3 "
                        "using only the standard library. Merge all overlapping or touching intervals and return them "
                        "sorted ascending by start."
                    ),
                },
            ],
            "grader": lambda r: run_isolated_python_code(extract_python_code(r["final_text"]), MERGE_INTERVALS_ASSERTS),
        },
        {
            "id": "q08_code_max_sliding_window",
            "category": "code_logic",
            "max_tokens": 280,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": "You are a precise Python 3 engineer. Output ONLY a single ```python ... ``` code block."},
                {
                    "role": "user",
                    "content": (
                        "Implement `def max_sliding_window(nums: list[int], k: int) -> list[int]:` in O(n) time "
                        "using `collections.deque` in Python 3. Return `[]` if `nums` is empty or `k <= 0`."
                    ),
                },
            ],
            "grader": lambda r: run_isolated_python_code(extract_python_code(r["final_text"]), MAX_SLIDING_WINDOW_ASSERTS),
        },
        {
            "id": "q09_logic_latency_math",
            "category": "code_logic",
            "max_tokens": 320,
            "reasoning_effort": "low",
            "messages": [
                {"role": "system", "content": "Solve concisely in at most 4 short steps and end with `FINAL_ANSWER: <integer>`."},
                {
                    "role": "user",
                    "content": (
                        "A GPU processes 40 MoE layers per token. Each layer routes to 8 experts: 5 hit VRAM at "
                        "0.04 ms each, and 3 miss to CPU at 0.20 ms each. Non-MoE dense work takes 6.0 ms total per "
                        "token. Because GPU hits and CPU misses overlap per layer, each layer's MoE latency is "
                        "max(VRAM_time, CPU_time). What is the exact total latency per token in milliseconds? "
                        "End with `FINAL_ANSWER: <integer>`."
                    ),
                },
            ],
            "grader": lambda r: grade_exact_number(r, 30.0),
        },
        {
            "id": "q10_logic_deduction",
            "category": "code_logic",
            "max_tokens": 320,
            "reasoning_effort": "low",
            "messages": [
                {"role": "system", "content": "Solve concisely in at most 4 short steps and end with `FINAL_ANSWER: <integer>`."},
                {
                    "role": "user",
                    "content": (
                        "Five servers A, B, C, D, E have distinct integer IDs from {1, 2, 3, 4, 5}. "
                        "Clues: (1) A + B = 8; (2) C = 2 * D; (3) E < D; (4) A > B. "
                        "What is the exact integer ID of server A? End with `FINAL_ANSWER: <integer>`."
                    ),
                },
            ],
            "grader": lambda r: grade_exact_number(r, 5.0),
        },
    ]

    probes_out: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = {}
    for spec in probes_spec:
        r = stream_chat_completion(
            base_url,
            model,
            spec["messages"],
            max_tokens=spec["max_tokens"],
            reasoning_effort=spec.get("reasoning_effort"),
            tools=spec.get("tools"),
            tool_choice=spec.get("tool_choice"),
            api_key=api_key,
            timeout_s=timeout_s,
        )
        ok, reason = spec["grader"](r)
        cat = spec["category"]
        bucket = by_category.setdefault(cat, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if ok:
            bucket["passed"] += 1
        probes_out.append({
            "id": spec["id"],
            "category": cat,
            "passed": bool(ok),
            "reason": reason,
            "wall_s": r["wall_s"],
            "ttft_ms": r["ttft_ms"],
            "completion_tokens": r["completion_tokens"],
            "preview": (r["final_text"] or json.dumps(r["tool_calls"]))[:140],
        })

    passed = sum(1 for p in probes_out if p["passed"])
    total = len(probes_out)
    swap_after = get_swap_used_mib()
    eng = log_cursor.read_since(off)
    return {
        "passed": passed,
        "total": total,
        "pass_rate_pct": round(100.0 * passed / total, 1) if total else 0.0,
        "by_category": by_category,
        "probes": probes_out,
        "swap_before_mib": round(swap_before, 1) if swap_before is not None else None,
        "swap_after_mib": round(swap_after, 1) if swap_after is not None else None,
        "swap_delta_mib": swap_delta(swap_before, swap_after),
        "engine": eng,
    }


# ---------------------------------------------------------------------------
# Managed PolyStrata server lifecycle
# ---------------------------------------------------------------------------


def parse_env_pairs(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item or item.startswith("="):
            raise ValueError(f"Invalid --env entry {item!r} (expected KEY=VALUE)")
        k, v = item.split("=", 1)
        out[k] = v
    return out


class ManagedServer:
    """Starts terminal/serve/server.py for managed benchmark runs and tears it down cleanly."""

    def __init__(
        self,
        *,
        exe: str,
        model_path: str,
        preset: str,
        host: str = "127.0.0.1",
        port: int = 18089,
        tokenizer_dir: str | None = None,
        expert_profile: str | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        terminal_dir: str | None = None,
        python_exe: str | None = None,
        startup_timeout_s: float = 240.0,
        allow_concurrent_proc: bool = False,
        trace_events: bool = False,
    ) -> None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
        self.exe = str(Path(exe).resolve())
        self.model_path = str(Path(model_path).resolve())
        self.preset = preset
        self.host = host
        self.port = port
        self.tokenizer_dir = str(Path(tokenizer_dir).resolve()) if tokenizer_dir else None
        self.expert_profile = str(Path(expert_profile).resolve()) if expert_profile else None
        self.extra_args = list(extra_args or [])
        self.extra_env = dict(extra_env or {})
        self.trace_events = bool(trace_events)
        if self.trace_events:
            self.extra_env["STRATA_TRACE_EVENTS"] = "1"
        self.terminal_dir = str(Path(terminal_dir).resolve()) if terminal_dir else str(REPO_ROOT / "terminal")
        self.python_exe = python_exe or sys.executable
        self.startup_timeout_s = startup_timeout_s
        self.allow_concurrent_proc = allow_concurrent_proc
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.engine_log_path: Path | None = None
        self.server_log_path: Path | None = None
        self._srv_log_fh: Any = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def build_config(self, tmp_dir: Path) -> tuple[Path, dict[str, Any], dict[str, str]]:
        spec = PRESETS[self.preset]
        env = os.environ.copy()
        env.update(spec["env"])
        env.update(self.extra_env)

        args = ["--model", self.model_path] + list(spec["args"])
        draft_vocab = spec.get("draft_vocab")
        has_draft_vocab_arg = any(
            a in ("--draft-vocab-file", "--draft-vocab")
            or a.startswith("--draft-vocab-file=")
            or a.startswith("--draft-vocab=")
            for a in self.extra_args
        )
        has_draft_vocab_env = bool(
            (env.get("STRATA_POLY_DF2_VOCAB") or "").strip()
            or (env.get("STRATA_QWEN4_DRAFT_VOCAB_FILE") or "").strip()
        )
        if draft_vocab and not has_draft_vocab_arg and not has_draft_vocab_env:
            dv_path = Path(draft_vocab)
            if not dv_path.is_absolute():
                dv_path = Path(self.terminal_dir) / dv_path
            if dv_path.is_file():
                args += ["--draft-vocab-file", str(dv_path)]
        if self.expert_profile:
            prof_copy = tmp_dir / "expert-profile.txt"
            shutil.copy2(self.expert_profile, prof_copy)
            args += ["--expert-profile", str(prof_copy)]
        args += self.extra_args

        self.engine_log_path = tmp_dir / "engine.log"
        self.server_log_path = tmp_dir / "server.log"
        cfg: dict[str, Any] = {
            "exe": self.exe,
            "args": args,
            "cwd": self.terminal_dir,
            "model_name": f"m4-quick-{self.preset}",
            "display_name": f"M4 Quick Bench ({self.preset})",
            "parallel": spec["parallel"],
            "log": str(self.engine_log_path),
            "lib_dirs": [],
            "port": self.port,
            "backend": "metal",
            "open_browser": False,
        }
        for k, v in (spec.get("server_config") or {}).items():
            cfg[k] = v
        if self.tokenizer_dir:
            cfg["tokenizer"] = self.tokenizer_dir
        cfg_path = tmp_dir / "serve_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        return cfg_path, cfg, env

    def __enter__(self) -> ManagedServer:
        assert_no_competing_processes(self.allow_concurrent_proc)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="polystrata-m4-quick-")
        tmp_path = Path(self._tmpdir.name)
        cfg_path, _, env = self.build_config(tmp_path)
        assert self.server_log_path is not None
        self._srv_log_fh = self.server_log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                self.python_exe, "-m", "serve.server",
                "--engine", "strata",
                "--config", str(cfg_path),
                "--host", self.host,
                "--port", str(self.port),
            ],
            cwd=self.terminal_dir,
            env=env,
            stdout=self._srv_log_fh,
            stderr=subprocess.STDOUT,
        )
        try:
            self._wait_ready()
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def _wait_ready(self) -> None:
        assert self.proc is not None
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = ""
                if self.server_log_path and self.server_log_path.exists():
                    tail = self.server_log_path.read_text(errors="replace")[-1000:]
                raise RuntimeError(f"Managed server exited early (rc={self.proc.returncode}):\n{tail}")
            try:
                discover_model(self.base_url, timeout_s=2.0)
                return
            except Exception:
                time.sleep(0.5)
        raise TimeoutError(f"Managed server did not become ready within {self.startup_timeout_s}s")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
            self.proc = None
        if self._srv_log_fh is not None:
            try:
                self._srv_log_fh.close()
            except OSError:
                pass
            self._srv_log_fh = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


# ---------------------------------------------------------------------------
# Summary aggregation & Baseline Diff
# ---------------------------------------------------------------------------


def build_headline(report: dict[str, Any]) -> dict[str, Any]:
    suites = report.get("suites") or {}
    h: dict[str, Any] = {}
    if "single" in suites:
        h["single_avg_decode_tps"] = suites["single"].get("avg_decode_tps")
        h["single_avg_ttft_ms"] = suites["single"].get("avg_ttft_ms")
    if "longctx" in suites:
        h["longctx_cold_ttft_ms"] = (suites["longctx"].get("turn1_cold") or {}).get("ttft_ms")
        h["longctx_warm_ttft_ms"] = (suites["longctx"].get("turn2_warm") or {}).get("ttft_ms")
        h["longctx_warm_decode_tps"] = (suites["longctx"].get("turn2_warm") or {}).get("stream_decode_tps")
        h["longctx_needle_pass"] = suites["longctx"].get("needle_pass")
    if "concurrent" in suites:
        cc = suites["concurrent"]
        mean_agg = cc.get("mean_agg_tps", cc.get("aggregate_wall_tps"))
        h["concurrent_mean_agg_tps"] = mean_agg
        h["concurrent_final_turn_agg_tps"] = cc.get("final_turn_agg_tps")
        h["concurrent_agg_decode_tps"] = cc.get("agg_decode_tps")
        h["concurrent_agg_wall_tps"] = mean_agg
        h["concurrent_per_stream_tps"] = cc.get("per_stream_decode_tps_avg")
        h["concurrent_avg_ttft_ms"] = cc.get("avg_ttft_ms")
        h["concurrent_ttft_drift_ratio"] = cc.get("ttft_drift_ratio")
        h["concurrent_swap_drift_mib"] = cc.get("swap_drift_mib")
        h["concurrent_cow_isolation_pass"] = cc.get("cow_isolation_pass")
    if "quality" in suites:
        h["quality_passed"] = suites["quality"].get("passed")
        h["quality_total"] = suites["quality"].get("total")
    h["swap_delta_mib"] = (report.get("system") or {}).get("swap_delta_mib")
    return h


# (key, display label, unit, direction: "higher"|"lower"|"bool"|"higher_abs"|"lower_abs", regression_gating: bool)
DIFF_METRICS: list[tuple[str, str, str, str, bool]] = [
    ("single_avg_decode_tps", "Single avg decode", "tok/s", "higher", True),
    ("single_avg_ttft_ms", "Single avg TTFT", "ms", "lower", False),
    ("longctx_cold_ttft_ms", "LongCtx cold TTFT", "ms", "lower", False),
    ("longctx_warm_ttft_ms", "LongCtx warm TTFT", "ms", "lower", False),
    ("longctx_warm_decode_tps", "LongCtx warm decode", "tok/s", "higher", True),
    ("longctx_needle_pass", "LongCtx needle recall", "", "bool", True),
    ("concurrent_mean_agg_tps", "Concurrent mean agg", "tok/s", "higher", True),
    ("concurrent_final_turn_agg_tps", "Concurrent final-turn agg", "tok/s", "higher", True),
    ("concurrent_agg_decode_tps", "Concurrent agg decode", "tok/s", "higher", True),
    ("concurrent_per_stream_tps", "Concurrent per-stream", "tok/s", "higher", True),
    ("concurrent_ttft_drift_ratio", "Concurrent TTFT drift", "x", "lower", False),
    ("concurrent_swap_drift_mib", "Concurrent swap drift", "MiB", "lower_abs", False),
    ("concurrent_cow_isolation_pass", "Concurrent CoW isolation", "", "bool", True),
    ("quality_passed", "Quality probes passed", "/10", "higher_abs", True),
    ("swap_delta_mib", "Swap delta", "MiB", "lower_abs", False),
]


def compare_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    regression_pct: float = 5.0,
) -> dict[str, Any]:
    """Compare current report against baseline JSON and classify each metric."""
    bh = dict(baseline.get("headline") or build_headline(baseline))
    ch = dict(current.get("headline") or build_headline(current))
    for hd in (bh, ch):
        if "concurrent_mean_agg_tps" not in hd and "concurrent_agg_wall_tps" in hd:
            hd["concurrent_mean_agg_tps"] = hd["concurrent_agg_wall_tps"]
    rows: list[dict[str, Any]] = []
    regressions: list[str] = []

    for key, label, unit, direction, gating in DIFF_METRICS:
        bv = bh.get(key)
        cv = ch.get(key)
        if bv is None and cv is None:
            continue
        status = "SAME"
        delta_str = "n/a"
        delta_pct: float | None = None

        if direction == "bool":
            b_str = "PASS" if bv else ("FAIL" if bv is False else "n/a")
            c_str = "PASS" if cv else ("FAIL" if cv is False else "n/a")
            if bv is not None and cv is not None:
                if bv == cv:
                    status, delta_str = "SAME", "0"
                elif cv and not bv:
                    status, delta_str = "IMPROVED", "FAIL->PASS"
                else:
                    status, delta_str = "REGRESSED", "PASS->FAIL"
                    if gating:
                        regressions.append(f"{label}: PASS -> FAIL")
        elif direction == "higher_abs":
            b_str = f"{bv}{unit}" if bv is not None else "n/a"
            c_str = f"{cv}{unit}" if cv is not None else "n/a"
            if bv is not None and cv is not None:
                diff = cv - bv
                delta_str = f"{diff:+d}"
                if diff > 0:
                    status = "IMPROVED"
                elif diff < 0:
                    status = "REGRESSED"
                    if gating:
                        regressions.append(f"{label}: {bv} -> {cv} ({diff:+d})")
        elif direction == "lower_abs":
            b_str = f"{bv:+.1f} {unit}" if bv is not None else "n/a"
            c_str = f"{cv:+.1f} {unit}" if cv is not None else "n/a"
            if bv is not None and cv is not None:
                diff = cv - bv
                delta_str = f"{diff:+.1f} {unit}"
                if diff <= -64.0:
                    status = "IMPROVED"
                elif diff >= 64.0:
                    status = "REGRESSED"
        else:
            fmt = "{:.2f}{}" if unit == "x" else "{:.2f} {}"
            b_str = fmt.format(bv, unit).strip() if bv is not None else "n/a"
            c_str = fmt.format(cv, unit).strip() if cv is not None else "n/a"
            if bv is not None and cv is not None and bv > 0:
                delta_pct = (cv - bv) / bv * 100.0
                delta_str = f"{delta_pct:+.1f}%"
                if direction == "higher":
                    if delta_pct > regression_pct:
                        status = "IMPROVED"
                    elif delta_pct < -regression_pct:
                        status = "REGRESSED"
                        if gating:
                            regressions.append(f"{label}: {bv:.2f} -> {cv:.2f} ({delta_pct:+.1f}%)")
                elif direction == "lower":
                    if delta_pct < -regression_pct:
                        status = "IMPROVED"
                    elif delta_pct > regression_pct:
                        status = "REGRESSED"
                        if gating:
                            regressions.append(f"{label}: {bv:.2f} -> {cv:.2f} ({delta_pct:+.1f}%)")

        rows.append({
            "key": key,
            "label": label,
            "baseline": b_str,
            "current": c_str,
            "delta": delta_str,
            "delta_pct": round(delta_pct, 2) if delta_pct is not None else None,
            "status": status,
        })

    return {
        "regression_pct": regression_pct,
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

    lines = [
        f"### Baseline Diff (threshold: +/-{diff['regression_pct']:.1f}%)",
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
    lines = [
        f"=== M4 Quick Benchmark Summary (git={report.get('git_sha') or 'unknown'}, mode={report.get('mode')}) ===",
        f"Endpoint: {report.get('url')}  Model: {report.get('model')}  Wall: {report['system']['total_wall_s']}s",
    ]
    sw_b = report["system"].get("swap_before_mib")
    sw_a = report["system"].get("swap_after_mib")
    sw_d = report["system"].get("swap_delta_mib")
    if sw_b is not None and sw_a is not None:
        lines.append(f"Swap: {sw_b:.1f} -> {sw_a:.1f} MiB ({sw_d:+.1f} MiB)")
    eng = report.get("engine") or {}
    if eng.get("vram_experts") is not None:
        lines.append(
            f"Engine: VRAM experts {eng['vram_experts']}/{eng.get('total_experts')} ({eng.get('vram_gib')} GiB) | "
            f"pressure={eng.get('host_ram_pressure_count', 0)} | ovf={eng.get('ovf_count', 0)} | "
            f"CoW restores={eng.get('cow_restore_count', 0)}"
        )

    suites = report.get("suites") or {}
    if "single" in suites:
        s = suites["single"]
        lines.append(
            f"[single]     avg_decode={s['avg_decode_tps']} tok/s | avg_ttft={s['avg_ttft_ms']} ms | "
            f"swap={s.get('swap_delta_mib')}"
        )
    if "longctx" in suites:
        lc = suites["longctx"]
        lines.append(
            f"[longctx]    cold_ttft={lc['turn1_cold']['ttft_ms']} ms | warm_ttft={lc['turn2_warm']['ttft_ms']} ms | "
            f"warm_decode={lc['turn2_warm']['stream_decode_tps']} tok/s | "
            f"needle={'PASS' if lc['needle_pass'] else 'FAIL'}"
        )
    if "concurrent" in suites:
        cc = suites["concurrent"]
        mean_agg = cc.get("mean_agg_tps", cc.get("aggregate_wall_tps"))
        final_agg = cc.get("final_turn_agg_tps")
        agg_dec = cc.get("agg_decode_tps")
        drift = cc.get("ttft_drift_ratio")
        sw_drift = cc.get("swap_drift_mib")
        drift_str = f"{drift:.2f}x" if drift is not None else "n/a"
        sw_drift_str = f"{sw_drift:+.1f} MiB" if sw_drift is not None else "n/a"
        n_turns = cc.get("concurrent_turns") or len(cc.get("turns") or []) or 1
        lines.append(
            f"[concurrent] turns={n_turns} | mean_agg={mean_agg} tok/s | final_agg={final_agg} tok/s | "
            f"agg_decode={agg_dec} tok/s | per_stream={cc['per_stream_decode_tps_avg']} tok/s | "
            f"ttft_drift={drift_str} | swap_drift={sw_drift_str} | "
            f"CoW_isolation={'PASS' if cc['cow_isolation_pass'] else 'FAIL'}"
        )
        turn_list = cc.get("turns") or []
        if turn_list:
            segs = []
            for t in turn_list:
                sw_t = f"{t['swap_mib']:.1f}MiB" if t.get("swap_mib") is not None else "n/a"
                dec_t = f", dec={t['agg_decode_tps']}" if t.get("agg_decode_tps") is not None else ""
                segs.append(
                    f"T{t['turn']}({t['agg_tps']} tok/s{dec_t}, ps={t['per_stream_tps']}, ttft={t['ttft_ms']}ms, swap={sw_t})"
                )
            extra_eng = ""
            if cc.get("cow_restore_ms_avg") is not None or cc.get("host_ram_pressure_count") is not None:
                cow_s = f"{cc['cow_restore_ms_avg']:.1f}ms" if cc.get("cow_restore_ms_avg") is not None else "n/a"
                extra_eng = f" | cow_avg={cow_s} pressure={cc.get('host_ram_pressure_count', 0)}"
            lines.append("             trajectory: " + " -> ".join(segs) + extra_eng)
    if "quality" in suites:
        q = suites["quality"]
        failed = [p["id"] for p in q["probes"] if not p["passed"]]
        tail = f" (failed: {', '.join(failed)})" if failed else ""
        lines.append(f"[quality]    {q['passed']}/{q['total']} ({q['pass_rate_pct']}%){tail}")
    tr = report.get("trace")
    if (
        isinstance(tr, dict)
        and not tr.get("fallback_only")
        and (int(tr.get("decode_window_count") or 0) + int(tr.get("prefill_chunk_count") or 0)) > 0
    ):
        hit_s = f"{tr['gpu_hit_pct']:.2f}%" if tr.get("gpu_hit_pct") is not None else "n/a"
        cpu_pct_s = f" ({tr['cpu_share_pct']:.1f}%)" if tr.get("cpu_share_pct") is not None else ""
        rw_pct_s = f" ({tr['route_wait_share_pct']:.1f}%)" if tr.get("route_wait_share_pct") is not None else ""
        p50_s = f"{tr['window_tps_p50']:.2f}" if tr.get("window_tps_p50") is not None else "n/a"
        p10_s = f"{tr['window_tps_p10']:.2f}" if tr.get("window_tps_p10") is not None else "n/a"
        max_w_s = f"{tr['max_window_dur_ms']:.1f}ms" if tr.get("max_window_dur_ms") is not None else "n/a"
        stalls = int(tr.get("stall_window_count") or 0)
        stall_ms = float(tr.get("stall_ms_total") or 0.0)
        stall_s = f"{stalls} ({stall_ms:.0f}ms)" if stalls > 0 else "0"
        lines.append(
            f"[trace]      gpu_hit={hit_s} (gpu={tr.get('gpu_experts', 0)}/cpu={tr.get('cpu_experts', 0)}) | "
            f"cpu_ms={float(tr.get('cpu_ms') or 0.0):.1f}{cpu_pct_s} | "
            f"route_wait_ms={float(tr.get('route_wait_ms') or 0.0):.1f}{rw_pct_s} | "
            f"win_tps p50={p50_s}/p10={p10_s} | max_win_ms={max_w_s} | stalls>=1.5s={stall_s}"
        )
        for sname in ALL_SUITES:
            sdata = suites.get(sname)
            strace = sdata.get("trace") if isinstance(sdata, dict) else None
            if (
                isinstance(strace, dict)
                and not strace.get("fallback_only")
                and (int(strace.get("decode_window_count") or 0) + int(strace.get("prefill_chunk_count") or 0)) > 0
            ):
                sh = f"{strace['gpu_hit_pct']:.1f}%" if strace.get("gpu_hit_pct") is not None else "n/a"
                sp50 = f"{strace['window_tps_p50']:.1f}" if strace.get("window_tps_p50") is not None else "n/a"
                sp10 = f"{strace['window_tps_p10']:.1f}" if strace.get("window_tps_p10") is not None else "n/a"
                smax = f"{strace['max_window_dur_ms']:.0f}ms" if strace.get("max_window_dur_ms") is not None else "n/a"
                s_extra = ""
                if int(strace.get("batch_decode_window_count") or 0) > 0:
                    s_extra += f" batch_wins={strace['batch_decode_window_count']}(slots<={strace.get('max_active_slots', 0)})"
                    if strace.get("batch_draft_accept_pct") is not None:
                        s_extra += f" bmtp={strace['batch_draft_accept_pct']:.1f}%"
                lines.append(
                    f"             {sname}: gpu_hit={sh} cpu_ms={float(strace.get('cpu_ms') or 0.0):.0f} "
                    f"rw_ms={float(strace.get('route_wait_ms') or 0.0):.0f} win_tps={sp50}/{sp10} "
                    f"max_win={smax} stalls={int(strace.get('stall_window_count') or 0)}{s_extra}"
                )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration & CLI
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


def aggregate_engine_telemetry(
    banner: dict[str, Any] | None,
    suite_results: dict[str, Any],
) -> dict[str, Any]:
    vram_experts = (banner or {}).get("vram_experts")
    total_experts = (banner or {}).get("total_experts")
    vram_gib = (banner or {}).get("vram_gib")
    pressure = 0
    ovf = 0
    cow_ms_all: list[float] = []
    serve_cnt = 0
    bdone_cnt = 0
    draft_acc = 0
    draft_tot = 0

    for res in suite_results.values():
        eng = (res or {}).get("engine") or {}
        if eng.get("vram_experts") is not None:
            vram_experts = eng["vram_experts"]
            total_experts = eng.get("total_experts")
            vram_gib = eng.get("vram_gib")
        pressure += int(eng.get("host_ram_pressure_count", 0))
        ovf += int(eng.get("ovf_count", 0))
        serve_cnt += int(eng.get("serve_lines_count", 0))
        bdone_cnt += int(eng.get("bdone_count", 0))
        draft_acc += int(eng.get("draft_accepted_total", 0))
        draft_tot += int(eng.get("draft_offered_total", 0))
        for c in eng.get("cow_restores") or []:
            cow_ms_all.append(float(c["ms"]))

    return {
        "vram_experts": vram_experts,
        "total_experts": total_experts,
        "vram_gib": vram_gib,
        "host_ram_pressure_count": pressure,
        "ovf_count": ovf,
        "cow_restore_count": len(cow_ms_all),
        "cow_restore_ms_avg": round(sum(cow_ms_all) / len(cow_ms_all), 2) if cow_ms_all else None,
        "serve_lines_count": serve_cnt,
        "bdone_count": bdone_cnt,
        "draft_accepted_total": draft_acc,
        "draft_offered_total": draft_tot,
        "draft_accept_pct": round(100.0 * draft_acc / draft_tot, 1) if draft_tot > 0 else None,
    }


def run_benchmark(
    *,
    base_url: str,
    model: str | None,
    api_key: str | None,
    engine_log: str | Path | None,
    suites: list[str],
    mode: str,
    preset: str | None = None,
    longctx_tokens: int = DEFAULT_LONGCTX_TOKENS,
    shared_prefix_tokens: int = DEFAULT_SHARED_PREFIX_TOKENS,
    concurrency: int = 2,
    concurrent_turns: int = 4,
    concurrent_turn_tokens: int = DEFAULT_CONCURRENT_TURN_TOKENS,
    quality_longctx_tokens: int = DEFAULT_QUALITY_LONGCTX_TOKENS,
    timeout_s: float = 300.0,
    trace_enabled: bool = True,
    save_trace: str | Path | None = None,
) -> dict[str, Any]:
    resolved_model = model or discover_model(base_url, api_key=api_key)
    cursor = EngineLogCursor(engine_log)
    banner = cursor.read_banner()
    t0 = time.monotonic()
    swap_before = get_swap_used_mib()
    suite_results: dict[str, Any] = {}
    prior_seen_trace_counts: dict[tuple[Any, ...], int] = {}
    all_trace_events: list[dict[str, Any]] = []
    raw_trace_by_suite: dict[str, list[dict[str, Any]]] = {}
    trace_available = False
    any_binary_trace = False

    for idx, name in enumerate(suites, start=1):
        st0 = time.monotonic()
        suite_t0_ms = int(time.time() * 1000)
        print(f"[progress] [{idx}/{len(suites)}] starting suite: {name} ...", flush=True)
        if name == "single":
            suite_results["single"] = run_suite_single(base_url, resolved_model, api_key, cursor, timeout_s)
        elif name == "longctx":
            suite_results["longctx"] = run_suite_longctx(
                base_url, resolved_model, api_key, cursor, timeout_s, target_tokens=longctx_tokens
            )
        elif name == "concurrent":
            suite_results["concurrent"] = run_suite_concurrent(
                base_url,
                resolved_model,
                api_key,
                cursor,
                timeout_s,
                shared_prefix_tokens=shared_prefix_tokens,
                concurrency=concurrency,
                concurrent_turns=concurrent_turns,
                concurrent_turn_tokens=concurrent_turn_tokens,
            )
        elif name == "quality":
            suite_results["quality"] = run_suite_quality(
                base_url,
                resolved_model,
                api_key,
                cursor,
                timeout_s,
                longctx_tokens=quality_longctx_tokens,
            )
        suite_t1_ms = int(time.time() * 1000)
        if trace_enabled:
            trace_payload = fetch_trace_window(
                base_url,
                api_key=api_key,
                since_ms=suite_t0_ms,
                until_ms=suite_t1_ms + 250,
            )
            if trace_payload is not None:
                trace_available = True
                eng_meta = trace_payload.get("engine") or {}
                bin_trace = bool(eng_meta.get("binary_trace"))
                any_binary_trace = any_binary_trace or bin_trace
                skip = dict(prior_seen_trace_counts)
                suite_events: list[dict[str, Any]] = []
                for ev in trace_payload.get("events") or []:
                    if not isinstance(ev, dict):
                        continue
                    ts = ev.get("ts_ms")
                    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(float(ts)):
                        continue
                    if float(ts) < float(suite_t0_ms) or float(ts) > float(suite_t1_ms + 250):
                        continue
                    key = _trace_event_key(ev)
                    if skip.get(key, 0) > 0:
                        skip[key] -= 1
                        continue
                    suite_events.append(ev)
                for ev in suite_events:
                    key = _trace_event_key(ev)
                    prior_seen_trace_counts[key] = prior_seen_trace_counts.get(key, 0) + 1
                suite_results[name]["trace"] = summarize_trace_events(suite_events, binary_trace=bin_trace)
                raw_trace_by_suite[name] = suite_events
                all_trace_events.extend(suite_events)
        print(f"[progress] [{idx}/{len(suites)}] finished suite: {name} ({time.monotonic() - st0:.1f}s)", flush=True)

    swap_after = get_swap_used_mib()
    total_wall_s = round(time.monotonic() - t0, 3)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": get_git_sha(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "mode": mode,
        "preset": preset,
        "url": base_url,
        "model": resolved_model,
        "suites_requested": suites,
        "system": {
            "swap_before_mib": round(swap_before, 1) if swap_before is not None else None,
            "swap_after_mib": round(swap_after, 1) if swap_after is not None else None,
            "swap_delta_mib": swap_delta(swap_before, swap_after),
            "total_wall_s": total_wall_s,
        },
        "engine": aggregate_engine_telemetry(banner, suite_results),
        "suites": suite_results,
    }
    if trace_available:
        report["trace"] = summarize_trace_events(all_trace_events, binary_trace=any_binary_trace)
    report["headline"] = build_headline(report)
    if save_trace:
        trace_path = Path(save_trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        capture = {
            "schema": "polystrata.trace.capture/v1",
            "timestamp_utc": report["timestamp_utc"],
            "url": base_url,
            "model": resolved_model,
            "summary": report.get("trace"),
            "suites": {
                sname: {
                    "summary": suite_results[sname].get("trace"),
                    "events": raw_trace_by_suite.get(sname, []),
                }
                for sname in suite_results
                if sname in raw_trace_by_suite
            },
        }
        trace_path.write_text(json.dumps(capture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="5-minute deterministic Apple M4 quick benchmark & 10-probe quality gate (stdlib only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  Attach to standing server:\n"
            "    python3 tools/bench_m4_quick.py --url http://127.0.0.1:8080 --suites all --save run.json\n"
            "  Compare against saved baseline and gate CI:\n"
            "    python3 tools/bench_m4_quick.py --url http://127.0.0.1:8080 --compare base.json --fail-on-regression\n"
            "  Managed launch with M4 P3 preset:\n"
            "    python3 tools/bench_m4_quick.py --exe build-metal/strata-poly --model-path model.gguf "
            "--preset m4-16gb-p3 --save p3.json\n"
            "  Offline diff of two saved JSON files:\n"
            "    python3 tools/bench_m4_quick.py --diff-only base.json cand.json --fail-on-regression\n"
        ),
    )

    # Attach mode
    attach = p.add_argument_group("Attach mode (already-running OpenAI-compatible server)")
    attach.add_argument("--url", help="Server base URL, e.g. http://127.0.0.1:8080")
    attach.add_argument("--api-key", default=None, help="Optional Bearer API key")
    attach.add_argument("--model", default=None, help="Model id (auto-discovered via GET /v1/models if omitted)")
    attach.add_argument("--engine-log", default=None, help="Optional PolyStrata engine log path for incremental parsing")

    # Managed mode
    mgd = p.add_argument_group("Managed launch mode (launches terminal/serve/server.py cleanly)")
    mgd.add_argument("--exe", default=None, help="Path to strata-poly binary")
    mgd.add_argument("--model-path", default=None, help="Path to GGUF model shard")
    mgd.add_argument(
        "--preset",
        default="m4-16gb-p3",
        choices=sorted(PRESETS.keys()),
        help="Managed launch flag preset (default: m4-16gb-p3)",
    )
    mgd.add_argument("--host", default="127.0.0.1", help="Bind host for managed server (default: 127.0.0.1)")
    mgd.add_argument("--port", type=int, default=18089, help="Bind port for managed server (default: 18089)")
    mgd.add_argument("--tokenizer", default=None, help="Optional tokenizer directory for managed server")
    mgd.add_argument("--expert-profile", default=None, help="Optional expert-profile.txt (copied to temp dir)")
    mgd.add_argument("--terminal-dir", default=None, help="Path to terminal/ directory (default: repo terminal/)")
    mgd.add_argument("--python-exe", default=None, help="Python executable for serve.server (default: current Python)")
    mgd.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to strata-poly (repeatable)")
    mgd.add_argument("--env", action="append", default=[], help="Extra environment variable KEY=VALUE (repeatable)")
    mgd.add_argument("--startup-timeout", type=float, default=240.0, help="Managed server startup timeout seconds")
    mgd.add_argument(
        "--allow-concurrent-proc",
        action="store_true",
        help="Allow managed launch even if another strata-poly or llama-server is running",
    )
    mgd.add_argument(
        "--trace-events",
        action="store_true",
        help="Enable opt-in engine TTRACE telemetry (sets STRATA_TRACE_EVENTS=1 in managed mode)",
    )

    # Suites & sizing
    st = p.add_argument_group("Suites & parameters")
    st.add_argument(
        "--suites",
        default="all",
        help="Suites to run: 'all' or comma-separated subset of single,longctx,concurrent,quality (default: all)",
    )
    st.add_argument(
        "--longctx-tokens",
        type=int,
        default=DEFAULT_LONGCTX_TOKENS,
        help=f"Target tokens for longctx suite (default: {DEFAULT_LONGCTX_TOKENS})",
    )
    st.add_argument(
        "--shared-prefix-tokens",
        type=int,
        default=DEFAULT_SHARED_PREFIX_TOKENS,
        help=f"Target shared prefix tokens for concurrent suite (default: {DEFAULT_SHARED_PREFIX_TOKENS})",
    )
    st.add_argument("--concurrency", type=int, default=2, help="Simultaneous streams in concurrent suite (default: 2)")
    st.add_argument(
        "--concurrent-turns",
        type=int,
        default=4,
        help="Consecutive growing-context turns per stream in concurrent suite, 1..8 (default: 4)",
    )
    st.add_argument(
        "--concurrent-turn-tokens",
        type=int,
        default=DEFAULT_CONCURRENT_TURN_TOKENS,
        help=f"Deterministic tool-output tokens appended per stream per turn in concurrent suite (default: {DEFAULT_CONCURRENT_TURN_TOKENS})",
    )
    st.add_argument(
        "--quality-longctx-tokens",
        type=int,
        default=DEFAULT_QUALITY_LONGCTX_TOKENS,
        help=f"Target tokens for quality multi-needle probes q04..q06 (default: {DEFAULT_QUALITY_LONGCTX_TOKENS})",
    )
    st.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout seconds (default: 300)")

    # Output & comparison
    out = p.add_argument_group("Reporting & baseline diff")
    out.add_argument("--save", default=None, help="Write structured JSON report to this path")
    out.add_argument("--no-trace", action="store_true", help="Skip GET /v1/trace queries after each suite")
    out.add_argument(
        "--save-trace",
        default=None,
        help="Write raw per-suite fetched /v1/trace events and summary JSON to this path",
    )
    out.add_argument("--compare", default=None, help="Baseline JSON path for side-by-side diff table")
    out.add_argument(
        "--diff-only",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        default=None,
        help="Skip live benchmark and render diff table between two saved JSON reports",
    )
    out.add_argument(
        "--regression-pct",
        type=float,
        default=5.0,
        help="Speed regression threshold percentage (default: 5.0)",
    )
    out.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 2 when quality drops, correctness fails, or speed regresses > --regression-pct",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    if args.diff_only:
        base_path, cand_path = Path(args.diff_only[0]), Path(args.diff_only[1])
        baseline = json.loads(base_path.read_text(encoding="utf-8"))
        candidate = json.loads(cand_path.read_text(encoding="utf-8"))
        diff = compare_reports(baseline, candidate, regression_pct=args.regression_pct)
        print(format_diff_table(diff, use_color=use_color))
        return 2 if (args.fail_on_regression and diff["has_regression"]) else 0

    has_attach = bool(args.url)
    has_managed = bool(args.exe or args.model_path)
    if has_attach and has_managed:
        parser.error("Choose either attach mode (--url) OR managed mode (--exe + --model-path), not both.")
    if not has_attach and not has_managed:
        parser.error("Provide --url (attach mode) or --exe + --model-path (managed mode), or --diff-only.")
    if has_managed and not (args.exe and args.model_path):
        parser.error("Managed mode requires both --exe and --model-path.")

    if not (1 <= args.concurrent_turns <= 8):
        parser.error("--concurrent-turns must be between 1 and 8.")
    if args.concurrent_turn_tokens < 64:
        parser.error("--concurrent-turn-tokens must be >= 64.")

    suites = parse_suites_arg(args.suites)
    extra_env = parse_env_pairs(args.env)

    if has_attach:
        report = run_benchmark(
            base_url=args.url,
            model=args.model,
            api_key=args.api_key,
            engine_log=args.engine_log,
            suites=suites,
            mode="attach",
            longctx_tokens=args.longctx_tokens,
            shared_prefix_tokens=args.shared_prefix_tokens,
            concurrency=args.concurrency,
            concurrent_turns=args.concurrent_turns,
            concurrent_turn_tokens=args.concurrent_turn_tokens,
            quality_longctx_tokens=args.quality_longctx_tokens,
            timeout_s=args.timeout,
            trace_enabled=not args.no_trace,
            save_trace=args.save_trace,
        )
    else:
        with ManagedServer(
            exe=args.exe,
            model_path=args.model_path,
            preset=args.preset,
            host=args.host,
            port=args.port,
            tokenizer_dir=args.tokenizer,
            expert_profile=args.expert_profile,
            extra_args=args.extra_arg,
            extra_env=extra_env,
            terminal_dir=args.terminal_dir,
            python_exe=args.python_exe,
            startup_timeout_s=args.startup_timeout,
            allow_concurrent_proc=args.allow_concurrent_proc,
            trace_events=args.trace_events,
        ) as srv:
            report = run_benchmark(
                base_url=srv.base_url,
                model=args.model,
                api_key=args.api_key,
                engine_log=srv.engine_log_path,
                suites=suites,
                mode="managed",
                preset=args.preset,
                longctx_tokens=args.longctx_tokens,
                shared_prefix_tokens=args.shared_prefix_tokens,
                concurrency=args.concurrency,
                concurrent_turns=args.concurrent_turns,
                concurrent_turn_tokens=args.concurrent_turn_tokens,
                quality_longctx_tokens=args.quality_longctx_tokens,
                timeout_s=args.timeout,
                trace_enabled=not args.no_trace,
                save_trace=args.save_trace,
            )

    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(format_report_summary(report))

    if args.compare:
        baseline = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        diff = compare_reports(baseline, report, regression_pct=args.regression_pct)
        print()
        print(format_diff_table(diff, use_color=use_color))
        if args.fail_on_regression and diff["has_regression"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
