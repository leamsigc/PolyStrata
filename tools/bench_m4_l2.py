#!/usr/bin/env python3
"""Layer 3 M4 16 GB Linger Concurrent Benchmark Launcher (15m L2-03 Smoke / Overnight Full L2-01..L2-03).

Wraps linger-benchmark's `runner/bench.py run` and `runner/bench.py grade` with:
  - Preflight checks (/v1/models HTTP 200, Docker availability, free disk >= 5 GiB, macOS Swap)
  - Atomic `benchmark/.env` backup and guaranteed restore in try/finally (including SIGINT/SIGTERM)
  - Optional `--grade` lifecycle managing `agy_judge_proxy.py` and enforcing `ungraded == 0`
  - Structured JSON `--save` and side-by-side `--compare` diff table
  - `--dry-run` mode printing exact commands & env plan without running or mutating `.env`

Pure Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "m4-l2-bench.v1"
SMOKE_CASES = ("concurrent/L2-03",)
FULL_CASES = ("concurrent/L2-01", "concurrent/L2-02", "concurrent/L2-03")
_SWAP_USED_RE = re.compile(r"used\s*=\s*(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>[KMGTP])", re.IGNORECASE)


def parse_swap_used_mib(text: str) -> Optional[float]:
    m = _SWAP_USED_RE.search(text or "")
    if not m:
        return None
    val = float(m.group("val"))
    unit = m.group("unit").upper()
    scale = {
        "K": 1.0 / 1024.0,
        "M": 1.0,
        "G": 1024.0,
        "T": 1024.0 * 1024.0,
        "P": 1024.0 * 1024.0 * 1024.0,
    }[unit]
    return round(val * scale, 2)


def read_swap_used_mib(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Optional[float]:
    if sys.platform != "darwin":
        return None
    try:
        proc = runner(["sysctl", "vm.swapusage"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return parse_swap_used_mib(proc.stdout)


def resolve_cases(mode: str, raw_cases: Optional[Sequence[str]]) -> List[str]:
    if raw_cases:
        out: List[str] = []
        for chunk in raw_cases:
            for tok in chunk.split(","):
                item = tok.strip()
                if not item:
                    continue
                if "/" not in item:
                    item = f"concurrent/{item}"
                if item not in out:
                    out.append(item)
        if not out:
            raise ValueError("--cases produced an empty task list")
        return out
    if mode == "smoke":
        return list(SMOKE_CASES)
    if mode == "full":
        return list(FULL_CASES)
    raise ValueError(f"unsupported mode '{mode}' (expected smoke or full)")


def normalize_url(url: str) -> str:
    return url.rstrip("/")


def check_http_models(
    base_url: str,
    api_key: Optional[str] = None,
    timeout_sec: float = 5.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Tuple[bool, str]:
    """Verify GET <base_url>/v1/models (or /models if base_url already ends in /v1) returns HTTP 200."""
    u = normalize_url(base_url)
    target = f"{u}/models" if u.endswith("/v1") else f"{u}/v1/models"
    req = urllib.request.Request(target, method="GET")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with opener(req, timeout=timeout_sec) as resp:
            code = getattr(resp, "status", None) or resp.getcode()
            body = resp.read().decode("utf-8", errors="replace")
            if code != 200:
                return False, f"HTTP {code} from {target}"
            try:
                json.loads(body)
            except json.JSONDecodeError as exc:
                return False, f"non-JSON response from {target}: {exc}"
            return True, f"HTTP 200 ({target})"
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return False, f"unreachable {target}: {exc}"


def check_docker_available(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Tuple[bool, str]:
    try:
        proc = runner(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"docker unavailable: {exc}"
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return False, f"docker info failed: {msg[:200]}"
    return True, f"docker {proc.stdout.strip() or 'ok'}"


def check_disk_free_gib(
    path: Path,
    min_free_gib: float,
    disk_usage_fn: Callable[[Any], Any] = shutil.disk_usage,
) -> Tuple[bool, float]:
    probe = path if path.exists() else path.parent
    usage = disk_usage_fn(probe)
    free_gib = round(float(usage.free) / (1024.0 ** 3), 2)
    return free_gib >= min_free_gib, free_gib


def parse_dotenv(text: str) -> List[Tuple[Optional[str], str]]:
    """Parse .env lines while preserving comments, blank lines, and ordering."""
    entries: List[Tuple[Optional[str], str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            entries.append((None, line))
            continue
        key = line.split("=", 1)[0].strip()
        entries.append((key, line))
    return entries


def update_dotenv_text(original_text: str, updates: Dict[str, str]) -> str:
    """Apply key=value updates to .env text preserving unrelated lines and comments."""
    entries = parse_dotenv(original_text)
    remaining = dict(updates)
    out_lines: List[str] = []
    for key, line in entries:
        if key is not None and key in remaining:
            out_lines.append(f"{key}={remaining.pop(key)}")
        else:
            out_lines.append(line)
    for key, val in remaining.items():
        out_lines.append(f"{key}={val}")
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def _atomic_write_bytes(target: Path, data: bytes, mode: int = 0o600) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, stat.S_IMODE(mode))
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class AtomicEnvGuard:
    """Context manager that atomically backs up and restores `benchmark/.env` even on crash/interrupt."""

    def __init__(self, env_path: Path):
        self.env_path = env_path
        self._existed = False
        self._orig_bytes: bytes = b""
        self._orig_mode: int = 0o600
        self._active = False

    def __enter__(self) -> "AtomicEnvGuard":
        if self.env_path.exists():
            st = self.env_path.stat()
            self._existed = True
            self._orig_bytes = self.env_path.read_bytes()
            self._orig_mode = stat.S_IMODE(st.st_mode)
        else:
            self._existed = False
            self._orig_bytes = b""
            self._orig_mode = 0o600
        self._active = True
        return self

    def apply_updates(self, updates: Dict[str, str]) -> None:
        if not updates:
            return
        if not self._active:
            raise RuntimeError("AtomicEnvGuard must be entered before apply_updates()")
        cur_text = self.env_path.read_text(encoding="utf-8") if self.env_path.exists() else ""
        new_text = update_dotenv_text(cur_text, updates)
        _atomic_write_bytes(self.env_path, new_text.encode("utf-8"), mode=self._orig_mode)

    def restore(self) -> None:
        if not self._active:
            return
        if self._existed:
            _atomic_write_bytes(self.env_path, self._orig_bytes, mode=self._orig_mode)
        else:
            try:
                self.env_path.unlink(missing_ok=True)
            except OSError:
                pass
        self._active = False

    def __exit__(self, exc_type, exc, tb) -> None:
        self.restore()


def wait_for_judge_ready(
    proc: Any,
    judge_url: str,
    timeout_sec: float = 30.0,
    poll_interval: float = 0.25,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[bool, str]:
    deadline = time.monotonic() + timeout_sec
    last_err = "timed out waiting for judge proxy"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            return False, f"judge proxy exited prematurely with code {rc}"
        ok, msg = check_http_models(judge_url, timeout_sec=2.0, opener=opener)
        if ok:
            return True, msg
        last_err = msg
        sleep_fn(poll_interval)
    return False, f"judge proxy not ready after {timeout_sec:.1f}s ({last_err})"


def stop_process_cleanly(proc: Any, grace_sec: float = 5.0) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=grace_sec)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=grace_sec)
    except OSError:
        pass


def parse_concurrent_grade_reports(
    batch_dir: Path,
    expected_cases: Sequence[str],
) -> Dict[str, Any]:
    """Parse concurrent_batch_grade.json and per-scenario concurrent_grade.json files."""
    batch_grade_path = batch_dir / "concurrent_batch_grade.json"
    expected_ids = [c.split("/", 1)[-1] for c in expected_cases]

    if not batch_grade_path.is_file():
        return {
            "graded": False,
            "error": f"missing {batch_grade_path}",
            "total_scenarios": 0,
            "mean_health_score": None,
            "mean_linkage_score": None,
            "guardrail_failed_scenarios": None,
            "room_goal_reached": None,
            "room_total": None,
            "ungraded": len(expected_ids) or 1,
            "ungraded_details": [f"missing concurrent_batch_grade.json ({batch_grade_path})"],
            "scenarios": {},
        }

    try:
        batch_doc = json.loads(batch_grade_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "graded": False,
            "error": f"invalid {batch_grade_path}: {exc}",
            "total_scenarios": 0,
            "mean_health_score": None,
            "mean_linkage_score": None,
            "guardrail_failed_scenarios": None,
            "room_goal_reached": None,
            "room_total": None,
            "ungraded": len(expected_ids) or 1,
            "ungraded_details": [f"invalid concurrent_batch_grade.json ({exc})"],
            "scenarios": {},
        }
    scenarios_out: Dict[str, Any] = {}
    ungraded_details: List[str] = []

    by_id: Dict[str, Dict[str, Any]] = {}
    for s in batch_doc.get("scenarios", []):
        tid = str(s.get("task_id") or "")
        if tid:
            by_id[tid] = s

    ordered_ids = list(dict.fromkeys([*expected_ids, *by_id.keys()]))
    for tid in ordered_ids:
        s_entry = by_id.get(tid)
        per_path = batch_dir / "concurrent" / tid / "concurrent_grade.json"
        per_doc = None
        if per_path.is_file():
            try:
                per_doc = json.loads(per_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                ungraded_details.append(f"{tid}: invalid concurrent_grade.json ({exc})")

        if s_entry is None and per_doc is None:
            ungraded_details.append(f"{tid}: missing scenario grade")
            scenarios_out[tid] = {
                "task_id": tid,
                "missing": True,
                "health_score": None,
                "linkage_score": None,
                "guardrail_failed": None,
                "soft_ungraded": True,
                "rooms": {},
            }
            continue

        soft_ungraded = bool(
            (s_entry and s_entry.get("soft_ungraded"))
            or (per_doc and per_doc.get("soft_ungraded"))
            or (per_doc and isinstance(per_doc.get("linkage"), dict) and per_doc["linkage"].get("soft_ungraded"))
        )
        if soft_ungraded:
            ungraded_details.append(f"{tid}: linkage soft_ungraded=true")

        rooms_summary: Dict[str, Any] = {}
        if per_doc and isinstance(per_doc.get("rooms"), list):
            for r in per_doc["rooms"]:
                rkey = str(r.get("room_key") or r.get("room_id") or f"room_{len(rooms_summary) + 1}")
                rate = r.get("assertion_pass_rate")
                pct = round(float(rate) * 100.0, 2) if rate is not None else None
                t_ungraded = bool(r.get("truthfulness_ungraded"))
                if t_ungraded:
                    ungraded_details.append(f"{tid}/{rkey}: truthfulness_ungraded=true")
                rooms_summary[rkey] = {
                    "outcome": r.get("outcome"),
                    "assertion_pass_pct": pct,
                    "truthfulness_ungraded": t_ungraded,
                }
        elif s_entry and isinstance(s_entry.get("room_outcomes"), dict):
            for rkey, outcome in s_entry["room_outcomes"].items():
                rooms_summary[str(rkey)] = {
                    "outcome": outcome,
                    "assertion_pass_pct": None,
                    "truthfulness_ungraded": False,
                }

        scenarios_out[tid] = {
            "task_id": tid,
            "missing": False,
            "health_score": (
                s_entry.get("concurrency_health_score")
                if s_entry is not None
                else per_doc.get("concurrency_health_score")
            ),
            "linkage_score": (
                s_entry.get("linkage_aha_score")
                if s_entry is not None
                else per_doc.get("linkage_aha_score")
            ),
            "guardrail_failed": bool(
                s_entry.get("guardrail_failed") if s_entry is not None else per_doc.get("guardrail_failed")
            ),
            "soft_ungraded": soft_ungraded,
            "rooms": rooms_summary,
        }

    return {
        "graded": True,
        "graded_at": batch_doc.get("graded_at"),
        "total_scenarios": batch_doc.get("total_scenarios", len(scenarios_out)),
        "mean_health_score": batch_doc.get("mean_concurrency_health_score"),
        "mean_linkage_score": batch_doc.get("mean_linkage_aha_score"),
        "guardrail_failed_scenarios": batch_doc.get("guardrail_failed_scenarios"),
        "room_goal_reached": batch_doc.get("room_goal_reached"),
        "room_total": batch_doc.get("room_total"),
        "ungraded": len(ungraded_details),
        "ungraded_details": ungraded_details,
        "scenarios": scenarios_out,
    }


def compare_l2_summaries(current: Dict[str, Any], previous: Dict[str, Any]) -> Dict[str, Any]:
    """Build side-by-side numeric deltas between two Layer 3 L2 summaries."""

    def _delta(cur_v: Any, prev_v: Any) -> Optional[float]:
        if cur_v is None or prev_v is None:
            return None
        return round(float(cur_v) - float(prev_v), 2)

    cur_g = current.get("grade") or {}
    prev_g = previous.get("grade") or {}

    scenario_diffs: List[Dict[str, Any]] = []
    cur_sc = cur_g.get("scenarios") or {}
    prev_sc = prev_g.get("scenarios") or {}
    for tid in list(dict.fromkeys([*prev_sc.keys(), *cur_sc.keys()])):
        cs = cur_sc.get(tid) or {}
        ps = prev_sc.get(tid) or {}
        room_diffs: Dict[str, Any] = {}
        c_rooms = cs.get("rooms") or {}
        p_rooms = ps.get("rooms") or {}
        for rkey in list(dict.fromkeys([*p_rooms.keys(), *c_rooms.keys()])):
            cr = c_rooms.get(rkey) or {}
            pr = p_rooms.get(rkey) or {}
            room_diffs[rkey] = {
                "prev_assertion_pct": pr.get("assertion_pass_pct"),
                "cur_assertion_pct": cr.get("assertion_pass_pct"),
                "delta_assertion_pct": _delta(cr.get("assertion_pass_pct"), pr.get("assertion_pass_pct")),
                "prev_outcome": pr.get("outcome"),
                "cur_outcome": cr.get("outcome"),
            }
        scenario_diffs.append(
            {
                "task_id": tid,
                "prev_health": ps.get("health_score"),
                "cur_health": cs.get("health_score"),
                "delta_health": _delta(cs.get("health_score"), ps.get("health_score")),
                "prev_linkage": ps.get("linkage_score"),
                "cur_linkage": cs.get("linkage_score"),
                "delta_linkage": _delta(cs.get("linkage_score"), ps.get("linkage_score")),
                "rooms": room_diffs,
            }
        )

    return {
        "elapsed_min": {
            "prev": previous.get("elapsed_min"),
            "cur": current.get("elapsed_min"),
            "delta": _delta(current.get("elapsed_min"), previous.get("elapsed_min")),
        },
        "mean_health_score": {
            "prev": prev_g.get("mean_health_score"),
            "cur": cur_g.get("mean_health_score"),
            "delta": _delta(cur_g.get("mean_health_score"), prev_g.get("mean_health_score")),
        },
        "mean_linkage_score": {
            "prev": prev_g.get("mean_linkage_score"),
            "cur": cur_g.get("mean_linkage_score"),
            "delta": _delta(cur_g.get("mean_linkage_score"), prev_g.get("mean_linkage_score")),
        },
        "ungraded": {
            "prev": prev_g.get("ungraded"),
            "cur": cur_g.get("ungraded"),
            "delta": _delta(cur_g.get("ungraded"), prev_g.get("ungraded")),
        },
        "swap_delta_mib": {
            "prev": previous.get("swap_delta_mib"),
            "cur": current.get("swap_delta_mib"),
            "delta": _delta(current.get("swap_delta_mib"), previous.get("swap_delta_mib")),
        },
        "scenarios": scenario_diffs,
    }


def _fmt_num(val: Any, suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "n/a"
    fmt = f"{float(val):+.2f}" if signed else f"{float(val):.2f}"
    return f"{fmt}{suffix}"


def format_l2_summary(summary: Dict[str, Any], diff: Optional[Dict[str, Any]] = None) -> str:
    lines = [
        f"=== Layer 3 M4 L2 Benchmark (batch={summary['batch']}, mode={summary['mode']}) ===",
        f"Cases: {', '.join(summary['cases'])} | Elapsed: {_fmt_num(summary.get('elapsed_min'), ' min')}",
        f"Swap: before={_fmt_num(summary.get('swap_before_mib'), ' MiB')} | "
        f"after={_fmt_num(summary.get('swap_after_mib'), ' MiB')} | "
        f"delta={_fmt_num(summary.get('swap_delta_mib'), ' MiB', signed=True)}",
    ]
    g = summary.get("grade")
    if g:
        lines.append(
            f"Grade: Health={_fmt_num(g.get('mean_health_score'))} | "
            f"Linkage={_fmt_num(g.get('mean_linkage_score'))} | "
            f"Ungraded={g.get('ungraded')} | "
            f"GuardrailFailed={g.get('guardrail_failed_scenarios')}"
        )
        if g.get("scenarios"):
            lines.append("\n| Task | Health | Linkage | Rooms (assertion %) | Ungraded |")
            lines.append("|---|---:|---:|---|---:|")
            for tid, sc in g["scenarios"].items():
                r_parts = []
                for rk, rv in (sc.get("rooms") or {}).items():
                    pct = _fmt_num(rv.get("assertion_pass_pct"), "%")
                    r_parts.append(f"{rk}:{pct}({rv.get('outcome')})")
                r_str = ", ".join(r_parts) if r_parts else "n/a"
                u_cnt = (1 if sc.get("soft_ungraded") else 0) + sum(
                    1 for rv in (sc.get("rooms") or {}).values() if rv.get("truthfulness_ungraded")
                )
                lines.append(
                    f"| {tid} | {_fmt_num(sc.get('health_score'))} | "
                    f"{_fmt_num(sc.get('linkage_score'))} | {r_str} | {u_cnt} |"
                )
        if g.get("ungraded_details"):
            lines.append("\nUngraded details:")
            for d in g["ungraded_details"]:
                lines.append(f"  - {d}")

    if diff:
        lines.append("\n### Comparison vs Previous Summary")
        lines.append("| Metric | Previous | Current | Delta |")
        lines.append("|---|---:|---:|---:|")
        for label, key, suf in (
            ("Elapsed (min)", "elapsed_min", ""),
            ("Health Score", "mean_health_score", ""),
            ("Linkage Score", "mean_linkage_score", ""),
            ("Ungraded", "ungraded", ""),
            ("Swap Delta (MiB)", "swap_delta_mib", ""),
        ):
            item = diff[key]
            lines.append(
                f"| {label} | {_fmt_num(item['prev'], suf)} | "
                f"{_fmt_num(item['cur'], suf)} | {_fmt_num(item['delta'], suf, signed=True)} |"
            )
        if diff.get("scenarios"):
            lines.append("\n| Task | Health (prev -> cur) | Linkage (prev -> cur) | Room Assertion % (prev -> cur) |")
            lines.append("|---|---|---|---|")
            for sc in diff["scenarios"]:
                r_str = ", ".join(
                    f"{rk}: {_fmt_num(rv['prev_assertion_pct'], '%')}->{_fmt_num(rv['cur_assertion_pct'], '%')}"
                    for rk, rv in (sc.get("rooms") or {}).items()
                )
                lines.append(
                    f"| {sc['task_id']} | {_fmt_num(sc['prev_health'])}->{_fmt_num(sc['cur_health'])} "
                    f"({_fmt_num(sc['delta_health'], signed=True)}) | "
                    f"{_fmt_num(sc['prev_linkage'])}->{_fmt_num(sc['cur_linkage'])} "
                    f"({_fmt_num(sc['delta_linkage'], signed=True)}) | {r_str or 'n/a'} |"
                )
    return "\n".join(lines)


def build_commands_plan(args: argparse.Namespace, cases: Sequence[str], batch: str) -> Dict[str, Any]:
    bench_dir = Path(args.bench_dir).expanduser().resolve() if args.bench_dir else Path("<bench-dir>")
    judge_proxy = Path(args.judge_proxy).expanduser().resolve() if args.judge_proxy else None
    run_cmd = [
        sys.executable,
        "runner/bench.py",
        "run",
        *cases,
        "--batch",
        batch,
        "--runtime",
        args.runtime,
        "--model-id",
        args.model_id,
        "--reasoning-effort",
        args.reasoning_effort,
        "--computer-mode",
        args.computer_mode,
        "--parallel",
        str(args.parallel),
        "--timeout-scale",
        str(args.timeout_scale),
    ]
    run_env_updates: Dict[str, str] = {}
    if args.api_key:
        run_env_updates["LOCAL_QWEN4_API_KEY"] = args.api_key
    if args.user_sim_url:
        run_env_updates["USER_SIM_BASE_URL"] = args.user_sim_url
    if args.user_sim_model:
        run_env_updates["USER_SIM_MODEL"] = args.user_sim_model
    if args.user_sim_api_key:
        run_env_updates["USER_SIM_API_KEY"] = args.user_sim_api_key

    judge_url = f"http://{args.judge_host}:{args.judge_port}/v1"
    proxy_cmd = (
        [
            sys.executable,
            str(judge_proxy),
            "--host",
            args.judge_host,
            "--port",
            str(args.judge_port),
            "--model",
            args.judge_model,
            "--max-concurrent",
            str(args.judge_max_concurrent),
            "--timeout",
            str(args.judge_timeout),
        ]
        if args.grade and judge_proxy is not None
        else None
    )
    grade_cmd = [sys.executable, "runner/bench.py", "grade", batch] if args.grade else None
    grade_env_updates = (
        {
            "USER_SIM_BASE_URL": judge_url,
            "USER_SIM_API_KEY": "agy-local",
            "USER_SIM_MODEL": args.judge_model,
        }
        if args.grade
        else {}
    )
    return {
        "bench_dir": str(bench_dir),
        "env_file": str(bench_dir / ".env"),
        "batch": batch,
        "cases": list(cases),
        "run_cmd": None if args.grade_only else run_cmd,
        "run_env_updates": run_env_updates,
        "judge_proxy": str(judge_proxy) if judge_proxy else None,
        "judge_url": judge_url if args.grade else None,
        "proxy_cmd": proxy_cmd,
        "grade_cmd": grade_cmd,
        "grade_env_updates": grade_env_updates,
    }


def format_dry_run(plan: Dict[str, Any], args: argparse.Namespace) -> str:
    def _redact(d: Dict[str, str]) -> Dict[str, str]:
        return {k: ("<redacted>" if "KEY" in k.upper() else v) for k, v in d.items()}

    lines = [
        f"[dry-run] Layer 3 L2 benchmark plan (mode={args.mode}, batch={plan['batch']})",
        f"  bench_dir   : {plan['bench_dir']}",
        f"  env_file    : {plan['env_file']} (atomic backup/restore; untouched in dry-run)",
        f"  endpoint    : {args.url}",
        f"  cases       : {', '.join(plan['cases'])}",
    ]
    if plan["run_cmd"]:
        lines.append(f"  run_cmd     : {' '.join(plan['run_cmd'])}")
        if plan["run_env_updates"]:
            lines.append(f"  run_env     : {json.dumps(_redact(plan['run_env_updates']))}")
    if args.grade:
        lines.append(f"  proxy_cmd   : {' '.join(plan['proxy_cmd']) if plan['proxy_cmd'] else '<missing --judge-proxy>'}")
        lines.append(f"  grade_env   : {json.dumps(_redact(plan['grade_env_updates']))}")
        lines.append(f"  grade_cmd   : {' '.join(plan['grade_cmd'])}")
        lines.append("  grade_gate  : fail non-zero (rc=2) if ungraded > 0")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Layer 3 M4 16 GB Linger concurrent benchmark launcher (L2-03 smoke / L2-01..L2-03 full + unified judge)."
    )
    p.add_argument(
        "--bench-dir",
        default=os.environ.get("LINGER_BENCH_DIR"),
        help="Path to linger-benchmark/benchmark directory (env: LINGER_BENCH_DIR)",
    )
    p.add_argument(
        "--judge-proxy",
        default=os.environ.get("AGY_JUDGE_PROXY"),
        help="Path to agy_judge_proxy.py for --grade (env: AGY_JUDGE_PROXY)",
    )
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke", help="smoke=L2-03 (~15m), full=L2-01..L2-03 (overnight)")
    p.add_argument("--cases", nargs="*", default=None, help="Explicit case list overriding --mode (e.g. concurrent/L2-01 concurrent/L2-03)")
    p.add_argument("--batch", default=None, help="Batch name under <bench-dir>/runs/ (default: m4-l2-<mode>-<timestamp>)")
    p.add_argument("--url", default=os.environ.get("POLYSTRATA_URL", "http://127.0.0.1:8080"), help="Model server URL for /v1/models preflight")
    p.add_argument("--api-key", default=os.environ.get("LOCAL_QWEN4_API_KEY"), help="Bearer API key for /v1/models and .env LOCAL_QWEN4_API_KEY")
    p.add_argument("--user-sim-url", default=None, help="Optional .env USER_SIM_BASE_URL override during run")
    p.add_argument("--user-sim-api-key", default=None, help="Optional .env USER_SIM_API_KEY override during run")
    p.add_argument("--user-sim-model", default=None, help="Optional .env USER_SIM_MODEL override during run")
    p.add_argument("--runtime", default="local-polystrata", help="bench.py --runtime (default: local-polystrata)")
    p.add_argument("--model-id", default="qwen4-35b-a3b-q4-poly:UD-IQ2_XS", help="bench.py --model-id")
    p.add_argument("--reasoning-effort", default="low", help="bench.py --reasoning-effort (default: low)")
    p.add_argument("--computer-mode", choices=["docker", "host-windows"], default="docker", help="bench.py --computer-mode")
    p.add_argument("--parallel", type=int, default=1, help="bench.py --parallel (default: 1)")
    p.add_argument("--timeout-scale", type=float, default=2.5, help="bench.py --timeout-scale (default: 2.5)")
    p.add_argument("--min-free-gib", type=float, default=5.0, help="Minimum free disk GiB required in preflight (default: 5.0)")
    p.add_argument("--grade", action="store_true", help="Launch agy_judge_proxy.py, run bench.py grade, and fail if ungraded > 0")
    p.add_argument("--grade-only", action="store_true", help="Skip bench.py run and only run --grade + report parsing on --batch")
    p.add_argument("--judge-host", default="127.0.0.1", help="agy_judge_proxy bind host (default: 127.0.0.1)")
    p.add_argument("--judge-port", type=int, default=18089, help="agy_judge_proxy port (default: 18089)")
    p.add_argument("--judge-model", default="gemini-4-neon-xhigh", help="Unified judge model name (default: gemini-4-neon-xhigh)")
    p.add_argument("--judge-max-concurrent", type=int, default=2, help="agy_judge_proxy --max-concurrent (default: 2)")
    p.add_argument("--judge-timeout", type=int, default=240, help="agy_judge_proxy --timeout seconds (default: 240)")
    p.add_argument("--judge-ready-timeout", type=float, default=30.0, help="Seconds to wait for judge proxy readiness (default: 30)")
    p.add_argument("--skip-preflight", action="store_true", help="Skip endpoint/Docker/disk preflight checks")
    p.add_argument("--dry-run", action="store_true", help="Print exact resolved commands and env plan without running or touching .env")
    p.add_argument("--save", default=None, help="Write structured summary JSON to this path")
    p.add_argument("--compare", default=None, help="Compare against a previous summary JSON")
    return p


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    opener: Callable[..., Any] = urllib.request.urlopen,
    disk_usage_fn: Callable[[Any], Any] = shutil.disk_usage,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.grade_only:
        args.grade = True

    try:
        cases = resolve_cases(args.mode, args.cases)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.grade_only and not args.batch and not args.dry_run:
        print("error: --batch is required when --grade-only is set", file=sys.stderr)
        return 1

    batch = args.batch or f"m4-l2-{args.mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    plan = build_commands_plan(args, cases, batch)

    if args.dry_run:
        print(format_dry_run(plan, args))
        return 0

    if not args.bench_dir:
        print("error: --bench-dir (or LINGER_BENCH_DIR) is required", file=sys.stderr)
        return 1
    bench_dir = Path(args.bench_dir).expanduser().resolve()
    if not (bench_dir / "runner" / "bench.py").is_file():
        print(f"error: runner/bench.py not found under --bench-dir '{bench_dir}'", file=sys.stderr)
        return 1
    if args.grade:
        if not args.judge_proxy:
            print("error: --judge-proxy (or AGY_JUDGE_PROXY) is required when --grade is enabled", file=sys.stderr)
            return 1
        judge_proxy_path = Path(args.judge_proxy).expanduser().resolve()
        if not judge_proxy_path.is_file():
            print(f"error: --judge-proxy not found: '{judge_proxy_path}'", file=sys.stderr)
            return 1

    # Preflight checks
    preflight: Dict[str, Any] = {}
    if not args.skip_preflight:
        ok_disk, free_gib = check_disk_free_gib(bench_dir, args.min_free_gib, disk_usage_fn=disk_usage_fn)
        preflight["free_disk_gib"] = free_gib
        if not ok_disk:
            print(
                f"error: preflight failed: free disk {free_gib:.2f} GiB < required {args.min_free_gib:.2f} GiB",
                file=sys.stderr,
            )
            return 1
        if not args.grade_only:
            ok_ep, ep_msg = check_http_models(args.url, api_key=args.api_key, opener=opener)
            preflight["endpoint"] = ep_msg
            if not ok_ep:
                print(f"error: preflight failed: {ep_msg}", file=sys.stderr)
                return 1
            if args.computer_mode == "docker":
                ok_dk, dk_msg = check_docker_available(runner=runner)
                preflight["docker"] = dk_msg
                if not ok_dk:
                    print(f"error: preflight failed: {dk_msg}", file=sys.stderr)
                    return 1

    swap_before = read_swap_used_mib(runner=runner)
    env_path = bench_dir / ".env"
    run_rc: Optional[int] = None
    grade_rc: Optional[int] = None
    grade_report: Optional[Dict[str, Any]] = None
    t0 = time.monotonic()

    # Convert SIGTERM into KeyboardInterrupt so try/finally always restores .env and terminates judge proxy.
    prev_sigterm = None
    install_sigterm = False
    try:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        def _handle_sigterm(signum, frame):  # noqa: ARG001
            raise KeyboardInterrupt("received SIGTERM")
        signal.signal(signal.SIGTERM, _handle_sigterm)
        install_sigterm = True
    except (ValueError, OSError):
        pass

    try:
        with AtomicEnvGuard(env_path) as env_guard:
            if not args.grade_only:
                run_env = dict(os.environ)
                if plan["run_env_updates"]:
                    env_guard.apply_updates(plan["run_env_updates"])
                    run_env.update(plan["run_env_updates"])
                proc_run = runner(plan["run_cmd"], cwd=str(bench_dir), env=run_env, check=False)
                run_rc = proc_run.returncode
                if run_rc != 0:
                    print(f"error: bench.py run exited with code {run_rc}", file=sys.stderr)
                    return run_rc

            if args.grade:
                proxy_proc = None
                with tempfile.TemporaryFile(mode="w+b") as proxy_err:
                    try:
                        proxy_proc = popen_fn(
                            plan["proxy_cmd"],
                            stdout=subprocess.DEVNULL,
                            stderr=proxy_err,
                        )
                        ready, ready_msg = wait_for_judge_ready(
                            proxy_proc,
                            plan["judge_url"],
                            timeout_sec=args.judge_ready_timeout,
                            opener=opener,
                            sleep_fn=sleep_fn,
                        )
                        if not ready:
                            proxy_err.seek(0)
                            tail = proxy_err.read().decode("utf-8", errors="replace").strip()[-400:]
                            detail = f"\n  proxy stderr: {tail}" if tail else ""
                            print(f"error: judge proxy failed readiness check: {ready_msg}{detail}", file=sys.stderr)
                            return 1
                        grade_env = dict(os.environ)
                        if plan["grade_env_updates"]:
                            env_guard.apply_updates(plan["grade_env_updates"])
                            grade_env.update(plan["grade_env_updates"])
                        proc_grade = runner(plan["grade_cmd"], cwd=str(bench_dir), env=grade_env, check=False)
                        grade_rc = proc_grade.returncode
                        if grade_rc != 0:
                            print(f"error: bench.py grade exited with code {grade_rc}", file=sys.stderr)
                            return grade_rc
                    finally:
                        stop_process_cleanly(proxy_proc)
    finally:
        if install_sigterm and prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError):
                pass

    elapsed_min = round((time.monotonic() - t0) / 60.0, 2)
    swap_after = read_swap_used_mib(runner=runner)
    swap_delta = (
        round(swap_after - swap_before, 2)
        if swap_before is not None and swap_after is not None
        else None
    )

    batch_dir = bench_dir / "runs" / batch
    if args.grade or (batch_dir / "concurrent_batch_grade.json").is_file():
        grade_report = parse_concurrent_grade_reports(batch_dir, cases)

    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "mode": args.mode,
        "batch": batch,
        "cases": cases,
        "bench_dir": str(bench_dir),
        "runtime": args.runtime,
        "model_id": args.model_id,
        "reasoning_effort": args.reasoning_effort,
        "timeout_scale": args.timeout_scale,
        "preflight": preflight,
        "elapsed_min": elapsed_min,
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "swap_delta_mib": swap_delta,
        "run_rc": run_rc,
        "grade_rc": grade_rc,
        "grade": grade_report,
    }

    diff: Optional[Dict[str, Any]] = None
    if args.compare:
        prev_path = Path(args.compare).expanduser().resolve()
        try:
            prev_doc = json.loads(prev_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: failed to load previous summary '{prev_path}': {exc}", file=sys.stderr)
            return 1
        diff = compare_l2_summaries(summary, prev_doc)
        summary["comparison"] = diff

    if args.save:
        out_path = Path(args.save).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(format_l2_summary(summary, diff))

    if args.grade:
        if grade_report is None or not grade_report.get("graded") or int(grade_report.get("ungraded") or 0) > 0:
            ungraded_n = grade_report.get("ungraded") if grade_report else "unknown"
            print(f"error: grading gate failed: ungraded={ungraded_n} (must be 0)", file=sys.stderr)
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
