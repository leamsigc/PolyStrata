#!/usr/bin/env python3
"""Layer 1 M4 16 GB Kernel Parity & Microbenchmark Gate (15-30s).

Runs Metal GPU parity tests, ARM64 NEON multi-row 0-ULP checks, opt-in
Metal IQ3_S/IQ2_XXS k1/k1g/gu_swiglu_q8 parity, and poly_mv_bench
baseline-vs-IQ3S-k1 microbenchmarks with JSON save/compare and regression gating.

Pure Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "m4-ops-bench.v1"
VALID_CHECKS = ("parity", "neon", "metal_k1", "mv_bench")
DEFAULT_MV_TYPES = "17,22,18,21,16"  # iq2_xs, iq2_s, iq3_xxs, iq3_s, iq2_xxs
CONCURRENT_PROC_NAMES = ("strata-poly", "llama-server")

# Regex for `poly_mv_bench <reps> <types> qwen4 <rounds>` output rows:
#   type       moe shape             opt0 us  opt1 us opt0 GB/s opt1 GB/s   check
#   iq3_s      k1 512->2048 c=8        123.4     45.6     12.34     33.45      OK
_MV_QWEN4_ROW_RE = re.compile(
    r"^\s*(?P<type>[A-Za-z0-9_]+)\s+"
    r"(?P<shape>.+?)\s+"
    r"(?P<opt0_us>\d+(?:\.\d+)?)\s+"
    r"(?P<opt1_us>\d+(?:\.\d+)?)\s+"
    r"(?P<opt0_gbps>\d+(?:\.\d+)?)\s+"
    r"(?P<opt1_gbps>\d+(?:\.\d+)?)\s+"
    r"(?P<check>OK|FAIL)\s*$"
)

# Regex for macOS `sysctl vm.swapusage`:
#   vm.swapusage: total = 2048.00M  used = 512.50M  free = 1535.50M  (encrypted)
_SWAP_USED_RE = re.compile(r"used\s*=\s*(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>[KMGTP])", re.IGNORECASE)


def parse_swap_used_mib(text: str) -> Optional[float]:
    """Parse `used` MiB from `sysctl vm.swapusage` output."""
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
    """Return current macOS Swap usage in MiB, or None on non-macOS / failure."""
    if sys.platform != "darwin":
        return None
    try:
        proc = runner(["sysctl", "vm.swapusage"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return parse_swap_used_mib(proc.stdout)


def read_git_sha(
    repo_root: Path,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Optional[str]:
    try:
        proc = runner(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return None


def find_repo_root(start: Optional[Path] = None) -> Path:
    here = (start or Path(__file__).resolve()).resolve()
    if here.is_file():
        here = here.parent
    for cand in (here, *here.parents):
        if (cand / "engine").is_dir() and (cand / "tools").is_dir():
            return cand
    return Path.cwd().resolve()


def resolve_build_dir(explicit: Optional[str], repo_root: Path, cwd: Optional[Path] = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    cur = (cwd or Path.cwd()).resolve()
    candidates = [
        repo_root / "build-metal",
        repo_root / "engine" / "build-metal",
        cur / "build-metal",
        cur / "engine" / "build-metal",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return repo_root / "engine" / "build-metal"


def parse_running_procs(ps_output: str, self_pid: Optional[int] = None) -> List[Dict[str, Any]]:
    """Find active strata-poly or llama-server processes from `ps -ax -o pid=,comm=,args=` output."""
    my_pid = os.getpid() if self_pid is None else self_pid
    hits: List[Dict[str, Any]] = []
    for raw_line in (ps_output or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid == my_pid:
            continue
        comm = os.path.basename(parts[1])
        args = parts[2] if len(parts) >= 3 else parts[1]
        # Skip shell/grep wrappers or python test harnesses merely mentioning the binary name.
        if comm in ("grep", "rg", "awk", "sed", "sh", "zsh", "bash", "ps"):
            continue
        matched = None
        for target in CONCURRENT_PROC_NAMES:
            if comm == target:
                matched = target
                break
            first_tok = os.path.basename(args.split()[0]) if args.split() else ""
            if first_tok == target:
                matched = target
                break
        if matched:
            hits.append({"pid": pid, "name": matched, "cmd": args})
    return hits


def detect_concurrent_model_procs(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    self_pid: Optional[int] = None,
) -> List[Dict[str, Any]]:
    try:
        proc = runner(["ps", "-ax", "-o", "pid=,comm=,args="], capture_output=True, text=True, check=False)
    except OSError:
        return []
    if proc.returncode != 0:
        return []
    return parse_running_procs(proc.stdout, self_pid=self_pid)


def parse_checks_arg(raw: str) -> List[str]:
    text = (raw or "all").strip().lower()
    if text == "all":
        return list(VALID_CHECKS)
    selected: List[str] = []
    for tok in text.split(","):
        item = tok.strip()
        if not item:
            continue
        if item not in VALID_CHECKS:
            raise ValueError(f"unknown check '{item}' (valid: all, {', '.join(VALID_CHECKS)})")
        if item not in selected:
            selected.append(item)
    if not selected:
        raise ValueError("no checks selected")
    return selected


def build_check_plan(
    checks: Sequence[str],
    build_dir: Path,
    *,
    mv_reps: int = 100,
    mv_rounds: int = 3,
    mv_types: str = DEFAULT_MV_TYPES,
) -> Dict[str, List[Dict[str, Any]]]:
    """Construct the exact command & environment plan for each selected check group."""
    plan: Dict[str, List[Dict[str, Any]]] = {}
    if "parity" in checks:
        plan["parity"] = [
            {
                "label": name,
                "cmd": [str(build_dir / name)],
                "env": {"MTL_DEBUG_LAYER": "1"},
                "unset_env": ["STRATA_METAL_IQ3S_K1", "STRATA_NEON_DOT_ROWS"],
            }
            for name in (
                "poly_qwen4_parity",
                "poly_basinkv_parity",
                "poly_memory_growth",
                "poly_advanced_parity",
                "poly_quantized_parity",
            )
        ]
    if "neon" in checks:
        plan["neon"] = [
            {
                "label": "quant_selftest_neon_multirow",
                "cmd": [str(build_dir / "quant_selftest")],
                "env": {"STRATA_NEON_DOT_ROWS": "1"},
                "unset_env": [],
            },
            {
                "label": "poly_cpu_x4_test_neon_multirow",
                "cmd": [str(build_dir / "poly_cpu_x4_test")],
                "env": {"STRATA_NEON_DOT_ROWS": "1", "STRATA_EXPERIMENT_DOWN_MULTIROW": "1"},
                "unset_env": [],
            },
        ]
    if "metal_k1" in checks:
        plan["metal_k1"] = [
            {
                "label": "poly_quantized_parity_iq3s_k1",
                "cmd": [str(build_dir / "poly_quantized_parity")],
                "env": {"STRATA_METAL_IQ3S_K1": "1", "MTL_DEBUG_LAYER": "1"},
                "unset_env": [],
            }
        ]
    if "mv_bench" in checks:
        cmd = [str(build_dir / "poly_mv_bench"), str(mv_reps), mv_types, "qwen4", str(mv_rounds)]
        plan["mv_bench"] = [
            {
                "label": "poly_mv_bench_baseline",
                "variant": "baseline",
                "cmd": list(cmd),
                "env": {"STRATA_METAL_IQ3S_K1": "0"},
                "unset_env": [],
            },
            {
                "label": "poly_mv_bench_iq3s_k1",
                "variant": "iq3s_k1",
                "cmd": list(cmd),
                "env": {"STRATA_METAL_IQ3S_K1": "1"},
                "unset_env": [],
            },
        ]
    return plan


def parse_mv_bench_output(text: str) -> List[Dict[str, Any]]:
    """Parse `poly_mv_bench ... qwen4 ...` stdout rows into structured dicts."""
    rows: List[Dict[str, Any]] = []
    section = "dense"
    for raw_line in (text or "").splitlines():
        low = raw_line.strip().lower()
        if not low:
            continue
        if low.startswith("type") and "moe shape" in low:
            section = "moe"
            continue
        if low.startswith("type") and "shape" in low:
            section = "dense"
            continue
        m = _MV_QWEN4_ROW_RE.match(raw_line)
        if not m:
            continue
        opt0_us = float(m.group("opt0_us"))
        opt1_us = float(m.group("opt1_us"))
        opt0_gbps = float(m.group("opt0_gbps"))
        opt1_gbps = float(m.group("opt1_gbps"))
        speedup = round(opt0_us / opt1_us, 4) if opt1_us > 0.0 else None
        rows.append(
            {
                "section": section,
                "type": m.group("type"),
                "shape": " ".join(m.group("shape").split()),
                "opt0_us": opt0_us,
                "opt1_us": opt1_us,
                "opt0_gbps": opt0_gbps,
                "opt1_gbps": opt1_gbps,
                "speedup_opt1_vs_opt0": speedup,
                "check": m.group("check"),
            }
        )
    return rows


def summarize_mv_bench(
    baseline_rows: Sequence[Dict[str, Any]],
    k1_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge baseline and STRATA_METAL_IQ3S_K1=1 poly_mv_bench rows and compute exact ratios."""
    base_map: Dict[str, Dict[str, Any]] = {}
    for row in baseline_rows:
        key = f"{row['type']}|{row['shape']}"
        base_map[key] = dict(row)

    k1_map: Dict[str, Dict[str, Any]] = {}
    for row in k1_rows:
        key = f"{row['type']}|{row['shape']}"
        k1_map[key] = dict(row)

    merged: Dict[str, Dict[str, Any]] = {}
    all_keys = list(dict.fromkeys([*base_map.keys(), *k1_map.keys()]))
    check_failures = 0
    for key in all_keys:
        b = base_map.get(key)
        k = k1_map.get(key)
        active = k or b
        assert active is not None
        if (b and b.get("check") != "OK") or (k and k.get("check") != "OK"):
            check_failures += 1
        k1_vs_base_ratio = None
        if b and k and k["opt1_us"] > 0.0:
            k1_vs_base_ratio = round(b["opt1_us"] / k["opt1_us"], 4)
        merged[key] = {
            "section": active["section"],
            "type": active["type"],
            "shape": active["shape"],
            "opt0_us": active["opt0_us"],
            "opt1_us": active["opt1_us"],
            "opt0_gbps": active["opt0_gbps"],
            "opt1_gbps": active["opt1_gbps"],
            "speedup_opt1_vs_opt0": active["speedup_opt1_vs_opt0"],
            "baseline_opt1_us": b["opt1_us"] if b else None,
            "baseline_opt1_gbps": b["opt1_gbps"] if b else None,
            "k1_vs_base_ratio": k1_vs_base_ratio,
            "check": "OK" if (not b or b["check"] == "OK") and (not k or k["check"] == "OK") else "FAIL",
        }
    return {
        "baseline_rows": list(baseline_rows),
        "iq3s_k1_rows": list(k1_rows),
        "rows": merged,
        "check_failures": check_failures,
    }


def _build_env(base_env: Dict[str, str], overrides: Dict[str, str], unset_keys: Sequence[str]) -> Dict[str, str]:
    env = dict(base_env)
    for k in unset_keys:
        env.pop(k, None)
    env.update(overrides)
    return env


def execute_plan(
    plan: Dict[str, List[Dict[str, Any]]],
    *,
    timeout_sec: int = 300,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    base_env: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Run all planned commands and collect structured pass/fail + mv_bench data."""
    env0 = os.environ if base_env is None else base_env
    results: Dict[str, Any] = {}
    mv_summary: Optional[Dict[str, Any]] = None

    for group_name, entries in plan.items():
        group_t0 = time.monotonic()
        cmd_results: List[Dict[str, Any]] = []
        passed = 0
        mv_base_rows: List[Dict[str, Any]] = []
        mv_k1_rows: List[Dict[str, Any]] = []

        for entry in entries:
            exe_path = Path(entry["cmd"][0])
            env = _build_env(dict(env0), entry.get("env", {}), entry.get("unset_env", []))
            t0 = time.monotonic()
            if not exe_path.is_file():
                rec = {
                    "label": entry["label"],
                    "cmd": entry["cmd"],
                    "env": entry.get("env", {}),
                    "returncode": 127,
                    "passed": False,
                    "duration_s": 0.0,
                    "error": f"binary not found: {exe_path}",
                }
                cmd_results.append(rec)
                continue
            try:
                proc = runner(
                    entry["cmd"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                dt_s = round(time.monotonic() - t0, 3)
                ok = proc.returncode == 0
                tail_out = "\n".join((proc.stdout or "").splitlines()[-8:])
                tail_err = "\n".join((proc.stderr or "").splitlines()[-8:])
                rec = {
                    "label": entry["label"],
                    "cmd": entry["cmd"],
                    "env": entry.get("env", {}),
                    "returncode": proc.returncode,
                    "passed": ok,
                    "duration_s": dt_s,
                    "stdout_tail": tail_out,
                    "stderr_tail": tail_err,
                }
                if group_name == "mv_bench" and ok:
                    parsed = parse_mv_bench_output(proc.stdout)
                    rec["parsed_rows"] = len(parsed)
                    if not parsed:
                        rec["passed"] = False
                        rec["error"] = "no poly_mv_bench rows parsed from stdout"
                        ok = False
                    elif any(r["check"] != "OK" for r in parsed):
                        rec["passed"] = False
                        rec["error"] = "poly_mv_bench reported FAIL check row"
                        ok = False
                    if entry.get("variant") == "baseline":
                        mv_base_rows = parsed
                    else:
                        mv_k1_rows = parsed
                if ok:
                    passed += 1
                cmd_results.append(rec)
            except subprocess.TimeoutExpired:
                cmd_results.append(
                    {
                        "label": entry["label"],
                        "cmd": entry["cmd"],
                        "env": entry.get("env", {}),
                        "returncode": 124,
                        "passed": False,
                        "duration_s": round(time.monotonic() - t0, 3),
                        "error": f"timed out after {timeout_sec}s",
                    }
                )
            except OSError as exc:
                cmd_results.append(
                    {
                        "label": entry["label"],
                        "cmd": entry["cmd"],
                        "env": entry.get("env", {}),
                        "returncode": 126,
                        "passed": False,
                        "duration_s": round(time.monotonic() - t0, 3),
                        "error": str(exc),
                    }
                )

        if group_name == "mv_bench":
            mv_summary = summarize_mv_bench(mv_base_rows, mv_k1_rows)

        group_ok = passed == len(entries) and (
            group_name != "mv_bench" or (mv_summary is not None and mv_summary["check_failures"] == 0)
        )
        results[group_name] = {
            "status": "PASS" if group_ok else "FAIL",
            "passed": passed,
            "total": len(entries),
            "duration_s": round(time.monotonic() - group_t0, 3),
            "commands": cmd_results,
        }
    return results, mv_summary


def compare_reports(
    current: Dict[str, Any],
    baseline: Dict[str, Any],
    *,
    regression_pct: float = 5.0,
) -> Dict[str, Any]:
    """Compare current Layer 1 JSON against a baseline JSON and flag regressions."""
    check_diffs: List[Dict[str, Any]] = []
    mv_diffs: List[Dict[str, Any]] = []
    regressions: List[str] = []

    cur_checks = current.get("checks", {})
    base_checks = baseline.get("checks", {})
    for name in list(dict.fromkeys([*base_checks.keys(), *cur_checks.keys()])):
        b_st = (base_checks.get(name) or {}).get("status", "N/A")
        c_st = (cur_checks.get(name) or {}).get("status", "N/A")
        if c_st == "FAIL":
            badge = "REGRESSED"
            regressions.append(f"check '{name}' failed (baseline={b_st}, current={c_st})")
        elif b_st == "FAIL" and c_st == "PASS":
            badge = "IMPROVED"
        else:
            badge = "SAME"
        check_diffs.append({"check": name, "baseline": b_st, "current": c_st, "badge": badge})

    cur_rows = (current.get("mv_bench") or {}).get("rows", {})
    base_rows = (baseline.get("mv_bench") or {}).get("rows", {})
    for key in list(dict.fromkeys([*base_rows.keys(), *cur_rows.keys()])):
        b = base_rows.get(key)
        c = cur_rows.get(key)
        if not b or not c:
            mv_diffs.append(
                {
                    "key": key,
                    "type": (c or b)["type"],
                    "shape": (c or b)["shape"],
                    "base_gbps": b["opt1_gbps"] if b else None,
                    "cur_gbps": c["opt1_gbps"] if c else None,
                    "base_us": b["opt1_us"] if b else None,
                    "cur_us": c["opt1_us"] if c else None,
                    "gbps_delta_pct": None,
                    "badge": "NEW" if c and not b else "MISSING",
                }
            )
            continue
        b_gbps = float(b["opt1_gbps"])
        c_gbps = float(c["opt1_gbps"])
        delta_pct = round(((c_gbps - b_gbps) / b_gbps) * 100.0, 2) if b_gbps > 0.0 else 0.0
        if c.get("check") != "OK":
            badge = "REGRESSED"
            regressions.append(f"mv_bench '{key}' check=FAIL")
        elif delta_pct < -regression_pct:
            badge = "REGRESSED"
            regressions.append(f"mv_bench '{key}' regressed {delta_pct:+.2f}% ({b_gbps:.2f} -> {c_gbps:.2f} GB/s)")
        elif delta_pct > regression_pct:
            badge = "IMPROVED"
        else:
            badge = "SAME"
        mv_diffs.append(
            {
                "key": key,
                "type": c["type"],
                "shape": c["shape"],
                "base_gbps": b_gbps,
                "cur_gbps": c_gbps,
                "base_us": float(b["opt1_us"]),
                "cur_us": float(c["opt1_us"]),
                "gbps_delta_pct": delta_pct,
                "badge": badge,
            }
        )

    return {
        "regression_pct": regression_pct,
        "checks": check_diffs,
        "mv_bench": mv_diffs,
        "regressions": regressions,
        "has_regression": len(regressions) > 0,
    }


def format_dry_run(build_dir: Path, plan: Dict[str, List[Dict[str, Any]]]) -> str:
    lines = [f"[dry-run] build_dir: {build_dir}"]
    for group, entries in plan.items():
        lines.append(f"\n[{group}]")
        for e in entries:
            env_bits = [f"{k}={v}" for k, v in e.get("env", {}).items()]
            unset_bits = [f"unset:{k}" for k in e.get("unset_env", [])]
            prefix = " ".join(env_bits + unset_bits)
            cmd_str = " ".join(e["cmd"])
            exists = Path(e["cmd"][0]).is_file()
            mark = "ok" if exists else "MISSING"
            lines.append(f"  - {e['label']} ({mark}): {prefix + ' ' if prefix else ''}{cmd_str}")
    return "\n".join(lines)


def format_summary(report: Dict[str, Any], diff: Optional[Dict[str, Any]] = None) -> str:
    lines = [
        f"=== Layer 1 M4 Ops Gate (git={report.get('git_sha') or 'unknown'}, build={report.get('build_dir')}) ===",
    ]
    if report.get("swap_before_mib") is not None or report.get("swap_after_mib") is not None:
        lines.append(
            f"Swap: before={report.get('swap_before_mib')} MiB, "
            f"after={report.get('swap_after_mib')} MiB, "
            f"delta={report.get('swap_delta_mib')} MiB"
        )
    lines.append("\n| Check | Status | Passed | Time (s) |")
    lines.append("|---|---:|---:|---:|")
    for name, info in report.get("checks", {}).items():
        lines.append(f"| {name} | {info['status']} | {info['passed']}/{info['total']} | {info['duration_s']:.2f} |")

    mv = report.get("mv_bench")
    if mv and mv.get("rows"):
        lines.append("\n### poly_mv_bench (qwen4 shapes: opt0 generic vs opt1 fast k1/gu_q8)")
        lines.append("| Type | Shape | opt0 us | opt1 us | opt1/opt0 | opt0 GB/s | opt1 GB/s | Check |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for row in mv["rows"].values():
            sp = f"{row['speedup_opt1_vs_opt0']:.2f}x" if row.get("speedup_opt1_vs_opt0") is not None else "n/a"
            lines.append(
                f"| {row['type']} | {row['shape']} | {row['opt0_us']:.1f} | {row['opt1_us']:.1f} | "
                f"{sp} | {row['opt0_gbps']:.2f} | {row['opt1_gbps']:.2f} | {row['check']} |"
            )

    if diff:
        lines.append(f"\n### Baseline Comparison (threshold: +/-{diff['regression_pct']:.1f}%)")
        lines.append("| Check | Baseline | Current | Verdict |")
        lines.append("|---|---|---|---|")
        for c in diff["checks"]:
            lines.append(f"| {c['check']} | {c['baseline']} | {c['current']} | {c['badge']} |")
        if diff["mv_bench"]:
            lines.append("\n| Type | Shape | Base GB/s | Cur GB/s | Delta % | Verdict |")
            lines.append("|---|---|---:|---:|---:|---|")
            for m in diff["mv_bench"]:
                bg = f"{m['base_gbps']:.2f}" if m["base_gbps"] is not None else "n/a"
                cg = f"{m['cur_gbps']:.2f}" if m["cur_gbps"] is not None else "n/a"
                dp = f"{m['gbps_delta_pct']:+.2f}%" if m["gbps_delta_pct"] is not None else "n/a"
                lines.append(f"| {m['type']} | {m['shape']} | {bg} | {cg} | {dp} | {m['badge']} |")
        if diff["regressions"]:
            lines.append("\nRegressions detected:")
            for r in diff["regressions"]:
                lines.append(f"  - {r}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Layer 1 M4 16 GB kernel parity, NEON 0-ULP, Metal k1, and poly_mv_bench gate."
    )
    p.add_argument("--build-dir", default=None, help="Metal CMake build directory (auto-detects build-metal / engine/build-metal)")
    p.add_argument(
        "--checks",
        default="all",
        help="Comma-separated checks to run: all, parity, neon, metal_k1, mv_bench (default: all)",
    )
    p.add_argument("--mv-reps", type=int, default=100, help="poly_mv_bench reps argument (default: 100)")
    p.add_argument("--mv-rounds", type=int, default=3, help="poly_mv_bench rounds argument (default: 3)")
    p.add_argument(
        "--mv-types",
        default=DEFAULT_MV_TYPES,
        help=f"Comma-separated GGML type IDs for poly_mv_bench (default: {DEFAULT_MV_TYPES})",
    )
    p.add_argument("--timeout", type=int, default=300, help="Per-command timeout in seconds (default: 300)")
    p.add_argument(
        "--allow-concurrent-proc",
        action="store_true",
        help="Bypass 16 GB safety guard when another strata-poly or llama-server is running",
    )
    p.add_argument("--dry-run", action="store_true", help="Print resolved commands and env vars without running")
    p.add_argument("--save", default=None, help="Write structured JSON report to this path")
    p.add_argument("--compare", default=None, help="Compare against a previously saved JSON report")
    p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 2 on any parity/check failure or microbench regression exceeding --regression-pct",
    )
    p.add_argument(
        "--regression-pct",
        type=float,
        default=5.0,
        help="Allowed microbenchmark regression percentage before flagging REGRESSED (default: 5.0)",
    )
    return p


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        checks = parse_checks_arg(args.checks)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    repo_root = find_repo_root()
    build_dir = resolve_build_dir(args.build_dir, repo_root)
    plan = build_check_plan(
        checks,
        build_dir,
        mv_reps=args.mv_reps,
        mv_rounds=args.mv_rounds,
        mv_types=args.mv_types,
    )

    if args.dry_run:
        print(format_dry_run(build_dir, plan))
        return 0

    if not args.allow_concurrent_proc:
        active = detect_concurrent_model_procs(runner=runner)
        if active:
            desc = ", ".join(f"{a['name']}(pid={a['pid']})" for a in active)
            print(
                f"error: refusing to run GPU/ops gate while competing model server is active: {desc}\n"
                "Stop it first to protect 16 GB unified memory, or pass --allow-concurrent-proc.",
                file=sys.stderr,
            )
            return 1

    swap_before = read_swap_used_mib(runner=runner)
    check_results, mv_summary = execute_plan(plan, timeout_sec=args.timeout, runner=runner)
    swap_after = read_swap_used_mib(runner=runner)
    swap_delta = (
        round(swap_after - swap_before, 2)
        if swap_before is not None and swap_after is not None
        else None
    )

    all_passed = all(info["status"] == "PASS" for info in check_results.values())
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_sha": read_git_sha(repo_root, runner=runner),
        "platform": platform.platform(),
        "build_dir": str(build_dir),
        "selected_checks": checks,
        "swap_before_mib": swap_before,
        "swap_after_mib": swap_after,
        "swap_delta_mib": swap_delta,
        "checks": check_results,
        "mv_bench": mv_summary,
        "all_passed": all_passed,
    }

    diff: Optional[Dict[str, Any]] = None
    if args.compare:
        base_path = Path(args.compare).expanduser().resolve()
        try:
            baseline = json.loads(base_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: failed to load baseline '{base_path}': {exc}", file=sys.stderr)
            return 1
        diff = compare_reports(report, baseline, regression_pct=args.regression_pct)
        report["comparison"] = diff

    if args.save:
        out_path = Path(args.save).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(format_summary(report, diff))

    if args.fail_on_regression:
        if not all_passed or (diff is not None and diff["has_regression"]):
            return 2
        return 0
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
