#!/usr/bin/env python3
"""Unit and mocked end-to-end tests for tools/bench_m4_quick.py (pure stdlib, zero GPU)."""

from __future__ import annotations

import http.server
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_m4_quick as bench  # noqa: E402


GOOD_MERGE_INTERVALS = """```python
def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    out = [intervals[0][:]]
    for s, e in intervals[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
```"""

GOOD_MAX_SLIDING_WINDOW = """```python
from collections import deque

def max_sliding_window(nums: list[int], k: int) -> list[int]:
    if not nums or k <= 0:
        return []
    dq = deque()
    out = []
    for i, x in enumerate(nums):
        while dq and dq[0] <= i - k:
            dq.popleft()
        while dq and nums[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out
```"""


class MockOpenAIState:
    def __init__(
        self,
        *,
        api_key: str | None = "test-secret",
        model_id: str = "mock-qwen4-p3",
        engine_log: Path | None = None,
        inject_cross_bleed: bool = False,
        inject_cross_bleed_turn: int | None = None,
        inject_pressure_turn: int | None = None,
        ttft_delay_per_turn_s: float = 0.0,
        reject_reasoning_effort: bool = False,
    ) -> None:
        self.api_key = api_key
        self.model_id = model_id
        self.engine_log = engine_log
        self.inject_cross_bleed = inject_cross_bleed
        self.inject_cross_bleed_turn = inject_cross_bleed_turn
        self.inject_pressure_turn = inject_pressure_turn
        self.ttft_delay_per_turn_s = ttft_delay_per_turn_s
        self.reject_reasoning_effort = reject_reasoning_effort
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.trace_events: list[dict] = []
        self.trace_enabled: bool = False
        self.trace_get_count: int = 0
        self.in_flight = 0
        self.max_in_flight = 0

    def append_log(self, line: str) -> None:
        if not self.engine_log:
            return
        with self.lock:
            with self.engine_log.open("a", encoding="utf-8") as f:
                f.write(line.rstrip("\n") + "\n")


def _make_handler(state: MockOpenAIState):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            pass

        def _check_auth(self) -> bool:
            if state.api_key:
                want = f"Bearer {state.api_key}"
                if self.headers.get("Authorization") != want:
                    body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": state.model_id}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/v1/trace") and state.trace_enabled:
                with state.lock:
                    state.trace_get_count += 1
                    events = list(state.trace_events)
                body = json.dumps({
                    "schema": "polystrata.trace/v1",
                    "server_time_ms": int(time.time() * 1000),
                    "engine": {
                        "model": state.model_id,
                        "backend": "metal",
                        "binary_trace": True,
                        "max_context": 32768,
                    },
                    "events": events,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length") or "0")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))

            if state.reject_reasoning_effort and "reasoning_effort" in payload:
                err = json.dumps({"error": "unknown field reasoning_effort"}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            with state.lock:
                state.requests.append(payload)
                state.in_flight += 1
                state.max_in_flight = max(state.max_in_flight, state.in_flight)
                if state.trace_enabled:
                    now_ms = int(time.time() * 1000)
                    state.trace_events.append({
                        "kind": "decode_window",
                        "ts_ms": now_ms,
                        "dur_ms": 250.0,
                        "tokens": 8,
                        "total_generated": len(state.requests) * 8,
                        "gpu_experts": 160,
                        "cpu_experts": 40,
                        "tmac_cpu_experts": 10,
                        "batch_cached": 0,
                        "batch_staged": 0,
                        "swapped_experts": 1,
                        "htod_bytes": 0,
                        "cpu_ms": 40.0,
                        "route_wait_ms": 15.0,
                        "stage_wait_ms": 0.0,
                    })

            try:
                content, reasoning, tool_calls, delay, prefill_delay = self._synthesize(payload)
                chunks = self._build_sse_chunks(content, reasoning, tool_calls, prompt_tokens=128)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                if prefill_delay > 0:
                    time.sleep(prefill_delay)
                for chunk in chunks:
                    if delay > 0:
                        time.sleep(delay)
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
            finally:
                with state.lock:
                    state.in_flight -= 1

        def _synthesize(self, payload: dict) -> tuple[str, str, list[dict] | None, float, float]:
            msgs = payload.get("messages") or []
            user_txt = msgs[-1].get("content", "") if msgs else ""
            sys_txt = msgs[0].get("content", "") if msgs and msgs[0].get("role") == "system" else ""
            all_hist_txt = "\n".join(m.get("content", "") for m in msgs)
            tools = payload.get("tools") or []

            # Detect multi-turn concurrent stream requests
            m_stream = re.search(r"stream=(stream_[a-z])\s*\|\s*turn=(\d+)", user_txt)
            if "SHARED_KEY_404" in sys_txt and m_stream:
                sname = m_stream.group(1)
                turn_idx = int(m_stream.group(2))
                restored_toks = 8000 + (turn_idx - 1) * 1500
                cow_ms = 20.0 + turn_idx * 2.5
                state.append_log(
                    f"strata-poly: conversation cache: restored {restored_toks} tokens (shared prefix) [CoW] "
                    f"in {cow_ms:.1f} ms; parked=1 bytes=409600000 evictions=0"
                )
                if state.inject_pressure_turn == turn_idx and sname == "stream_a":
                    state.append_log(
                        "strata-poly: host RAM pressure (avail=2100 MiB < soft_floor=3072 MiB): released 64 MiB"
                    )
                state.append_log(f"BDONE 0 48 stop {1200.0 + turn_idx * 100.0:.1f}")
                prefill_delay = state.ttft_delay_per_turn_s * max(0, turn_idx - 1)

                should_bleed = sname == "stream_a" and (
                    (state.inject_cross_bleed_turn is not None and turn_idx == state.inject_cross_bleed_turn)
                    or (state.inject_cross_bleed and state.inject_cross_bleed_turn is None and "SHARED_KEY_404" in user_txt)
                )
                bleed = " BUILD-MAPLE-4419" if should_bleed else ""

                if "SHARED_KEY_404" in user_txt:
                    # Final recall turn: verify Turn-1 build tag is actually present in conversation history!
                    tag_map = {
                        "stream_a": ("STREAM_A_BUILD_TAG", "BUILD-PINE-8831"),
                        "stream_b": ("STREAM_B_BUILD_TAG", "BUILD-MAPLE-4419"),
                        "stream_c": ("STREAM_C_BUILD_TAG", "BUILD-CEDAR-6104"),
                        "stream_d": ("STREAM_D_BUILD_TAG", "BUILD-BIRCH-2957"),
                    }
                    tag_key, tag_val = tag_map[sname]
                    recalled_tag = tag_val if tag_val in all_hist_txt else "MISSING_FROM_HISTORY"
                    return (
                        f"SHARED_KEY_404={bench.SHARED_KEY_VAL} {tag_key}={recalled_tag}{bleed}\n"
                        f"Turn {turn_idx} delta summarized for {sname} with isolated CoW paged KV blocks.",
                        "",
                        None,
                        0.012,
                        prefill_delay,
                    )
                return (
                    f"- Turn {turn_idx} delta for {sname} processed.{bleed}\n"
                    f"- Queue depth steady, cache hit stable, zero eviction stalls.",
                    "",
                    None,
                    0.012,
                    prefill_delay,
                )

            state.append_log(
                "strata serve: prompt 512 tokens = 256 reused + 256 read in 120 ms (2133.3 tok/s), "
                "64 generated in 2000 ms (32.0 tok/s), drafts accepted 40 of 48"
            )

            if tools:
                return (
                    "",
                    "",
                    [
                        {
                            "index": 0,
                            "id": "call_mock_1",
                            "type": "function",
                            "function": {
                                "name": "query_cluster_metrics",
                                "arguments": json.dumps({
                                    "cluster": "m4-prod-01",
                                    "window_minutes": 15,
                                    "include_swap": True,
                                }),
                            },
                        }
                    ],
                    0.002,
                    0.0,
                )

            if "PROJECT_CODENAME_7492" in user_txt:
                return f"The exact codename is {bench.LONGCTX_NEEDLE_VAL}. All subsystems stable.", "", None, 0.002, 0.0
            if "polystrata-edge" in user_txt:
                return (
                    '<think>checking schema</think>'
                    '{"service":"polystrata-edge","port":8443,"tls":true,"replicas":4,"tags":["metal","m4","moe"]}',
                    "",
                    None,
                    0.002,
                    0.0,
                )
            if "BUG-315" in user_txt:
                return (
                    json.dumps([
                        {"id": "BUG-104", "priority": 1, "owner": "Lin"},
                        {"id": "BUG-209", "priority": 2, "owner": "Maya"},
                        {"id": "BUG-315", "priority": 3, "owner": "Omar"},
                        {"id": "BUG-402", "priority": 4, "owner": "Zoe"},
                    ]),
                    "",
                    None,
                    0.002,
                    0.0,
                )
            if "ALPHA_CODE" in user_txt:
                return '{"alpha": "AMBER-19", "beta": "QUARTZ-42", "gamma": "BASALT-73"}', "", None, 0.002, 0.0
            if "ALPHA_BUDGET_MIB + BETA_BUDGET_MIB + GAMMA_BUDGET_MIB" in user_txt:
                return "4280 + 3150 + 1870 = 9300\nFINAL_ANSWER: 9300", "adding three budgets", None, 0.002, 0.0
            if "ALPHA_BUDGET_MIB - GAMMA_BUDGET_MIB" in user_txt:
                return "4280 - 1870 = 2410\nFINAL_ANSWER: 2410", "subtracting gamma from alpha", None, 0.002, 0.0
            if "merge_intervals" in user_txt:
                return GOOD_MERGE_INTERVALS, "", None, 0.002, 0.0
            if "max_sliding_window" in user_txt:
                return GOOD_MAX_SLIDING_WINDOW, "", None, 0.002, 0.0
            if "40 MoE layers" in user_txt:
                return "40 * 0.60 + 6.0 = 30 ms.\nFINAL_ANSWER: 30", "checking overlap max", None, 0.002, 0.0
            if "Five servers A, B, C, D, E" in user_txt:
                return "E=1, D=2, B=3, C=4, A=5.\nFINAL_ANSWER: 5", "solving constraints", None, 0.002, 0.0
            if payload.get("reasoning_effort") == "low":
                return "Throughput is 20.0 tok/s with ~1.7 tok/step.", "computing 256 / 12.8", None, 0.002, 0.0
            return "Unified memory lets CPU and GPU share a single physical address space cleanly.", "", None, 0.002, 0.0

        def _build_sse_chunks(
            self,
            content: str,
            reasoning: str,
            tool_calls: list[dict] | None,
            prompt_tokens: int,
        ) -> list[str]:
            out: list[str] = []
            comp = 0
            if reasoning:
                for tok in reasoning.split(" "):
                    comp += 1
                    out.append(
                        "data: "
                        + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": tok + " "}}]})
                        + "\n\n"
                    )
            if tool_calls:
                tc = tool_calls[0]
                args_str = tc["function"]["arguments"]
                mid = len(args_str) // 2
                comp += 2
                out.append(
                    "data: "
                    + json.dumps({
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": {"name": tc["function"]["name"], "arguments": args_str[:mid]},
                                }]
                            },
                        }]
                    })
                    + "\n\n"
                )
                out.append(
                    "data: "
                    + json.dumps({
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "function": {"arguments": args_str[mid:]},
                                }]
                            },
                        }]
                    })
                    + "\n\n"
                )
            elif content:
                # Split into ~6 chunks to exercise streaming decode timing
                step = max(1, len(content) // 6)
                for i in range(0, len(content), step):
                    comp += 1
                    out.append(
                        "data: "
                        + json.dumps({"choices": [{"index": 0, "delta": {"content": content[i : i + step]}}]})
                        + "\n\n"
                    )
            out.append(
                "data: "
                + json.dumps({
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": max(comp, 4)},
                })
                + "\n\n"
            )
            out.append("data: [DONE]\n\n")
            return out

    return Handler


class MockServerFixture:
    def __init__(self, state: MockOpenAIState) -> None:
        self.state = state
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.srv.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> MockServerFixture:
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=5)


class TestParsersAndTelemetry(unittest.TestCase):
    def test_parse_macos_swapusage_units(self):
        self.assertAlmostEqual(
            bench.parse_macos_swapusage("total = 8192.00M  used = 6280.50M  free = 1911.50M  (encrypted)"),
            6280.5,
        )
        self.assertAlmostEqual(
            bench.parse_macos_swapusage("total = 8.00G  used = 1.50G  free = 6.50G"),
            1536.0,
        )
        self.assertAlmostEqual(
            bench.parse_macos_swapusage("total = 2048.00K  used = 512.00K  free = 1536.00K"),
            0.5,
        )
        self.assertIsNone(bench.parse_macos_swapusage("unavailable"))

    def test_get_swap_non_macos_fallback(self):
        with mock.patch.object(bench.sys, "platform", "freebsd14"):
            self.assertIsNone(bench.get_swap_used_mib())
        self.assertIsNone(bench.swap_delta(None, 100.0))
        self.assertEqual(bench.swap_delta(100.0, 75.5), -24.5)

    def test_strip_thinking(self):
        self.assertEqual(bench.strip_thinking("<think>step 1\nstep 2</think>FINAL_ANSWER: 42"), "FINAL_ANSWER: 42")
        self.assertEqual(bench.strip_thinking("plain answer"), "plain answer")
        self.assertEqual(bench.strip_thinking("answer before <think>unclosed"), "answer before")
        self.assertEqual(bench.strip_thinking("<think>only unclosed"), "only unclosed")

    def test_parse_serve_line_and_gate_status(self):
        active = bench.parse_serve_line(
            "strata serve: prompt 312 tokens = 128 reused + 184 read in 900 ms (204.4 tok/s), "
            "200 generated in 6500 ms (30.8 tok/s), drafts accepted 110 of 130"
        )
        self.assertEqual(active["prompt_tokens"], 312)
        self.assertEqual(active["reused_tokens"], 128)
        self.assertEqual(active["engine_decode_tps"], 30.8)
        self.assertEqual(active["draft_accepted"], 110)
        self.assertEqual(active["draft_total"], 130)
        self.assertEqual(active["guesses_gate_status"], "ACTIVE")

        throttled = bench.parse_serve_line(
            "strata serve: prompt 100 tokens = 0 reused + 100 read in 100 ms (1000.0 tok/s), "
            "200 generated in 8000 ms (25.0 tok/s), drafts accepted 4 of 12"
        )
        self.assertEqual(throttled["guesses_gate_status"], "SHUT_OFF_OR_THROTTLED")

    def test_engine_log_cursor_incremental_and_truncation(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "engine.log"
            log.write_text(
                "strata-poly: loaded in 5.8 s; 4720 of 10496 routed experts in VRAM (5.1 GiB), 7 CPU threads\n",
                encoding="utf-8",
            )
            cursor = bench.EngineLogCursor(log)
            banner = cursor.read_banner()
            self.assertEqual(banner["vram_experts"], 4720)
            self.assertEqual(banner["total_experts"], 10496)
            self.assertEqual(banner["vram_gib"], 5.1)

            off1 = cursor.mark()
            with log.open("a", encoding="utf-8") as f:
                f.write(
                    "strata-poly: conversation cache: restored 6161 tokens (shared prefix) [CoW] in 27.1 ms; "
                    "parked=1 bytes=538000000 evictions=0\n"
                )
                f.write("strata-poly: host RAM pressure (avail=2200 MiB < soft_floor=3072 MiB): released 128 MiB\n")
                f.write("strata-poly: --snap-dtype fp16 detected value > 65504; permanently switching to bf16\n")
                f.write("BDONE 1 96 stop 5420.5\n")
            s1 = cursor.read_since(off1)
            self.assertEqual(s1["cow_restore_count"], 1)
            self.assertEqual(s1["cow_restore_ms_avg"], 27.1)
            self.assertEqual(s1["host_ram_pressure_count"], 1)
            self.assertEqual(s1["ovf_count"], 1)
            self.assertEqual(s1["bdone_count"], 1)
            self.assertEqual(s1["bdone_events"][0]["produced"], 96)

            # Simulate log truncation/rotation: offset resets to 0 cleanly
            off2 = cursor.mark()
            log.write_text("BDONE 0 32 stop 1100.0\n", encoding="utf-8")
            s2 = cursor.read_since(off2)
            self.assertEqual(s2["bdone_count"], 1)
            self.assertEqual(s2["bdone_events"][0]["slot"], 0)


class TestSafetyGuardsAndManagedConfig(unittest.TestCase):
    def test_competing_process_guard(self):
        fake_hit = subprocess.CompletedProcess(["pgrep", "-x", "strata-poly"], 0, "12345\n", "")
        fake_miss = subprocess.CompletedProcess(["pgrep", "-x", "llama-server"], 1, "", "")
        with mock.patch.object(bench.subprocess, "run", side_effect=[fake_hit, fake_miss]):
            with self.assertRaises(RuntimeError) as ctx:
                bench.assert_no_competing_processes(allow_concurrent_proc=False)
            self.assertIn("strata-poly", str(ctx.exception))
            self.assertIn("12345", str(ctx.exception))

        # Allowed override skips pgrep check
        bench.assert_no_competing_processes(allow_concurrent_proc=True)

    def test_managed_presets_and_temp_profile_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            src_prof = Path(td) / "orig-profile.txt"
            src_prof.write_text("0 0 100\n", encoding="utf-8")
            for preset in ("m4-16gb-p3", "m4-16gb-v6", "m4-16gb-lossless", "m4-16gb-single16k"):
                srv = bench.ManagedServer(
                    exe=str(Path(td) / "strata-poly"),
                    model_path=str(Path(td) / "model.gguf"),
                    preset=preset,
                    expert_profile=str(src_prof),
                    extra_args=["--threads", "6"],
                    extra_env={"CUSTOM_FLAG": "1"},
                )
                run_dir = Path(td) / f"run_{preset}"
                run_dir.mkdir()
                cfg_path, cfg, env = srv.build_config(run_dir)
                self.assertTrue(cfg_path.exists())
                # Winning M4 policy: never inject --ram-experts-mib -1 or --pool-uncached by default
                self.assertNotIn("--ram-experts-mib", cfg["args"])
                self.assertNotIn("--pool-uncached", cfg["args"])
                self.assertEqual(env["STRATA_NEON_DOT_ROWS"], "1")
                self.assertEqual(env["STRATA_METAL_IQ3S_K1"], "1")
                self.assertEqual(env["CUSTOM_FLAG"], "1")
                # Profile must be copied to temp dir, not pointing at original
                idx = cfg["args"].index("--expert-profile")
                self.assertNotEqual(Path(cfg["args"][idx + 1]).resolve(), src_prof.resolve())

    def test_m4_16gb_p3_aligned_and_v6_draft_vocab_resolution(self):
        p3 = bench.PRESETS["m4-16gb-p3"]
        v6 = bench.PRESETS["m4-16gb-v6"]

        # m4-16gb-p3 carries the live-48496d4 prefill/consensus flags and stays default-off for --swap-adaptive.
        def _flag_pair(args: list[str], flag: str) -> str:
            idx = args.index(flag)
            return args[idx + 1]

        self.assertEqual(_flag_pair(p3["args"], "--prefill-cache-bias"), "1.0")
        self.assertEqual(_flag_pair(p3["args"], "--prefill-cache-bias-max"), "2048")
        self.assertIn("--prefill-prefetch", p3["args"])
        self.assertEqual(_flag_pair(p3["args"], "--consensus-bias"), "0.8")
        self.assertNotIn("--swap-adaptive", p3["args"])

        # m4-16gb-v6 mirrors m4-16gb-p3 + --swap-adaptive + optional draft_vocab + v6 opt-in Metal kernels.
        self.assertEqual(v6["args"], p3["args"] + ["--swap-adaptive"])
        self.assertEqual(v6["parallel"], p3["parallel"])
        self.assertEqual(v6["server_config"], p3["server_config"])
        self.assertEqual(
            v6["env"],
            {
                **p3["env"],
                "STRATA_METAL_STAGE_RING": "1",
                "STRATA_METAL_MUL_AT": "1",
                "STRATA_METAL_GR_FUSED": "1",
            },
        )
        self.assertEqual(v6.get("draft_vocab"), "data/draft_vocab.bin")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            clean_env = {
                k: v for k, v in os.environ.items()
                if k not in ("STRATA_POLY_DF2_VOCAB", "STRATA_QWEN4_DRAFT_VOCAB_FILE")
            }
            with mock.patch.dict(os.environ, clean_env, clear=True):
                # Case 1: draft_vocab file present under terminal_dir -> resolved and appended.
                term_with = td_path / "term_with"
                dv_file = term_with / "data" / "draft_vocab.bin"
                dv_file.parent.mkdir(parents=True)
                dv_file.write_bytes(b"\x00\x00\x00\x00")
                run_with = td_path / "run_with"
                run_with.mkdir()
                srv_with = bench.ManagedServer(
                    exe=str(td_path / "strata-poly"),
                    model_path=str(td_path / "model.gguf"),
                    preset="m4-16gb-v6",
                    terminal_dir=str(term_with),
                )
                _, cfg_with, _ = srv_with.build_config(run_with)
                self.assertIn("--swap-adaptive", cfg_with["args"])
                self.assertEqual(_flag_pair(cfg_with["args"], "--draft-vocab-file"), str(dv_file.resolve()))

                # Case 2: draft_vocab file missing -> cleanly omitted without crashing.
                term_empty = td_path / "term_empty"
                term_empty.mkdir()
                run_empty = td_path / "run_empty"
                run_empty.mkdir()
                srv_empty = bench.ManagedServer(
                    exe=str(td_path / "strata-poly"),
                    model_path=str(td_path / "model.gguf"),
                    preset="m4-16gb-v6",
                    terminal_dir=str(term_empty),
                )
                _, cfg_empty, _ = srv_empty.build_config(run_empty)
                self.assertIn("--swap-adaptive", cfg_empty["args"])
                self.assertNotIn("--draft-vocab-file", cfg_empty["args"])

                # Case 3: explicit --draft-vocab-file in extra_args -> preset does not duplicate it.
                custom_dv = td_path / "custom_vocab.bin"
                custom_dv.write_bytes(b"\x01\x00\x00\x00")
                run_override = td_path / "run_override"
                run_override.mkdir()
                srv_override = bench.ManagedServer(
                    exe=str(td_path / "strata-poly"),
                    model_path=str(td_path / "model.gguf"),
                    preset="m4-16gb-v6",
                    terminal_dir=str(term_with),
                    extra_args=["--draft-vocab-file", str(custom_dv)],
                )
                _, cfg_override, _ = srv_override.build_config(run_override)
                self.assertEqual(cfg_override["args"].count("--draft-vocab-file"), 1)
                self.assertEqual(_flag_pair(cfg_override["args"], "--draft-vocab-file"), str(custom_dv))

                # Case 4: conflicting --draft-vocab CLI flags (separate or =form) suppress auto --draft-vocab-file.
                for idx, extra in enumerate((["--draft-vocab", "65536"], ["--draft-vocab=65536"])):
                    run_dv = td_path / f"run_dv_{idx}"
                    run_dv.mkdir()
                    srv_dv = bench.ManagedServer(
                        exe=str(td_path / "strata-poly"),
                        model_path=str(td_path / "model.gguf"),
                        preset="m4-16gb-v6",
                        terminal_dir=str(term_with),
                        extra_args=extra,
                    )
                    _, cfg_dv, _ = srv_dv.build_config(run_dv)
                    self.assertNotIn("--draft-vocab-file", cfg_dv["args"])

                # Case 5: conflicting env vars (extra_env or inherited os.environ) suppress auto --draft-vocab-file.
                for idx, extra_env in enumerate((
                    {"STRATA_POLY_DF2_VOCAB": "65536"},
                    {"STRATA_QWEN4_DRAFT_VOCAB_FILE": str(custom_dv)},
                )):
                    run_env = td_path / f"run_env_{idx}"
                    run_env.mkdir()
                    srv_env = bench.ManagedServer(
                        exe=str(td_path / "strata-poly"),
                        model_path=str(td_path / "model.gguf"),
                        preset="m4-16gb-v6",
                        terminal_dir=str(term_with),
                        extra_env=extra_env,
                    )
                    _, cfg_env, _ = srv_env.build_config(run_env)
                    self.assertNotIn("--draft-vocab-file", cfg_env["args"])

            # Inherited os.environ suppresses auto --draft-vocab-file unless explicitly cleared by extra_env.
            with mock.patch.dict(os.environ, {**clean_env, "STRATA_POLY_DF2_VOCAB": "65536"}, clear=True):
                run_inh = td_path / "run_inh"
                run_inh.mkdir()
                srv_inh = bench.ManagedServer(
                    exe=str(td_path / "strata-poly"),
                    model_path=str(td_path / "model.gguf"),
                    preset="m4-16gb-v6",
                    terminal_dir=str(term_with),
                )
                _, cfg_inh, _ = srv_inh.build_config(run_inh)
                self.assertNotIn("--draft-vocab-file", cfg_inh["args"])

                run_clr = td_path / "run_clr"
                run_clr.mkdir()
                srv_clr = bench.ManagedServer(
                    exe=str(td_path / "strata-poly"),
                    model_path=str(td_path / "model.gguf"),
                    preset="m4-16gb-v6",
                    terminal_dir=str(term_with),
                    extra_env={"STRATA_POLY_DF2_VOCAB": ""},
                )
                _, cfg_clr, _ = srv_clr.build_config(run_clr)
                self.assertEqual(_flag_pair(cfg_clr["args"], "--draft-vocab-file"), str(dv_file.resolve()))

    def test_parse_suites_and_env(self):
        self.assertEqual(bench.parse_suites_arg("all"), list(bench.ALL_SUITES))
        self.assertEqual(bench.parse_suites_arg("quality, single, quality"), ["quality", "single"])
        with self.assertRaises(ValueError):
            bench.parse_suites_arg("bogus")
        self.assertEqual(bench.parse_env_pairs(["A=1", "B=x=y"]), {"A": "1", "B": "x=y"})
        with self.assertRaises(ValueError):
            bench.parse_env_pairs(["NOEQUALS"])


class TestQualityGraders(unittest.TestCase):
    def test_q01_json_object(self):
        ok, _ = bench.grade_q01_json_object({
            "final_text": '{"service":"polystrata","port":8080,"tls":true,"replicas":2,"tags":["a","b","c"]}'
        })
        self.assertTrue(ok)
        # Markdown fence must fail strict raw JSON check
        ok_fence, reason = bench.grade_q01_json_object({
            "final_text": '```json\n{"service":"s","port":8080,"tls":true,"replicas":2,"tags":["a","b","c"]}\n```'
        })
        self.assertFalse(ok_fence)
        self.assertIn("fence", reason)
        # Bool for int port must fail
        ok_bool, _ = bench.grade_q01_json_object({
            "final_text": '{"service":"s","port":true,"tls":true,"replicas":2,"tags":["a","b","c"]}'
        })
        self.assertFalse(ok_bool)

    def test_q02_json_array(self):
        good = json.dumps([
            {"id": "BUG-104", "priority": 1, "owner": "Lin"},
            {"id": "BUG-209", "priority": 2, "owner": "Maya"},
            {"id": "BUG-315", "priority": 3, "owner": "Omar"},
            {"id": "BUG-402", "priority": 4, "owner": "Zoe"},
        ])
        self.assertTrue(bench.grade_q02_json_array({"final_text": good})[0])
        unsorted = json.dumps([
            {"id": "BUG-209", "priority": 2, "owner": "Maya"},
            {"id": "BUG-104", "priority": 1, "owner": "Lin"},
            {"id": "BUG-315", "priority": 3, "owner": "Omar"},
            {"id": "BUG-402", "priority": 4, "owner": "Zoe"},
        ])
        self.assertFalse(bench.grade_q02_json_array({"final_text": unsorted})[0])

    def test_q03_tool_call_primary_and_fallback(self):
        primary = {
            "final_text": "",
            "tool_calls": [{
                "function": {
                    "name": "query_cluster_metrics",
                    "arguments": '{"cluster": "m4-prod-01", "window_minutes": 15, "include_swap": true}',
                }
            }],
        }
        ok, msg = bench.grade_q03_tool_call(primary)
        self.assertTrue(ok, msg)
        self.assertIn("tool_calls", msg)

        fallback = {
            "final_text": '{"name": "query_cluster_metrics", "arguments": {"cluster": "m4-prod-01", "window_minutes": 15, "include_swap": true}}',
            "tool_calls": [],
        }
        ok_fb, msg_fb = bench.grade_q03_tool_call(fallback)
        self.assertTrue(ok_fb, msg_fb)
        self.assertIn("content_fallback", msg_fb)

        bad = {"final_text": "sure, checking cluster", "tool_calls": []}
        self.assertFalse(bench.grade_q03_tool_call(bad)[0])

    def test_q07_q08_isolated_code_execution(self):
        ok1, msg1 = bench.run_isolated_python_code(
            bench.extract_python_code(GOOD_MERGE_INTERVALS), bench.MERGE_INTERVALS_ASSERTS
        )
        self.assertTrue(ok1, msg1)
        ok2, msg2 = bench.run_isolated_python_code(
            bench.extract_python_code(GOOD_MAX_SLIDING_WINDOW), bench.MAX_SLIDING_WINDOW_ASSERTS
        )
        self.assertTrue(ok2, msg2)
        bad_ok, _ = bench.run_isolated_python_code("def merge_intervals(x): return x", bench.MERGE_INTERVALS_ASSERTS)
        self.assertFalse(bad_ok)
        to_ok, to_msg = bench.run_isolated_python_code(
            "def merge_intervals(x):\n    while True: pass", bench.MERGE_INTERVALS_ASSERTS, timeout_s=0.3
        )
        self.assertFalse(to_ok)
        self.assertIn("timed out", to_msg)

    def test_exact_number_grader(self):
        self.assertTrue(bench.grade_exact_number({"final_text": "Result.\nFINAL_ANSWER: 30"}, 30.0)[0])
        self.assertTrue(bench.grade_exact_number({"final_text": "<think>calc 29?</think>FINAL_ANSWER: 30"}, 30.0)[0])
        self.assertTrue(bench.grade_exact_number({"final_text": "FINAL_ANSWER: **9,300**"}, 9300.0)[0])
        self.assertFalse(bench.grade_exact_number({"final_text": "FINAL_ANSWER: 29"}, 30.0)[0])

    def test_extract_final_number_ignores_hyphenated_identifiers(self):
        # Bug #2 regression: hyphenated codes like AMBER-19 / BASALT-73 must never parse as -19 / -73
        self.assertIsNone(bench.extract_final_number("Found AMBER-19 and BASALT-73 in ledger"))
        self.assertIsNone(bench.extract_final_number("BUG-315 m4-prod-01 BUILD-MAPLE-4419"))
        self.assertEqual(
            bench.extract_final_number("Sum is 4280 + 3150 + 1870 = 9,300 (codes AMBER-19, BASALT-73)."),
            9300.0,
        )
        self.assertEqual(
            bench.extract_final_number("4280 - 1870 = 2410 from BASALT-73"),
            2410.0,
        )
        self.assertEqual(bench.extract_final_number("**A = 5**"), 5.0)
        self.assertEqual(bench.extract_final_number("Temperature delta = -19"), -19.0)

    def test_calibrated_corpus_density_and_cli_defaults(self):
        # Bug #3 regression: ~2.75 chars/token calibration (not 4.0 chars/token) + crisp daytime defaults
        self.assertAlmostEqual(bench.CHARS_PER_TOKEN, 2.75)
        doc_12k = bench.build_deterministic_corpus(12000, [(0.5, "FACT_LINE")])
        self.assertGreater(len(doc_12k), 30000)
        self.assertLess(len(doc_12k), 36000)
        delta_1k = bench.build_turn_tool_output("stream_a", 1, 0, 1000)
        self.assertGreater(len(delta_1k), 2300)
        self.assertLess(len(delta_1k), 3300)

        args = bench.build_arg_parser().parse_args(["--url", "http://127.0.0.1:8080"])
        self.assertEqual(args.longctx_tokens, 12000)
        self.assertEqual(args.shared_prefix_tokens, 6000)
        self.assertEqual(args.concurrent_turn_tokens, 1000)
        self.assertEqual(args.quality_longctx_tokens, 8000)


class TestConcurrentTiming(unittest.TestCase):
    def run_timed_turns(self, first_delay):
        # Each concurrent reader advances its own clock as it receives two SSE chunks.
        class Clock(threading.local):
            now = 0.0

            def monotonic(self):
                return self.now

        clock = Clock()
        delays = (first_delay, 0.250, 0.375, 0.500)

        def chunks(delay):
            clock.now += delay
            yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n'
            clock.now += 0.250
            yield b'data: {"choices":[{"delta":{"content":"last"}}]}\n'
            yield b'data: [DONE]\n'

        @contextmanager
        def response(request, timeout):
            prompt = json.loads(request.data)["messages"][-1]["content"]
            turn = re.search(r"stream=stream_[a-z] \| turn=(\d+)", prompt)
            yield chunks(delays[int(turn[1]) - 1] if turn else 0.0)  # Prefix priming has no turn number.

        with mock.patch.object(bench, "time", clock), mock.patch.object(bench.urllib.request, "urlopen", response), \
                mock.patch.object(bench, "get_swap_used_mib", return_value=None):
            return bench.run_suite_concurrent(
                "http://localhost", "mock", None, bench.EngineLogCursor(None), timeout_s=30,
                shared_prefix_tokens=300, concurrency=2, concurrent_turns=4, concurrent_turn_tokens=100,
            )

    def test_concurrent_ttft_drift_and_decode_window(self):
        res = self.run_timed_turns(0.125)
        self.assertEqual([t["ttft_ms"] for t in res["turns"]], [125, 250, 375, 500])
        self.assertEqual(res["ttft_drift_ratio"], 4.0)
        self.assertEqual(res["turns"][3]["agg_decode_window_s"], 0.25)
        self.assertEqual(res["turns"][3]["agg_decode_tps"], 12.0)
        self.assertEqual(res["turns"][3]["agg_tps"], 5.33)
        self.assertGreater(res["agg_decode_tps"], res["mean_agg_tps"])

    def test_zero_initial_ttft_has_no_drift_ratio(self):
        res = self.run_timed_turns(0.0)
        self.assertEqual(res["turns"][0]["ttft_ms"], 0.0)
        self.assertEqual(res["turns"][-1]["ttft_ms"], 500.0)
        self.assertIsNone(res["ttft_drift_ratio"])


class TestMockServerEndToEnd(unittest.TestCase):
    def assert_reported_drift(self, suite):
        first = suite["turns"][0]["ttft_ms"]
        last = suite["turns"][-1]["ttft_ms"]
        self.assertGreaterEqual(first, 0)
        self.assertEqual(suite["ttft_drift_ratio"], round(last / first, 3) if first else None)

    def test_full_attach_mode_all_four_suites_save_and_compare(self):
        with tempfile.TemporaryDirectory() as td:
            eng_log = Path(td) / "engine.log"
            eng_log.write_text(
                "strata-poly: loaded in 4.2 s; 4720 of 10496 routed experts in VRAM (5.1 GiB), 7 CPU threads\n",
                encoding="utf-8",
            )
            save_path = Path(td) / "run1.json"
            state = MockOpenAIState(api_key="k123", engine_log=eng_log)

            with MockServerFixture(state) as mock_srv:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = bench.main([
                        "--url", mock_srv.url,
                        "--api-key", "k123",
                        "--engine-log", str(eng_log),
                        "--suites", "all",
                        "--longctx-tokens", "600",
                        "--shared-prefix-tokens", "400",
                        "--concurrent-turns", "4",
                        "--concurrent-turn-tokens", "120",
                        "--quality-longctx-tokens", "500",
                        "--save", str(save_path),
                    ])
                self.assertEqual(rc, 0, buf.getvalue())
                summary_text = buf.getvalue()

            report = json.loads(save_path.read_text(encoding="utf-8"))
            self.assertEqual(report["model"], "mock-qwen4-p3")
            self.assertEqual(report["mode"], "attach")
            self.assertEqual(report["engine"]["vram_experts"], 4720)
            self.assertGreaterEqual(report["engine"]["cow_restore_count"], 8)
            self.assertEqual(report["engine"]["host_ram_pressure_count"], 0)
            self.assertEqual(report["engine"]["ovf_count"], 0)

            self.assertTrue(report["suites"]["longctx"]["needle_pass"])
            cc = report["suites"]["concurrent"]
            self.assertEqual(cc["concurrent_turns"], 4)
            self.assertEqual(len(cc["turns"]), 4)
            self.assertTrue(cc["cow_isolation_pass"])
            self.assertGreater(cc["mean_agg_tps"], 0)
            self.assertGreater(cc["final_turn_agg_tps"], 0)
            self.assertGreater(cc["agg_decode_tps"], 0)
            self.assert_reported_drift(cc)
            self.assertEqual([t["max_tokens"] for t in cc["turns"]], [128, 128, 128, 256])
            self.assertIn("[progress]", summary_text)
            self.assertIn("agg_decode=", summary_text)
            self.assertIn("trajectory:", summary_text)
            self.assertIn("ttft_drift=", summary_text)
            self.assertIn("swap_drift=", summary_text)

            # Bug #1 regression: concurrent prompts must use harmless build tags (zero credential/PIN/secret wording)
            conc_reqs = [
                req for req in state.requests
                if "stream=stream_" in req["messages"][-1].get("content", "")
            ]
            self.assertEqual(len(conc_reqs), 8)
            for req in conc_reqs:
                combined = "\n".join(m.get("content", "") for m in req["messages"]).lower()
                self.assertNotRegex(combined, r"\b(credential|credentials|pin|pins|secret)\b")

            # Bug #2 regression: verify q05/q06 max_tokens=192 + reasoning_effort=none and q09/q10 max_tokens=320
            q_reqs = {
                "q05": next(r for r in state.requests if "ALPHA_BUDGET_MIB + BETA_BUDGET_MIB" in r["messages"][-1].get("content", "")),
                "q06": next(r for r in state.requests if "ALPHA_BUDGET_MIB - GAMMA_BUDGET_MIB" in r["messages"][-1].get("content", "")),
                "q09": next(r for r in state.requests if "40 MoE layers" in r["messages"][-1].get("content", "")),
                "q10": next(r for r in state.requests if "Five servers A, B, C, D, E" in r["messages"][-1].get("content", "")),
            }
            self.assertEqual(q_reqs["q05"]["max_tokens"], 192)
            self.assertEqual(q_reqs["q05"]["reasoning_effort"], "none")
            self.assertEqual(q_reqs["q06"]["max_tokens"], 192)
            self.assertEqual(q_reqs["q06"]["reasoning_effort"], "none")
            self.assertEqual(q_reqs["q09"]["max_tokens"], 320)
            self.assertEqual(q_reqs["q10"]["max_tokens"], 320)

            # Verify multi-turn message history actually grew across turns (2 -> 4 -> 6 -> 8 messages)
            stream_a_msg_lens = [
                len(req["messages"])
                for req in state.requests
                if "stream=stream_a" in req["messages"][-1].get("content", "")
            ]
            self.assertEqual(stream_a_msg_lens, [2, 4, 6, 8])

            self.assertGreaterEqual(state.max_in_flight, 2, "concurrent streams must overlap in flight")
            self.assertEqual(report["suites"]["quality"]["passed"], 10, report["suites"]["quality"]["probes"])
            self.assertEqual(report["suites"]["quality"]["total"], 10)

            # Verify --compare against itself exits 0 with SAME badges and Concurrent agg decode row
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = bench.main(["--diff-only", str(save_path), str(save_path), "--fail-on-regression"])
            self.assertEqual(rc2, 0)
            self.assertIn("SAME", buf2.getvalue())
            self.assertIn("Concurrent agg decode", buf2.getvalue())
            self.assertNotIn("[progress]", buf2.getvalue())

    def test_multi_turn_concurrent_trajectory_drift_swap_and_pressure(self):
        with tempfile.TemporaryDirectory() as td:
            eng_log = Path(td) / "engine.log"
            eng_log.write_text("", encoding="utf-8")
            state = MockOpenAIState(
                api_key=None,
                engine_log=eng_log,
                ttft_delay_per_turn_s=0.04,
                inject_pressure_turn=3,
            )
            # Deterministic swap readings across: suite_before, before_t1, (t_before, t_after) x 4, suite_after
            swap_seq = [
                1000.0,  # suite_swap_before
                1010.0,  # swap_before_turn_1
                1010.0, 1030.0,  # Turn 1
                1030.0, 1065.0,  # Turn 2
                1065.0, 1120.0,  # Turn 3
                1120.0, 1190.0,  # Turn 4
                1190.0,  # suite_swap_after
            ]
            with MockServerFixture(state) as mock_srv:
                with mock.patch.object(bench, "get_swap_used_mib", side_effect=swap_seq):
                    res = bench.run_suite_concurrent(
                        mock_srv.url,
                        "mock-qwen4-p3",
                        None,
                        bench.EngineLogCursor(eng_log),
                        timeout_s=30.0,
                        shared_prefix_tokens=300,
                        concurrency=2,
                        concurrent_turns=4,
                        concurrent_turn_tokens=100,
                    )

            self.assertTrue(res["cow_isolation_pass"])
            self.assertEqual(len(res["turns"]), 4)
            # Real HTTP timings include scheduling jitter. TestConcurrentTiming controls the exact delays.
            self.assert_reported_drift(res)
            self.assertGreater(res["turns"][3]["ttft_ms"], 0)
            self.assertGreater(res["turns"][3]["agg_decode_tps"], 0)
            # Exact per-turn swap trajectory & Turn1->Turn4 swap_drift_mib
            self.assertEqual([t["swap_mib"] for t in res["turns"]], [1030.0, 1065.0, 1120.0, 1190.0])
            self.assertEqual(res["swap_before_turn_1_mib"], 1010.0)
            self.assertEqual(res["swap_after_turn_T_mib"], 1190.0)
            self.assertEqual(res["swap_drift_mib"], 180.0)
            # Engine-log pressure and per-turn [CoW] restore latency creep
            self.assertEqual(res["host_ram_pressure_count"], 1)
            self.assertEqual(res["turns"][2]["engine"]["host_ram_pressure_count"], 1)
            self.assertEqual(res["turns"][0]["engine"]["cow_restore_ms_avg"], 22.5)
            self.assertEqual(res["turns"][3]["engine"]["cow_restore_ms_avg"], 30.0)
            self.assertAlmostEqual(res["cow_restore_ms_avg"], 26.25, places=2)

    def test_cow_cross_bleed_detected_on_final_and_intermediate_turns(self):
        # Case 1: cross-bleed on final turn (Turn 3)
        state_final = MockOpenAIState(api_key=None, inject_cross_bleed=True)
        with MockServerFixture(state_final) as mock_srv:
            res = bench.run_suite_concurrent(
                mock_srv.url,
                "mock-qwen4-p3",
                None,
                bench.EngineLogCursor(None),
                timeout_s=30.0,
                shared_prefix_tokens=300,
                concurrency=2,
                concurrent_turns=3,
                concurrent_turn_tokens=100,
            )
        self.assertFalse(res["cow_isolation_pass"])
        self.assertTrue(res["turns"][0]["cow_isolation_pass"])
        self.assertFalse(res["turns"][2]["cow_isolation_pass"])
        self.assertFalse(res["streams"]["stream_a"]["isolation_pass"])
        self.assertEqual(res["streams"]["stream_a"]["cross_bleed_tags"], ["BUILD-MAPLE-4419"])

        # Case 2: cross-bleed on intermediate Turn 2 (even when final Turn 3 is clean)
        state_mid = MockOpenAIState(api_key=None, inject_cross_bleed_turn=2)
        with MockServerFixture(state_mid) as mock_srv:
            res_mid = bench.run_suite_concurrent(
                mock_srv.url,
                "mock-qwen4-p3",
                None,
                bench.EngineLogCursor(None),
                timeout_s=30.0,
                shared_prefix_tokens=300,
                concurrency=2,
                concurrent_turns=3,
                concurrent_turn_tokens=100,
            )
        self.assertFalse(res_mid["cow_isolation_pass"])
        self.assertFalse(res_mid["turns"][1]["cow_isolation_pass"])
        self.assertEqual(res_mid["turns"][1]["streams"]["stream_a"]["cross_bleed_tags"], ["BUILD-MAPLE-4419"])
        self.assertTrue(res_mid["turns"][2]["cow_isolation_pass"])

    def test_concurrent_turns_bounds_validation(self):
        with self.assertRaises(ValueError):
            bench.run_suite_concurrent(
                "http://127.0.0.1:1", "m", None, bench.EngineLogCursor(None), 5.0, concurrent_turns=0
            )
        with self.assertRaises(ValueError):
            bench.run_suite_concurrent(
                "http://127.0.0.1:1", "m", None, bench.EngineLogCursor(None), 5.0, concurrent_turns=9
            )
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                bench.main(["--url", "http://127.0.0.1:1", "--concurrent-turns", "9"])
        self.assertEqual(ctx.exception.code, 2)

    def test_graceful_retry_when_server_rejects_reasoning_effort(self):
        state = MockOpenAIState(api_key=None, reject_reasoning_effort=True)
        with MockServerFixture(state) as mock_srv:
            r = bench.stream_chat_completion(
                mock_srv.url,
                "mock-qwen4-p3",
                [{"role": "user", "content": "hello"}],
                max_tokens=32,
                reasoning_effort="low",
            )
        self.assertIn("Unified memory", r["final_text"])


class TestCompareAndRegressionGate(unittest.TestCase):
    def _sample(
        self,
        *,
        tps=30.0,
        warm_tps=28.0,
        mean_agg_tps=34.0,
        final_agg_tps=32.0,
        agg_decode_tps=40.0,
        ttft_drift=1.20,
        swap_drift=0.0,
        q_pass=10,
        needle=True,
        cow=True,
        swap=0.0,
    ):
        return {
            "headline": {
                "single_avg_decode_tps": tps,
                "single_avg_ttft_ms": 2200.0,
                "longctx_cold_ttft_ms": 8000.0,
                "longctx_warm_ttft_ms": 400.0,
                "longctx_warm_decode_tps": warm_tps,
                "longctx_needle_pass": needle,
                "concurrent_mean_agg_tps": mean_agg_tps,
                "concurrent_final_turn_agg_tps": final_agg_tps,
                "concurrent_agg_decode_tps": agg_decode_tps,
                "concurrent_per_stream_tps": mean_agg_tps / 2.0,
                "concurrent_ttft_drift_ratio": ttft_drift,
                "concurrent_swap_drift_mib": swap_drift,
                "concurrent_cow_isolation_pass": cow,
                "quality_passed": q_pass,
                "quality_total": 10,
                "swap_delta_mib": swap,
            }
        }

    def test_improved_and_same_pass_gate(self):
        base = self._sample()
        better = self._sample(
            tps=33.0,
            mean_agg_tps=38.0,
            final_agg_tps=36.0,
            agg_decode_tps=45.0,
            ttft_drift=1.05,
            swap_drift=-96.0,
            swap=-120.0,
        )
        diff = bench.compare_reports(base, better, regression_pct=5.0)
        self.assertFalse(diff["has_regression"])
        statuses = {r["key"]: r["status"] for r in diff["rows"]}
        self.assertEqual(statuses["single_avg_decode_tps"], "IMPROVED")
        self.assertEqual(statuses["concurrent_mean_agg_tps"], "IMPROVED")
        self.assertEqual(statuses["concurrent_final_turn_agg_tps"], "IMPROVED")
        self.assertEqual(statuses["concurrent_agg_decode_tps"], "IMPROVED")
        self.assertEqual(statuses["concurrent_ttft_drift_ratio"], "IMPROVED")
        self.assertEqual(statuses["concurrent_swap_drift_mib"], "IMPROVED")
        self.assertEqual(statuses["longctx_warm_decode_tps"], "SAME")
        self.assertEqual(statuses["swap_delta_mib"], "IMPROVED")

    def test_drift_regression_and_legacy_headline_compat(self):
        base = self._sample(ttft_drift=1.10, swap_drift=10.0)
        drifted = self._sample(ttft_drift=1.85, swap_drift=140.0)
        diff = bench.compare_reports(base, drifted, regression_pct=5.0)
        statuses = {r["key"]: r["status"] for r in diff["rows"]}
        self.assertEqual(statuses["concurrent_ttft_drift_ratio"], "REGRESSED")
        self.assertEqual(statuses["concurrent_swap_drift_mib"], "REGRESSED")
        # Legacy report using concurrent_agg_wall_tps still diffs cleanly
        legacy = {"headline": {"concurrent_agg_wall_tps": 30.0}}
        modern = {"headline": {"concurrent_mean_agg_tps": 34.0}}
        diff_leg = bench.compare_reports(legacy, modern, regression_pct=5.0)
        self.assertEqual(diff_leg["rows"][0]["status"], "IMPROVED")

    def test_speed_quality_and_isolation_regressions_exit_2(self):
        base = self._sample()
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "base.json"
            bp.write_text(json.dumps(base), encoding="utf-8")

            for name, bad in [
                ("speed", self._sample(tps=27.5)),
                ("final_turn_speed", self._sample(final_agg_tps=29.0)),
                ("quality", self._sample(q_pass=9)),
                ("cow", self._sample(cow=False)),
                ("needle", self._sample(needle=False)),
            ]:
                cp = Path(td) / f"{name}.json"
                cp.write_text(json.dumps(bad), encoding="utf-8")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = bench.main(["--diff-only", str(bp), str(cp), "--regression-pct", "5.0", "--fail-on-regression"])
                self.assertEqual(rc, 2, f"{name} must trigger exit code 2:\n{buf.getvalue()}")
                self.assertIn("REGRESSED", buf.getvalue())


class TestTraceTelemetryAndIntegration(unittest.TestCase):
    def test_summarize_trace_events_mixed_live_and_stalls(self):
        events = [
            {"kind": "pin_restore", "ts_ms": 1000, "dur_ms": 28.5, "reused": 4096, "prompt_tokens": 4200},
            {
                "kind": "prefill_chunk",
                "ts_ms": 1500,
                "dur_ms": 400.0,
                "gpu_experts": 100,
                "cpu_experts": 50,
                "tmac_cpu_experts": 20,
                "batch_cached": 120,
                "batch_staged": 40,
                "swapped_experts": 5,
                "htod_bytes": 1024,
                "cpu_ms": 100.0,
                "route_wait_ms": 20.0,
                "stage_wait_ms": 15.0,
            },
            {
                "kind": "prefill_chunk",
                "ts_ms": 2100,
                "dur_ms": 600.0,
                "gpu_experts": 200,
                "cpu_experts": 50,
                "tmac_cpu_experts": 30,
                "batch_cached": 180,
                "batch_staged": 60,
                "swapped_experts": 10,
                "htod_bytes": 2048,
                "cpu_ms": 150.0,
                "route_wait_ms": 30.0,
                "stage_wait_ms": 25.0,
            },
            # Solo decode windows: 10/0.25=40 tok/s, 15/0.5=30 tok/s
            {
                "kind": "decode_window",
                "ts_ms": 2400,
                "dur_ms": 250.0,
                "tokens": 10,
                "total_generated": 10,
                "gpu_experts": 300,
                "cpu_experts": 100,
                "tmac_cpu_experts": 40,
                "swapped_experts": 2,
                "htod_bytes": 512,
                "cpu_ms": 50.0,
                "route_wait_ms": 10.0,
                "stage_wait_ms": 0.0,
            },
            {
                "kind": "decode_window",
                "ts_ms": 2900,
                "dur_ms": 500.0,
                "tokens": 15,
                "total_generated": 25,
                "gpu_experts": 150,
                "cpu_experts": 50,
                "tmac_cpu_experts": 10,
                "swapped_experts": 3,
                "htod_bytes": 512,
                "cpu_ms": 100.0,
                "route_wait_ms": 20.0,
                "stage_wait_ms": 0.0,
            },
            # Batch decode windows: 12/0.25=48 tok/s, plus Swap/OS stall outlier 4/2.0=2 tok/s
            {
                "kind": "decode_window",
                "ts_ms": 3200,
                "dur_ms": 250.0,
                "tokens": 12,
                "batch": True,
                "active_slots": 2,
                "steps": 4,
                "drafts_offered": 8,
                "drafts_accepted": 6,
                "gpu_experts": 200,
                "cpu_experts": 25,
                "cpu_ms": 40.0,
                "route_wait_ms": 10.0,
                "stage_wait_ms": 5.0,
            },
            {
                "kind": "decode_window",
                "ts_ms": 5200,
                "dur_ms": 2000.0,
                "tokens": 4,
                "batch": True,
                "active_slots": 3,
                "steps": 2,
                "drafts_offered": 4,
                "drafts_accepted": 2,
                "gpu_experts": 50,
                "cpu_experts": 25,
                "cpu_ms": 60.0,
                "route_wait_ms": 10.0,
                "stage_wait_ms": 5.0,
            },
            # request_done must NOT be double-counted into expert/timing totals
            {
                "kind": "request_done",
                "ts_ms": 5300,
                "dur_ms": 4300.0,
                "gpu_experts": 99999,
                "cpu_experts": 99999,
                "cpu_ms": 9999.0,
            },
        ]
        s = bench.summarize_trace_events(events, binary_trace=True)
        self.assertTrue(s["binary_trace"])
        self.assertFalse(s["fallback_only"])
        self.assertEqual(s["event_count"], 8)
        self.assertEqual(s["pin_restore_count"], 1)
        self.assertEqual(s["prefill_chunk_count"], 2)
        self.assertEqual(s["decode_window_count"], 4)
        self.assertEqual(s["batch_decode_window_count"], 2)
        self.assertEqual(s["max_active_slots"], 3)
        self.assertAlmostEqual(s["pin_restore_ms"], 28.5)
        self.assertAlmostEqual(s["prefill_ms"], 1000.0)
        self.assertAlmostEqual(s["decode_ms"], 3000.0)
        self.assertEqual(s["gpu_experts"], 1000)
        self.assertEqual(s["cpu_experts"], 300)
        self.assertEqual(s["tmac_cpu_experts"], 100)
        self.assertEqual(s["batch_cached"], 300)
        self.assertEqual(s["batch_staged"], 100)
        self.assertEqual(s["swapped_experts"], 20)
        self.assertEqual(s["htod_bytes"], 4096)
        self.assertAlmostEqual(s["gpu_hit_pct"], round(100.0 * 1000 / 1300, 2))
        self.assertAlmostEqual(s["cpu_ms"], 500.0)
        self.assertAlmostEqual(s["route_wait_ms"], 100.0)
        self.assertAlmostEqual(s["stage_wait_ms"], 50.0)
        # total_phase_ms = 1000 + 3000 = 4000 -> cpu 12.5%, route_wait 2.5%
        self.assertAlmostEqual(s["cpu_share_pct"], 12.5)
        self.assertAlmostEqual(s["route_wait_share_pct"], 2.5)
        # sorted window_tps = [2.0, 30.0, 40.0, 48.0]
        self.assertAlmostEqual(s["window_tps_min"], 2.0)
        self.assertAlmostEqual(s["window_tps_max"], 48.0)
        self.assertAlmostEqual(s["window_tps_p50"], 35.0)
        self.assertAlmostEqual(s["window_tps_p10"], 10.4)
        self.assertAlmostEqual(s["max_window_dur_ms"], 2000.0)
        self.assertEqual(s["stall_window_count"], 1)
        self.assertAlmostEqual(s["stall_ms_total"], 2000.0)
        self.assertEqual(s["batch_drafts_offered"], 12)
        self.assertEqual(s["batch_drafts_accepted"], 8)
        self.assertAlmostEqual(s["batch_draft_accept_pct"], 66.7)

    def test_summarize_trace_events_empty_fallback_and_corrupted(self):
        empty = bench.summarize_trace_events([], binary_trace=False)
        self.assertFalse(empty["binary_trace"])
        self.assertFalse(empty["fallback_only"])
        self.assertEqual(empty["event_count"], 0)
        self.assertEqual(empty["max_active_slots"], 0)
        self.assertIsNone(empty["gpu_hit_pct"])
        self.assertIsNone(empty["cpu_share_pct"])
        self.assertIsNone(empty["route_wait_share_pct"])
        self.assertIsNone(empty["window_tps_p50"])
        self.assertIsNone(empty["window_tps_p10"])
        self.assertIsNone(empty["max_window_dur_ms"])
        self.assertEqual(empty["stall_window_count"], 0)
        self.assertEqual(empty["stall_ms_total"], 0.0)
        self.assertIsNone(empty["batch_draft_accept_pct"])

        fallback = bench.summarize_trace_events(
            [
                {"kind": "request_done", "source": "history_fallback", "ts_ms": 1000, "dur_ms": 500.0},
                {"kind": "request_done", "source": "history_fallback", "ts_ms": 2000, "dur_ms": 600.0},
            ],
            binary_trace=False,
        )
        self.assertTrue(fallback["fallback_only"])
        self.assertEqual(fallback["event_count"], 2)
        self.assertEqual(fallback["decode_window_count"], 0)
        self.assertIsNone(fallback["gpu_hit_pct"])

        corrupted = bench.summarize_trace_events(
            [
                None,  # type: ignore[list-item]
                "not-a-dict",  # type: ignore[list-item]
                {"kind": "unknown_kind", "dur_ms": "bad"},
                {
                    "kind": "decode_window",
                    "dur_ms": 0.0,
                    "tokens": 10,
                    "gpu_experts": -5,
                    "cpu_experts": None,
                    "cpu_ms": float("nan"),
                    "route_wait_ms": float("inf"),
                    "stage_wait_ms": "oops",
                    "active_slots": True,
                    "drafts_offered": -1,
                },
                {
                    "kind": "decode_window",
                    "dur_ms": 300.0,
                    "tokens": 0,
                    "batch": True,
                    "active_slots": "bad",
                },
            ],
            binary_trace=True,
        )
        self.assertEqual(corrupted["event_count"], 3)
        self.assertEqual(corrupted["decode_window_count"], 2)
        self.assertEqual(corrupted["batch_decode_window_count"], 1)
        self.assertEqual(corrupted["gpu_experts"], 0)
        self.assertEqual(corrupted["cpu_experts"], 0)
        self.assertIsNone(corrupted["gpu_hit_pct"])
        self.assertIsNone(corrupted["window_tps_p50"])
        self.assertAlmostEqual(corrupted["max_window_dur_ms"], 300.0)
        self.assertEqual(corrupted["cpu_ms"], 0.0)
        self.assertEqual(corrupted["route_wait_ms"], 0.0)
        self.assertEqual(corrupted["stage_wait_ms"], 0.0)

    def test_fetch_trace_window_valid_errors_and_schema_validation(self):
        response_cfg: dict[str, object] = {
            "status": 200,
            "body": "",
            "last_path": None,
            "last_auth": None,
        }

        class TraceHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_GET(self) -> None:
                response_cfg["last_path"] = self.path
                response_cfg["last_auth"] = self.headers.get("Authorization")
                status = int(response_cfg["status"])
                body = str(response_cfg["body"]).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TraceHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            host, port = srv.server_address
            base_url = f"http://{host}:{port}"

            valid_payload = {
                "schema": "polystrata.trace/v1",
                "server_time_ms": 5000,
                "engine": {"model": "m", "backend": "metal", "binary_trace": True},
                "events": [{"kind": "decode_window", "ts_ms": 4000, "dur_ms": 250.0, "tokens": 8}],
            }
            response_cfg["status"] = 200
            response_cfg["body"] = json.dumps(valid_payload)
            got = bench.fetch_trace_window(base_url, api_key="tok-xyz", since_ms=1000, until_ms=5000)
            self.assertEqual(got, valid_payload)
            self.assertEqual(response_cfg["last_auth"], "Bearer tok-xyz")
            self.assertIn("since_ms=1000", str(response_cfg["last_path"]))
            self.assertIn("until_ms=5000", str(response_cfg["last_path"]))

            for code, body in [
                (404, "{}"),
                (401, '{"error":"unauthorized"}'),
                (500, '{"error":"boom"}'),
                (200, "not valid json"),
                (200, json.dumps({"schema": "foreign.trace/v0", "events": []})),
                (200, json.dumps({"schema": "polystrata.trace/v1", "events": "not-a-list"})),
            ]:
                response_cfg["status"] = code
                response_cfg["body"] = body
                self.assertIsNone(bench.fetch_trace_window(base_url, since_ms=1, until_ms=2))
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5)

    def test_managed_server_build_config_trace_events_opt_in(self):
        with tempfile.TemporaryDirectory() as td:
            clean_env = {k: v for k, v in os.environ.items() if k != "STRATA_TRACE_EVENTS"}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                srv_off = bench.ManagedServer(
                    exe=str(Path(td) / "strata-poly"),
                    model_path=str(Path(td) / "model.gguf"),
                    preset="m4-16gb-p3",
                )
                d_off = Path(td) / "off"
                d_off.mkdir()
                _, cfg_off, env_off = srv_off.build_config(d_off)
                self.assertNotIn("STRATA_TRACE_EVENTS", env_off)
                self.assertNotIn("--trace-events", cfg_off["args"])

                srv_on = bench.ManagedServer(
                    exe=str(Path(td) / "strata-poly"),
                    model_path=str(Path(td) / "model.gguf"),
                    preset="m4-16gb-p3",
                    trace_events=True,
                )
                d_on = Path(td) / "on"
                d_on.mkdir()
                _, _, env_on = srv_on.build_config(d_on)
                self.assertEqual(env_on["STRATA_TRACE_EVENTS"], "1")

    def test_format_report_summary_and_compare_backward_compat(self):
        base_report = {
            "schema_version": 1,
            "git_sha": "abc1234",
            "mode": "attach",
            "url": "http://127.0.0.1:8080",
            "model": "qwen4",
            "system": {"swap_before_mib": 100.0, "swap_after_mib": 100.0, "swap_delta_mib": 0.0, "total_wall_s": 12.0},
            "engine": {},
            "suites": {
                "single": {"avg_decode_tps": 30.0, "avg_ttft_ms": 200.0, "swap_delta_mib": 0.0},
            },
            "headline": {"single_avg_decode_tps": 30.0, "single_avg_ttft_ms": 200.0, "swap_delta_mib": 0.0},
        }
        # Old report without "trace" renders cleanly without [trace]
        txt_old = bench.format_report_summary(base_report)
        self.assertNotIn("[trace]", txt_old)

        # Fallback-only trace must also omit [trace] block
        fb_report = {
            **base_report,
            "trace": bench.summarize_trace_events(
                [{"kind": "request_done", "source": "history_fallback", "ts_ms": 1000, "dur_ms": 500.0}],
                binary_trace=False,
            ),
        }
        self.assertNotIn("[trace]", bench.format_report_summary(fb_report))

        # Live trace renders concise [trace] summary and per-suite one-liner
        live_events = [
            {
                "kind": "decode_window",
                "ts_ms": 2000,
                "dur_ms": 250.0,
                "tokens": 10,
                "gpu_experts": 180,
                "cpu_experts": 20,
                "cpu_ms": 40.0,
                "route_wait_ms": 10.0,
            },
            {
                "kind": "decode_window",
                "ts_ms": 4000,
                "dur_ms": 1800.0,
                "tokens": 5,
                "batch": True,
                "active_slots": 2,
                "drafts_offered": 4,
                "drafts_accepted": 3,
                "gpu_experts": 160,
                "cpu_experts": 40,
                "cpu_ms": 200.0,
                "route_wait_ms": 50.0,
            },
        ]
        tr_sum = bench.summarize_trace_events(live_events, binary_trace=True)
        new_report = {
            **base_report,
            "suites": {
                "single": {**base_report["suites"]["single"], "trace": tr_sum},
            },
            "trace": tr_sum,
        }
        txt_live = bench.format_report_summary(new_report)
        self.assertIn("[trace]", txt_live)
        self.assertIn("gpu_hit=85.00%", txt_live)
        self.assertIn("stalls>=1.5s=1 (1800ms)", txt_live)
        self.assertIn("single: gpu_hit=85.0%", txt_live)
        self.assertIn("bmtp=75.0%", txt_live)

        # compare_reports between old baseline (no trace) and new report (with trace) stays compatible
        diff = bench.compare_reports(base_report, new_report, regression_pct=5.0)
        self.assertFalse(diff["has_regression"])
        self.assertEqual(diff["rows"][0]["status"], "SAME")

    def test_e2e_trace_capture_dedup_save_trace_and_no_trace(self):
        with tempfile.TemporaryDirectory() as td:
            save_path = Path(td) / "report.json"
            trace_path = Path(td) / "trace.json"
            state = MockOpenAIState(api_key="k123")
            state.trace_enabled = True

            with MockServerFixture(state) as mock_srv:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = bench.main([
                        "--url", mock_srv.url,
                        "--api-key", "k123",
                        "--suites", "single,longctx",
                        "--longctx-tokens", "400",
                        "--save", str(save_path),
                        "--save-trace", str(trace_path),
                    ])
                self.assertEqual(rc, 0, buf.getvalue())
                summary_txt = buf.getvalue()

                report = json.loads(save_path.read_text(encoding="utf-8"))
                saved_trace = json.loads(trace_path.read_text(encoding="utf-8"))
                self.assertEqual(state.trace_get_count, 2)
                self.assertIn("trace", report)
                self.assertTrue(report["trace"]["binary_trace"])
                self.assertEqual(report["suites"]["single"]["trace"]["decode_window_count"], 4)
                self.assertEqual(report["suites"]["longctx"]["trace"]["decode_window_count"], 2)
                # Verify zero double-counting across consecutive suites
                self.assertEqual(report["trace"]["decode_window_count"], 6)
                self.assertEqual(saved_trace["schema"], "polystrata.trace.capture/v1")
                self.assertEqual(len(saved_trace["suites"]["single"]["events"]), 4)
                self.assertEqual(len(saved_trace["suites"]["longctx"]["events"]), 2)
                self.assertIn("[trace]", summary_txt)

                # Now verify --no-trace skips /v1/trace completely
                state.trace_get_count = 0
                save_no_trace = Path(td) / "no_trace.json"
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = bench.main([
                        "--url", mock_srv.url,
                        "--api-key", "k123",
                        "--suites", "single",
                        "--no-trace",
                        "--save", str(save_no_trace),
                    ])
                self.assertEqual(rc2, 0, buf2.getvalue())
                self.assertEqual(state.trace_get_count, 0)
                rep2 = json.loads(save_no_trace.read_text(encoding="utf-8"))
                self.assertNotIn("trace", rep2)
                self.assertNotIn("trace", rep2["suites"]["single"])

    def test_run_benchmark_boundary_event_dedup_same_ms(self):
        ev1 = {"kind": "decode_window", "ts_ms": 1000000, "dur_ms": 250.0, "tokens": 10, "total_generated": 10}
        ev2 = {"kind": "decode_window", "ts_ms": 1000000, "dur_ms": 250.0, "tokens": 12, "total_generated": 12}
        fake_single = {"avg_decode_tps": 30.0, "avg_ttft_ms": 100.0, "turns": {}, "engine": None}
        fake_longctx = {
            "needle_pass": True,
            "turn1_cold": {"ttft_ms": 500.0},
            "turn2_warm": {"ttft_ms": 100.0, "stream_decode_tps": 28.0},
            "engine": None,
        }
        payloads = [
            {"schema": "polystrata.trace/v1", "engine": {"binary_trace": True}, "events": [ev1]},
            {"schema": "polystrata.trace/v1", "engine": {"binary_trace": True}, "events": [ev1, ev2]},
        ]
        with (
            mock.patch.object(bench, "run_suite_single", return_value=dict(fake_single)),
            mock.patch.object(bench, "run_suite_longctx", return_value=dict(fake_longctx)),
            mock.patch.object(bench, "fetch_trace_window", side_effect=payloads),
            mock.patch.object(bench.time, "time", return_value=1000.0),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rep = bench.run_benchmark(
                    base_url="http://127.0.0.1:18080",
                    model="mock-m4",
                    api_key=None,
                    engine_log=None,
                    suites=["single", "longctx"],
                    mode="attach",
                )
        self.assertEqual(rep["suites"]["single"]["trace"]["decode_window_count"], 1)
        self.assertEqual(rep["suites"]["single"]["trace"]["window_tps_max"], 40.0)
        self.assertEqual(rep["suites"]["longctx"]["trace"]["decode_window_count"], 1)
        self.assertEqual(rep["suites"]["longctx"]["trace"]["window_tps_max"], 48.0)
        self.assertEqual(rep["trace"]["decode_window_count"], 2)

    def test_summarize_trace_events_excludes_zero_forward_admission_spike(self):
        events = [
            # Simulated unpatched 0-decode-step admission window (1 token from prefill logits in 0.08 ms = 12,500 tok/s!)
            {
                "kind": "decode_window",
                "ts_ms": 1000,
                "dur_ms": 0.08,
                "tokens": 1,
                "total_generated": 1,
                "gpu_experts": 0,
                "cpu_experts": 0,
                "batch_cached": 0,
                "batch_staged": 0,
            },
            # Real solo decode windows: 8/0.25=32.0 tok/s, 10/0.25=40.0 tok/s
            {
                "kind": "decode_window",
                "ts_ms": 1300,
                "dur_ms": 250.0,
                "tokens": 8,
                "total_generated": 9,
                "gpu_experts": 160,
                "cpu_experts": 40,
            },
            {
                "kind": "decode_window",
                "ts_ms": 1550,
                "dur_ms": 250.0,
                "tokens": 10,
                "total_generated": 19,
                "gpu_experts": 180,
                "cpu_experts": 20,
            },
        ]
        s = bench.summarize_trace_events(events, binary_trace=True)
        self.assertEqual(s["event_count"], 3)
        self.assertAlmostEqual(s["window_tps_min"], 32.0)
        self.assertAlmostEqual(s["window_tps_p50"], 36.0)
        self.assertAlmostEqual(s["window_tps_max"], 40.0)

        # Only zero-forward admission events -> window_tps stats stay None instead of spiking
        only_adm = bench.summarize_trace_events([events[0]], binary_trace=True)
        self.assertEqual(only_adm["event_count"], 1)
        self.assertIsNone(only_adm["window_tps_max"])
        self.assertIsNone(only_adm["window_tps_p50"])


if __name__ == "__main__":
    unittest.main()
