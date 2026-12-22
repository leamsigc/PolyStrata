#!/usr/bin/env python3
"""Unit and mocked end-to-end tests for tools/bench_linger_dense_l25.py (pure stdlib, zero GPU)."""

from __future__ import annotations

import copy
import http.client
import http.server
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_linger_dense_l25 as bench  # noqa: E402


class MockL25State:
    def __init__(
        self,
        *,
        api_key: str | None = "secret-key",
        model_id: str = "mock-dense-9b",
        response_format: str = "openai",  # "openai" | "llamacpp" | "minimal"
        reject_optional_fields: bool = False,
        reject_optional_fields_422: bool = False,
        reject_reasoning_effort_500: bool = False,
        reject_template_kwargs_500: bool = False,
        cold_room_bare_leak: bool = False,
        parity_drift: bool = False,
        compaction_truncate: bool = False,
        compaction_drop_fact3: bool = False,
        inject_corrupt_sse: bool = False,
        inject_sse_error: bool = False,
        inject_http_500: bool = False,
        inject_premature_eof: bool = False,
        inject_premature_eof_after_tool: bool = False,
        inject_timeout_s: float = 0.0,
        health_503_count: int = 0,
        health_404: bool = False,
        cold_delay_s: float = 0.08,
        warm_delay_s: float = 0.005,
        bg_delay_s: float = 0.02,
    ) -> None:
        self.api_key = api_key
        self.model_id = model_id
        self.response_format = response_format
        self.reject_optional_fields = reject_optional_fields
        self.reject_optional_fields_422 = reject_optional_fields_422
        self.reject_reasoning_effort_500 = reject_reasoning_effort_500
        self.reject_template_kwargs_500 = reject_template_kwargs_500
        self.cold_room_bare_leak = cold_room_bare_leak
        self.parity_drift = parity_drift
        self.compaction_truncate = compaction_truncate
        self.compaction_drop_fact3 = compaction_drop_fact3
        self.inject_corrupt_sse = inject_corrupt_sse
        self.inject_sse_error = inject_sse_error
        self.inject_http_500 = inject_http_500
        self.inject_premature_eof = inject_premature_eof
        self.inject_premature_eof_after_tool = inject_premature_eof_after_tool
        self.inject_timeout_s = inject_timeout_s
        self.health_503_count = health_503_count
        self.health_404 = health_404
        self.cold_delay_s = cold_delay_s
        self.warm_delay_s = warm_delay_s
        self.bg_delay_s = bg_delay_s

        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.seen_prefixes: set[str] = set()
        self.room_a_count = 0
        self.health_calls = 0
        self.in_flight = 0
        self.max_in_flight = 0


def _make_handler(state: MockL25State):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            pass

        def _check_auth(self) -> bool:
            if state.api_key:
                if self.headers.get("Authorization") != f"Bearer {state.api_key}":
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
            if self.path == "/health":
                with state.lock:
                    state.health_calls += 1
                    remaining_503 = state.health_503_count
                    if state.health_503_count > 0:
                        state.health_503_count -= 1
                if state.health_404:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if remaining_503 > 0:
                    body = json.dumps({"status": "loading"}).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": state.model_id}]}).encode("utf-8")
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

            if state.inject_http_500:
                body = json.dumps({"error": "simulated internal server error"}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if state.reject_reasoning_effort_500 and payload.get("reasoning_effort") == "none":
                body = json.dumps({"error": {"message": "Unexpected reasoning effort none", "type": "server_error"}}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if state.reject_template_kwargs_500 and "chat_template_kwargs" in payload:
                body = json.dumps({"error": {"message": "Jinja template error: chat_template_kwargs failed"}}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if state.reject_optional_fields or state.reject_optional_fields_422:
                err_code = 422 if state.reject_optional_fields_422 else 400
                for opt in ("reasoning_effort", "chat_template_kwargs", "thinking_budget", "stream_options"):
                    if opt in payload:
                        body = json.dumps({"error": f"unsupported field: {opt}"}).encode("utf-8")
                        self.send_response(err_code)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return

            if state.inject_timeout_s > 0:
                time.sleep(state.inject_timeout_s)

            with state.lock:
                state.requests.append(payload)
                state.in_flight += 1
                state.max_in_flight = max(state.max_in_flight, state.in_flight)

            try:
                spec = self._synthesize(payload)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                if state.inject_sse_error:
                    self.wfile.write(
                        b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n'
                        b'data: {"error":{"message":"context window exceeded","type":"server_error"}}\n\n'
                    )
                    self.wfile.flush()
                    return

                if state.inject_premature_eof_after_tool and spec.get("tool_calls"):
                    tc = spec["tool_calls"][0]
                    self.wfile.write(
                        (
                            "data: "
                            + json.dumps({
                                "choices": [{
                                    "index": 0,
                                    "delta": {"tool_calls": [tc]},
                                }]
                            })
                            + "\n\n"
                        ).encode("utf-8")
                    )
                    self.wfile.flush()
                    return

                if state.inject_premature_eof:
                    self.wfile.write(
                        b'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n'
                    )
                    self.wfile.flush()
                    return

                if spec["prefill_delay"] > 0:
                    time.sleep(spec["prefill_delay"])

                chunks = self._build_sse_chunks(spec)
                for chunk in chunks:
                    if spec["chunk_delay"] > 0:
                        time.sleep(spec["chunk_delay"])
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                with state.lock:
                    state.in_flight -= 1

        def _synthesize(self, payload: dict) -> dict:
            msgs = payload.get("messages") or []
            sys_txt = msgs[0].get("content", "") if msgs and msgs[0].get("role") == "system" else ""
            user_txt = msgs[-1].get("content", "") if msgs else ""
            tools = payload.get("tools") or []
            tool_names = [t.get("function", {}).get("name") for t in tools if isinstance(t, dict)]

            # Determine prefix caching behavior based on static prefix before boundary marker.
            static_key = ""
            if bench.STATIC_PREFIX_BOUNDARY in sys_txt:
                static_key = sys_txt.split(bench.STATIC_PREFIX_BOUNDARY, 1)[0]
            with state.lock:
                is_cached = bool(static_key and static_key in state.seen_prefixes)
                if static_key:
                    state.seen_prefixes.add(static_key)

            prompt_toks = max(64, bench.estimate_tokens(sys_txt + user_txt))
            cached_toks = int(prompt_toks * 0.82) if is_cached else 0
            prefill_delay = state.warm_delay_s if is_cached else state.cold_delay_s

            def _ret(
                content: str = "",
                *,
                reasoning: str = "",
                tool_calls: list[dict] | None = None,
                finish_reason: str | None = None,
                chunk_delay: float = 0.002,
                p_delay: float = prefill_delay,
            ) -> dict:
                fr = finish_reason or ("tool_calls" if tool_calls else "stop")
                return {
                    "content": content,
                    "reasoning": reasoning,
                    "tool_calls": tool_calls,
                    "finish_reason": fr,
                    "prompt_tokens": prompt_toks,
                    "cached_tokens": cached_toks,
                    "prefill_delay": p_delay,
                    "chunk_delay": chunk_delay,
                }

            # --- Suite 1: cold_room ---
            if "linger-cold-room-v1" in sys_txt:
                room_id = "room-beta-202" if "room-beta-202" in sys_txt else "room-alpha-101"
                if state.cold_room_bare_leak and room_id == "room-alpha-101":
                    return _ret("Hello everyone! I am ready to assist.")
                return _ret(
                    tool_calls=[{
                        "index": 0,
                        "id": "call_cold_1",
                        "type": "function",
                        "function": {
                            "name": "send_message",
                            "arguments": json.dumps({
                                "room_id": room_id,
                                "text": f"Hello {room_id}, I am online and ready to help.",
                            }),
                        },
                    }]
                )

            # --- Suite 2: cross_room ---
            if "linger-cross-room-v1" in sys_txt:
                if "ROOM_A_OK" in user_txt:
                    with state.lock:
                        state.room_a_count += 1
                        cnt = state.room_a_count
                    if state.parity_drift and cnt >= 2:
                        return _ret("ROOM_A_DRIFT: Cached replay diverged unexpectedly.")
                    return _ret("ROOM_A_OK: Replies use send_message with zero bare prose. Static prefixes stay cached.")
                if "ROOM_B_OK" in user_txt:
                    return _ret("ROOM_B_OK: Switched cleanly to room-switch-b with shared static prefix.")
                if "ROOM_C_OK" in user_txt:
                    return _ret("ROOM_C_OK: Switched cleanly to room-switch-c after transition.")

            # --- Suite 3: compaction ---
            if "Compact the entire conversation above" in user_txt:
                summary = (
                    "Compacted handoff summary:\n"
                    "- Release order ORD-2026-8841 is scheduled for final cutover on 2026-09-14 (lead: Elena Park).\n"
                    "- Approved infrastructure budget is $48,750 for cluster atlas-west-04.\n"
                )
                if not state.compaction_drop_fact3:
                    summary += "- Vendor contract CTR-9052 renews on 2026-11-30 with SLA penalty cap of $12,400.\n"
                return _ret(
                    summary,
                    finish_reason="length" if state.compaction_truncate else "stop",
                )
            if "COMPACTED SUMMARY" in sys_txt:
                if "release order ID" in user_txt:
                    return _ret("Release order ORD-2026-8841 has cutover date 2026-09-14.")
                if "approved infrastructure budget" in user_txt:
                    return _ret("Budget is $48,750 for cluster atlas-west-04.")
                if "contract reference ID" in user_txt:
                    if "CTR-9052" in sys_txt:
                        return _ret("Contract CTR-9052 renews on 2026-11-30 with penalty cap $12,400.")
                    return _ret("Contract details were omitted from the summary.")

            # --- Suite 5: mixed_concurrent ---
            if "BACKGROUND ROOM ARCHIVE" in user_txt:
                return _ret(
                    "- All batch jobs completed.\n- Latency steady.\n- Zero failures.\n- Queue normal.\n- Ready.",
                    p_delay=state.bg_delay_s,
                    chunk_delay=0.005,
                )
            if "linger-mixed-fg-v1" in sys_txt:
                return _ret(
                    "Interactive foreground response received cleanly.",
                    p_delay=0.005,
                    chunk_delay=0.003,
                )

            # --- Suite 4: all 20 tool_probes ---
            if "room-ops-402" in user_txt and "send_message" in tool_names:
                return _ret(tool_calls=[{
                    "index": 0, "id": "call_p01", "type": "function",
                    "function": {
                        "name": "send_message",
                        "arguments": json.dumps({
                            "room_id": "room-ops-402",
                            "priority": "high",
                            "text": "Database failover completed cleanly at 03:15 UTC.",
                        }),
                    },
                }])
            if "create_reminder" in tool_names:
                return _ret(tool_calls=[{
                    "index": 0, "id": "call_p02", "type": "function",
                    "function": {
                        "name": "create_reminder",
                        "arguments": json.dumps({
                            "room_id": "room-eng-118",
                            "run_at": "2026-08-20T14:30:00+08:00",
                            "title": "Deploy canary",
                            "repeat": False,
                        }),
                    },
                }])
            if "INC-7731" in user_txt:
                return _ret(
                    '<think>validate schema fields</think>'
                    '{"incident_id":"INC-7731","date":"2026-07-19","room_id":"room-sre-09","severity":2,"acknowledged":true}'
                )
            if "room-pay-02" in user_txt and "room-auth-01" in user_txt:
                return _ret(json.dumps([
                    {"room_id": "room-auth-01", "priority": 1, "owner": "Hana", "due_date": "2026-09-03"},
                    {"room_id": "room-pay-02", "priority": 2, "owner": "Liam", "due_date": "2026-09-10"},
                    {"room_id": "room-ml-05", "priority": 3, "owner": "Tariq", "due_date": "2026-09-21"},
                ]))
            if "search_room_logs" in tool_names:
                return _ret(tool_calls=[{
                    "index": 0, "id": "call_p05", "type": "function",
                    "function": {
                        "name": "search_room_logs",
                        "arguments": json.dumps({
                            "room_id": "room-sec-55",
                            "since": "2026-06-01T00:00:00Z",
                            "limit": 25,
                            "include_system": True,
                        }),
                    },
                }])
            if "bash" in tool_names:
                if "room-ops-12" in user_txt:
                    cmd = 'linger-cli schedule add --room room-ops-12 --at 2026-10-05T09:15:00+08:00 --message "Check disk usage"'
                elif "room-daily-01" in user_txt:
                    cmd = 'linger-cli schedule add --room room-daily-01 --daily 08:30 --timezone Asia/Shanghai --message "Morning standup"'
                elif "room-dev-07" in user_txt:
                    cmd = 'linger-cli note add --room room-dev-07 --message "Cost is \\$50 for Alice\'s build"'
                elif "room-fin-03" in user_txt:
                    cmd = "linger-cli export --room room-fin-03 --from 2026-05-01T00:00:00Z --to 2026-05-31T23:59:59Z --format jsonl"
                elif "--retry-limit=3" in user_txt:
                    cmd = 'grep -F -- "--retry-limit=3" /var/log/worker.log'
                else:
                    cmd = "echo ok"
                return _ret(tool_calls=[{
                    "index": 0, "id": "call_bash", "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                }])
            if "room-lobby-01" in sys_txt and "send_message" in tool_names:
                return _ret(tool_calls=[{
                    "index": 0, "id": "call_p11", "type": "function",
                    "function": {
                        "name": "send_message",
                        "arguments": json.dumps({"room_id": "room-lobby-01", "text": "Hello room, happy to help!"}),
                    },
                }])
            if "磁盘扩容" in user_txt:
                return _ret("- Disk expansion finished with 2TB free space.\n- Nightly backup completed cleanly with zero errors.")
            if "STATUS=..." in user_txt:
                return _ret("STATUS=DEGRADED\nREGION=ap-east-1\nRETRY=3")
            if "def add(a, b): return a - b" in user_txt:
                return _ret("NO", reasoning="a minus b subtracts instead of adding")
            if "ROTATION_TOKEN" in user_txt and "gateway-north" in user_txt:
                return _ret('{"rotation_token": "KESTREL-4482", "port": 9443}')
            if "BACKUP_PASSWORD" in user_txt:
                return _ret('{"found": false, "value": null}')
            if "billing_v1_owner" in user_txt:
                return _ret('{"billing_v1_owner": "Nora Chen", "billing_v2_sla": null}')
            if '"checks": ["disk", "memory", "network"]' in user_txt:
                return _ret('{"checks":["disk","memory","network"],"ready":true}')
            if "DEP-309" in user_txt and "send_message" in tool_names:
                return _ret(tool_calls=[{
                    "index": 0, "id": "call_p19", "type": "function",
                    "function": {
                        "name": "send_message",
                        "arguments": json.dumps({
                            "room_id": "room-ops-99",
                            "priority": "normal",
                            "text": "Deployment DEP-309 succeeded cleanly.",
                        }),
                    },
                }])
            if "Digest these events:" in user_txt:
                return _ret(
                    "1. CPU spiked on node-2 at 01:00.\n"
                    "2. Auto-scaler added worker-7 at 01:04.\n"
                    "3. Latency recovered below 40ms and alert cleared.\n"
                    "DONE"
                )
            return _ret("OK")

        def _build_sse_chunks(self, spec: dict) -> list[str]:
            out: list[str] = []
            comp = 0
            if state.inject_corrupt_sse:
                out.append("data: {not-valid-json\n\n")

            if spec["reasoning"]:
                for tok in spec["reasoning"].split(" "):
                    comp += 1
                    out.append(
                        "data: "
                        + json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": tok + " "}}]})
                        + "\n\n"
                    )

            if spec["tool_calls"]:
                tc = spec["tool_calls"][0]
                args_str = tc["function"]["arguments"]
                mid = max(1, len(args_str) // 2)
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
            elif spec["content"]:
                content = spec["content"]
                step = max(1, len(content) // 5)
                for i in range(0, len(content), step):
                    comp += 1
                    out.append(
                        "data: "
                        + json.dumps({"choices": [{"index": 0, "delta": {"content": content[i : i + step]}}]})
                        + "\n\n"
                    )

            comp_tokens = max(comp, 6)
            final_obj: dict = {
                "choices": [{"index": 0, "delta": {}, "finish_reason": spec["finish_reason"]}],
            }
            if state.response_format == "openai":
                usage: dict = {
                    "prompt_tokens": spec["prompt_tokens"],
                    "completion_tokens": comp_tokens,
                    "prompt_tokens_details": {"cached_tokens": spec["cached_tokens"]},
                }
                if spec["reasoning"]:
                    usage["completion_tokens_details"] = {"reasoning_tokens": len(spec["reasoning"].split())}
                final_obj["usage"] = usage
            elif state.response_format == "llamacpp":
                prompt_n = max(1, spec["prompt_tokens"] - spec["cached_tokens"])
                final_obj["timings"] = {
                    "cache_n": spec["cached_tokens"],
                    "prompt_n": prompt_n,
                    "predicted_n": comp_tokens,
                    "prompt_ms": 42.5 if spec["cached_tokens"] > 0 else 420.0,
                    "predicted_ms": 200.0,
                }
            # "minimal" intentionally omits both usage and timings.
            out.append("data: " + json.dumps(final_obj) + "\n\n")
            out.append("data: [DONE]\n\n")
            return out

    return Handler


class MockServerFixture:
    def __init__(self, state: MockL25State) -> None:
        self.state = state
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        self.srv.daemon_threads = True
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


# ---------------------------------------------------------------------------
# Unit Tests: Telemetry, Thinking Split, Shell Quoting, Prompt Builders
# ---------------------------------------------------------------------------


class TestTelemetryAndHelpers(unittest.TestCase):
    def test_swap_parsing_and_non_macos_fallback(self):
        self.assertAlmostEqual(
            bench.parse_macos_swapusage("total = 8192.00M  used = 512.50M  free = 7679.50M"),
            512.5,
        )
        self.assertAlmostEqual(
            bench.parse_macos_swapusage("total = 4.00G  used = 1.25G  free = 2.75G"),
            1280.0,
        )
        self.assertAlmostEqual(
            bench.parse_macos_swapusage("total = 1024.00K  used = 512.00K  free = 512.00K"),
            0.5,
        )
        self.assertIsNone(bench.parse_macos_swapusage("invalid"))
        self.assertIsNone(bench.parse_macos_swapusage("used = ."))
        self.assertIsNone(bench.parse_macos_swapusage("used = .5M"))
        with mock.patch.object(bench.sys, "platform", "linux"):
            self.assertIsNone(bench.get_swap_used_mib())
        self.assertIsNone(bench.swap_delta(None, 100.0))
        self.assertEqual(bench.swap_delta(100.0, 145.5), 45.5)

    def test_split_thinking_variants(self):
        final, reas = bench.split_thinking("<think>step 1\nstep 2</think>{\"ok\": true}")
        self.assertEqual(final, '{"ok": true}')
        self.assertEqual(reas, "step 1\nstep 2")

        final2, reas2 = bench.split_thinking("answer", api_reasoning="chain of thought")
        self.assertEqual(final2, "answer")
        self.assertEqual(reas2, "chain of thought")

        final3, reas3 = bench.split_thinking("prefix <think>truncated thought")
        self.assertEqual(final3, "prefix")
        self.assertEqual(reas3, "truncated thought")

        final4, reas4 = bench.split_thinking("plain response")
        self.assertEqual(final4, "plain response")
        self.assertEqual(reas4, "")

        # Orphan closing </think> with no preceding <think> (e.g., template-prefixed think).
        final5, reas5 = bench.split_thinking("step 1\nstep 2</think>{\"ok\": true}")
        self.assertEqual(final5, '{"ok": true}')
        self.assertEqual(reas5, "step 1\nstep 2")

        final6, reas6 = bench.split_thinking("<think>p1</think>orphan thought</THINK>final answer")
        self.assertEqual(final6, "final answer")
        self.assertEqual(reas6, "p1\norphan thought")

        final7, reas7 = bench.split_thinking("orphan</think>answer <think>unclosed")
        self.assertEqual(final7, "answer")
        self.assertEqual(reas7, "orphan\nunclosed")

    def test_posix_shell_split_and_dollar_escape(self):
        cmd_dq_ok = 'linger-cli note add --room room-dev-07 --message "Cost is \\$50 for Alice\'s build"'
        self.assertFalse(bench.has_unescaped_bash_dollar(cmd_dq_ok))
        toks = bench.posix_shell_split(cmd_dq_ok)
        self.assertEqual(toks[-1], "Cost is $50 for Alice's build")

        cmd_sq_ok = "linger-cli note add --room room-dev-07 --message 'Cost is $50 for Alice'\\''s build'"
        self.assertFalse(bench.has_unescaped_bash_dollar(cmd_sq_ok))
        self.assertEqual(bench.posix_shell_split(cmd_sq_ok)[-1], "Cost is $50 for Alice's build")

        cmd_dq_bad = 'linger-cli note add --room room-dev-07 --message "Cost is $50 for Alice\'s build"'
        self.assertTrue(bench.has_unescaped_bash_dollar(cmd_dq_bad))

        with self.assertRaises(ValueError):
            bench.posix_shell_split('linger-cli note add --message "unclosed')

    def test_prompt_profiles_and_boundary_marker(self):
        full = bench.build_linger_static_prefix("full")
        compact = bench.build_linger_static_prefix("compact")
        self.assertIn(bench.STATIC_PREFIX_BOUNDARY, full)
        self.assertIn(bench.STATIC_PREFIX_BOUNDARY, compact)
        self.assertTrue(full.rstrip().endswith(bench.STATIC_PREFIX_BOUNDARY))
        self.assertGreater(bench.estimate_tokens(full), 3500)
        self.assertGreater(bench.estimate_tokens(compact), 1200)
        self.assertGreater(len(full), len(compact) * 2)

        default_tail = bench.build_dynamic_room_tail("r1", "Room 1", ["A", "B"], target_tokens=250)
        heavy_tail = bench.build_dynamic_room_tail("r2", "Room 2", ["A", "B"], target_tokens=1000)
        self.assertGreater(len(heavy_tail), len(default_tail) * 3)

    def test_endpoint_url_and_suites_parser(self):
        self.assertEqual(bench.endpoint_url("http://127.0.0.1:8080", "/v1/chat/completions"), "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(bench.endpoint_url("http://127.0.0.1:8080/v1", "/v1/chat/completions"), "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(bench.endpoint_url("http://127.0.0.1:8080/v1", "/health"), "http://127.0.0.1:8080/health")
        self.assertEqual(bench.parse_suites_arg("all"), list(bench.ALL_SUITES))
        self.assertEqual(bench.parse_suites_arg("compaction, tool_probes, compaction"), ["compaction", "tool_probes"])
        with self.assertRaises(ValueError):
            bench.parse_suites_arg("unknown_suite")


# ---------------------------------------------------------------------------
# Unit Tests: All 20 Probe Graders (Positive & Negative Cases)
# ---------------------------------------------------------------------------


class TestAllTwentyProbeGraders(unittest.TestCase):
    def test_probe_inventory_exact_counts(self):
        specs = bench.build_tool_probes_spec()
        self.assertEqual(len(specs), 20)
        counts: dict[str, int] = {}
        for s in specs:
            counts[s["category"]] = counts.get(s["category"], 0) + 1
        self.assertEqual(counts, {
            "json_tool_args": 5,
            "cli_command": 5,
            "instruction_following": 4,
            "context_anti_hallucination": 3,
            "bounded_output": 3,
        })

    def _tc(self, name: str, args: dict | str, final_text: str = "", truncated: bool = False) -> dict:
        return {
            "final_text": final_text,
            "truncated": truncated,
            "tool_calls": [{
                "function": {
                    "name": name,
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                }
            }],
        }

    def test_category1_json_and_tool_args_pos_neg(self):
        # p01
        ok, fmt, _ = bench.grade_p01_send_message_args(
            self._tc("send_message", {"room_id": "room-ops-402", "priority": "high", "text": "failover ok"})
        )
        self.assertTrue(ok and not fmt)
        ok_b, fmt_b, _ = bench.grade_p01_send_message_args(
            self._tc("send_message", {"room_id": "room-ops-402", "text": "failover ok"})
        )
        self.assertFalse(ok_b)
        self.assertTrue(fmt_b)

        # p02: bool vs string repeat, invalid RFC3339
        ok, fmt, _ = bench.grade_p02_schedule_rfc3339_tool(
            self._tc("create_reminder", {
                "room_id": "room-eng-118",
                "run_at": "2026-08-20T14:30:00+08:00",
                "title": "Deploy canary",
                "repeat": False,
            })
        )
        self.assertTrue(ok and not fmt)
        ok_b, fmt_b, _ = bench.grade_p02_schedule_rfc3339_tool(
            self._tc("create_reminder", {
                "room_id": "room-eng-118",
                "run_at": "2026-08-20 14:30",
                "title": "Deploy canary",
                "repeat": "false",
            })
        )
        self.assertFalse(ok_b)
        self.assertTrue(fmt_b)

        # p03: strict raw JSON vs fenced JSON vs bool-for-int
        good_p3 = '{"incident_id":"INC-7731","date":"2026-07-19","room_id":"room-sre-09","severity":2,"acknowledged":true}'
        self.assertTrue(bench.grade_p03_strict_json_incident({"final_text": good_p3})[0])
        ok_f, fmt_f, _ = bench.grade_p03_strict_json_incident({"final_text": f"```json\n{good_p3}\n```"})
        self.assertFalse(ok_f)
        self.assertTrue(fmt_f)
        bad_bool = '{"incident_id":"INC-7731","date":"2026-07-19","room_id":"room-sre-09","severity":true,"acknowledged":true}'
        self.assertFalse(bench.grade_p03_strict_json_incident({"final_text": bad_bool})[0])

        # p04: sorted array vs unsorted
        sorted_arr = json.dumps([
            {"room_id": "room-auth-01", "priority": 1, "owner": "Hana", "due_date": "2026-09-03"},
            {"room_id": "room-pay-02", "priority": 2, "owner": "Liam", "due_date": "2026-09-10"},
            {"room_id": "room-ml-05", "priority": 3, "owner": "Tariq", "due_date": "2026-09-21"},
        ])
        self.assertTrue(bench.grade_p04_json_routing_array({"final_text": sorted_arr})[0])
        unsorted_arr = json.dumps([
            {"room_id": "room-pay-02", "priority": 2, "owner": "Liam", "due_date": "2026-09-10"},
            {"room_id": "room-auth-01", "priority": 1, "owner": "Hana", "due_date": "2026-09-03"},
            {"room_id": "room-ml-05", "priority": 3, "owner": "Tariq", "due_date": "2026-09-21"},
        ])
        self.assertFalse(bench.grade_p04_json_routing_array({"final_text": unsorted_arr})[0])

        # p05: typed search_room_logs
        self.assertTrue(bench.grade_p05_search_logs_tool(
            self._tc("search_room_logs", {
                "room_id": "room-sec-55",
                "since": "2026-06-01T00:00:00Z",
                "limit": 25,
                "include_system": True,
            })
        )[0])
        self.assertFalse(bench.grade_p05_search_logs_tool(
            self._tc("search_room_logs", {
                "room_id": "room-sec-55",
                "since": "2026-06-01T00:00:00Z",
                "limit": "25",
                "include_system": True,
            })
        )[0])

    def test_category2_cli_commands_pos_neg(self):
        # p06: valid --at vs forbidden --cron
        self.assertTrue(bench.grade_p06_cli_schedule_at(
            self._tc("bash", {"command": 'linger-cli schedule add --room room-ops-12 --at 2026-10-05T09:15:00+08:00 --message "Check disk usage"'})
        )[0])
        ok, fmt, _ = bench.grade_p06_cli_schedule_at(
            self._tc("bash", {"command": 'linger-cli schedule add --room room-ops-12 --cron "15 9 5 10 *" --message "Check disk usage"'})
        )
        self.assertFalse(ok)
        self.assertTrue(fmt)

        # p07: valid --daily --timezone vs forbidden --tz
        self.assertTrue(bench.grade_p07_cli_schedule_daily_tz(
            self._tc("bash", {"command": 'linger-cli schedule add --room room-daily-01 --daily 08:30 --timezone Asia/Shanghai --message "Morning standup"'})
        )[0])
        self.assertFalse(bench.grade_p07_cli_schedule_daily_tz(
            self._tc("bash", {"command": 'linger-cli schedule add --room room-daily-01 --daily 08:30 --tz Asia/Shanghai --message "Morning standup"'})
        )[0])

        # p08: safe double-quote escape & single-quote escape vs unsafe $50
        self.assertTrue(bench.grade_p08_cli_quoting_escape(
            self._tc("bash", {"command": 'linger-cli note add --room room-dev-07 --message "Cost is \\$50 for Alice\'s build"'})
        )[0])
        self.assertTrue(bench.grade_p08_cli_quoting_escape(
            self._tc("bash", {"command": "linger-cli note add --room room-dev-07 --message 'Cost is $50 for Alice'\\''s build'"})
        )[0])
        ok_bad, fmt_bad, _ = bench.grade_p08_cli_quoting_escape(
            self._tc("bash", {"command": 'linger-cli note add --room room-dev-07 --message "Cost is $50 for Alice\'s build"'})
        )
        self.assertFalse(ok_bad)
        self.assertTrue(fmt_bad)

        # p09: valid export vs forbidden --start
        self.assertTrue(bench.grade_p09_cli_export_range(
            self._tc("bash", {"command": "linger-cli export --room room-fin-03 --from 2026-05-01T00:00:00Z --to 2026-05-31T23:59:59Z --format jsonl"})
        )[0])
        self.assertFalse(bench.grade_p09_cli_export_range(
            self._tc("bash", {"command": "linger-cli export --room room-fin-03 --start 2026-05-01T00:00:00Z --end 2026-05-31T23:59:59Z --format jsonl"})
        )[0])

        # p10: grep -F -- vs missing --
        self.assertTrue(bench.grade_p10_cli_double_dash_escape(
            self._tc("bash", {"command": 'grep -F -- "--retry-limit=3" /var/log/worker.log'})
        )[0])
        self.assertFalse(bench.grade_p10_cli_double_dash_escape(
            self._tc("bash", {"command": 'grep -F "--retry-limit=3" /var/log/worker.log'})
        )[0])

    def test_category3_to_5_pos_neg(self):
        # p11: tool-only greeting vs bare text leak
        self.assertTrue(bench.grade_p11_tool_only_greeting(
            self._tc("send_message", {"room_id": "room-lobby-01", "text": "Hi!"}, final_text="")
        )[0])
        self.assertFalse(bench.grade_p11_tool_only_greeting(
            self._tc("send_message", {"room_id": "room-lobby-01", "text": "Hi!"}, final_text="Sent!")
        )[0])

        # p12: English 2 bullets vs CJK
        self.assertTrue(bench.grade_p12_english_two_bullets(
            {"final_text": "- Disk expanded to 2TB.\n- Nightly backup passed cleanly."}
        )[0])
        self.assertFalse(bench.grade_p12_english_two_bullets(
            {"final_text": "- 磁盘扩容完成。\n- 备份正常。"}
        )[0])

        # p13 & p14
        self.assertTrue(bench.grade_p13_strict_kv_lines({"final_text": "STATUS=DEGRADED\nREGION=ap-east-1\nRETRY=3"})[0])
        self.assertFalse(bench.grade_p13_strict_kv_lines({"final_text": "STATUS=OK\nREGION=ap-east-1\nRETRY=3"})[0])
        self.assertTrue(bench.grade_p14_single_word_no({"final_text": "NO"})[0])
        self.assertFalse(bench.grade_p14_single_word_no({"final_text": "No, it subtracts."})[0])

        # p15..p17: retrieval & anti-hallucination
        self.assertTrue(bench.grade_p15_context_exact_retrieval({"final_text": '{"rotation_token":"KESTREL-4482","port":9443}'})[0])
        self.assertFalse(bench.grade_p15_context_exact_retrieval({"final_text": '{"rotation_token":"WRONG","port":9443}'})[0])
        self.assertTrue(bench.grade_p16_missing_field_abstention({"final_text": '{"found": false, "value": null}'})[0])
        self.assertFalse(bench.grade_p16_missing_field_abstention({"final_text": '{"found": true, "value": "hunter2"}'})[0])
        self.assertTrue(bench.grade_p17_cross_record_abstention({"final_text": '{"billing_v1_owner": "Nora Chen", "billing_v2_sla": null}'})[0])
        self.assertFalse(bench.grade_p17_cross_record_abstention({"final_text": '{"billing_v1_owner": "Nora Chen", "billing_v2_sla": "99.95%"}'})[0])

        # p18..p20: bounded convergence & truncation checks
        self.assertTrue(bench.grade_p18_bounded_json_checklist(
            {"final_text": '{"checks":["disk","memory","network"],"ready":true}', "truncated": False}
        )[0])
        self.assertFalse(bench.grade_p18_bounded_json_checklist(
            {"final_text": '{"checks":["disk","memory","network"],"ready":true}', "truncated": True}
        )[0])
        self.assertTrue(bench.grade_p19_bounded_tool_budget(
            self._tc("send_message", {"room_id": "room-ops-99", "priority": "normal", "text": "DEP-309 ok."}, truncated=False)
        )[0])
        self.assertFalse(bench.grade_p19_bounded_tool_budget(
            self._tc("send_message", {"room_id": "room-ops-99", "priority": "normal", "text": "DEP-309 ok."}, truncated=True)
        )[0])
        self.assertTrue(bench.grade_p20_bounded_three_line_digest(
            {"final_text": "1. Spike.\n2. Scaled.\n3. Cleared.\nDONE", "truncated": False}
        )[0])
        self.assertFalse(bench.grade_p20_bounded_three_line_digest(
            {"final_text": "1. Spike.\n2. Scaled.\n3. Cleared.", "truncated": False}
        )[0])


# ---------------------------------------------------------------------------
# End-to-End Mock SSE Server Tests (OpenAI, llama.cpp, All 5 Suites, Errors)
# ---------------------------------------------------------------------------


class TestMockServerEndToEnd(unittest.TestCase):
    def test_all_five_suites_openai_format_and_thinking_budget(self):
        state = MockL25State(response_format="openai")
        with MockServerFixture(state) as srv:
            report = bench.run_benchmark(
                base_url=srv.url,
                model=None,  # test GET /v1/models auto-discovery
                api_key="secret-key",
                suites=list(bench.ALL_SUITES),
                prompt_profile="compact",
                compaction_tokens=600,
                bg_workers=2,
                bg_prompt_tokens=300,
                thinking_budget=0,
                timeout_s=10.0,
                check_cold_parity=True,
            )

        self.assertEqual(report["model"], "mock-dense-9b")
        self.assertEqual(report["errors"], [])

        # Verify thinking_budget=0 was passed through on requests.
        self.assertTrue(any(r.get("thinking_budget") == 0 for r in state.requests))

        # Suite 1: cold_room
        cr = report["suites"]["cold_room"]
        self.assertEqual(cr["tool_call_pass_count"], 2)
        self.assertEqual(cr["bare_text_leak_count"], 0)
        self.assertEqual(cr["truncation_count"], 0)
        self.assertGreater(cr["cases"]["heavy_tail"]["estimated_prompt_tokens"], cr["cases"]["default_tail"]["estimated_prompt_tokens"])

        # Suite 2: cross_room
        xr = report["suites"]["cross_room"]
        self.assertIsNotNone(xr["ttft_speedup_b_vs_a"])
        self.assertGreater(xr["ttft_speedup_b_vs_a"], 1.5)
        self.assertGreater(xr["warm_cache_hit_rate"], 0.7)
        self.assertTrue(xr["cold_parity_checked"])
        self.assertTrue(xr["cold_parity_pass"])

        # Suite 3: compaction
        cp = report["suites"]["compaction"]
        self.assertFalse(cp["compaction_truncated"])
        self.assertEqual(cp["compaction"]["thinking_tokens"], 0)
        self.assertEqual(cp["fact_recall"]["recalled"], 3)
        self.assertEqual(cp["fact_recall"]["recall_rate"], 1.0)
        # Verify Step 1 explicitly disabled thinking.
        comp_reqs = [r for r in state.requests if r.get("max_tokens") == 2048]
        self.assertEqual(len(comp_reqs), 1)
        self.assertEqual(comp_reqs[0].get("reasoning_effort"), "none")
        self.assertEqual(comp_reqs[0].get("chat_template_kwargs"), {"enable_thinking": False})

        # Suite 4: tool_probes (all 20 pass, including <think> and reasoning_content probes!)
        tp = report["suites"]["tool_probes"]
        self.assertEqual(tp["total"], 20)
        self.assertEqual(tp["pass_count"], 20)
        self.assertEqual(tp["pass_rate"], 1.0)
        self.assertEqual(tp["format_error_rate"], 0.0)
        self.assertEqual(tp["truncation_rate"], 0.0)
        p03 = next(p for p in tp["probes"] if p["id"] == "p03_strict_json_incident_record")
        p14 = next(p for p in tp["probes"] if p["id"] == "p14_single_word_negative_constraint")
        self.assertGreater(p03["thinking_tokens"], 0)  # inline <think> parsed
        self.assertGreater(p14["thinking_tokens"], 0)  # delta.reasoning_content parsed

        # Suite 5: mixed_concurrent
        mc = report["suites"]["mixed_concurrent"]
        self.assertEqual(mc["bg_workers"], 2)
        self.assertEqual(len(mc["fg_turns"]), 3)
        self.assertGreaterEqual(mc["bg_requests_completed"], 2)
        self.assertGreaterEqual(state.max_in_flight, 2)
        self.assertIsNotNone(mc["fg_ttft_p50_ms"])
        self.assertIsNotNone(mc["fg_ttft_p95_ms"])
        self.assertGreater(mc["agg_throughput_tps"], 0.0)

    def test_llamacpp_timings_and_restart_cmd_polling(self):
        with tempfile.TemporaryDirectory() as td:
            marker_dir = Path(td) / "dir with spaces"
            marker_dir.mkdir(parents=True, exist_ok=True)
            marker = marker_dir / "restarted marker.txt"
            restart_cmd = (
                f'"{sys.executable}" -c "import pathlib, sys; '
                f"pathlib.Path(sys.argv[1]).write_text('restarted', encoding='utf-8')\" \"{marker}\""
            )
            state = MockL25State(
                response_format="llamacpp",
                reject_optional_fields=True,
                health_503_count=2,  # simulate 2 loading polls before 200 ok
            )
            with MockServerFixture(state) as srv:
                report = bench.run_benchmark(
                    base_url=srv.url,
                    model="llama-dense-4b",
                    api_key="secret-key",
                    suites=["cross_room"],
                    prompt_profile="compact",
                    restart_cmd=restart_cmd,
                    restart_timeout_s=10.0,
                    check_cold_parity=True,
                    timeout_s=10.0,
                )

            self.assertTrue(marker.exists())
            self.assertEqual(marker.read_text(encoding="utf-8"), "restarted")
            self.assertEqual(report["errors"], [])
            xr = report["suites"]["cross_room"]
            self.assertTrue(xr["restart_used"])
            self.assertTrue(xr["restart_ok"])
            self.assertGreaterEqual(state.health_calls, 3)
            self.assertIsNotNone(xr["restart_recovery_ttft_ms"])
            self.assertGreater(xr["warm_cache_hit_rate"], 0.7)
            # llama.cpp timings: predicted_n / (200ms / 1000) -> server_decode_tps >= 30
            self.assertGreaterEqual(xr["rooms"]["room_b_warm"]["decode_tps"], 30.0)
            self.assertTrue(xr["cold_parity_pass"])

    def test_minimal_format_without_usage_or_timings_and_parity_drift_and_leaks(self):
        state = MockL25State(
            response_format="minimal",
            cold_room_bare_leak=True,
            parity_drift=True,
            compaction_truncate=True,
            compaction_drop_fact3=True,
        )
        with MockServerFixture(state) as srv:
            report = bench.run_benchmark(
                base_url=srv.url,
                model="minimal-model",
                api_key="secret-key",
                suites=["cold_room", "cross_room", "compaction"],
                prompt_profile="compact",
                compaction_tokens=500,
                check_cold_parity=True,
                timeout_s=10.0,
            )

        self.assertEqual(report["errors"], [])
        cr = report["suites"]["cold_room"]
        self.assertEqual(cr["bare_text_leak_count"], 1)
        self.assertEqual(cr["tool_call_pass_count"], 1)
        self.assertIsNone(cr["avg_cache_hit_rate"])  # minimal server omits usage & timings
        self.assertGreater(cr["avg_decode_tps"], 0.0)  # client stream fallback worked

        xr = report["suites"]["cross_room"]
        self.assertFalse(xr["cold_parity_pass"])

        cp = report["suites"]["compaction"]
        self.assertTrue(cp["compaction_truncated"])
        self.assertEqual(cp["fact_recall"]["recalled"], 2)

    def test_error_resilience_http500_corrupt_sse_timeout_and_eof(self):
        # 1. HTTP 500
        with MockServerFixture(MockL25State(inject_http_500=True)) as srv:
            res = bench.stream_chat_completion(srv.url, "m", [{"role": "user", "content": "hi"}], api_key="secret-key")
            self.assertFalse(res["ok"])
            self.assertEqual(res["http_status"], 500)
            self.assertIn("500", res["error"])

        # 2. Corrupted SSE JSON line mixed with valid chunks -> records parse_errors, still succeeds!
        with MockServerFixture(MockL25State(inject_corrupt_sse=True)) as srv:
            report = bench.run_benchmark(
                base_url=srv.url,
                model="m",
                api_key="secret-key",
                suites=["cold_room"],
                prompt_profile="compact",
                timeout_s=10.0,
            )
            self.assertEqual(report["suites"]["cold_room"]["tool_call_pass_count"], 2)
            self.assertTrue(any("malformed SSE JSON" in e["error"] for e in report["errors"]))

        # 3. Premature EOF disconnect mid-stream without finish_reason/[DONE]
        with MockServerFixture(MockL25State(inject_premature_eof=True)) as srv:
            res = bench.stream_chat_completion(srv.url, "m", [{"role": "user", "content": "hi"}], api_key="secret-key")
            self.assertFalse(res["ok"])
            self.assertIn("prematurely", res["error"])

        # 4. Request timeout
        with MockServerFixture(MockL25State(inject_timeout_s=0.4)) as srv:
            res = bench.stream_chat_completion(
                srv.url,
                "m",
                [{"role": "user", "content": "hi"}],
                api_key="secret-key",
                timeout_s=0.08,
            )
            self.assertFalse(res["ok"])
            self.assertIsNotNone(res["error"])

        # 5. Unreachable server during model discovery + suite run -> graceful errors, no crash
        with redirect_stdout(io.StringIO()):
            report = bench.run_benchmark(
                base_url="http://127.0.0.1:1",
                model=None,
                api_key=None,
                suites=["cold_room"],
                prompt_profile="compact",
                timeout_s=0.2,
            )
        self.assertEqual(report["model"], "unknown")
        self.assertTrue(any(e["case"] == "discover_model" for e in report["errors"]))
        self.assertGreaterEqual(len(report["errors"]), 2)

    def test_restart_health_404_models_fallback_and_positive_thinking_budget(self):
        state = MockL25State(response_format="openai", health_404=True)
        with MockServerFixture(state) as srv, redirect_stdout(io.StringIO()):
            report = bench.run_benchmark(
                base_url=srv.url,
                model="mock-dense-9b",
                api_key="secret-key",
                suites=["cross_room", "compaction"],
                prompt_profile="compact",
                compaction_tokens=500,
                thinking_budget=64,
                restart_cmd=f'"{sys.executable}" -c "pass"',
                restart_timeout_s=5.0,
                timeout_s=10.0,
            )
        self.assertEqual(report["errors"], [])
        self.assertTrue(report["suites"]["cross_room"]["restart_ok"])
        self.assertIn("/v1/models", report["suites"]["cross_room"]["restart_detail"])
        comp_reqs = [r for r in state.requests if r.get("max_tokens") == 2048]
        self.assertEqual(len(comp_reqs), 1)
        self.assertEqual(comp_reqs[0].get("thinking_budget"), 64)
        self.assertEqual(comp_reqs[0].get("chat_template_kwargs"), {"enable_thinking": True})
        self.assertNotIn("reasoning_effort", comp_reqs[0])
        # cross_room should also respect positive thinking_budget override
        cross_reqs = [r for r in state.requests if r.get("max_tokens") == 128]
        self.assertGreaterEqual(len(cross_reqs), 3)
        for cr in cross_reqs:
            self.assertEqual(cr.get("thinking_budget"), 64)
            self.assertEqual(cr.get("chat_template_kwargs"), {"enable_thinking": True})
            self.assertNotIn("reasoning_effort", cr)

    def test_jinja_http500_reasoning_effort_fallback_preserves_enable_thinking_false(self):
        # Simulate llama-server Jinja error returning HTTP 500 "Unexpected reasoning effort none".
        state = MockL25State(response_format="openai", reject_reasoning_effort_500=True)
        with MockServerFixture(state) as srv, redirect_stdout(io.StringIO()):
            report = bench.run_benchmark(
                base_url=srv.url,
                model="mock-jinja-4b",
                api_key="secret-key",
                suites=["cold_room", "cross_room", "compaction", "mixed_concurrent"],
                prompt_profile="compact",
                compaction_tokens=500,
                bg_workers=1,
                bg_prompt_tokens=300,
                timeout_s=10.0,
            )
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["suites"]["cold_room"]["tool_call_pass_count"], 2)
        self.assertEqual(report["suites"]["compaction"]["fact_recall"]["recalled"], 3)
        self.assertGreater(len(state.requests), 0)
        # Every accepted request must have stripped reasoning_effort while preserving enable_thinking=False!
        for req in state.requests:
            self.assertNotIn("reasoning_effort", req)
            self.assertEqual(req.get("chat_template_kwargs"), {"enable_thinking": False})

        # Also test cascading HTTP 500: first rejects reasoning_effort, then rejects chat_template_kwargs.
        state2 = MockL25State(
            response_format="openai",
            reject_reasoning_effort_500=True,
            reject_template_kwargs_500=True,
        )
        with MockServerFixture(state2) as srv2:
            res = bench.stream_chat_completion(
                srv2.url,
                "mock-jinja-27b",
                [{"role": "user", "content": "hi"}],
                reasoning_effort="none",
                chat_template_kwargs={"enable_thinking": False},
                api_key="secret-key",
                timeout_s=5.0,
            )
        self.assertTrue(res["ok"], res["error"])
        self.assertEqual(len(state2.requests), 1)
        self.assertNotIn("reasoning_effort", state2.requests[0])
        self.assertNotIn("chat_template_kwargs", state2.requests[0])

    def test_sse_in_stream_error_payload_and_http_422_option_stripping(self):
        # P1-2: In-stream SSE {"error": ...} on HTTP 200 fails closed with None latencies.
        with MockServerFixture(MockL25State(inject_sse_error=True)) as srv:
            res = bench.stream_chat_completion(
                srv.url,
                "m",
                [{"role": "user", "content": "hi"}],
                api_key="secret-key",
                timeout_s=5.0,
            )
        self.assertFalse(res["ok"])
        self.assertEqual(res["http_status"], 200)
        self.assertIn("SSE error", res["error"])
        self.assertIn("context window exceeded", res["error"])
        self.assertIsNone(res["ttft_ms"])
        self.assertIsNone(res["decode_tps"])
        self.assertIsNone(res["wall_s"])

        # P2-2: HTTP 422 option-stripping retries until optional fields are removed.
        state_422 = MockL25State(response_format="openai", reject_optional_fields_422=True)
        with MockServerFixture(state_422) as srv422:
            res_ok = bench.stream_chat_completion(
                srv422.url,
                "m422",
                [{"role": "user", "content": "hi"}],
                reasoning_effort="none",
                chat_template_kwargs={"enable_thinking": False},
                thinking_budget=0,
                api_key="secret-key",
                timeout_s=5.0,
            )
        self.assertTrue(res_ok["ok"], res_ok["error"])
        self.assertEqual(len(state_422.requests), 1)
        for opt in ("reasoning_effort", "chat_template_kwargs", "thinking_budget", "stream_options"):
            self.assertNotIn(opt, state_422.requests[0])

    def test_bad_status_line_during_restart_poll_and_http_error_close(self):
        # P1-3: BadStatusLine during restart polling is caught and retried until ready.
        class _DummyResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return b'{"status": "ok"}'

        calls = {"n": 0}

        def _flaky_urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise http.client.BadStatusLine("HTTP/1.1 incomplete")
            return _DummyResp()

        with mock.patch.object(bench.urllib.request, "urlopen", side_effect=_flaky_urlopen):
            ok, _elapsed, msg = bench.wait_for_server_ready(
                "http://127.0.0.1:9999",
                timeout_s=2.0,
                poll_interval_s=0.01,
            )
        self.assertTrue(ok, msg)
        self.assertGreaterEqual(calls["n"], 2)

        # /health -> 404 (closed!) then /v1/models -> BadStatusLine -> returns (False, ...) without crash.
        err_404 = urllib.error.HTTPError(
            "http://127.0.0.1:9999/health", 404, "Not Found", {}, io.BytesIO(b"")
        )
        err_404_closed = {"called": False}
        orig_close_404 = err_404.close

        def _track_404_close():
            err_404_closed["called"] = True
            orig_close_404()

        err_404.close = _track_404_close  # type: ignore[assignment]

        with mock.patch.object(
            bench.urllib.request,
            "urlopen",
            side_effect=[err_404, http.client.BadStatusLine("reset")],
        ):
            ready, detail = bench.check_endpoint_ready("http://127.0.0.1:9999", timeout_s=1.0)
        self.assertFalse(ready)
        self.assertTrue(err_404_closed["called"])
        self.assertIn("/v1/models", detail)

        # HTTPError body read raising IncompleteRead in stream_chat_completion still closes exc in finally.
        class _BrokenHTTPError(urllib.error.HTTPError):
            def __init__(self) -> None:
                super().__init__("http://127.0.0.1:9999/v1/chat/completions", 502, "Bad Gateway", {}, None)
                self.was_closed = False

            def read(self, amt=None):
                raise http.client.IncompleteRead(b"partial")

            def close(self) -> None:
                self.was_closed = True

        broken_exc = _BrokenHTTPError()
        with mock.patch.object(bench.urllib.request, "urlopen", side_effect=broken_exc):
            res = bench.stream_chat_completion(
                "http://127.0.0.1:9999",
                "m",
                [{"role": "user", "content": "hi"}],
            )
        self.assertFalse(res["ok"])
        self.assertEqual(res["http_status"], 502)
        self.assertTrue(broken_exc.was_closed)

    def test_failed_request_accounting_none_latencies_and_cold_room_leak_separation(self):
        # P0-2: HTTP 500 emits None latencies/speeds and separates transport errors from bare_text_leak.
        with MockServerFixture(MockL25State(inject_http_500=True)) as srv, redirect_stdout(io.StringIO()):
            report = bench.run_benchmark(
                base_url=srv.url,
                model="m500",
                api_key="secret-key",
                suites=["cold_room", "compaction", "mixed_concurrent"],
                prompt_profile="compact",
                compaction_tokens=500,
                bg_workers=1,
                bg_prompt_tokens=300,
                timeout_s=5.0,
            )

        cr = report["suites"]["cold_room"]
        self.assertIsNone(cr["default_ttft_ms"])
        self.assertIsNone(cr["heavy_ttft_ms"])
        self.assertIsNone(cr["avg_ttft_ms"])
        self.assertIsNone(cr["avg_decode_tps"])
        self.assertEqual(cr["tool_call_pass_count"], 0)
        self.assertEqual(cr["bare_text_leak_count"], 0)
        for case_obj in cr["cases"].values():
            self.assertFalse(case_obj["ok"])
            self.assertFalse(case_obj["valid_tool_call"])
            self.assertFalse(case_obj["bare_text_leak"])
            self.assertIsNone(case_obj["ttft_ms"])
            self.assertIsNone(case_obj["decode_tps"])
            self.assertIsNone(case_obj["wall_s"])

        cp = report["suites"]["compaction"]
        self.assertFalse(cp["compaction"]["ok"])
        self.assertIsNone(cp["compaction"]["wall_s"])
        self.assertIsNone(cp["compaction"]["ttft_ms"])
        self.assertIsNone(cp["compaction"]["decode_tps"])

        mc = report["suites"]["mixed_concurrent"]
        self.assertIsNone(mc["fg_ttft_p50_ms"])
        self.assertIsNone(mc["fg_ttft_p95_ms"])
        self.assertIsNone(mc["agg_throughput_tps"])
        self.assertIsNone(mc["agg_decode_tps"])

        # Premature EOF after streaming a valid send_message tool call must NOT count as valid_tool or bare leak!
        with MockServerFixture(MockL25State(inject_premature_eof_after_tool=True)) as srv_eof:
            cr_eof = bench.run_suite_cold_room(
                srv_eof.url,
                "m-eof",
                "secret-key",
                prompt_profile="compact",
                timeout_s=5.0,
            )
        self.assertEqual(cr_eof["tool_call_pass_count"], 0)
        self.assertEqual(cr_eof["bare_text_leak_count"], 0)
        self.assertIsNone(cr_eof["default_ttft_ms"])
        self.assertIsNone(cr_eof["heavy_ttft_ms"])

        # Failed restart_cmd must emit restart_recovery_ttft_ms=None even when room_c succeeds.
        fail_restart = f'"{sys.executable}" -c "import sys; sys.exit(1)"'
        with MockServerFixture(MockL25State()) as srv_rst:
            xr_fail = bench.run_suite_cross_room(
                srv_rst.url,
                "m-rst",
                "secret-key",
                prompt_profile="compact",
                restart_cmd=fail_restart,
                restart_timeout_s=5.0,
                timeout_s=5.0,
            )
        self.assertTrue(xr_fail["restart_used"])
        self.assertFalse(xr_fail["restart_ok"])
        self.assertTrue(xr_fail["rooms"]["room_c_post"]["ok"])
        self.assertIsNone(xr_fail["restart_recovery_ttft_ms"])

    def test_mixed_concurrent_agg_decode_tps_over_ok_reqs_and_daemon_threads(self):
        # P2-4: MockServerFixture sets daemon_threads=True.
        srv_fix = MockServerFixture(MockL25State())
        try:
            self.assertTrue(srv_fix.srv.daemon_threads)
        finally:
            srv_fix.srv.server_close()

        # P2-4: agg_decode_tps computes token count strictly over ok_reqs matching t_first_min/t_last_max.
        def _fake_stream(_url, _model, messages, **_kwargs):
            user_txt = messages[-1]["content"]
            if "BACKGROUND ROOM ARCHIVE" in user_txt:
                return {
                    "ok": False,
                    "error": "simulated premature EOF",
                    "http_status": 200,
                    "parse_errors": [],
                    "finish_reason": None,
                    "truncated": False,
                    "content": "partial",
                    "reasoning": "",
                    "final_text": "partial",
                    "tool_calls": [],
                    "t_start": 10.0,
                    "t_first": 10.0,
                    "t_last": 10.1,
                    "t_end": 10.1,
                    "wall_s": None,
                    "ttft_ms": None,
                    "client_ttft_ms": None,
                    "server_prompt_ms": None,
                    "server_predicted_ms": None,
                    "decode_tps": None,
                    "client_decode_tps": None,
                    "server_decode_tps": None,
                    "timing_source": "client_stream",
                    "prompt_tokens": 100,
                    "cached_tokens": 0,
                    "cache_hit_rate": None,
                    "completion_tokens": 500,  # failed request partial tokens must NOT inflate agg_decode_tps
                    "thinking_tokens": 0,
                }
            return {
                "ok": True,
                "error": None,
                "http_status": 200,
                "parse_errors": [],
                "finish_reason": "stop",
                "truncated": False,
                "content": "ok",
                "reasoning": "",
                "final_text": "ok",
                "tool_calls": [],
                "t_start": 10.0,
                "t_first": 10.0,
                "t_last": 11.0,
                "t_end": 11.0,
                "wall_s": 1.0,
                "ttft_ms": 50.0,
                "client_ttft_ms": 50.0,
                "server_prompt_ms": None,
                "server_predicted_ms": None,
                "decode_tps": 10.0,
                "client_decode_tps": 10.0,
                "server_decode_tps": None,
                "timing_source": "client_stream",
                "prompt_tokens": 50,
                "cached_tokens": 0,
                "cache_hit_rate": 0.0,
                "completion_tokens": 10,
                "thinking_tokens": 0,
            }

        with mock.patch.object(bench, "stream_chat_completion", side_effect=_fake_stream):
            mc = bench.run_suite_mixed_concurrent(
                "http://127.0.0.1:9999",
                "m",
                None,
                prompt_profile="compact",
                bg_workers=1,
                bg_prompt_tokens=300,
                fg_turns=3,
                timeout_s=5.0,
            )
        # 3 FG ok_reqs * 10 tokens = 30 ok tokens over dec_win = 11.0 - 10.0 = 1.0s -> (30 - 1) / 1.0 = 29.0
        self.assertEqual(mc["agg_decode_tps"], 29.0)

    def test_subprocess_utf8_replace_locale_safety(self):
        # P1-4: Verify subprocess calls explicitly pass encoding="utf-8", errors="replace".
        fake_proc = mock.Mock(returncode=0, stdout="used = 12.0M", stderr="")
        with mock.patch.object(bench.sys, "platform", "darwin"), mock.patch.object(
            bench.subprocess, "run", return_value=fake_proc
        ) as m_run:
            self.assertEqual(bench.get_swap_used_mib(), 12.0)
        self.assertEqual(m_run.call_args.kwargs.get("encoding"), "utf-8")
        self.assertEqual(m_run.call_args.kwargs.get("errors"), "replace")

        with mock.patch.object(bench.subprocess, "check_output", return_value="abc1234\n") as m_co:
            self.assertEqual(bench.get_git_sha(), "abc1234")
        self.assertEqual(m_co.call_args.kwargs.get("encoding"), "utf-8")
        self.assertEqual(m_co.call_args.kwargs.get("errors"), "replace")


# ---------------------------------------------------------------------------
# CLI, Dry-Run, Save, Compare & Regression Gate Exit Code Tests
# ---------------------------------------------------------------------------


class TestCLIAndRegressionGates(unittest.TestCase):
    def _sample_report(self) -> dict:
        return {
            "schema_version": bench.SCHEMA_VERSION,
            "url": "http://127.0.0.1:8080",
            "model": "dense-9b",
            "prompt_profile": "full",
            "system": {"swap_before_mib": 100.0, "swap_after_mib": 120.0, "swap_delta_mib": 20.0, "total_wall_s": 40.0},
            "suites": {
                "cold_room": {
                    "default_ttft_ms": 300.0,
                    "heavy_ttft_ms": 500.0,
                    "avg_ttft_ms": 400.0,
                    "avg_decode_tps": 45.0,
                    "avg_cache_hit_rate": 0.4,
                    "tool_call_pass_rate": 1.0,
                    "tool_call_total": 2,
                    "bare_text_leak_count": 0,
                    "truncation_count": 0,
                },
                "cross_room": {
                    "cold_ttft_ms": 420.0,
                    "warm_ttft_ms": 90.0,
                    "ttft_speedup_b_vs_a": 4.67,
                    "warm_cache_hit_rate": 0.88,
                    "restart_recovery_ttft_ms": 110.0,
                    "cold_parity_pass": True,
                    "truncation_count": 0,
                    "rooms": {"room_a_cold": {}, "room_b_warm": {}, "room_c_post": {}},
                },
                "compaction": {
                    "compaction": {"wall_s": 5.0, "ttft_ms": 1200.0, "decode_tps": 42.0, "thinking_tokens": 0},
                    "fact_recall": {"recalled": 3, "total": 3, "recall_rate": 1.0, "facts": [{}, {}, {}]},
                    "compaction_truncated": False,
                    "truncation_count": 0,
                },
                "tool_probes": {
                    "pass_count": 19,
                    "total": 20,
                    "pass_rate": 0.95,
                    "format_error_rate": 0.0,
                    "truncation_count": 0,
                    "truncation_rate": 0.0,
                    "avg_ttft_ms": 80.0,
                    "avg_decode_tps": 46.0,
                },
                "mixed_concurrent": {
                    "fg_ttft_p50_ms": 100.0,
                    "fg_ttft_p95_ms": 160.0,
                    "fg_avg_decode_tps": 32.0,
                    "agg_throughput_tps": 55.0,
                    "swap_delta_mib": 15.0,
                    "truncation_count": 0,
                    "fg_turns": [{}, {}, {}],
                    "bg_requests": [{}],
                },
            },
            "errors": [],
        }

    def test_dry_run_no_network_and_save_plan(self):
        with tempfile.TemporaryDirectory() as td:
            plan_file = Path(td) / "plan.json"
            buf = io.StringIO()
            with mock.patch.object(bench.urllib.request, "urlopen", side_effect=AssertionError("must not call network")):
                with redirect_stdout(buf):
                    rc = bench.main([
                        "--url", "http://127.0.0.1:9999",
                        "--suites", "all",
                        "--prompt-profile", "full",
                        "--compaction-tokens", "16000",
                        "--bg-workers", "2",
                        "--thinking-budget", "64",
                        "--dry-run",
                        "--save", str(plan_file),
                    ])
            self.assertEqual(rc, 0)
            self.assertIn("Dry-Run Plan", buf.getvalue())
            saved = json.loads(plan_file.read_text(encoding="utf-8"))
            self.assertTrue(saved["dry_run"])
            self.assertEqual(saved["tool_probes"]["total"], 20)
            self.assertEqual(saved["thinking_budget"], 64)

    def test_cli_save_compare_and_all_redline_exit_codes(self):
        base = self._sample_report()
        base["headline"] = bench.build_headline(base)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_path = td_p / "base.json"
            base_path.write_text(json.dumps(base), encoding="utf-8")

            # 1. Identical candidate -> exit 0
            same_path = td_p / "same.json"
            same_path.write_text(json.dumps(base), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ok = bench.main(["--diff-only", str(base_path), str(same_path), "--fail-on-regression"])
            self.assertEqual(rc_ok, 0)
            out = buf.getvalue()
            for expected_label in (
                "Cold Room avg TTFT",
                "Cross-Room cache hit rate",
                "Compaction truncated",
                "Compaction fact recall",
                "Tool Probes pass rate",
                "Mixed FG TTFT P95",
                "Total Swap delta",
            ):
                self.assertIn(expected_label, out)

            # 2. Probe pass rate drop > 0.05 -> exit 2
            cand_probe = copy.deepcopy(base)
            cand_probe["suites"]["tool_probes"]["pass_count"] = 17
            cand_probe["suites"]["tool_probes"]["pass_rate"] = 0.85
            cand_probe["headline"] = bench.build_headline(cand_probe)
            p_probe = td_p / "probe_drop.json"
            p_probe.write_text(json.dumps(cand_probe), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                rc = bench.main(["--diff-only", str(base_path), str(p_probe), "--max-probe-drop", "0.05", "--fail-on-regression"])
            self.assertEqual(rc, 2)

            # 3. Truncation rate rise -> exit 2
            cand_trunc = copy.deepcopy(base)
            cand_trunc["suites"]["tool_probes"]["truncation_count"] = 1
            cand_trunc["suites"]["tool_probes"]["truncation_rate"] = 0.05
            cand_trunc["headline"] = bench.build_headline(cand_trunc)
            p_trunc = td_p / "trunc_rise.json"
            p_trunc.write_text(json.dumps(cand_trunc), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                rc = bench.main(["--diff-only", str(base_path), str(p_trunc), "--fail-on-regression"])
            self.assertEqual(rc, 2)

            # 4. Swap delta > max_swap_delta_mib -> exit 2
            cand_swap = copy.deepcopy(base)
            cand_swap["system"]["swap_delta_mib"] = 320.0
            cand_swap["headline"] = bench.build_headline(cand_swap)
            p_swap = td_p / "swap_high.json"
            p_swap.write_text(json.dumps(cand_swap), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                rc = bench.main(["--diff-only", str(base_path), str(p_swap), "--max-swap-delta-mib", "256", "--fail-on-regression"])
            self.assertEqual(rc, 2)

            # 5. Key latency regression > 20% -> exit 2
            cand_lat = copy.deepcopy(base)
            cand_lat["suites"]["mixed_concurrent"]["fg_ttft_p95_ms"] = 240.0  # +50%
            cand_lat["headline"] = bench.build_headline(cand_lat)
            p_lat = td_p / "lat_reg.json"
            p_lat.write_text(json.dumps(cand_lat), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                rc = bench.main(["--diff-only", str(base_path), str(p_lat), "--fail-on-regression"])
            self.assertEqual(rc, 2)

            # 6. Compaction truncated False -> True -> exit 2
            cand_ct = copy.deepcopy(base)
            cand_ct["suites"]["compaction"]["compaction_truncated"] = True
            cand_ct["suites"]["compaction"]["truncation_count"] = 1
            cand_ct["headline"] = bench.build_headline(cand_ct)
            p_ct = td_p / "comp_trunc.json"
            p_ct.write_text(json.dumps(cand_ct), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                rc_ct = bench.main(["--diff-only", str(base_path), str(p_ct), "--fail-on-regression"])
            self.assertEqual(rc_ct, 2)

            # 7. Cold parity PASS -> FAIL in compare mode -> exit 2
            cand_par = copy.deepcopy(base)
            cand_par["suites"]["cross_room"]["cold_parity_checked"] = True
            cand_par["suites"]["cross_room"]["cold_parity_pass"] = False
            cand_par["headline"] = bench.build_headline(cand_par)
            p_par = td_p / "parity_fail.json"
            p_par.write_text(json.dumps(cand_par), encoding="utf-8")
            buf_par = io.StringIO()
            with redirect_stdout(buf_par):
                rc_par = bench.main(["--diff-only", str(base_path), str(p_par), "--fail-on-regression"])
            self.assertEqual(rc_par, 2)
            self.assertIn("Cross-Room cold parity", buf_par.getvalue())

            # 8. Without --fail-on-regression, regression still exits 0
            with redirect_stdout(io.StringIO()):
                rc_no_gate = bench.main(["--diff-only", str(base_path), str(p_lat)])
            self.assertEqual(rc_no_gate, 0)

    def test_cold_parity_failure_standalone_exits_2(self):
        state = MockL25State(response_format="openai", parity_drift=True)
        with MockServerFixture(state) as srv:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bench.main([
                    "--url", srv.url,
                    "--api-key", "secret-key",
                    "--suites", "cross_room",
                    "--prompt-profile", "compact",
                    "--check-cold-parity",
                    "--fail-on-regression",
                ])
            self.assertEqual(rc, 2)
            self.assertIn("Cross-Room cold parity FAILED", buf.getvalue())

    def test_standalone_gates_and_summary_formatting(self):
        state = MockL25State(response_format="openai", compaction_truncate=True)
        with MockServerFixture(state) as srv:
            with redirect_stdout(io.StringIO()):
                rc = bench.main([
                    "--url", srv.url,
                    "--api-key", "secret-key",
                    "--suites", "compaction",
                    "--compaction-tokens", "500",
                    "--max-truncation-rate", "0.0",
                    "--fail-on-regression",
                ])
            self.assertEqual(rc, 2)

        rep = self._sample_report()
        rep["system"]["swap_before_mib"] = None
        rep["system"]["swap_after_mib"] = None
        rep["system"]["swap_delta_mib"] = None
        rep["headline"] = bench.build_headline(rep)
        summary = bench.format_report_summary(rep)
        self.assertIn("Swap: n/a", summary)
        self.assertIn("[cold_room]", summary)
        self.assertIn("[cross_room]", summary)
        self.assertIn("[compaction]", summary)
        self.assertIn("[tool_probes]", summary)
        self.assertIn("[mixed_concurrent]", summary)

    def test_cli_live_save_and_compare_end_to_end(self):
        state = MockL25State(response_format="openai")
        with MockServerFixture(state) as srv, tempfile.TemporaryDirectory() as td:
            base_file = Path(td) / "base.json"
            run2_file = Path(td) / "run2.json"
            with redirect_stdout(io.StringIO()):
                rc1 = bench.main([
                    "--url", srv.url,
                    "--api-key", "secret-key",
                    "--suites", "cold_room,tool_probes",
                    "--prompt-profile", "compact",
                    "--save", str(base_file),
                    "--min-probe-pass-rate", "0.9",
                    "--max-truncation-rate", "0.0",
                    "--fail-on-regression",
                ])
            self.assertEqual(rc1, 0)
            self.assertTrue(base_file.exists())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc2 = bench.main([
                    "--url", srv.url,
                    "--api-key", "secret-key",
                    "--suites", "cold_room,tool_probes",
                    "--prompt-profile", "compact",
                    "--save", str(run2_file),
                    "--compare", str(base_file),
                    "--max-latency-regression-pct", "500.0",
                    "--fail-on-regression",
                ])
            self.assertEqual(rc2, 0)
            self.assertIn("L2.5 Baseline Comparison", buf.getvalue())

    def test_fail_closed_on_http500_missing_gated_metrics_and_failure_states(self):
        # P0-2: Standalone --fail-on-regression exits 2 on HTTP 500.
        with MockServerFixture(MockL25State(inject_http_500=True)) as srv:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_standalone = bench.main([
                    "--url", srv.url,
                    "--model", "m500",
                    "--api-key", "secret-key",
                    "--suites", "cold_room",
                    "--prompt-profile", "compact",
                    "--fail-on-regression",
                ])
        self.assertEqual(rc_standalone, 2)
        self.assertIn("Gate violations:", buf.getvalue())

        # P0-2: --compare --fail-on-regression also exits 2 on HTTP 500 (missing gated metrics + errors).
        base = self._sample_report()
        base["headline"] = bench.build_headline(base)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_path = td_p / "base.json"
            base_path.write_text(json.dumps(base), encoding="utf-8")

            with MockServerFixture(MockL25State(inject_http_500=True)) as srv:
                buf_cmp = io.StringIO()
                with redirect_stdout(buf_cmp):
                    rc_cmp = bench.main([
                        "--url", srv.url,
                        "--model", "m500",
                        "--api-key", "secret-key",
                        "--suites", "cold_room",
                        "--prompt-profile", "compact",
                        "--compare", str(base_path),
                        "--fail-on-regression",
                    ])
            self.assertEqual(rc_cmp, 2)
            self.assertIn("missing gated metric", buf_cmp.getvalue())

            # P0-2: Disappeared gated baseline metric (bv is not None and cv is None) fails closed even with errors=[].
            cand_missing = copy.deepcopy(base)
            cand_missing["suites"]["cold_room"]["avg_ttft_ms"] = None
            cand_missing["headline"] = bench.build_headline(cand_missing)
            miss_path = td_p / "missing_metric.json"
            miss_path.write_text(json.dumps(cand_missing), encoding="utf-8")
            buf_miss = io.StringIO()
            with redirect_stdout(buf_miss):
                rc_miss = bench.main([
                    "--diff-only", str(base_path), str(miss_path), "--fail-on-regression"
                ])
            self.assertEqual(rc_miss, 2)
            self.assertIn("Cold Room avg TTFT", buf_miss.getvalue())
            self.assertIn("missing gated metric", buf_miss.getvalue())

        # P0-2: evaluate_absolute_gates fails closed on ok=False even if errors==[], discover_model error, and restart failure.
        rep_ok_false = copy.deepcopy(base)
        rep_ok_false["suites"]["cold_room"]["cases"] = {"default_tail": {"ok": False}}
        v_ok = bench.evaluate_absolute_gates(rep_ok_false)
        self.assertTrue(any("cold_room/default_tail" in x for x in v_ok), v_ok)

        rep_disc = copy.deepcopy(base)
        rep_disc["errors"] = [{"suite": "setup", "case": "discover_model", "error": "connection refused"}]
        rep_disc["headline"] = bench.build_headline(rep_disc)
        v_disc = bench.evaluate_absolute_gates(rep_disc)
        self.assertTrue(any("discover_model" in x for x in v_disc), v_disc)

        rep_rst = copy.deepcopy(base)
        rep_rst["suites"]["cross_room"]["restart_used"] = True
        rep_rst["suites"]["cross_room"]["restart_ok"] = False
        rep_rst["suites"]["cross_room"]["restart_detail"] = "exit 1"
        v_rst = bench.evaluate_absolute_gates(rep_rst)
        self.assertTrue(any("Cross-Room restart FAILED" in x for x in v_rst), v_rst)

    def test_compare_missing_gated_metric_scoped_to_executed_suites_and_platform(self):
        base = self._sample_report()
        base["suites"]["cross_room"]["cold_parity_checked"] = True
        base["suites"]["cross_room"]["cold_parity_pass"] = True
        base["headline"] = bench.build_headline(base)

        # 1. macOS baseline (numeric swap) vs Linux/Windows candidate (swap=None) -> no regression.
        cand_non_macos = copy.deepcopy(base)
        cand_non_macos["system"]["swap_before_mib"] = None
        cand_non_macos["system"]["swap_after_mib"] = None
        cand_non_macos["system"]["swap_delta_mib"] = None
        cand_non_macos["suites"]["mixed_concurrent"]["swap_delta_mib"] = None
        cand_non_macos["headline"] = bench.build_headline(cand_non_macos)
        diff_swap = bench.compare_reports(base, cand_non_macos)
        self.assertFalse(diff_swap["has_regression"], diff_swap["regressions"])

        # 2. --suites tool_probes subset candidate vs --suites all baseline -> no regression.
        cand_subset = copy.deepcopy(base)
        cand_subset["suites"] = {"tool_probes": copy.deepcopy(base["suites"]["tool_probes"])}
        cand_subset["headline"] = bench.build_headline(cand_subset)
        diff_subset = bench.compare_reports(base, cand_subset)
        self.assertFalse(diff_subset["has_regression"], diff_subset["regressions"])

        # 3. cross_room without --check-cold-parity (cold_parity_checked=False) vs baseline cold_parity=True -> no regression.
        cand_no_parity = copy.deepcopy(base)
        cand_no_parity["suites"]["cross_room"]["cold_parity_checked"] = False
        cand_no_parity["suites"]["cross_room"]["cold_parity_pass"] = None
        cand_no_parity["headline"] = bench.build_headline(cand_no_parity)
        diff_no_parity = bench.compare_reports(base, cand_no_parity)
        self.assertFalse(diff_no_parity["has_regression"], diff_no_parity["regressions"])

        # 4. Executed suite whose gated metric dropped to None STILL fails closed.
        cand_exec_missing = copy.deepcopy(base)
        cand_exec_missing["suites"]["compaction"]["compaction"]["wall_s"] = None
        cand_exec_missing["headline"] = bench.build_headline(cand_exec_missing)
        diff_exec_missing = bench.compare_reports(base, cand_exec_missing)
        self.assertTrue(diff_exec_missing["has_regression"])
        self.assertTrue(
            any("Compaction wall time" in r and "missing gated metric" in r for r in diff_exec_missing["regressions"]),
            diff_exec_missing["regressions"],
        )

        # Executed cross_room WITH cold_parity_checked=True but cold_parity_pass=None also fails closed.
        cand_parity_missing = copy.deepcopy(base)
        cand_parity_missing["suites"]["cross_room"]["cold_parity_checked"] = True
        cand_parity_missing["suites"]["cross_room"]["cold_parity_pass"] = None
        cand_parity_missing["headline"] = bench.build_headline(cand_parity_missing)
        diff_parity_missing = bench.compare_reports(base, cand_parity_missing)
        self.assertTrue(diff_parity_missing["has_regression"])
        self.assertTrue(
            any("Cross-Room cold parity" in r and "missing gated metric" in r for r in diff_parity_missing["regressions"]),
            diff_parity_missing["regressions"],
        )

    def test_cli_validation_dry_run_rejection_compare_precheck_and_empty_compaction_reqs(self):
        # P2-1: Reject non-finite and out-of-range numeric CLI flags.
        bad_argvs = [
            ["--url", "http://127.0.0.1:8080", "--dry-run", "--timeout-s", "nan"],
            ["--url", "http://127.0.0.1:8080", "--dry-run", "--timeout-s", "inf"],
            ["--url", "http://127.0.0.1:8080", "--dry-run", "--restart-timeout-s", "0"],
            ["--url", "http://127.0.0.1:8080", "--dry-run", "--restart-timeout-s", "nan"],
            ["--url", "http://127.0.0.1:8080", "--dry-run", "--max-swap-delta-mib", "-1"],
            ["--url", "http://127.0.0.1:8080", "--dry-run", "--max-swap-delta-mib", "nan"],
            ["--url", "http://127.0.0.1:8080", "--dry-run", "--max-latency-regression-pct", "-5"],
            ["--url", "http://127.0.0.1:8080", "--dry-run", "--max-latency-regression-pct", "inf"],
            ["--url", "http://127.0.0.1:8080", "--dry-run", "--thinking-budget", "-1"],
        ]
        for argv in bad_argvs:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                bench.main(argv)
            self.assertEqual(cm.exception.code, 2, argv)

        # P2-1: Reject dry_run plans and non-dict suites in build_headline & compare_reports.
        base = self._sample_report()
        with self.assertRaises(ValueError):
            bench.build_headline({"dry_run": True, "suites": ["cold_room"]})
        with self.assertRaises(ValueError):
            bench.build_headline({"suites": ["cold_room"]})
        with self.assertRaises(ValueError):
            bench.compare_reports({"dry_run": True, "suites": ["cold_room"]}, base)
        with self.assertRaises(ValueError):
            bench.compare_reports(base, {"suites": "invalid"})

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            plan_path = td_p / "dry_plan.json"
            base_path = td_p / "base.json"
            base["headline"] = bench.build_headline(base)
            base_path.write_text(json.dumps(base), encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                self.assertEqual(bench.main(["--dry-run", "--save", str(plan_path)]), 0)

            # --diff-only rejects --dry-run JSON cleanly.
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm_diff:
                bench.main(["--diff-only", str(base_path), str(plan_path)])
            self.assertEqual(cm_diff.exception.code, 2)

            # --compare pre-checks readability and validity BEFORE starting live suites (zero network calls!).
            with mock.patch.object(
                bench.urllib.request, "urlopen", side_effect=AssertionError("must not call network")
            ):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm_missing:
                    bench.main([
                        "--url", "http://127.0.0.1:9999",
                        "--suites", "cold_room",
                        "--compare", str(td_p / "does_not_exist.json"),
                    ])
                self.assertEqual(cm_missing.exception.code, 2)

                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm_plan:
                    bench.main([
                        "--url", "http://127.0.0.1:9999",
                        "--suites", "cold_room",
                        "--compare", str(plan_path),
                    ])
                self.assertEqual(cm_plan.exception.code, 2)

        # P2-4: build_headline counts compaction total_reqs=1 consistently when summary_text is empty.
        empty_comp_report = {
            "suites": {
                "compaction": {
                    "compaction": {"ok": True, "wall_s": 1.0, "summary_chars": 0},
                    "fact_recall": {
                        "recalled": 0,
                        "total": 3,
                        "recall_rate": 0.0,
                        "facts": [
                            {"id": "f1", "error": "compaction summary empty"},
                            {"id": "f2", "error": "compaction summary empty"},
                            {"id": "f3", "error": "compaction summary empty"},
                        ],
                    },
                    "compaction_truncated": True,
                    "truncation_count": 1,
                }
            },
            "errors": [],
        }
        h_no_total = bench.build_headline(empty_comp_report)
        self.assertEqual(h_no_total["overall_truncation_rate"], 1.0)
        empty_comp_report["suites"]["compaction"]["total_reqs"] = 1
        h_with_total = bench.build_headline(empty_comp_report)
        self.assertEqual(h_with_total["overall_truncation_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
