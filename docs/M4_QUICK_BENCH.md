# Apple M4 (16 GB) Benchmark Guide (3-Layer Pyramid)

This guide explains how to test engine changes on a **16 GB Apple M4 MacBook (macOS Metal)** without waiting hours for every edit.
All three tools use only the Python 3.9+ standard library. No extra Python packages are needed.

> **Hardware scope & limits:** This 3-layer pyramid (including its `m4-16gb-*` presets, 16 GB single-process guard, macOS `sysctl vm.swapusage` Swap tracking, Layer 1 Metal/NEON binary list, and Qwen4 BPE `2.75 chars/token` corpus sizing) is **currently calibrated and validated only on a 16 GB Apple M4 MacBook running macOS Metal** (`Qwen4-35B-A3B` `UD-IQ2_XS` / `GSQ-RCO-IQ3_XXS`). It has **not** yet been validated on 24 GB+ Macs, other Apple Silicon generations, CUDA, HIP, SYCL, Linux, or Windows (though `--url` attach mode can point at other OpenAI-compatible servers with manual flag tuning).

> **On this page:** [Overview](#overview-the-3-layer-pyramid) · [16 GB safety rules](#16-gb-safety-rules) ·
> [Layer 1: Kernel ops gate](#layer-1-kernel-parity-and-microbench-1530-s) ·
> [Layer 2: Daytime quick benchmark](#layer-2-daytime-quick-benchmark-57-min) ·
> [Layer 3: Full Linger L2 suite](#layer-3-linger-l2-smoke-and-overnight-full-suite) ·
> [Baseline diff workflow](#baseline-diff-workflow)

---

## Overview: the 3-layer pyramid

Run the smallest layer that answers your question. Move up only after the lower layer passes.

| Layer | Script | Measured time (16 GB M4) | What it checks | When to run |
|---|---|---|---|---|
| **Layer 1** | `tools/bench_m4_ops.py` | ~15–30 s | Metal kernel parity (`MTL_DEBUG_LAYER=1`), ARM64 NEON multi-row 0-ULP parity, opt-in Metal `IQ3_S`/`IQ2_XXS` `k1` parity, and `poly_mv_bench` throughput | After every C++ or Metal kernel edit |
| **Layer 2** | `tools/bench_m4_quick.py` | **~5 min** (`--suites single,longctx`) / **~16.6 min** (`--suites all --concurrent-turns 4`) | Real HTTP SSE server: `single` decode, `longctx` (~12K needle), `concurrent` (**4 consecutive growing-context turns**, ~6K -> ~10K+, configurable up to 24K+), and `quality` (10 judge-free objective probes) | Daytime fast check (`single,longctx`) or full daytime regression (`all`) for engine, routing, KV, or preset changes |
| **Layer 3** | `tools/bench_m4_l2.py` | ~15–25 min (`smoke`) or ~45–75 min overnight (`full`) | End-to-end Linger multi-room concurrent tasks (`L2-03` smoke or `L2-01..L2-03` full) with unified LLM judge (`ungraded == 0` gate) | Final daytime sanity (`smoke`) and overnight soft quality + cross-room linkage (`full`) |

Layer 2's `concurrent` suite runs **4 consecutive growing-context concurrent turns** (`--concurrent-turns 4`, growing each stream from ~6K to ~10K+ tokens by default, configurable up to 24K+ via CLI flags). That catches incremental prefill slowdown, `[CoW]` restore latency creep, pure `agg_decode_tps` regressions, and macOS Swap drift during a short daytime run, leaving overnight Layer 3 `L2-01..L2-03` for long-run soft quality and cross-room linkage.

> **Measured numbers note:** Exact speeds, latencies, and Swap numbers depend on your Mac chip, unified memory size, model quantization, and background apps. Always compare against a same-day baseline run on the same machine ([COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md)).

---

## 16 GB safety rules

A 35B MoE model uses most of a 16 GB Mac's unified memory. Follow two rules to keep measurements clean and avoid memory thrashing:

1. **Run one model server at a time.** Both Layer 1 (`bench_m4_ops.py`) and Layer 2 managed mode (`bench_m4_quick.py --exe ...`) check for active `strata-poly` and `llama-server` processes and refuse to start if one is already running. Pass `--allow-concurrent-proc` only if you intentionally want to override that guard.
2. **Watch the Swap delta.** Every layer records macOS Swap usage (`sysctl vm.swapusage`) before and after the run. A sharp positive Swap delta means the run spilled out of unified memory and throughput numbers may reflect paging instead of compute.

---

## Layer 1: Kernel parity and microbench (15–30 s)

`tools/bench_m4_ops.py` runs four selectable check groups (`--checks all` or a comma-separated subset of `parity,neon,metal_k1,mv_bench`):

- **`parity`**: runs `poly_qwen4_parity`, `basinkv_metal_test`, `poly_memory_growth`, `poly_advanced_parity`, and `poly_quantized_parity` with `MTL_DEBUG_LAYER=1` and opt-in flags unset.
- **`neon`**: runs `quant_selftest` (`STRATA_NEON_DOT_ROWS=1`) and `poly_cpu_x4_test` (`STRATA_NEON_DOT_ROWS=1 STRATA_EXPERIMENT_DOWN_MULTIROW=1`) to verify 0-ULP ARM64 NEON multi-row parity.
- **`metal_k1`**: runs `poly_quantized_parity` with `STRATA_METAL_IQ3S_K1=1 MTL_DEBUG_LAYER=1`.
- **`mv_bench`**: runs `poly_mv_bench` for `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, and `iq2_xxs` (`qwen4` shapes) with `STRATA_METAL_IQ3S_K1=0` vs `1`, parses `us` and `GB/s`, and computes speedup ratios.

### Commands

Preview the exact binaries and environment variables without running anything:

```sh
python3 tools/bench_m4_ops.py --dry-run
```

Run the full Layer 1 gate and save a baseline report (auto-detects `build-metal` or `engine/build-metal`, or pass `--build-dir`):

```sh
python3 tools/bench_m4_ops.py \
  --build-dir engine/build-metal \
  --save /tmp/m4_ops_base.json
```

Compare a new build against the baseline and fail with exit code `2` if any check fails or any `poly_mv_bench` shape regresses by more than 5%:

```sh
python3 tools/bench_m4_ops.py \
  --build-dir engine/build-metal \
  --compare /tmp/m4_ops_base.json \
  --save /tmp/m4_ops_cand.json \
  --fail-on-regression \
  --regression-pct 5.0
```

Run only NEON and Metal `k1` checks after a targeted kernel change:

```sh
python3 tools/bench_m4_ops.py --checks neon,metal_k1
```

---

## Layer 2: Daytime quick benchmark (5–7 min)

`tools/bench_m4_quick.py` benchmarks a live OpenAI-compatible server over SSE (`temperature=0`, `seed=42`) with four deterministic suites (`--suites all` or comma-separated `single,longctx,concurrent,quality`). Corpus lengths are calibrated to ~2.75 chars/token for structured log lines under Qwen4 BPE and stay configurable up to 24K+ via CLI flags:

- **`single`**: 1 short warmup (excluded from averages) plus 3 fixed prompts (code generation, technical explanation, and short `reasoning_effort="low"` response).
- **`longctx`**: deterministic ~12K-token prompt (`--longctx-tokens 12000`) with an embedded needle, measuring cold prefill TTFT, warm cached follow-up decode speed, Swap delta, and exact needle recall.
- **`concurrent`**: primes a shared ~6K-token prefix (`--shared-prefix-tokens 6000`), then runs **4 consecutive growing-context turns** (`--concurrent-turns 4`, adding `--concurrent-turn-tokens 1000` per turn so each stream grows from ~6K to ~10K+) with 2 heterogeneous concurrent streams (`A` and `B`) carrying distinct service build tags. Reports per-turn trajectory (`agg_tps`, pure `agg_decode_tps` excluding prefill TTFT, `per_stream_tps`, `ttft_ms`, `swap_mib`), `ttft_drift_ratio`, `swap_drift_mib`, and cross-stream CoW isolation (`PASS`/`FAIL`).
- **`quality`**: 10 judge-free objective probes requiring zero external API calls (3 strict JSON / OpenAI `tools` probes, 3 ~8K-token multi-needle cross-section aggregation probes via `--quality-longctx-tokens 8000`, and 4 executable Python code & exact-answer logic probes).

### Commands

**Attach mode** (hit an already-running `strata-poly`, `llama-server`, or `oMLX` server; optionally parse incremental PolyStrata engine metrics via `--engine-log`):

```sh
python3 tools/bench_m4_quick.py \
  --url http://127.0.0.1:8080 \
  --engine-log /tmp/strata_server.log \
  --save /tmp/m4_quick_base.json
```

Compare after a change and fail with exit code `2` on quality drop or speed regression:

```sh
python3 tools/bench_m4_quick.py \
  --url http://127.0.0.1:8080 \
  --engine-log /tmp/strata_server.log \
  --compare /tmp/m4_quick_base.json \
  --save /tmp/m4_quick_cand.json \
  --fail-on-regression
```

**Managed launch mode** (starts and tears down `terminal/serve/server.py` automatically, capturing engine logs; presets: `m4-16gb-p3`, `m4-16gb-lossless`, `m4-16gb-single16k`):

```sh
python3 tools/bench_m4_quick.py \
  --exe engine/build-metal/strata-poly \
  --model-path /path/to/model.gguf \
  --preset m4-16gb-p3 \
  --port 18089 \
  --save /tmp/m4_quick_p3.json
```

Compare two previously saved Layer 2 reports offline without starting or contacting a server:

```sh
python3 tools/bench_m4_quick.py \
  --diff-only /tmp/m4_quick_base.json /tmp/m4_quick_cand.json \
  --fail-on-regression
```

Run only the multi-turn growing-context concurrent suite and objective quality probes:

```sh
python3 tools/bench_m4_quick.py \
  --url http://127.0.0.1:8080 \
  --suites concurrent,quality \
  --concurrent-turns 4 \
  --concurrent-turn-tokens 1000
```

---

## Layer 3: Linger L2 smoke and overnight full suite

`tools/bench_m4_l2.py` wraps `linger-benchmark/benchmark/runner/bench.py` (`run` and `grade`) for real multi-room concurrent tasks:

- **`--mode smoke`**: runs `concurrent/L2-03` only (~15 min daytime sanity check).
- **`--mode full`**: runs `concurrent/L2-01`, `concurrent/L2-02`, and `concurrent/L2-03` (overnight full evaluation for long-run soft quality and cross-room linkage).
- **`--cases ...`**: overrides `--mode` with an explicit task list.

Before starting, the launcher checks:
- Model endpoint `GET /v1/models` returns HTTP 200 JSON.
- Docker is reachable (when `--computer-mode docker`).
- At least `--min-free-gib` (default `5.0`) GiB of disk space is free.
- Initial and final macOS Swap usage.

Any temporary updates to `benchmark/.env` (such as `--api-key` or `--grade` judge URL) are written atomically and restored in `try/finally` even on crash, `Ctrl-C`, or `SIGTERM`. When `--grade` is enabled, the launcher starts `agy_judge_proxy.py` (default `127.0.0.1:18089`, `gemini-4-neon-xhigh`), waits for readiness, runs `bench.py grade`, stops the proxy in `finally`, and **exits with code `2` if `ungraded > 0`**.

### Commands

Preview the exact commands and redacted `.env` plan without touching `.env` or running anything:

```sh
python3 tools/bench_m4_l2.py \
  --bench-dir /path/to/linger-benchmark/benchmark \
  --judge-proxy /path/to/agy_judge_proxy.py \
  --mode smoke \
  --grade \
  --dry-run
```

Run a daytime `L2-03` smoke test with unified grading and save the summary:

```sh
python3 tools/bench_m4_l2.py \
  --bench-dir /path/to/linger-benchmark/benchmark \
  --judge-proxy /path/to/agy_judge_proxy.py \
  --url http://127.0.0.1:8080 \
  --model-id qwen4-35b-a3b-q4-poly:UD-IQ2_XS \
  --mode smoke \
  --batch m4-smoke-base \
  --grade \
  --save /tmp/m4_l2_smoke_base.json
```

Run the overnight full `L2-01..L2-03` suite and compare against a previous summary:

```sh
python3 tools/bench_m4_l2.py \
  --bench-dir /path/to/linger-benchmark/benchmark \
  --judge-proxy /path/to/agy_judge_proxy.py \
  --url http://127.0.0.1:8080 \
  --model-id qwen4-35b-a3b-q4-poly:UD-IQ2_XS \
  --mode full \
  --batch m4-full-cand \
  --grade \
  --compare /tmp/m4_l2_full_base.json \
  --save /tmp/m4_l2_full_cand.json
```

Re-grade an existing batch without re-running the benchmark:

```sh
python3 tools/bench_m4_l2.py \
  --bench-dir /path/to/linger-benchmark/benchmark \
  --judge-proxy /path/to/agy_judge_proxy.py \
  --batch m4-full-cand \
  --grade-only \
  --save /tmp/m4_l2_full_cand.json
```

> **Tip (overnight runs):** You can configure `LINGER_BENCH_DIR` and `AGY_JUDGE_PROXY` in your shell or schedule an unattended overnight `--mode full --grade` run using `/schedule` once your daytime Layer 1 and Layer 2 gates are green.

---

## Baseline diff workflow

Use the same `--save` -> `--compare` pattern across all three layers:

1. **Record a baseline before editing** on your target Mac and model pack:
   - Layer 1: `python3 tools/bench_m4_ops.py --save base_l1.json`
   - Layer 2: `python3 tools/bench_m4_quick.py --url http://127.0.0.1:8080 --save base_l2.json`
   - Layer 3 (when needed): `python3 tools/bench_m4_l2.py --mode smoke --grade --save base_l3.json`
2. **Iterate fast with Layer 1 (~15–30 s)** after each C++/Metal edit using `--compare base_l1.json --fail-on-regression`.
3. **Validate end-to-end daytime behavior with Layer 2 (~5–7 min)** using `--compare base_l2.json --fail-on-regression`. Check `single`, `longctx`, the 4-turn `concurrent` trajectory (`agg_decode_tps`, `ttft_drift_ratio`, `swap_drift_mib`, CoW isolation), and `quality` (`10/10` target).
4. **Confirm with Layer 3** (`--mode smoke --grade` daytime or `--mode full --grade` overnight) using `--compare base_l3.json`, verifying `ungraded == 0` alongside Health, Linkage, room assertion %, elapsed minutes, and Swap delta.

### Exit codes

| Exit code | Meaning |
|---|---|
| `0` | All checks passed (and no regression / `ungraded == 0`) |
| `1` | Missing binary/file, preflight failure, process guard triggered, or runtime error |
| `2` | Gate failure (`--fail-on-regression` in Layer 1/2, or `ungraded > 0` during `--grade` in Layer 3) or invalid CLI arguments |
