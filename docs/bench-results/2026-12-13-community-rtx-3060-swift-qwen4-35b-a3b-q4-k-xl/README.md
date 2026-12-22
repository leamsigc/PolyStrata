# Community speed benchmark: PolyStrata 0.2.20-poly.14 on RTX 3060 12 GB

**Model:** Swift-Qwen4-35B-A3B Q4_K_XL (`swift-qwen4-35b-a3b-q4_k_xl`)  
**Measured:** 2026-12-13  
**Benchmark:** `tools/strata_bench.py` quick speed check (`--long`, three repetitions)  
**Contributor:** `@SphCry`

This is a speed benchmark against an already-running PolyStrata server. It is not the separate standardized `strata bench run` protocol and is not a model-quality evaluation.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3060, 12 GiB VRAM.
- CPU: Intel Xeon E5-2697 v4, 18 cores / 36 threads.
- Installed RAM: **64 GiB (reported installed capacity)**. The benchmark collector returned an invalid `0.0 GiB`; this report uses the known installed capacity instead. It is not a live or peak RAM measurement from the benchmark.
- OS: Windows 10 (build 19045).
- NVIDIA driver: 621.47; CUDA driver support reported as 13.5.
- PolyStrata package version: `0.2.20-poly.14`.
- Runtime/build metadata: `strata_version=0.1.66`, `engine_version=0.1.66`. These are engine/runtime build identifiers, not the package version.
- Storage: NVMe SSD + SATA HDD; exact drive models omitted.

The GPU detail block in the source JSON is a **post-suite snapshot taken while the server remained running**: 170 W power limit, 132.92 W power draw, PCIe Gen3 x16, P-state P2 and 72.84 °C. These are neither peak readings nor an idle-baseline measurement; they should not be interpreted as either.

## Model and runtime configuration

- Model display name: `Swift-Qwen4-35B-A3B-Q4_K_XL`.
- Runtime model ID: `swift-qwen4-35b-a3b-q4_k_xl`.
- Architecture: `qwen4exp`.
- Quantization label `Q4_K_XL` is present in the model display name and GGUF filename; the benchmark JSON's separate `quant` field was null.
- Context limit: 524,288 tokens; parallel slots: 1.
- KV configuration: `--basinkv`; `--window 3` was supplied in `user_args`. Detailed BasinKV initialization parameters were not captured in this benchmark's own result file.
- Conversation cache: `--conversation-cache-mib auto`. The benchmark's `engine_info` snapshot reports `conversation_cache_min_free_mib=8192`; that is a runtime-reported value, not an additional argument in the supplied launch JSON.
- VRAM reserve/staging: `--vram-reserve-mib 960 --stage-ring 1 --stage-next 1`.
- Drafting: the supplied launcher configuration says `drafting=mtp`; `user_args` contains `--dmtp`, `--dmtp-weights q8`, `--draft-screen` and `--leviathan`. The benchmark request records contain non-zero draft counters. Layer count and DMTP block size are not claimed here because the available detailed engine log belongs to another benchmark invocation.
- Vision helper configuration: CPU mode (`gpu=false`), 18 threads, maximum 300 tokens. Vision was not a workload in this speed suite.
- Launcher sampling defaults: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, repetition penalty 1.0, frequency and presence penalties 0.0.
- Benchmark request overrides: the benchmark script sends `temperature=0`; `think=false`. The measured suite therefore did not use the saved server temperature default of 1.0. Other sampling fields were not explicitly overridden by the benchmark script.

### Sanitized launcher arguments

Local absolute paths have been replaced with placeholders. The block below combines the supplied launch JSON's `args` and `user_args`. The JSON does not contain a `--serve` argument; the benchmark confirms that an HTTP server was available on port 8080, but its result file did not capture the process argv. Accordingly, the block is a sanitized rendering of the supplied configuration, not a fully captured process command line.

```powershell
.\engine-poly\strata-poly.exe `
    --model "<MODEL_DIR>\Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf" `
    --max-context 524288 `
    --expert-profile "<POLYSTRATA_DATA>\packs\<MODEL_PACK>\expert-profile.txt" `
    --conversation-cache-mib auto `
    --basinkv `
    --vram-reserve-mib 960 `
    --stage-ring 1 `
    --stage-next 1 `
    --window 3 `
    --dmtp "<DMTP_DIR>" `
    --dmtp-weights q8 `
    --draft-screen `
    --leviathan
```

Run the command above from `<POLYSTRATA_ROOT>\terminal`. The executable is `<POLYSTRATA_ROOT>\terminal\engine-poly\strata-poly.exe`; the working directory is `<POLYSTRATA_ROOT>\terminal`. The HTTP port is `8080`, GPU index is `0`, and tokenizer directory is `<POLYSTRATA_DATA>\packs\<MODEL_PACK>\tokenizer`. The vision helper is `<POLYSTRATA_ROOT>\terminal\engine-poly\strata-vision.exe` and uses `<MODEL_DIR>\mmproj-BF16.gguf`.

The launcher JSON was supplied by the user. The benchmark connected to an already-running server (`started_server=false`), so its own result JSON does not capture the live process argv (`machine.launch=null`, `machine.config={}`). The endpoint `http://127.0.0.1:8080` was used by the benchmark, but the exact server process command line cannot be independently recovered from `results.json`. The separate engine log available for this submission belongs to a different benchmark invocation (`polystrata.py benchmark`), so its detailed startup lines are deliberately not used as evidence for this `strata_bench.py` run.

### Benchmark command

The server launch and benchmark invocation are separate operations. The benchmark connected to the existing server at loopback port 8080:

```powershell
cd <POLYSTRATA_ROOT>\terminal
.\.venv\Scripts\python.exe .\tools\strata_bench.py `
    --url "http://127.0.0.1:8080" `
    --runs 3 `
    --long `
    --out "<BENCH_OUTPUT_DIR>"
```

## Method

Before collecting measurements, the suite discarded a warm-up chat, a 1K-token prompt, and two calibration prompts (approximately 200 and 800 words). Model loading was not timed because the server was already running. The expert cache was not explicitly reset between warm-up, calibration and measured requests; its contents may therefore have remained warm or evolved during the suite.

The `reused_tokens=0` values for the fresh-prompt workload refer to conversation-prefix reuse reported by that metric. They do **not** establish that the model's expert cache was cold or unused.

- Short chat: three questions, up to 100 generated tokens, three runs per question (9 requests).
- Fresh prompts: approximately 4K, 16K and 32K input-token tests, three requests per size (9 requests); each used a unique tag and reported zero reused conversation-prefix tokens. Output cap: 24 tokens.
- Agent session: three sessions of six turns each (18 requests), with four tools and a project-document corpus. Each turn could generate up to 64 tokens. Follow-up cache statistics cover the 15 turns after the first turn in each session.

Prompt/decode throughput comes from engine timings. Summary medians for short-chat and agent prompt throughput are calculated from the per-request timing records in `results.json`; other summaries are copied from the benchmark result aggregates. TTFT is measured by the client over HTTP. Total suite duration: 213.9 seconds. **All 36 measured requests succeeded; none failed and none were skipped.**

## Results

Values are medians with minimum–maximum ranges. Total latency is end-to-end request time (`total_s`); generated-token values are the actual generated counts.

| Workload | Actual prompt tokens, median (range) | Reused tokens, median (range) | Output cap | Requests | Generated tokens, median (range) | Prompt tok/s, median (range) | Decode tok/s, median (range) | TTFT s, median (range) | Total latency s, median (range) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| Short chat | 57 (54–62) | 0 | 100 | 9 | 100 (100–100) | 145.1 (138.5–176.6) | 75.9 (68.7–87.7) | 0.416 (0.374–0.438) | 1.707 (1.550–1.870) |
| Fresh 4K prompt | 4,020 (4,020–4,020) | 0 | 24 | 3 | 24 (24–24) | 1,176.0 (1,161.5–1,180.4) | 73.8 (67.2–80.8) | 3.468 (3.444–3.498) | 3.788 (3.786–3.793) |
| Fresh 16K prompt | 16,058 (16,058–16,058) | 0 | 24 | 3 | 24 (24–24) | 1,437.1 (1,421.5–1,447.7) | 64.9 (61.7–76.2) | 11.218 (11.185–11.473) | 11.594 (11.543–11.773) |
| Fresh 32K prompt | 32,049 (32,049–32,049) | 0 | 24 | 3 | 24 (24–24) | 1,290.6 (1,290.4–1,297.1) | 69.6 (67.7–69.6) | 24.905 (24.855–25.011) | 25.240 (25.184–25.339) |
| Agent first turns | 546 (546–546) | 0 | 64 | 3 | 13 (12–32) | 671.8 (631.7–680.0) | 95.9 (72.4–98.9) | 0.852 (0.841–0.900) | 0.979 (0.955–1.334) |
| Agent follow-up turns | 9,078 (4,047–14,956) | 5,772 (557–12,008) | 64 | 15 | 61 (39–64) | 834.5 (701.3–1,036.4) | 79.4 (65.4–87.0) | 3.405 (2.280–3.920) | 4.188 (3.109–4.702) |

For the agent workload there were 18 requests overall: three first turns plus 15 follow-up turns. The two agent rows separate those populations; the follow-up row does not include the three initial turns.

### Agent session and in-session conversation cache

| Turn in session 1 | Prompt tokens | Reused | Read | Prompt tok/s | TTFT s | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 631.7 | 0.900 | 72.4 |
| 1 | 4,067 | 577 | 3,490 | 1,036.4 | 3.392 | 79.5 |
| 2 | 5,729 | 4,130 | 1,599 | 706.2 | 2.305 | 69.3 |
| 3 | 9,098 | 5,792 | 3,306 | 867.5 | 3.855 | 80.8 |
| 4 | 11,952 | 9,153 | 2,799 | 834.5 | 3.403 | 79.4 |
| 5 | 14,956 | 12,008 | 2,948 | 761.5 | 3.920 | 76.6 |

- Conversation-cache hit rate across follow-up turns: **69.1%** (69.0–69.1%).
- Earlier-turn tokens that had to be read again per session: **5** (5–5).
- New document content read per session: **14,137 tokens** (14,136–14,137); this is read once and is not part of the earlier-turn reread count.
- First-turn TTFT, with no conversation history cached: **0.852 s median** (0.841–0.900 s).
- Corpus: `repo_docs` — `README.md`, `docs/HOW_IT_WORKS.md`, `docs/DETAILS.md`, `docs/INSTALL.md` and `docs/MODELS.md`.

This measures reuse within a live agent conversation. It does **not** test persistent KV-cache storage on HDD, reuse after a server restart, or cache durability across sessions/processes.

## Engine telemetry notes

The API's `engine_info` snapshot reports:

- `expert_slots=3227`, `experts=10496`, `expert_cache_mib=6356`.
- `pool_workers=25`.
- `conversation_cache_mib=6656`, `conversation_cache_slots=4`, `conversation_cache_min_free_mib=8192`.
- `reserve_mib=960`, `vram_free_mib=989`.

These are API-reported snapshot values, not peak memory measurements.

There is a telemetry inconsistency around drafting: `engine_info.drafting` is reported as `off`, but the 36 request records contain non-zero draft counters. The per-request counters total **1,588 drafts offered and 1,119 accepted (70.47%)**. Therefore, the summary field `drafting=off` should not be treated as proof that MTP/DMTP was inactive; the request counters and supplied launcher configuration both indicate drafting activity.

## Limitations

- Speed only: no correctness, reasoning-quality, coding, tool-use or needle-in-a-haystack evaluation was run.
- No concurrency test was run (`clients=0`); the server reports one parallel slot.
- No persistent KV-cache-on-disk or restart-persistence test was run.
- The benchmark collector's RAM reading was invalid and has been replaced with the known installed capacity; it is not a measured peak.
- Engine/GPU memory values are snapshots, not peaks. Post-suite GPU power/temperature values are not peak readings and are not an idle baseline.
- The expert-cache state was not explicitly reset or independently measured between requests.
- The explicit `quant` field, model revision, GGUF hashes, expert-profile hash/content, PolyStrata source commit and executable hash/build provenance are not recorded.
- Do not compare these numbers directly with the separate standardized `strata bench run` profile: the workload, sampling and reporting protocol differ.

## Privacy and publication notes

Absolute local paths have been replaced with generic placeholders throughout the README and JSON. Exact SSD/HDD model identifiers have been removed. No engine-log excerpt is included: the available log corresponds to a separate `polystrata.py benchmark` invocation, not this `strata_bench.py` run. It should not be attached as evidence for these measurements. No API keys, access tokens, passwords or credentials are included in this publication set.

## Files

- `README.md`: this human-readable report.
- `results.json`: raw per-request measurements and result metadata. **This file is intentionally unchanged by the correction pack; keep the version already present in the PR.**
- `launch-config.json`: sanitized launcher configuration as supplied; it does not claim to be process argv captured by the benchmark.

Benchmark implementation: [`terminal/tools/strata_bench.py` at `v0.2.20-poly.14`](https://github.com/simplexai-labs/PolyStrata/blob/v0.2.20-poly.14/terminal/tools/strata_bench.py).  
Community benchmark guidance: [`docs/COMMUNITY_BENCHMARKS.md`](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/COMMUNITY_BENCHMARKS.md).  
Separate standard protocol: [`docs/BENCHMARK_PROTOCOL.md`](https://github.com/simplexai-labs/PolyStrata/blob/v0.2.20-poly.14/docs/BENCHMARK_PROTOCOL.md).
