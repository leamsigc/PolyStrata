# Radeon 780M / 32 GB DDR5 UMA — Qwen4 35B-A3B IQ4_XS, 256K and PLE Direct

Measured locally on 2026-12-08 by [blazar-source](https://github.com/blazar-source). Results-only companion to [issue #590](https://github.com/simplexai-labs/PolyStrata/issues/590) and the [Hugging Face discussion](https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF/discussions/1). These are custom field measurements, not runs of the draft standard benchmark protocol.

## Hardware and software

- AMD Ryzen 7 255 (8 cores / 16 threads), Radeon 780M iGPU (gfx1103), shared 32 GB DDR5. BIOS 6 GiB VRAM reservation; Linux-visible RAM approximately 24 GiB, 18 GiB GTT limit, 4 GiB swap. NVMe SSD; no discrete GPU.
- Ubuntu 26.04.1 LTS, Linux 7.0.0-44-generic. Locally used boot parameters: `ttm.pages_limit=4718592 amdgpu.cwsr_enable=0`. These are observations, not universal recommendations.
- [PolyStrata v0.2.20-poly.12](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.12), release tag commit `461eeedf3863208539302fe731624cfc2dbfd16e`, bundled engine 0.1.66, source `12b1aa6eb62bc3af`, HIP iGPU Linux x64 build (gfx1103/gfx1150), ROCm 10.2.0a20260930, hipBLASLt 100500. [Runtime archive](https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20-poly.12/strata-poly-linux-x64-hip-igpu-12b1aa6eb62bc3af.tar.gz), SHA-256 `766f1009211c0184c19d2efc12f2460cde5925dac28179c68e72161f375522a7`.
- Active desktop; background load and file-cache state were not fully controlled. The owner reports concurrent DSH activity using a remote DeepSeek API during the long retrieval test; its memory impact was not separately measured. No power limits or clock measurements were recorded.

## Model and configuration

| File | Source and revision | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf | [bartowski](https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF/tree/e5f9144f581c49e996fcd679039991ca77d894e1) | 32227349376 | 487379b7dffdb9c6b802c392b6f59fb04398a4045a20750fcae8ad106b16ce4f |
| MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c) | 1578429920 | 7f8c0bb48b83d2cb25bc97d1106c6d751a8be588ef8dd4a109b18b15e86e33aa |

Full configuration, including all environment switches, is in [configuration.json](configuration.json). The engine flags were:

```text
--model <MODEL_GGUF> --draft-model <MTP_GGUF>
--max-context 262144 --kv q4_0 --threads 6
--vram-reserve-mib 3072 --ram-experts-mib 1024
--expert-swaps 0 --prompt-batch 512 --prompt-cache 2
--conversation-cache-mib 0 --window 4 --lookup 0
--defer-rank 4 --expert-profile <PROFILE_COPY> --ple-direct
```

For the baseline omit `--ple-direct`. Dynamic KV allocation, no `--kv-whole`, no BasinKV, no expert pruning or extra lossy expert quantization. Initial expert placement: 7,293 / 10,496 routed experts, reported 11.4 GiB in GPU memory (UMA, not dedicated physical VRAM). The same pre-trained synthetic-workload expert profile was copied before each run. Profile and exact synthetic fixtures are included; not a cold/untrained expert-profile comparison.

Sampling: temperature 0.7, top-p 0.95, top-k 40, min-p 0, seed 42, presence/frequency penalties 0, repetition penalty 1. CLI runs used the explicit sampling flags. API runs used the server defaults recorded in the configuration, with thinking disabled for retrieval. CLI process scope MemoryHigh=17G, MemoryMax=19G, MemorySwapMax=0, CPUWeight=50; server used MemoryHigh=18G and otherwise the same limits.

## Method and reproduction

Each CLI run loaded a fresh engine with the same model, draft, initial profile, input IDs and output limit for its context size. No prompt reuse in these CLI runs; no separate warm-up. Input fixtures are exact comma-separated token IDs for the pinned model's tokenizer, from synthetic code-like repeated structures, not real project code. They are compressed with gzip; [manifest](prompts/manifest.json) records uncompressed SHA-256. A fresh copy of the profile is needed for every run. Example (after extracting the token file):

```text
strata-poly <flags above> --tokens @heldout-32768.txt --max-new 192
  --temperature 0.7 --top-p 0.95 --top-k 40 --min-p 0 --seed 42
```

Use [reproduce_cli.py](reproduce_cli.py) to construct the equivalent command from the recorded configuration; it defaults to printing the command, and optionally runs it in a bounded user systemd scope. It is an adaptation for reproduction, not the original runner. Original measured rows and selected verbatim timing lines are in [results.json](results.json) and [logs/cli-timings.txt](logs/cli-timings.txt). The API retrieval fixture contains the exact text sent to the server. Use the same config with the local Terminal server (`--engine strata --config <server-config> --host 127.0.0.1 --offline`); request details are in [reproduce.md](reproduce.md).

Prompt and decode throughput are engine timings. CLI `inference_s` is calculated from input/prefill rate plus output/decode rate, excluding startup; it is not measured client latency. `load_s` is the separately logged load time. RAM/swap figures are minima of system-wide MemAvailable/SwapFree sampled approximately every 0.5 s for CLI and coding, 1 s for retrieval; GTT is a sampled system-wide peak, not process-exclusive VRAM. Disk counters refer to the model disk, not exclusive process I/O. TTFT and peak dedicated VRAM were not measured. JSON keys use tokens, seconds, tokens/s, KiB and bytes as indicated by their suffixes.

## Results: PLE Direct off versus on

| Actual input tokens | PLE Direct | Generated tokens per run | Runs | Prefill tok/s median (range) | Decode tok/s median (range) | Min available RAM (GiB) |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 8,192 | off | 384 | 1 | 307.4 | 28.72 | 4.80 |
| 8,192 | on | 384 | 1 | 336.2 | 25.58 | 4.72 |
| 32,768 | off | 192 | 3 | 325.8 (323.1–326.0) | 14.34 (14.25–19.35) | 3.66–4.22 |
| 32,768 | on | 192 | 2 | 327.8 (325.0–330.6) | 20.46 (20.45–20.47) | 3.57–3.75 |
| 131,072 | off | 128 | 1 | 253.5 | 14.48 | 2.90 |
| 131,072 | on | 128 | 1 | 258.9 | 15.26 | 2.89 |
| 261,888 | off | 128 | 1 | 193.9 | 9.64 | 2.81 |
| 261,888 | on | 128 | 1 | 191.5 | 12.73 | 2.61 |

All 11 CLI runs completed with their requested input and output lengths. TTFT not measured. The arithmetic mean at 32K was 15.98 tok/s off vs 20.46 on (+28.0%). At 261,888 input tokens, decode improved by 32.1% in a single run per arm; prefill was slightly slower, so total inference time did not improve in that pair. At 8K decode was 10.9% slower with PLE Direct. Different file-cache and desktop states remain confounders. The unusually high speculative acceptance on synthetic repeated prompts is not a general-workload claim.

## Coding check: fresh Codex CLI workspace

Codex CLI 0.160.1, local Responses API, one new Python JSONL log analyzer task. Exact [task](coding/TASK.md), [independent grader](coding/grade.py), generated solution and unit tests are included. The task was unchanged; no network or other project access was requested. Sampling settings were verified from six server traces.

- 281.5 s measured agent task elapsed time, excluding server startup. Six requests, 6,419 generated tokens, maximum prompt plus generated tokens 17,015.
- Token-weighted decode 27.11 tok/s; maximum per-request decode 27.7; token-weighted prefill 253.35 tok/s for newly read tokens; MTP acceptance 88.3%.
- Independent checks **8/8**, model-written unit tests **20/20**; README present. [Timing lines](logs/coding-timings.txt), [grader output](logs/independent-grade.txt), [unit tests](logs/unit-tests.txt).
- Minimum available RAM 4.24 GiB. One task, not a general coding benchmark or evidence that other configurations have identical quality.

## Long-context retrieval and memory gate

A separate API request, with three synthetic identifiers planted near 5%, 50%, 95% of the 250,000-token source archive, produced the exact three expected values in JSON. Actual API input 250,149 tokens (250,126 before API wrapping); 44 output tokens; 1,290.1 s client request elapsed; engine prefill 194.6 tok/s and decode 10.0 tok/s; MTP 32/33. Finish reason stop; no GPU reset or OOM in the recorded kernel check.

**Retrieval correctness PASS (3/3); overall memory acceptance FAIL.** The minimum available RAM was 1,437,240 KiB (1.37 GiB), below our preselected 2 GiB floor, and swap free fell to 8 KiB. Concurrent DSH use with DeepSeek API was reported by the owner; a repeat with that workload closed was not performed. The successful CLI 261,888 + 128 test retained 2.61 GiB. These are separate workloads, so do not equate their memory behavior.

Our local operational decision was conditional acceptance: normal coding use is functional, but close unnecessary apps before near-full-window jobs and monitor memory. This is not a claim of unconditional stability or full 256K retrieval quality. Vision, other quantizations, and standardized benchmark protocol were not tested in this report.

Thanks to the PolyStrata maintainers for the portable HIP iGPU runtime and PLE Direct support.
