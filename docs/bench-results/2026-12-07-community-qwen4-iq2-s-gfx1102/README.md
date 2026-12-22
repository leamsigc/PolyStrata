# Community benchmark: Qwen4-35B-A3B GSQ-RCO IQ2_S on RX 7600 XT 16 GB (gfx1102)

**Date:** 2026-12-07
**Engine:** PolyStrata v0.2.20-poly.12, strata-poly 0.1.66, Windows RDNA3 HIP prebuilt, ROCm 10.2.0
**Model:** ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ2_S (12.47 GB) + shared IQ4_NL n-gram table as shard 2
**Full reports:** [JuggyBob/polymath PR #6](https://github.com/JuggyBob/polymath/pull/6)
**Earlier thread:** [issue #485](https://github.com/simplexai-labs/PolyStrata/issues/485)

## Hardware

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 7600 XT, 16 GB, gfx1102 / RDNA3 |
| CPU | AMD Ryzen 5 7600X, 6C/12T |
| RAM | 31.1 GB |
| OS | Windows 11 |

## Settings

| Item | Value |
|---|---|
| Server context | 131072 for the standard prompts, 262144 and 524288 for the long-context points |
| KV | q8_0, --kv-whole |
| PLE | --ple-direct (n-gram table read from disk) |
| Draft | 2-bit MTP draft head (STRATA_QWEN4_DRAFT_HEAD2=1); MTP file patched to Qwen's 2026-12-07 version |
| Sampling | temperature 1.0, top_p 0.95, top_k 20, thinking high |
| Port | 8098 |

## Results

### Standard prompts (128K server, 16 generated tokens)

| Actual prompt | Prefill tok/s | Decode tok/s | Draft acc |
|---:|---:|---:|---:|
| 43 | 79.6 | 52.7 | 5/10 |
| 138 | 455.1 | 68.1 | 8/11 |
| 841 | 1,069.7 | 66.8 | 6/8 |
| 3,235 | 1,119.0 | 65.6 | 6/7 |

### Long context (16 generated tokens)

| Server context | Prompt total | Prefill tok/s | Decode tok/s | Draft acc | Engine private RAM |
|---:|---:|---:|---:|---:|---:|
| 131,072 | 133,024 | 805.3 | 49.2 | 70% | ~4.8 GB |
| 262,144 | 237,524 | 531.9 | 41.0 | 71% | 6.78 GB |
| 524,288 | 464,689 | 411.6 | 31.5 | 45.5% | 6.38 GB |

Engine startup was 38-67 s across these points. At 512K the log shows VRAM pressure (dxgi=14194/14782 MiB, arena=4231 MiB), so most experts are handed off from RAM.

### MTP draft depth (patched MTP, 16 generated tokens)

| Depth | 138: decode / acc | 841: decode / acc | 3235: decode / acc |
|---|---:|---:|---:|
| 2 | 57.2 / 88% | 44.6 / 44% | 50.5 / 86% |
| 3 | 45.2 / 60% | 55.4 / 67% | 46.2 / 56% |
| 4 | 46.1 / 67% | 34.1 / 18% | 40.2 / 33% |

Depth 2 is the best setting on this card.

### Repair fixture v6 at 128K

Python 108/108, C++ 64/64, JS 42/73, Rust 24/38 (1800 s timeout). Full comparison with the Qwen3.6 baselines in the polymath report.

## Context

For reference, llama.cpp b13042 on the same file read a 2.4K prompt at 1,206 tok/s and decoded at 47.6 tok/s; Strata 0.1.74 with a Unsloth UD-IQ3_XXS read 3.2K at ~1,003 tok/s and decoded at ~63 tok/s.

## Caveats

- Single runs, no medians.
- Synthetic repeated-text prompts.
- gfx1102 is unvalidated for Qwen4 by this project.
- The MTP patch and --ple-direct are opt-in features measured on CUDA by their authors.
