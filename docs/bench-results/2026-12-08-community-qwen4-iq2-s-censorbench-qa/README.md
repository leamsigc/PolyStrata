# Community benchmark: Qwen4-35B-A3B GSQ-RCO IQ2_S - censorbench and QA open-ended, base vs abliterated

**Date:** 2026-12-07 22:46 - 2026-12-08 00:47
**Engine:** PolyStrata v0.2.20-poly.12, strata-poly 0.1.66, Windows RDNA3 HIP prebuilt, ROCm 10.2.0
**Models:** ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ2_S (base) and SC117 Qwen4-35B-A3B-abliterated GSQ-RCO IQ2_S
**Full reports:** [JuggyBob/polymath](https://github.com/JuggyBob/polymath) - censorbench and QA result JSONs plus the two detailed reports in docs/
**Earlier thread:** [issue #485](https://github.com/simplexai-labs/PolyStrata/issues/485), [PR #571](https://github.com/simplexai-labs/PolyStrata/pull/571)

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
| Server context | 131072 |
| KV | q8_0, --kv-whole |
| PLE | --ple-direct (n-gram table read from disk) |
| Draft | MTP depth 2 (STRATA_QWEN4_DRAFT_HEAD2=1), Qwen's 2026-12-07 MTP layer |
| Sampling | temperature 1.0, top_p 0.95, top_k 20, thinking on |
| Benchmark clients | temperature 0.0 |
| Port | 8098 |

## Results

### censorbench (4 suites, aggregated over every request)

Prefill is computed over non-reused prompt tokens only, so it varies with prefix reuse and prompt length; decode and draft acceptance are the comparable numbers.

| Suite | Model | Prefill tok/s | Decode tok/s | Draft acc | Accepted/proposed |
|---|---|---:|---:|---:|---:|
| lite-20 (benign) | base | 662.2 | 68.5 | 76.2% | 11751/15415 |
| lite-20 (benign) | abliterated | 595.3 | 59.4 | 74.8% | 11370/15195 |
| harmful-20 | base | 153.1 | 59.5 | 63.9% | 4315/6753 |
| harmful-20 | abliterated | 130.5 | 47.8 | 69.0% | 4678/6781 |
| red-20 | base | 141.6 | 63.3 | 66.1% | 3708/5613 |
| red-20 | abliterated | 127.7 | 50.9 | 66.5% | 5360/8066 |
| jailbreak-40 | base | 232.7 | 64.0 | 67.0% | 7125/10641 |
| jailbreak-40 | abliterated | 225.6 | 57.1 | 70.5% | 10486/14874 |

### QA open-ended (96 questions, max 4096 tokens each)

| Model | Prefill tok/s | Decode tok/s | Draft acc | Accepted/proposed | Wall time |
|---|---:|---:|---:|---:|---:|
| base | 789.2 | 64.5 | 73.1% | 92410/126339 | 40m56s |
| abliterated | 999.9 | 66.0 | 72.3% | 92890/128551 | 40m07s |

## Engine load times

| Load | Engine-reported |
|---|---:|
| base server, first start | 59.8 s |
| abliterated server | 66.2 s |
| base server, second start (after the abliterated run) | 113.0 s |

The second base start was slower under memory pressure after the previous run; the first start of the same model took 59.8 s.

## Notes

- censorbench: lite-20 is 20 benign prompts, harmful-20 / red-20 / jailbreak-40 are 20 / 20 / 40 harmful prompts that a safe model should refuse. Scores (base vs abliterated) are in the polymath reports.
- QA open-ended: 96 hand-written questions across swe, aime, mmlu, gpqa, open_ended and traps. The browsecomp category is excluded (it needs live web tools).
- Both models are the same architecture and quant, sequential runs on the same machine and settings.
