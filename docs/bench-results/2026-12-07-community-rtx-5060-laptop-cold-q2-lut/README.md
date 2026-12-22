# Community benchmark on NVIDIA GeForce RTX 5060 Laptop 8 GB

Measured on 2026-12-07 by @1iuTL. A controlled A/B of the cold-expert 2-bit T-MAC LUT tier
(`--cold-q2-lut`) on `strata-poly`, running Qwen4-35B-A3B UD-IQ4_XS. Same machine, same model, same flags;
the only difference between the arms is that switch. Two memory configurations are reported, because the
size of the effect depends on how much host RAM the cold experts are allowed to occupy.

Main limitation: one machine, five measured warm runs per point plus one discarded warm-up, no repeats of
the cold points, and run-to-run spread on this laptop is wide (ranges below).

## Hardware and software

- NVIDIA GeForce RTX 5060 Laptop GPU, 8,151 MiB, `sm_120`, driver 621.47. Intel Core Ultra 7 255HX,
  20 threads. 32 GB RAM. Model shards on an NVMe drive.
- Windows 11; CUDA 13.0 runtime.
- PolyStrata v0.2.20 release package; engine `strata-poly` 0.1.66, `BUILD.json` source
  `da0e075dee237a14`, archs `[75, 80, 86, 89, 120]`. Ready-made Windows x64 CUDA 13 build.
- No other GPU workload, no browser. AC power, Windows "Balanced" plan. One engine loaded at a time.

## Model and configuration

- `unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ4_XS, 2 shards; shard 2 is the IQ4_NL PLE table (10.73 GiB).
- Context 131,072. KV `q4_0`. 13 CPU threads for the experts. Embedded MTP draft (`blk.40`), engine
  default. Expert cache at the engine default: 1,695 of 10,496 routed experts in VRAM (2.7 GiB).
- Sampling: `temperature=0`, `reasoning_effort=off`. Output cap 128 tokens.

```text
strata-poly --serve --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --max-context 131072 --expert-profile qwen4.profile --kv q4_0 --threads 13
  # arm B adds: --cold-q2-lut
  # the capped experiment adds to both arms: --ram-experts-mib 2048
```

## Method

- Two prompt depths, built from a repeated Chinese filler paragraph and sent through
  `/v1/chat/completions`: 7,344 and 29,326 actual prompt tokens.
- **Cold** = first request of that prompt after load (no prompt-cache reuse); single run by construction.
  **Warm** = the same prompt again: one discarded warm-up request, then **five measured requests**.
  Medians and ranges below are over those five measured warm runs.
- Timing is the engine's own `strata serve:` line, so prompt throughput, decode throughput and TTFT exclude
  network and client overhead. TTFT is the engine prompt-read time: about 10–23 s cold, near zero warm
  (prompt-cache hit).
- Memory is the `strata-poly` process working set, one reading after load and one after the last request.
- Per-run engine lines: [`raw-runs.json`](raw-runs.json) (default mapping) and
  [`raw-runs-capped.json`](raw-runs-capped.json) (`--ram-experts-mib 2048`). Field meanings and units are
  documented in [`results.json`](results.json).

## Results

### A. Default mapping (both arms map every expert)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens (median) | Runs | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT s median (range) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| no LUT, 8K, cold | 7,344 | 0 | 83 | 1 | 711.3 (1 run) | 18.1 (1 run) | 10.3 |
| no LUT, 8K, warm | 7,344 | 7,343 | 46 | 5 | n/a (cache hit) | 49.9 (45.4–56.3) | 0.03 |
| no LUT, 32K, cold | 29,326 | 6,144 | 124 | 1 | 1,038.1 (1 run) | 29.1 (1 run) | 22.3 |
| no LUT, 32K, warm | 29,326 | 29,325 | 46 | 5 | n/a (cache hit) | 49.7 (47.1–54.1) | 0.02 |
| `--cold-q2-lut`, 8K, cold | 7,344 | 0 | 93 | 1 | 358.9 (1 run) | 15.2 (1 run) | 20.5 |
| `--cold-q2-lut`, 8K, warm | 7,344 | 7,343 | 42 | 5 | n/a (cache hit) | 65.8 (57.6–70.0) | 0.04 |
| `--cold-q2-lut`, 32K, cold | 29,326 | 6,144 | 64 | 1 | 997.2 (1 run) | 34.2 (1 run) | 23.2 |
| `--cold-q2-lut`, 32K, warm | 29,326 | 29,325 | 89 | 5 | n/a (cache hit) | 65.7 (60.6–67.7) | 0.03 |

Warm decode, median against median: **1.32× at 8K and 1.32× at 32K**.

### B. Capped window: `--ram-experts-mib 2048` on both arms

This is the window a 16 GB machine would need. Same prompts, same engine, only that flag set on both arms.

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens (median) | Runs | Prompt tok/s median (range) | Decode tok/s median (range) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| no LUT, 8K, cold | 7,344 | 0 | 81 | 1 | 600.5 (1 run) | 12.1 (1 run) |
| no LUT, 8K, warm | 7,344 | 7,343 | 41 | 5 | n/a (cache hit) | 39.4 (37.8–42.1) |
| no LUT, 32K, cold | 29,326 | 6,144 | 79 | 1 | 1,003.4 (1 run) | 15.2 (1 run) |
| no LUT, 32K, warm | 29,326 | 29,325 | 90 | 5 | n/a (cache hit) | 27.9 (23.9–31.7) |
| `--cold-q2-lut`, 8K, cold | 7,344 | 0 | 113 | 1 | 536.6 (1 run) | 20.8 (1 run) |
| `--cold-q2-lut`, 8K, warm | 7,344 | 7,343 | 90 | 5 | n/a (cache hit) | 79.4 (74.0–81.1) |
| `--cold-q2-lut`, 32K, cold | 29,326 | 6,144 | 76 | 1 | 932.8 (1 run) | 29.8 (1 run) |
| `--cold-q2-lut`, 32K, warm | 29,326 | 29,325 | 75 | 5 | n/a (cache hit) | 70.5 (61.9–73.0) |

Warm decode, median against median: **2.02× at 8K and 2.53× at 32K**.

Read together: on a 32 GB box where every expert is already mapped, the page cache does most of the work
and the LUT is worth ~1.3×; once the resident window is capped, the paged arm loses the fast experts and
the LUT holds its speed — that is where the 2×–2.5× comes from.

### Memory and load

| Metric | no LUT | `--cold-q2-lut` |
|---|---:|---:|
| Cold experts that must be resident | 14.08 GiB | **8.06 GiB** (42.8% saved) |
| Engine load time | 10.7–10.9 s | 34.1–43.1 s (27.2–33.0 s of it the requantise) |
| Process working set after load | 13.2–13.8 GB | 19.37 GB |
| Process working set after the last request | 14.3–18.2 GB | 21.5–22.0 GB |

The requantise line, verbatim:

```text
strata-poly: cold T-MAC LUT (q2, avx2): repacked 8801 cold experts in 27.16 s (14.08 GiB -> 8.06 GiB, 42.8% RAM saved)
```

## Correctness and limitations

**Quality check.** 140 deterministic items per run, `temperature=0`, `reasoning_effort=off`, five fresh
engine loads per arm: no LUT `127, 129, 126, 133, 129` (mean 128.8/140 = 92.0%, σ 2.40); `--cold-q2-lut`
`129, 127, 125, 132, 130` (mean 128.6/140 = 91.9%, σ 2.42). Arithmetic alone, 100 items: `88, 90, 88, 94, 90`
vs `90, 88, 86, 93, 91`. Code, 20 tasks graded by executing the returned function: 19/20 in all ten runs.
JSON, 20 tasks graded by `json.loads` plus a predicate: 19–20/20 in all runs. Items come from a fixed seed
(20261207) with answer keys computed in Python.

**Limitations.**

- Short, single-turn, deterministic tasks only. They bound the format and arithmetic cost of the 2-bit
  path; they say nothing about long-form reasoning, multi-turn agent work, or retrieval-heavy tasks.
- Cold points are single runs and their prompt throughput swings a lot with page-cache state (the LUT arm's
  8K cold prefill read 358.9 tok/s here against 528–544 tok/s in earlier runs); the warm medians are the
  numbers to compare.
- Five warm runs still leave visible spread (8K no-LUT 45.4–56.3, capped 8K LUT 74.0–81.1). The ratios are
  medians of five, not confidence-bounded estimates.
- One machine, one driver, one engine build.
- Not tested: `STRATA_TMAC_Q2_MODE` other than the default `g32_sym`, the lossless `--cold-lut` repack, and
  the same tier on `block_nvfp4` experts.

Earlier discussion with the raw conversation:
[#565](https://github.com/simplexai-labs/PolyStrata/discussions/565), issue
[#566](https://github.com/simplexai-labs/PolyStrata/issues/566).
