# Dual RTX 2060 draft-cache boost A/B on poly.14 with P1.2 telemetry

Measured on 2026-12-13. This community benchmark compares draft-cache boost 1.0 and 4.0 on the same custom Windows CUDA build of PolyStrata. Boost 4.0 increased median paired decode throughput by 4.96%, with individual changes from +0.17% to +7.37% over three pairs.

## Hardware and build

- Two RTX 2060 6 GiB cards (SM75) under WDDM. GPU 0 was on PCIe 3.0 x16 and GPU 1 on PCIe 3.0 x4, with observed H2D bandwidth of about 12.3 and 3.1 GB/s respectively. The host used a Core i7-8700K and 48 GiB of installed RAM.
- Windows 11 Pro build 22631, NVIDIA driver 621.47, CUDA 13.0.88, MSVC 14.44.35207, Release build targeting `sm_75`. Storage type, GPU power limits and complete background load records were unavailable.
- Upstream base was [`v0.2.20-poly.14`](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.14) at `88dcc0ab182b7d8c4f74eea74d8712d57bbb4d9d`. The custom build used local commit `46f5583428f1134fa517ed8daed9fb37ca5827f1` with opt-in P1.2 per-stage and per-phase expert telemetry enabled in both arms. The [source diff](p1.2-source.diff) applies to the upstream base. The build flags and binary and diff SHA-256 values are in [configuration.json](configuration.json).

## Configuration and workload

- Swift Qwen4-35B-A3B UD-IQ4_XS, `Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf` and `Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf`. The source model revision is unverified.
- Both arms used whole Q8_0 KV, a configured 131,072-token context, `--layer-split 25` (25/15 trunk split), physical VRAM accounting, a requested 256 MiB VRAM reserve, and MTP window 4. The control used the implicit boost 1.0. The other arm added `--draft-cache-boost 4.0`.
- Each arm started a fresh server with the same locked expert-profile seed and zero prior requests. The seed hash is recorded in the configuration. The exact expert profile is private, which limits replication of startup cache residency and speed. The [startup log excerpts](startup-excerpts.txt) record per-GPU trunk residency at each start.
- Each arm streamed one [synthetic retrieval request](workload.json) with thinking off, temperature 0, and a 256-token output cap. Every arm processed 3,072 fresh input tokens, reused zero prompt tokens, and reached the cap. Execution order was control first in pairs 1 and 3, boost first in pair 2. Engine throughput excludes model loading. TTFT is client time to the first nonempty SSE content delta. The [per-request results](results.json) include original API timing fields and client wall times.

## Results

Each cell with an arrow shows control then boost, independent of execution order.

| Pair | Execution order | Prefill (tok/s) | Decode (tok/s) | Decode change | TTFT (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 1.0 then 4.0 | 409.0 → 413.9 | 55.6 → 59.7 | +7.37% | 7,532 → 7,422 |
| 2 | 4.0 then 1.0 | 410.5 → 419.6 | 59.4 → 59.5 | +0.17% | 7,500 → 7,343 |
| 3 | 1.0 then 4.0 | 407.8 → 407.6 | 56.4 → 59.2 | +4.96% | 7,562 → 7,563 |

Across the three pairs, the median prefill change was +1.20% and the median TTFT change was −1.46%. The layer-40 MTP expert-cache hit rate rose from 0% to 57.19–57.86%, while the measured MTP phase duration fell by 13.73–23.74%. All six requests completed with 15/15 requested fields matched, the exact sum 105065, and zero request-accounting deltas. The captures recorded no OOM or CUDA errors.

## Limits

These results cover one non-thinking workload at about 3K input tokens, one hardware topology, and three pairs. The 131,072-token context is a capacity setting. Full-window recall, peak inference memory, and performance on the official release binary were unmeasured. In pair 2, both arms had 78 estimated verify steps and identical accepted-draft counts, with only a +0.17% decode change. The larger changes in the other pairs include differences in speculative work. The three paired results describe the observed range and do not establish statistical significance.
