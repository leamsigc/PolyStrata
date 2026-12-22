# Recomputed benchmark tables

## Quick suite

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 44.4 (40.9-50.3) | 0.84 (0.80-0.88) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 258.1 (257.8-259.1) | not measured | 15.59 (15.53-15.62) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 293.1 (292.5-293.3) | not measured | 54.82 (54.81-54.91) |
| agent session, follow-up turns | 14925 (14924-14936) at the last turn | see details | up to 64 | 3 | see details | 46.6 (43.1-52.6) | 15.47 (9.11-16.73) |

## Agent cache

Follow-up cache hit by session: 69.05 (69.04-69.06)%. Earlier tokens read again: 5 (5-5) per session. New tokens read: 14142 (14142-14143) per session. First-turn TTFT: 2.69 (2.67-2.75) s.

| Turn (session 1) | Prompt tokens | Reused | Read | Prompt tok/s | TTFT (s) | Decode tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 546 | 0 | 546 | 200.4 | 2.754 | 51.6 |
| 1 | 4055 | 559 | 3496 | 209.4 | 16.728 | 43.1 |
| 2 | 5717 | 4118 | 1599 | 175.1 | 9.198 | 44.3 |
| 3 | 9086 | 5780 | 3306 | 202.4 | 16.354 | 48.0 |
| 4 | 11935 | 9136 | 2799 | 193.3 | 14.5 | 43.4 |
| 5 | 14924 | 11976 | 2948 | 190.7 | 15.488 | 43.4 |

## Concurrent clients

| Clients | Rounds | Total tok/s median and range | TTFT p50 (s) | TTFT p95 (s) | Latency p50 (s) | Latency p95 (s) | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 3 | 33.41 (31.70-34.04) | 2.779 | 4.993 | 5.853 | 7.972 | 0 |

## CLI benchmark

| Run | Prompt label | Actual prompt tokens | Reused | Generated | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | MTP accepted/offered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | short | 33 | 0 | 256 | 41.8 | 45.5 | 0.794 | 126/165 |
| 1 | long-2000 | 2959 | 0 | 256 | 212.4 | 43.2 | 13.948 | 122/154 |
| 1 | long-8000 | 10326 | 2048 | 241 | 230.5 | 45.5 | 35.989 | 116/148 |
| 2 | short | 33 | 0 | 256 | 43.0 | 46.0 | 0.791 | 126/161 |
| 2 | long-2000 | 2959 | 2958 | 256 | 9.9 | 42.4 | 0.139 | 119/157 |
| 2 | long-8000 | 10326 | 10325 | 235 | 8.1 | 46.0 | 0.158 | 113/140 |
| 3 | short | 33 | 0 | 256 | 45.9 | 45.9 | 0.734 | 123/157 |
| 3 | long-2000 | 2959 | 2958 | 256 | 10.1 | 44.4 | 0.173 | 130/159 |
| 3 | long-8000 | 10326 | 10325 | 255 | 8.2 | 45.5 | 0.148 | 123/155 |

Prompt labels are estimates. Reuse comes from the matching engine request. The first long-8000 request reused a prefix.

## Dedicated 32K needle run

| Nominal length | Depth (%) | Tool result | Actual prompt tokens | Elapsed (s) | Expected | Observed | Exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32k | 10 | FOUND | 28044 | 117.4 | meadow-copper-504 | meadow-copper-504 | yes |
| 32k | 50 | FOUND | 28044 | 118.2 | falcon-quartz-940 | falcon-quartz-940 | yes |
| 32k | 90 | FOUND | 28045 | 68.6 | willow-cobalt-696 | willow-cobalt-696 | yes |

## Needle ladder

| Nominal length | Depth (%) | Tool result | Actual prompt tokens | Elapsed (s) | Expected | Observed | Exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8k | 10 | FOUND | 7325 | 33.0 | meadow-copper-504 | meadow-copper-504 | yes |
| 8k | 50 | FOUND | 7325 | 33.1 | falcon-quartz-940 | falcon-quartz-940 | yes |
| 8k | 90 | FOUND | 7326 | 25.1 | willow-cobalt-696 | willow-cobalt-696 | yes |
| 16k | 10 | FOUND | 14378 | 61.3 | falcon-saffron-138 | falcon-saffron-138 | yes |
| 16k | 50 | FOUND | 14376 | 37.0 | quartz-tundra-528 | quartz-tundra-528 | yes |
| 16k | 90 | FOUND | 14376 | 36.9 | quartz-glacier-192 | quartz-glacier-192 | yes |
| 32k | 10 | FOUND | 28044 | 109.6 | tundra-falcon-946 | tundra-falcon-946 | yes |
| 32k | 50 | FOUND | 28044 | 68.7 | willow-glacier-745 | willow-glacier-745 | yes |
| 32k | 90 | FOUND | 28045 | 68.3 | falcon-juniper-150 | falcon-juniper-150 | yes |

The tool skipped 48K and 60K before sending requests.

## Memory and drafting

| Measurement | Value |
| --- | --- |
| Routed experts in VRAM at load | 545/10496 (1086 MiB) |
| Reported expert-cache shrink targets | 515, 311, 533, 501 |
| Dedicated GPU peak | 6617 MiB (6.46 GiB) |
| Shared GPU peak | 2331 MiB (2.28 GiB) |
| Host RAM peak from free-memory samples | 46.95 GiB |
| Engine-wide embedded MTP acceptance | 2483/3287 (75.5%) |

GPU peaks are sampled independently. For the RAM receipt, the rounded 255.6 GiB installed total reproduces SUMMARY.csv in decimal GB. The table uses the total in bytes from metrics and reports GiB.
