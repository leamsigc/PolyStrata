#### Report-template Results table (B: strata_bench.py, results.json)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 100.3 (78.1-111.8) | 0.78 (0.69-0.83) |
| Qwen3.6-35B-A3B UD-Q4_K_M, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1080.8 (994.7-1228.1) | not measured | 3.82 (3.76-4.56) |
| Qwen3.6-35B-A3B UD-Q4_K_M, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1158.4 (1123.2-1165.3) | not measured | 14.64 (14.35-14.83) |
| Qwen3.6-35B-A3B UD-Q4_K_M, agent session, follow-up turns | 14969 (14969-14969) at the last turn | 11968 (11968-11969) at the last turn | up to 64 | 3 | 785.5 (671.9-919.5) | 89.7 (76.2-105.2) | 4.17 (2.66-4.99) |
| Groot 19B-A3B Q4_K_M, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 88.1 (76.0-124.8) | 0.84 (0.82-0.87) |
| Groot 19B-A3B Q4_K_M, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1754.5 (1386.7-1770.4) | not measured | 3.02 (2.97-3.13) |
| Groot 19B-A3B Q4_K_M, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1286.8 (1281.9-1301.3) | not measured | 13.24 (13.19-13.26) |
| Groot 19B-A3B Q4_K_M, agent session, follow-up turns | 15006 (14988-15008) at the last turn | 12008 (11991-12009) at the last turn | up to 64 | 3 | 1116.5 (916.0-1272.0) | 89.7 (72.8-93.6) | 3.50 (2.01-4.01) |
| Inkling 2 Mini UD-Q4_K_XL, short chat | 44 (43-50) | 0 | 100 (100-100) | 9 | not measured | 45.1 (41.0-45.8) | 1.12 (1.03-1.55) |
| Inkling 2 Mini UD-Q4_K_XL, 4K prompt, fresh | 4075 (4075-4075) | 0 (0-0) | 24 (24-24) | 3 | 580.4 (507.9-600.7) | not measured | 7.08 (6.83-8.08) |
| Inkling 2 Mini UD-Q4_K_XL, 16K prompt, fresh | 16128 (16128-16128) | 0 (0-0) | 24 (24-24) | 3 | 561.9 (548.0-567.6) | not measured | 28.76 (28.46-29.48) |
| Inkling 2 Mini UD-Q4_K_XL, agent session, follow-up turns | 15746 (15742-15775) at the last turn | 12601 (12597-12629) at the last turn | up to 64 | 3 | 429.6 (400.2-472.3) | 43.1 (40.8-45.4) | 7.66 (4.07-8.50) |
| Qwen4-35B-A3B UD-Q4_K_XL, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 70.4 (59.3-91.6) | 0.94 (0.82-1.22) |
| Qwen4-35B-A3B UD-Q4_K_XL, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 948.4 (930.2-1036.5) | not measured | 4.45 (4.39-4.77) |
| Qwen4-35B-A3B UD-Q4_K_XL, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1278.2 (1269.7-1314.1) | not measured | 13.17 (13.13-13.18) |
| Qwen4-35B-A3B UD-Q4_K_XL, agent session, follow-up turns | 14925 (14914-14926) at the last turn | 11977 (11966-11978) at the last turn | up to 64 | 3 | 783.5 (637.1-828.5) | 74.5 (61.6-78.7) | 4.38 (3.00-5.54) |

#### Headline (medians; A = 3 fresh loads per prompt, B = strata_bench)

| Model | Experts in VRAM (load 1) | Short-prompt decode | ~31K prefill | ~31K decode | B chat decode | B 4K prefill | B 16K prefill | B 2-client total | MTP kept (A) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B UD-Q4_K_M | 4,214 of 10,496 | 98.3 | 884 | 72.8 | 100.3 | 1,081 | 1,158 | 54.8 | 84% |
| Groot 19B-A3B Q4_K_M | 4,312 of 5,248 | 98.7 | 967 | 82.2 | 88.1 | 1,754 | 1,287 | 52.3 | 76% |
| Inkling 2 Mini UD-Q4_K_XL | 1,697 of 3,072 | 45.0 | 487 | 37.6 | 45.1 | 580 | 562 | 33.2 | drafting off |
| Qwen4-35B-A3B UD-Q4_K_XL | 3,509 of 10,496 | 63.6 | 1,264 | 68.0 | 70.4 | 948 | 1,278 | 45.3 | 78% |

#### A detail: polystrata.py benchmark, median (min–max) of 3 fresh loads; the short prompt is pooled over all 6 loads

| Model | Prompt, tokens | Prefill, tok/s | Decode, tok/s | TTFT, s | Peak card VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B UD-Q4_K_M | 21 | 93.7 (23.5–97.4) | 98.3 (69.8–99.9) | 0.23 (0.22–0.90) | 11.58 GiB |
| Qwen3.6-35B-A3B UD-Q4_K_M | 2,947 | 1,070.5 (1,050.3–1,077.3) | 90.8 (84.2–100.1) | 3.42 (3.12–3.43) | 11.83 GiB |
| Qwen3.6-35B-A3B UD-Q4_K_M | 10,314 | 1,119.4 (1,065.7–1,119.5) | 96.0 (94.6–97.2) | 8.08 (7.92–8.20) | 11.83 GiB |
| Qwen3.6-35B-A3B UD-Q4_K_M | 31,757 | 883.9 (877.9–885.2) | 72.8 (72.4–74.7) | 36.59 (36.56–36.84) | 11.83 GiB |
| Groot 19B-A3B Q4_K_M | 21 | 103.8 (89.4–114.1) | 98.7 (88.8–102.2) | 0.21 (0.19–0.24) | 11.56 GiB |
| Groot 19B-A3B Q4_K_M | 2,947 | 1,824.9 (1,620.9–1,846.8) | 112.0 (110.4–112.7) | 2.38 (2.38–2.44) | 11.81 GiB |
| Groot 19B-A3B Q4_K_M | 10,314 | 1,341.0 (1,244.2–1,366.7) | 98.6 (96.6–111.6) | 6.92 (6.78–7.32) | 11.81 GiB |
| Groot 19B-A3B Q4_K_M | 31,757 | 966.9 (965.3–968.2) | 82.2 (81.1–84.9) | 33.60 (33.56–33.66) | 11.81 GiB |
| Inkling 2 Mini UD-Q4_K_XL | 25 | 39.5 (8.4–40.5) | 45.0 (38.6–45.2) | 0.72 (0.69–3.12) | 11.58 GiB |
| Inkling 2 Mini UD-Q4_K_XL | 2,757 | 556.0 (548.4–560.9) | 43.0 (42.9–43.2) | 5.39 (5.33–5.43) | 11.80 GiB |
| Inkling 2 Mini UD-Q4_K_XL | 10,487 | 532.2 (523.6–533.7) | 41.7 (41.6–41.7) | 15.96 (15.92–16.23) | 11.80 GiB |
| Inkling 2 Mini UD-Q4_K_XL | 30,727 | 486.7 (486.6–487.8) | 37.6 (37.6–37.7) | 63.54 (63.42–63.56) | 11.80 GiB |
| Qwen4-35B-A3B UD-Q4_K_XL | 33 | 78.0 (3.6–82.6) | 63.6 (20.4–67.3) | 0.43 (0.40–9.15) | 11.57 GiB |
| Qwen4-35B-A3B UD-Q4_K_XL | 2,959 | 874.3 (599.8–883.5) | 69.7 (60.6–71.4) | 3.85 (3.83–5.32) | 11.80 GiB |
| Qwen4-35B-A3B UD-Q4_K_XL | 10,326 | 1,054.6 (1,046.2–1,100.2) | 72.2 (71.1–72.9) | 8.38 (8.17–8.49) | 11.80 GiB |
| Qwen4-35B-A3B UD-Q4_K_XL | 31,769 | 1,263.7 (1,243.8–1,273.3) | 68.0 (64.5–68.5) | 26.16 (25.55–26.20) | 11.81 GiB |

#### poly.12 against poly.13 (strata_bench.py, one fresh load per version per pair, same expert-profile snapshot)

Per-load medians as the tool reports them, in tok/s; the change is poly.13's median over poly.12's. The last column is
the single UNOFFICIAL poly.13 load on the older Qwen4 shard 1 file, against poly.13 on the pinned file.

| Model | Metric | Pairs | poly.12 per load | poly.13 per load | poly.12 median | poly.13 median | Change | poly.13, older Qwen4 file (unofficial) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M | chat decode | 1 | 99.8 | 98.7 | 99.8 | 98.7 | -1.1% | — |
| Qwen3.6-35B-A3B UD-Q4_K_M | agent decode | 1 | 94.0 | 96.1 | 94.0 | 96.1 | +2.2% | — |
| Qwen3.6-35B-A3B UD-Q4_K_M | 2-client total | 1 | 61.2 | 60.4 | 61.2 | 60.4 | -1.2% | — |
| Qwen3.6-35B-A3B UD-Q4_K_M | 4K prefill | 1 | 1201.7 | 1222.7 | 1201.7 | 1222.7 | +1.7% | — |
| Qwen3.6-35B-A3B UD-Q4_K_M | 16K prefill | 1 | 1160.8 | 1184.7 | 1160.8 | 1184.7 | +2.1% | — |
| Groot 19B-A3B Q4_K_M | chat decode | 1 | 89.1 | 88.2 | 89.1 | 88.2 | -1.0% | — |
| Groot 19B-A3B Q4_K_M | agent decode | 1 | 88.6 | 88.6 | 88.6 | 88.6 | +0.0% | — |
| Groot 19B-A3B Q4_K_M | 2-client total | 1 | 52.0 | 51.2 | 52.0 | 51.2 | -1.4% | — |
| Groot 19B-A3B Q4_K_M | 4K prefill | 1 | 1673.3 | 1735.9 | 1673.3 | 1735.9 | +3.7% | — |
| Groot 19B-A3B Q4_K_M | 16K prefill | 1 | 1263.5 | 1287.3 | 1263.5 | 1287.3 | +1.9% | — |
| Inkling 2 Mini UD-Q4_K_XL | chat decode | 1 | 46.1 | 45.7 | 46.1 | 45.7 | -0.9% | — |
| Inkling 2 Mini UD-Q4_K_XL | agent decode | 1 | 44.3 | 43.9 | 44.3 | 43.9 | -0.9% | — |
| Inkling 2 Mini UD-Q4_K_XL | 2-client total | 1 | 33.5 | 33.4 | 33.5 | 33.4 | -0.4% | — |
| Inkling 2 Mini UD-Q4_K_XL | 4K prefill | 1 | 595.3 | 584.7 | 595.3 | 584.7 | -1.8% | — |
| Inkling 2 Mini UD-Q4_K_XL | 16K prefill | 1 | 572.0 | 576.6 | 572.0 | 576.6 | +0.8% | — |
| Qwen4-35B-A3B UD-Q4_K_XL | chat decode | 3 | 65.6 / 67.7 / 60.3 | 68.2 / 67.2 / 68.2 | 65.6 | 68.2 | +4.0% | 68.4 (+0.3%) |
| Qwen4-35B-A3B UD-Q4_K_XL | agent decode | 3 | 70.1 / 71.7 / 66.5 | 71.0 / 71.6 / 71.7 | 70.1 | 71.6 | +2.1% | 70.8 (-1.1%) |
| Qwen4-35B-A3B UD-Q4_K_XL | 2-client total | 3 | 45.8 / 43.3 / 42.0 | 46.0 / 45.6 / 45.5 | 43.3 | 45.6 | +5.3% | 45.6 (+0.0%) |
| Qwen4-35B-A3B UD-Q4_K_XL | 4K prefill | 3 | 923.7 / 1018.7 / 934.6 | 930.7 / 996.7 / 979.2 | 934.6 | 979.2 | +4.8% | 1042.5 (+6.5%) |
| Qwen4-35B-A3B UD-Q4_K_XL | 16K prefill | 3 | 1232.7 / 1261.7 / 1190.6 | 1298.2 / 1277.8 / 1261.5 | 1232.7 | 1277.8 | +3.7% | 1266.6 (-0.9%) |

#### Loads

| Folder | Loads | Engine requests | Experts in VRAM per load | CPU threads | Conversation cache | Images |
| --- | ---: | ---: | --- | --- | --- | --- |
| groot-q4_k_m-compare | 2 (all healthy) | 86 | P12-pair1 4364, P13-pair1 4321 | 7 | 8192 MiB | off |
| groot-q4_k_m | 7 (all healthy) | 58 | A-default-run1 4312, A-default-run2 4304, A-default-run3 4303, A-24000-run1 4298, A-24000-run2 4297, A-24000-run3 4302, B-official 4299 | 7 | 8192 MiB | off |
| inkling-ud-q4_k_xl-compare | 2 (all healthy) | 86 | P12-pair1 1692, P13-pair1 1681 | 7 | 8192 MiB | off |
| inkling-ud-q4_k_xl | 7 (all healthy) | 58 | A-default-run1 1697, A-default-run2 1700, A-default-run3 1699, A-24000-run1 1697, A-24000-run2 1697, A-24000-run3 1697, B-official 1698 | 7 | 8192 MiB | off |
| qwen36-ud-q4_k_m-compare | 2 (all healthy) | 86 | P12-pair1 4262, P13-pair1 4218 | 7 | 8192 MiB | off |
| qwen36-ud-q4_k_m | 7 (all healthy) | 58 | A-default-run1 4214, A-default-run2 4215, A-default-run3 4214, A-24000-run1 4214, A-24000-run2 4214, A-24000-run3 4214, B-official 4214 | 7 | 8192 MiB | off |
| qwen4-ud-q4_k_xl-compare | 7 (all healthy) | 301 | P12-pair1 3579, P13-pair1 3539, P13-oldfile 3539, P12-pair2 3579, P13-pair2 3539, P12-pair3 3579, P13-pair3 3539 | 7 | 8192 MiB | off |
| qwen4-ud-q4_k_xl | 7 (all healthy) | 58 | A-default-run1 3509, A-default-run2 3511, A-default-run3 3509, A-24000-run1 3511, A-24000-run2 3509, A-24000-run3 3509, B-official 3509 | 7 | 8192 MiB | off |
