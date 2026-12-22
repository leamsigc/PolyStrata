# Tables (written by tables.py from the raw files; do not edit by hand)

Numbers are recomputed from `A/*/results.json`, `mirror/*.json`, `needle/*.json`, `demo/*.json`, `engine.log`,
`memavail.txt` and `vram.txt` of each load. The #505 column is poly.11 on 2026-12-06 (the same binary as poly.11
here), read from `../2026-12-06-rx6700xt-poly11-hip/`. Medians over 3 runs (chat: 9 requests; agent: 15 turns).
tok/s = tokens per second; s = seconds.

## Report-template Results table (strata_bench.py, poly.12)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 51.8 (44.2-59.7) | 0.78 (0.68-10.52) |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 947.4 (737.9-952.0) | not measured | 4.49 (4.47-5.48) |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1231.8 (1206.1-1231.9) | not measured | 13.49 (13.35-13.55) |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 1256.8 (1252.7-1261.1) | not measured | 25.97 (25.46-26.02) |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, agent session, follow-up turns | 14920 (14919-14946) at the last turn | 11972 (11971-11998) at the last turn | up to 64 | 3 | 728.5 (487.7-800.1) | 70.4 (50.5-73.5) | 4.44 (2.97-4.91) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 1, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 64.5 (56.1-70.8) | 0.71 (0.66-1.01) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 2, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 63.7 (57.9-71.7) | 0.70 (0.66-0.75) |
| Qwen3.6 UD-Q4_K_M, poly.12, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 97.5 (74.5-114.4) | 0.61 (0.58-0.70) |
| Qwen3.6 UD-Q4_K_M, poly.12, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1157.4 (1103.0-1160.4) | not measured | 3.71 (3.69-3.75) |
| Qwen3.6 UD-Q4_K_M, poly.12, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1151.6 (1129.9-1154.7) | not measured | 14.30 (14.20-14.49) |
| Qwen3.6 UD-Q4_K_M, poly.12, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 890.1 (876.8-891.7) | not measured | 36.30 (35.97-36.84) |
| Qwen3.6 UD-Q4_K_M, poly.12, agent session, follow-up turns | 14969 (14965-14975) at the last turn | 11968 (11960-11972) at the last turn | up to 64 | 3 | 768.5 (661.6-938.9) | 88.8 (75.3-109.6) | 4.17 (2.52-4.83) |

Medians and ranges over the requests that returned a token. The agent rows cover turns 1-5 of 3 sessions.
The two repeat loads ran `strata_bench.py` only; their other rows are in the next table.

## Report-template rows of the other loads

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 1, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 993.1 (956.0-994.4) | not measured | 4.29 (4.23-4.33) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1251.1 (1236.6-1253.0) | not measured | 13.16 (13.05-13.45) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 1, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 1260.3 (1250.3-1263.4) | not measured | 25.87 (25.41-26.07) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 1, agent session, follow-up turns | 14935 (14926-14935) at the last turn | 11987 (11978-11987) at the last turn | up to 64 | 3 | 790.9 (640.0-830.6) | 67.8 (55.2-74.1) | 4.24 (2.76-4.43) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 2, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 992.2 (951.7-995.2) | not measured | 4.28 (4.26-4.33) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 2, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1253.6 (1250.5-1255.4) | not measured | 13.16 (13.05-13.27) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 2, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 1254.9 (1251.4-1263.3) | not measured | 26.00 (25.40-26.06) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 2, agent session, follow-up turns | 14922 (14916-14949) at the last turn | 11974 (11968-12001) at the last turn | up to 64 | 3 | 791.3 (618.9-854.6) | 69.9 (57.6-78.1) | 4.24 (2.79-4.54) |
| Qwen4 UD-Q4_K_XL, poly.11, load 1, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 66.1 (57.0-75.1) | 0.71 (0.67-1.16) |
| Qwen4 UD-Q4_K_XL, poly.11, load 1, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 960.6 (929.1-962.4) | not measured | 4.43 (4.37-4.45) |
| Qwen4 UD-Q4_K_XL, poly.11, load 1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1177.7 (1139.3-1241.7) | not measured | 14.10 (13.19-14.42) |
| Qwen4 UD-Q4_K_XL, poly.11, load 1, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 1252.2 (1230.3-1252.5) | not measured | 26.05 (25.64-26.48) |
| Qwen4 UD-Q4_K_XL, poly.11, load 1, agent session, follow-up turns | 14945 (14915-14960) at the last turn | 11997 (11967-12011) at the last turn | up to 64 | 3 | 762.2 (597.2-780.2) | 70.1 (58.7-79.2) | 4.38 (2.91-4.67) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 1, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 68.9 (59.2-71.0) | 0.69 (0.66-0.80) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 1, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 975.8 (943.7-978.6) | not measured | 4.35 (4.31-4.37) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1230.0 (1164.5-1255.8) | not measured | 13.50 (13.02-14.10) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 1, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 1260.3 (1230.1-1263.2) | not measured | 25.86 (25.42-26.48) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 1, agent session, follow-up turns | 14929 (14926-14935) at the last turn | 11981 (11978-11987) at the last turn | up to 64 | 3 | 769.7 (531.1-800.0) | 70.8 (57.6-80.5) | 4.33 (2.87-4.60) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 2, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 63.9 (55.5-68.6) | 0.69 (0.65-0.75) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 2, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 986.1 (953.3-990.1) | not measured | 4.31 (4.27-4.33) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 2, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1249.4 (1197.2-1255.3) | not measured | 13.25 (13.16-13.64) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 2, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 1256.1 (1251.7-1263.2) | not measured | 25.95 (25.42-26.05) |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 2, agent session, follow-up turns | 14952 (14936-14959) at the last turn | 12003 (11988-12010) at the last turn | up to 64 | 3 | 784.6 (599.6-832.9) | 70.7 (54.0-75.0) | 4.25 (2.78-4.47) |
| Qwen3.6 UD-Q4_K_M, poly.11, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 101.1 (85.5-109.7) | 0.59 (0.58-0.66) |
| Qwen3.6 UD-Q4_K_M, poly.11, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1176.6 (1124.8-1183.1) | not measured | 3.65 (3.61-3.66) |
| Qwen3.6 UD-Q4_K_M, poly.11, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1159.6 (1139.0-1161.0) | not measured | 14.26 (14.09-14.39) |
| Qwen3.6 UD-Q4_K_M, poly.11, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 891.6 (881.7-893.8) | not measured | 36.22 (35.89-36.62) |
| Qwen3.6 UD-Q4_K_M, poly.11, agent session, follow-up turns | 14978 (14963-14988) at the last turn | 11977 (11959-11981) at the last turn | up to 64 | 3 | 769.3 (668.6-954.7) | 90.7 (79.8-99.3) | 4.07 (2.47-4.76) |

## Qwen4-35B-A3B UD-Q4_K_XL, 64K: poly.12 against poly.11 (first load of each)

| Metric | poly.12 | poly.11 | poly.11 in #505 | poly.12 vs poly.11 | poly.11 vs #505 (drift) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat, writing (tok/s) | 51.8 | 66.1 | 63.9 | -21.6% | +3.4% |
| Chat, first token (s) | 0.78 | 0.71 | 0.72 | +9.9% | -1.4% |
| 4K prompt, reading (tok/s) | 947.4 | 960.6 | 992.4 | -1.4% | -3.2% |
| 4K prompt, first token (s) | 4.49 | 4.43 | 4.33 | +1.4% | +2.3% |
| 16K prompt, reading (tok/s) | 1,231.8 | 1,177.7 | 1,249.4 | +4.6% | -5.7% |
| 16K prompt, first token (s) | 13.49 | 14.1 | 13.26 | -4.3% | +6.3% |
| 32K prompt, reading (tok/s) | 1,256.8 | 1,252.2 | 1,259 | +0.4% | -0.5% |
| 32K prompt, first token (s) | 25.97 | 26.05 | 25.95 | -0.3% | +0.4% |
| Agent session, writing (tok/s) | 70.4 | 70.1 | 69.1 | +0.4% | +1.4% |
| Agent turn, first token (s) | 4.44 | 4.38 | 4.25 | +1.4% | +3.1% |
| Agent cache hit (%) | 69.04 | 69.07 | 69.05 | -0.0% | +0.0% |
| 2 clients, total writing (tok/s) | 45.86 | 46.67 | 45.82 | -1.7% | +1.9% |
| mirror.py short, writing, cold (tok/s) | 64.2 | 65.8 | 67.2 | -2.4% | -2.1% |
| mirror.py short, writing, warm (tok/s) | 64.3 | 66.7 | 69 | -3.6% | -3.3% |
| mirror.py 24K, reading, cold (tok/s) | 1,122.2 | 1,123.6 | 1,134.6 | -0.1% | -1.0% |
| mirror.py 24K, first token, cold (s) | 21.1 | 21.1 | 20.9 | +0.0% | +1.0% |
| mirror.py 24K, first token, warm (s) | 0.3 | 0.3 | 0.4 | +0.0% | -25.0% |
| Needle at 32k (found) | 3/3 | 3/3 | 3/3 |  |  |
| Needle ladder 8k-60k (found) | 15/15 | 15/15 | 15/15 |  |  |
| MTP drafts accepted (%) | 76.8 | 79.4 | 77.5 | -3.3% | +2.5% |
| Peak VRAM (GiB) | 11.82 | 11.63 | 11.63 | +1.6% | +0.0% |
| Peak RAM in use (GB) | 4.78 | 4.59 | 4.79 | +4.1% | -4.2% |

## Qwen3.6-35B-A3B UD-Q4_K_M, 64K, tail skip 6: poly.12 against poly.11

| Metric | poly.12 | poly.11 | poly.11 in #505 | poly.12 vs poly.11 | poly.11 vs #505 (drift) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat, writing (tok/s) | 97.5 | 101.1 | 95.7 | -3.6% | +5.6% |
| Chat, first token (s) | 0.61 | 0.59 | 0.73 | +3.4% | -19.2% |
| 4K prompt, reading (tok/s) | 1,157.4 | 1,176.6 | 1,070.2 | -1.6% | +9.9% |
| 4K prompt, first token (s) | 3.71 | 3.65 | 3.95 | +1.6% | -7.6% |
| 16K prompt, reading (tok/s) | 1,151.6 | 1,159.6 | 1,142.9 | -0.7% | +1.5% |
| 16K prompt, first token (s) | 14.3 | 14.26 | 14.52 | +0.3% | -1.8% |
| 32K prompt, reading (tok/s) | 890.1 | 891.6 | 888.4 | -0.2% | +0.4% |
| 32K prompt, first token (s) | 36.3 | 36.22 | 36.41 | +0.2% | -0.5% |
| Agent session, writing (tok/s) | 88.8 | 90.7 | 91.3 | -2.1% | -0.7% |
| Agent turn, first token (s) | 4.17 | 4.07 | 4.08 | +2.5% | -0.2% |
| Agent cache hit (%) | 68.69 | 68.69 | 68.7 | +0.0% | -0.0% |
| 2 clients, total writing (tok/s) | 64.8 | 60.51 | 59.52 | +7.1% | +1.7% |
| mirror.py short, writing, cold (tok/s) | 94.8 | 90.8 | 100.4 | +4.4% | -9.6% |
| mirror.py short, writing, warm (tok/s) | 101.3 | 102.2 | 101.6 | -0.9% | +0.6% |
| mirror.py 24K, reading, cold (tok/s) | 749.4 | 751.6 | 747.9 | -0.3% | +0.5% |
| mirror.py 24K, first token, cold (s) | 31.5 | 31.5 | 31.6 | +0.0% | -0.3% |
| mirror.py 24K, first token, warm (s) | 0.3 | 0.4 | 0.4 | -25.0% | +0.0% |
| Needle at 32k (found) | 3/3 | 3/3 | 3/3 |  |  |
| Needle ladder 8k-60k (found) | 15/15 | 15/15 | 15/15 |  |  |
| MTP drafts accepted (%) | 83.3 | 84.9 | 85.9 | -1.9% | -1.2% |
| Peak VRAM (GiB) | 11.82 | 11.65 | 11.65 | +1.5% | +0.0% |
| Peak RAM in use (GB) | 3.37 | 3.36 | 3.34 | +0.3% | +0.6% |

## Qwen4: all three loads per version (strata_bench.py)

Loads ran in this order: poly.12 Qwen4 load 1, poly.12 Qwen3.6, poly.11 Qwen4 load 1, poly.11 Qwen3.6, then
poly.11 repeat 1, poly.12 repeat 1, poly.11 repeat 2, poly.12 repeat 2. Medians of the three loads are rounded to
1 place and the change is taken between them, as in `COMPARE-qwen4-repeat-loads.csv`.

| Metric | poly.12 load 1 | poly.12 repeat 1 | poly.12 repeat 2 | poly.11 load 1 | poly.11 repeat 1 | poly.11 repeat 2 | poly.12 median | poly.11 median | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat, writing (tok/s) | 51.8 | 64.5 | 63.7 | 66.1 | 68.9 | 63.9 | 63.7 | 66.1 | -3.6% |
| Chat, first token (s) | 0.78 | 0.71 | 0.7 | 0.71 | 0.69 | 0.69 | 0.7 | 0.7 | +0.0% |
| 4K prompt, reading (tok/s) | 947.4 | 993.1 | 992.2 | 960.6 | 975.8 | 986.1 | 992.2 | 975.8 | +1.7% |
| 4K prompt, first token (s) | 4.49 | 4.29 | 4.28 | 4.43 | 4.35 | 4.31 | 4.3 | 4.3 | +0.0% |
| 16K prompt, reading (tok/s) | 1,231.8 | 1,251.1 | 1,253.6 | 1,177.7 | 1,230 | 1,249.4 | 1,251.1 | 1,230 | +1.7% |
| 16K prompt, first token (s) | 13.49 | 13.16 | 13.16 | 14.1 | 13.5 | 13.25 | 13.2 | 13.5 | -2.2% |
| 32K prompt, reading (tok/s) | 1,256.8 | 1,260.3 | 1,254.9 | 1,252.2 | 1,260.3 | 1,256.1 | 1,256.8 | 1,256.1 | +0.1% |
| 32K prompt, first token (s) | 25.97 | 25.87 | 26 | 26.05 | 25.86 | 25.95 | 26 | 25.9 | +0.4% |
| Agent session, writing (tok/s) | 70.4 | 67.8 | 69.9 | 70.1 | 70.8 | 70.7 | 69.9 | 70.7 | -1.1% |
| Agent turn, first token (s) | 4.44 | 4.24 | 4.24 | 4.38 | 4.33 | 4.25 | 4.2 | 4.3 | -2.3% |
| Agent cache hit (%) | 69.04 | 69.06 | 69.04 | 69.07 | 69.05 | 69.08 | 69 | 69.1 | -0.1% |
| 2 clients, total writing (tok/s) | 45.86 | 47.84 | 50.63 | 46.67 | 46.69 | 47.44 | 47.8 | 46.7 | +2.4% |
| MTP drafts accepted (%) | 76.8 | 74.3 | 78.4 | 79.4 | 74.1 | 75.3 | 76.8 | 75.3 | +2.0% |

## Qwen4 short chat, every request (strata_bench.py, 9 per load, in the order sent)

| Load | Writing (tok/s) | First token (s) |
| --- | --- | --- |
| Qwen4 UD-Q4_K_XL, poly.12, load 1 | 49.0, 44.2, 45.7, 48.8, 51.8, 58.7, 56.3, 59.7, 54.4 | 0.68, 0.78, 0.87, 0.85, 10.52, 0.77, 0.82, 0.70, 0.76 |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 1 | 68.5, 64.5, 56.1, 62.2, 70.8, 59.6, 69.5, 68.3, 63.5 | 1.01, 0.74, 0.72, 0.71, 0.66, 0.69, 0.70, 0.68, 0.71 |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 2 | 61.9, 59.9, 57.9, 67.6, 71.7, 63.7, 67.9, 66.0, 62.2 | 0.71, 0.75, 0.73, 0.70, 0.66, 0.68, 0.70, 0.66, 0.68 |
| Qwen4 UD-Q4_K_XL, poly.11, load 1 | 62.8, 57.0, 58.5, 66.1, 70.6, 63.5, 66.5, 75.1, 67.3 | 0.70, 0.74, 0.74, 0.71, 0.67, 0.72, 1.16, 0.67, 0.69 |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 1 | 67.8, 59.2, 61.7, 68.9, 69.1, 69.8, 70.6, 71.0, 60.8 | 0.69, 0.80, 0.72, 0.71, 0.68, 0.69, 0.70, 0.66, 0.68 |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 2 | 67.7, 57.3, 56.6, 64.8, 62.9, 55.5, 63.9, 68.6, 67.3 | 0.69, 0.75, 0.73, 0.72, 0.68, 0.68, 0.69, 0.65, 0.68 |

## Expert cache right after loading (engine.log)

| Load | Experts at load | Experts after the first resize | GiB | VRAM left (MiB) | VRAM pressure guard lines |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 UD-Q4_K_XL, poly.12, load 1 | 3,197 | 3,284 | 6.31 | 180 | 0 |
| Qwen3.6 UD-Q4_K_M, poly.12 | 3,875 | 3,962 | 7.05 | 176 | 0 |
| Qwen4 UD-Q4_K_XL, poly.11, load 1 | 3,197 | 3,182 | 6.11 | 391 | 2 |
| Qwen3.6 UD-Q4_K_M, poly.11 | 3,875 | 3,850 | 6.84 | 388 | 2 |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 1 | 3,197 | 3,182 | 6.11 | 391 | 2 |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 1 | 3,197 | 3,279 | 6.31 | 177 | 0 |
| Qwen4 UD-Q4_K_XL, poly.11, repeat load 2 | 3,197 | 3,182 | 6.11 | 391 | 2 |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 2 | 3,197 | 3,278 | 6.31 | 177 | 0 |

## Demo replies (5 prompts x 2 families, temperature 0): parts that differ

| Comparison | Part | Differ | Identical | Identical ones |
| --- | --- | ---: | ---: | --- |
| poly.12 vs poly.11 (same day) | reasoning | 8 | 2 | Qwen4 4-summary, Qwen4 5-toolcall |
| poly.12 vs poly.11 (same day) | answer | 8 | 2 | Qwen4 5-toolcall, Qwen3.6 5-toolcall |
| poly.12 vs poly.11 (same day) | tool_calls | 0 | 10 | all |
| poly.11 vs poly.11 (run-to-run drift reference) | reasoning | 8 | 2 | Qwen4 4-summary, Qwen4 5-toolcall |
| poly.11 vs poly.11 (run-to-run drift reference) | answer | 8 | 2 | Qwen4 5-toolcall, Qwen3.6 5-toolcall |
| poly.11 vs poly.11 (run-to-run drift reference) | tool_calls | 0 | 10 | all |
| poly.12 vs poly.11 (#505) | reasoning | 8 | 2 | Qwen4 4-summary, Qwen4 5-toolcall |
| poly.12 vs poly.11 (#505) | answer | 8 | 2 | Qwen4 5-toolcall, Qwen3.6 5-toolcall |
| poly.12 vs poly.11 (#505) | tool_calls | 0 | 10 | all |

## Needle ladder (needle_bench.py, thinking off; 3 depths per step: 10%, 50%, 90%)

| Load | Step | Prompt tokens | Found |
| --- | --- | ---: | ---: |
| Qwen4 UD-Q4_K_XL, poly.12, load 1 | 8k | 7,325 to 7,326 | 3/3 |
| Qwen4 UD-Q4_K_XL, poly.12, load 1 | 16k | 14,376 to 14,378 | 3/3 |
| Qwen4 UD-Q4_K_XL, poly.12, load 1 | 32k | 28,044 to 28,045 | 3/3 |
| Qwen4 UD-Q4_K_XL, poly.12, load 1 | 48k | 41,935 to 41,936 | 3/3 |
| Qwen4 UD-Q4_K_XL, poly.12, load 1 | 60k | 51,146 to 51,149 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.12 | 8k | 7,314 to 7,315 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.12 | 16k | 14,365 to 14,367 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.12 | 32k | 28,033 to 28,034 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.12 | 48k | 41,924 to 41,925 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.12 | 60k | 51,135 to 51,138 | 3/3 |
| Qwen4 UD-Q4_K_XL, poly.11, load 1 | 8k | 7,325 to 7,326 | 3/3 |
| Qwen4 UD-Q4_K_XL, poly.11, load 1 | 16k | 14,376 to 14,378 | 3/3 |
| Qwen4 UD-Q4_K_XL, poly.11, load 1 | 32k | 28,044 to 28,045 | 3/3 |
| Qwen4 UD-Q4_K_XL, poly.11, load 1 | 48k | 41,935 to 41,936 | 3/3 |
| Qwen4 UD-Q4_K_XL, poly.11, load 1 | 60k | 51,146 to 51,149 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.11 | 8k | 7,314 to 7,315 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.11 | 16k | 14,365 to 14,367 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.11 | 32k | 28,033 to 28,034 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.11 | 48k | 41,924 to 41,925 | 3/3 |
| Qwen3.6 UD-Q4_K_M, poly.11 | 60k | 51,135 to 51,138 | 3/3 |

## Check

MATCH: 600 checks of recomputed values against SUMMARY.csv, COMPARE-poly11-poly12.csv, COMPARE-qwen4-repeat-loads.csv, DEMO-DIFF.csv, the tool's own tables and README.md, 0 differ.
