# Community benchmark on AMD Radeon RX 6700 XT 12 GB

Measured on 2026-12-12 by firetussin. I tested four models at poly.14 setup defaults on one card, with one benchmark load per model. The [release notes](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.14) say the HIP packages were "not executed on physical AMD". This is the first known run of the poly.14 rdna2 HIP package on a physical AMD card.

## Hardware and software

- Radeon RX 6700 XT 12 GB (gfx1031), PCIe 4.0 x16, Ryzen 5 3600, 10 threads and 56 GiB RAM visible, NVMe SSD.
- Debian 13 LXC on Proxmox VE 9, kernel 7.0.14-32-pve with amdgpu, bundled ROCm 10.2.0a20260930.
- PolyStrata v0.2.20-poly.14 (`88dcc0ab1`), `strata-poly` 0.1.66, Linux x64 rdna2 HIP release binary.
- No other GPU workloads. Stock power limit.

## Model and configuration

- [Setup pins](../../../terminal/setup.py#L136-L153) for `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `GrootTeam_Groot-19B-A3B-261023-Q4_K_M.gguf`, `Inkling-2-Mini-UD-Q4_K_XL.gguf` and `Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`.
- Text only. Setup supplied the packs and profiles. Expert counts persisted across six earlier loads per model.
- 32,768 tokens, `--kv-whole`, `--conversation-cache-mib auto` (8 GiB), default prefill and memory settings.
- MTP on Qwen3.6, Groot and Qwen4. Inkling offered no drafts. Thinking off, temperature 0, no calibration or speed projection flags.

```text
# From terminal/, launch one server at a time. LOCAL_URL is the loopback HTTP URL on port 8099.
./run-qwen36-ud-q4_k_m.sh
./run-groot-q4_k_m.sh
./run-inkling-ud-q4_k_xl.sh
./run-qwen4-ud-q4_k_xl.sh

# Run once per server with a separate output directory.
timeout 5400 .venv/bin/python -u tools/strata_bench.py --url "$LOCAL_URL" --runs 3 --clients 2 --long --out "$OUT"
```

## Method

[Prompts and script](../../../terminal/tools/strata_bench.py) used the local server on port 8099. Timing excluded model loading, a warm-up chat and a 1K prompt. Three rounds each covered three chats (100 tokens each), fresh 4K and 16K prompts (24), a six-turn session (64 per turn) and two simultaneous clients (128 each). Only agent turns reused history.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen3.6, short chat | 46 (43-51) | 0 | 100 | 9 | 54.8 (49.3-63.8) | 98.3 (88.7-107.5) | 0.947 (0.883-1.018) |
| Qwen3.6, 4K | 4019 | 0 | 24 | 3 | 1065.3 (1001.5-1238.9) | 91.5 (65.7-101.5) | 3.957 (3.885-4.692) |
| Qwen3.6, 16K | 16058 | 0 | 24 | 3 | 1121.7 (1121.4-1142.3) | 82.2 (57.8-83.6) | 15.061 (14.752-15.208) |
| Qwen3.6, agent session | 9127 (4118-14971) | 5759 (602-11968) | 49 (42-59) | 3 x 5 turns | 797.4 (693.0-907.0) | 89.6 (73.6-104.1) | 4.324 (2.802-5.029) |
| Qwen3.6, 2 clients | not measured | not measured | 256 | 3 | not measured | 52.82 (51.88-54.54) total | 2.205 (1.020-3.624) |
| Groot, short chat | 46 (43-51) | 0 | 100 | 9 | 52.0 (50.5-60.0) | 86.9 (81.7-125.4) | 0.953 (0.933-1.011) |
| Groot, 4K | 4019 | 0 | 24 | 3 | 1735.1 (1346.0-1768.7) | 72.5 (68.6-75.8) | 3.133 (3.103-3.252) |
| Groot, 16K | 16058 | 0 | 24 | 3 | 1205.5 (1142.5-1292.0) | 60.6 (50.9-62.0) | 14.349 (13.255-14.935) |
| Groot, agent session | 9142 (4104-14993) | 5775 (602-11990) | 58 (45-64) | 3 x 5 turns | 1091.6 (752.3-1245.8) | 87.1 (68.3-95.2) | 3.846 (2.322-4.788) |
| Groot, 2 clients | not measured | not measured | 256 | 3 | not measured | 46.77 (45.39-47.57) total | 2.532 (1.192-4.037) |
| Inkling, short chat | 44 (43-50) | 0 | 100 | 9 | 44.5 (23.2-48.4) | 44.9 (36.4-45.5) | 1.110 (1.047-1.912) |
| Inkling, 4K | 4075 | 0 | 24 | 3 | 577.1 (450.1-587.0) | 46.3 (44.7-46.6) | 7.124 (7.023-9.106) |
| Inkling, 16K | 16128 | 0 | 24 | 3 | 550.7 (543.4-555.1) | 44.1 (43.4-44.2) | 29.350 (29.129-29.735) |
| Inkling, agent session | 9513 (4239-15789) | 6090 (584-12643) | 58 (46-64) | 3 x 5 turns | 411.0 (391.2-458.8) | 43.0 (40.9-44.6) | 7.851 (4.235-9.232) |
| Inkling, 2 clients | not measured | not measured | 256 | 3 | not measured | 32.53 (29.30-32.91) total | 3.356 (1.146-5.908) |
| Qwen4, short chat | 57 (54-62) | 0 | 100 | 9 | 76.4 (70.7-82.2) | 67.0 (55.3-74.4) | 0.818 (0.772-0.873) |
| Qwen4, 4K | 4020 | 0 | 24 | 3 | 963.0 (954.8-1052.1) | 58.3 (58.3-70.1) | 4.293 (4.234-4.658) |
| Qwen4, 16K | 16058 | 0 | 24 | 3 | 1219.9 (1094.8-1283.7) | 63.0 (51.1-64.8) | 13.606 (13.199-15.205) |
| Qwen4, agent session | 9096 (4048-14975) | 5790 (558-12026) | 64 (58-64) | 3 x 5 turns | 785.2 (526.4-835.8) | 70.5 (54.3-80.0) | 4.400 (2.972-6.704) |
| Qwen4, 2 clients | not measured | not measured | 256 | 3 | not measured | 41.42 (35.46-46.19) total | 2.478 (0.864-4.844) |

Agent rows summarize turns 2-6 across three sessions. Rates use engine timings. For two clients, throughput counts both outputs over wall time per round and TTFT covers six requests. TTFT runs from request to first token.

Per-run data for [Qwen3.6](qwen36/results.json), [Groot](groot/results.json), [Inkling](inkling/results.json) and [Qwen4](qwen4/results.json). Median short-chat latency from request to completion was 1.92, 2.12, 3.33 and 2.29 seconds, respectively. Peak memory was not measured by the tool.

## Correctness and limitations

All four suites finished without request failures. The tool skipped 32K because the context was 32,768 tokens. It checks request completion without grading answers. Vision was untested.

[Poly.13 on this card](https://github.com/simplexai-labs/PolyStrata/pull/676) provides the baseline. In paired runs, poly.14 was within about 3% on Qwen3.6, Inkling and Qwen4. Groot decode was about 4-5% slower, and Qwen4 kept fewer MTP drafts.
