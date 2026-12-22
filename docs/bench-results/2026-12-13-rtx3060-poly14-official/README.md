# Community benchmark on NVIDIA RTX 3060 12 GB

Measured on 2026-12-12–13 by firetussin. Four models on the poly.14 Windows CUDA package, with only two to four loads per model on one card.

## Hardware and software

- RTX 3060 12 GB, Xeon W-2145 (8 cores, 16 threads), 64 GB RAM, NVMe SSD, PCIe 3.0 x16.
- Windows 11 build 26300, NVIDIA driver 591.59, CUDA 13.0.
- PolyStrata v0.2.20-poly.14 (`88dcc0ab`), release binary `strata-poly` 0.1.66 (`ee02deab19a38d72`).
- Idle Windows desktop on this GPU, 170 W power limit.

## Model and configuration

- [Pinned repositories and revisions](../../../terminal/setup.py#L133) for `Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`, `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`, `Qwen3.6-35B-A3B-UD-Q3_K_M.gguf` and `Tiel-Coder-35B-A3B-MTP-UD-Q3_K_XL.gguf`.
- Vision off (explicit `--vision no` except on Qwen4). No custom packs or profiles.
- 32,768 tokens, automatic conversation cache, default KV, streaming, prefill and RAM settings. Qwen4 reserved 960 MiB and Qwen3.6 used `--tail-skip 6`.
- MTP on (Q8_0 draft for Gemma), thinking off, temperature 0, no calibration or speed projection.

```text
python serve/server.py --engine strata --config strata-qwen4-ud-q4_k_xl.json --port 8099
python serve/server.py --engine strata --config strata-gemma4-ud-q4_k_m.json --port 8099
python serve/server.py --engine strata --config strata-qwen36-ud-q3_k_m.json --port 8099
python serve/server.py --engine strata --config strata-tiel-ud-q3_k_xl.json --port 8099
```

## Method

From `terminal/`, start one server per load with Qwen4's bundled expert profile or an empty profile for the others. After the ready check, run [`python tools/strata_bench.py --clients 2 --long`](../../../terminal/tools/strata_bench.py). Discard one warm-up chat and a 1K prompt. Repeat each test three times with fresh tags except for agent history. Output caps were 100 tokens per chat, 24 per fresh prompt, 64 per agent turn and 128 per client.

## Results

Medians and ranges across load medians. Runs count requests, agent follow-up turns or two-client bursts. Rates use engine timings except for burst totals over wall time. TTFT is per request over HTTP, excluding loading.

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen4 short chat | 57 | 0 | 100 | 27 | 187.7 (179.8–190.6) | 55.7 (43.1–58.5) | 0.33 (0.33–0.34) |
| Qwen4 4K | 4020 | 0 | 24 | 9 | 1205.9 (1174.8–1232.8) | 77.1 (63.9–81.4) | 3.38 (3.30–3.47) |
| Qwen4 16K | 16058 | 0 | 24 | 9 | 1684.5 (1673.5–1693.6) | 78.0 (75.9–81.5) | 9.66 (9.62–9.77) |
| Qwen4 agent session | 9079 (9079–9096) | 5773 (5773–5790) | 64 | 45 | 965.1 (928.3–973.3) | 85.3 (83.4–86.5) | 3.19 (3.19–3.20) |
| Qwen4 2 clients | not measured | not measured | 256 | 9 | not measured | 62.8 (62.7–63.9) | 1.36 (1.34–1.44) |
| Gemma 4 short chat | 48 | 0 | 100 | 36 | 156.8 (154.5–163.4) | 80.1 (78.6–81.4) | 0.31 (0.30–0.31) |
| Gemma 4 4K | 4101 | 0 | 24 | 12 | 1544.0 (1466.7–1546.7) | 68.9 (63.6–75.7) | 2.72 (2.71–2.86) |
| Gemma 4 16K | 16390 | 0 | 24 | 12 | 1713.2 (1673.7–1714.4) | 56.9 (52.4–60.2) | 9.66 (9.66–10.02) |
| Gemma 4 agent session | 9304 (9301–9307) | 5822 (5822–5823) | 50 | 60 | 1169.0 (1166.5–1172.1) | 74.6 (73.2–77.5) | 2.77 (2.76–2.77) |
| Gemma 4 2 clients | not measured | not measured | 256 | 12 | not measured | 64.9 (64.7–65.8) | 1.25 (1.25–1.30) |
| Qwen3.6 short chat | 46 | 0 | 100 | 18 | 173.8 (170.0–177.5) | 116.0 (115.0–116.9) | 0.28 (0.27–0.29) |
| Qwen3.6 4K | 4019 | 0 | 24 | 6 | 1798.6 (1794.3–1802.9) | 104.4 (103.9–104.8) | 2.26 (2.25–2.26) |
| Qwen3.6 16K | 16058 | 0 | 24 | 6 | 2138.0 (2129.3–2146.7) | 86.3 (81.1–91.4) | 7.57 (7.53–7.61) |
| Qwen3.6 agent session | 9116 (9113–9119) | 5756 | 48 (46–49) | 30 | 1259.9 (1254.3–1265.6) | 109.6 (107.8–111.4) | 2.53 (2.53–2.54) |
| Qwen3.6 2 clients | not measured | not measured | 256 | 6 | not measured | 87.4 (86.9–88.0) | 1.02 (1.01–1.02) |
| Tiel Coder short chat | 225 | 0 | 100 | 18 | 519.3 (507.5–531.0) | 95.8 (92.8–98.7) | 0.45 (0.44–0.46) |
| Tiel Coder 4K | 4025 | 0 | 24 | 6 | 1740.4 (1720.7–1760.1) | 99.1 (93.5–104.6) | 2.33 (2.31–2.36) |
| Tiel Coder 16K | 16058 | 0 | 24 | 6 | 2082.1 (2071.1–2093.0) | 105.0 (101.3–108.7) | 7.77 (7.73–7.82) |
| Tiel Coder agent session | 9412 (9408–9416) | 6105 (6101–6108) | 56 (55–56) | 30 | 1296.2 (1295.9–1296.5) | 88.1 (87.1–89.0) | 2.24 (2.23–2.25) |
| Tiel Coder 2 clients | not measured | not measured | 256 | 6 | not measured | 72.1 (71.8–72.4) | 1.40 (1.38–1.42) |

Per-load JSON — Qwen4 [N1](qwen4-ud-q4_k_xl/N1/results.json), [N2](qwen4-ud-q4_k_xl/N2/results.json), [N3](qwen4-ud-q4_k_xl/N3/results.json) · Gemma 4 [N1](gemma4-ud-q4_k_m/N1/results.json), [N2](gemma4-ud-q4_k_m/N2/results.json), [N3](gemma4-ud-q4_k_m/N3/results.json), [N4](gemma4-ud-q4_k_m/N4/results.json) · Qwen3.6 [N1](qwen36-ud-q3_k_m/N1/results.json), [N2](qwen36-ud-q3_k_m/N2/results.json) · Tiel Coder [N1](tiel-ud-q3_k_xl/N1/results.json), [N2](tiel-ud-q3_k_xl/N2/results.json)

Two-client request latency was 2.74 (1.40–5.28) seconds across all requests. Whole-load GPU samples peaked at 11,693 MiB. No failures. The 32K prompt exceeded the available context.

## Correctness and limitations

All 11 loads replied `ready`. Each model's first load found 3/3 needles at 32K and 9/9 across the ladder. No quality or vision evaluation.

See [#681](https://github.com/simplexai-labs/PolyStrata/pull/681) for poly.13 on this card. Against the overnight poly.13 reruns, all five headline throughput medians were within 5% per model. Gemma 4 single-stream decode was about 3–6% lower across tests.
