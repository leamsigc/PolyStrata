# Community benchmark on NVIDIA RTX 3060 12 GB

Measured on 2026-12-16 by firetussin. Four models on the poly.15 Windows CUDA package, with only two to four loads per model on one card.

## Hardware and software

- RTX 3060 12 GB, Xeon W-2145 (8 cores, 16 threads), 64 GB RAM, NVMe SSD, PCIe 3.0 x16.
- Windows 11 build 26300, NVIDIA driver 591.59, engine built with CUDA 13.0 (driver reports 13.1).
- PolyStrata v0.2.20-poly.15 (`d729601e`), release binary `strata-poly` 0.1.66 (`deecbf6bd284aef4`).
- Windows desktop on this GPU, Steam and Edge closed, 170 W power limit.

## Model and configuration

- [Pinned repositories and revisions](https://github.com/simplexai-labs/PolyStrata/blob/d729601e0ee36f772df3b39a35c6ef296f0e8745/terminal/setup.py#L133) for `Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`, `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`, `Qwen3.6-35B-A3B-UD-Q3_K_M.gguf` and `Tiel-Coder-35B-A3B-MTP-UD-Q3_K_XL.gguf`.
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

From `terminal/`, start a fresh server for each load with Qwen4's bundled expert profile or an empty profile for the other models. After the ready check, run [`python tools/strata_bench.py --clients 2 --long`](https://github.com/simplexai-labs/PolyStrata/blob/d729601e0ee36f772df3b39a35c6ef296f0e8745/terminal/tools/strata_bench.py). Discard one warm-up chat and a 1K prompt. Keep the expert cache warm within each load. Repeat each test three times with fresh tags, retaining conversation history within each agent session. Output caps were 100 tokens per chat, 24 per fresh prompt, 64 per agent turn and 128 per client.

## Results

Medians and ranges across load medians. Runs count requests, agent follow-up turns or two-client bursts. Rates use engine timings except for burst totals over wall time. TTFT is per request over HTTP, excluding loading. Two clients shared one server slot, so latency includes queueing.

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4 short chat | 57 | 0 | 100 | 27 | 213.9 (212.2–215.5) | 80.1 (79.0–83.8) | 0.28 (0.27–0.28) |
| Qwen4 4K | 4020 | 0 | 24 | 9 | 1265.7 (1241.1–1266.6) | 78.5 (75.4–82.2) | 3.20 (3.19–3.25) |
| Qwen4 16K | 16058 | 0 | 24 | 9 | 1730.1 (1724.2–1743.0) | 82.1 (78.7–86.6) | 9.35 (9.28–9.39) |
| Qwen4 agent session | 9091 (9091–9101) | 5785 (5785–5795) | 64 | 45 | 981.9 (981.3–982.4) | 80.6 (76.2–81.2) | 3.18 (3.18–3.19) |
| Qwen4 2 clients | not measured | not measured | 256 | 9 | not measured | 64.3 (63.3–65.7) | 1.33 (1.28–1.35) |
| Gemma 4 short chat | 48 | 0 | 100 | 18 | 153.8 (153.6–154.0) | 81.2 (81.0–81.4) | 0.32 |
| Gemma 4 4K | 4101 | 0 | 24 | 6 | 1419.9 (1407.1–1432.8) | 70.8 (67.1–74.5) | 2.99 (2.97–3.01) |
| Gemma 4 16K | 16390 | 0 | 24 | 6 | 1677.9 (1675.5–1680.2) | 56.1 (52.5–59.6) | 9.95 (9.91–9.99) |
| Gemma 4 agent session | 9322 (9321–9322) | 5837 | 51 (50–52) | 30 | 1149.6 (1148.6–1150.6) | 71.6 (71.4–71.8) | 2.86 (2.85–2.86) |
| Gemma 4 2 clients | not measured | not measured | 256 | 6 | not measured | 63.4 (61.4–65.3) | 1.30 (1.28–1.31) |
| Qwen3.6 short chat | 46 | 0 | 100 | 36 | 174.0 (166.3–178.2) | 114.3 (113.5–115.1) | 0.27 (0.27–0.30) |
| Qwen3.6 4K | 4019 | 0 | 24 | 12 | 1805.4 (1746.7–1810.5) | 106.5 (99.7–112.5) | 2.24 (2.24–2.33) |
| Qwen3.6 16K | 16058 | 0 | 24 | 12 | 2103.1 (1889.9–2128.0) | 95.4 (85.1–105.4) | 7.70 (7.62–8.53) |
| Qwen3.6 agent session | 9124 (9113–9131) | 5766 (5752–5769) | 47 (46–49) | 60 | 1255.5 (1244.9–1267.9) | 109.2 (106.9–112.1) | 2.54 (2.49–2.55) |
| Qwen3.6 2 clients | not measured | not measured | 256 | 12 | not measured | 86.9 (84.2–88.3) | 1.03 (1.00–1.04) |
| Tiel Coder short chat | 225 | 0 | 100 | 36 | 535.6 (512.8–545.6) | 97.3 (97.0–100.2) | 0.43 (0.42–0.44) |
| Tiel Coder 4K | 4025 | 0 | 24 | 12 | 1758.7 (1697.5–1766.0) | 95.1 (86.0–96.9) | 2.32 (2.30–2.41) |
| Tiel Coder 16K | 16058 | 0 | 24 | 12 | 2077.2 (2072.4–2080.2) | 95.7 (94.5–96.2) | 7.81 (7.79–7.84) |
| Tiel Coder agent session | 9421 (9420–9423) | 6114 (6113–6116) | 54 (53–55) | 60 | 1296.2 (1294.5–1303.0) | 84.2 (77.8–86.4) | 2.24 (2.22–2.24) |
| Tiel Coder 2 clients | not measured | not measured | 256 | 12 | not measured | 71.4 (70.6–72.0) | 1.37 (1.34–1.39) |

Per-load JSON — Qwen4 [N1](qwen4-ud-q4_k_xl/N1/results.json), [N2](qwen4-ud-q4_k_xl/N2/results.json), [N3](qwen4-ud-q4_k_xl/N3/results.json) · Gemma 4 [N1](gemma4-ud-q4_k_m/N1/results.json), [N2](gemma4-ud-q4_k_m/N2/results.json) · Qwen3.6 [N1](qwen36-ud-q3_k_m/N1/results.json), [N2](qwen36-ud-q3_k_m/N2/results.json), [N3](qwen36-ud-q3_k_m/N3/results.json), [N4](qwen36-ud-q3_k_m/N4/results.json) · Tiel Coder [N1](tiel-ud-q3_k_xl/N1/results.json), [N2](tiel-ud-q3_k_xl/N2/results.json), [N3](tiel-ud-q3_k_xl/N3/results.json), [N4](tiel-ud-q3_k_xl/N4/results.json)

Two-client request latency was 2.66 (1.39–4.61) seconds across all 78 requests. The engine reported 410–986 MiB of free VRAM after the suite. No requests failed. The suite skipped the 32K prompt because it exceeded the available context.

## Correctness and limitations

All 13 loads replied `ready`. No quality or vision evaluation.

I interleaved loads with [poly.14](https://github.com/simplexai-labs/PolyStrata/pull/700) reruns on the same night. The jump in Qwen4 short-chat decode from 55.7 tok/s in #700 to 80.1 tok/s here cannot be attributed to poly.15 because the same-night poly.14 reruns reached 83.3 tok/s (80.3–86.2). An initial throughput difference over 5% triggered extra loads for Qwen3.6 and Tiel Coder. After repeats, 39 of 40 summary medians were within 5%. Qwen4 agent decode was 10% lower (80.6 vs 89.6 tok/s). This is not a confirmed regression. The agent test reads package docs that changed in poly.15, so the prompts differed (corpus SHA-256 prefixes `385bf60361b7` vs `7787e1a9c0f9`). Both releases rounded to 69.1% cache hits and 3.2 s to first token per follow-up.
