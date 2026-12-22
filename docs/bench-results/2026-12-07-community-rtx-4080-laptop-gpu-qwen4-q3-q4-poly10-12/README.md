# Community benchmark: RTX 4080 Laptop 12 GB — Qwen4-35B-A3B Q3_K_XL & Q4_K_XL on poly.10 / poly.11 / poly.12

Measured 2026-12-04 → 2026-12-07 by `moodygit`. Scope: **one box**, one model family (Qwen4-35B-A3B), two quantizations (UD-Q3_K_XL, UD-Q4_K_XL), across **poly.10 → poly.11 → poly.12**, sweeping drafter choice (DFlash2 vs embedded MTP) and the new `--kv nvfp4` KV cache. Numbers are the engine's own (`tools/strata_bench.py`, 3 runs, medians; thinking off, temperature 0). Not a correctness suite (a needle check is included). Limits: single machine, run-to-run spread on chat decode is wide (see ranges).

## Hardware and software

- **GPU / VRAM:** RTX 4080 Laptop GPU, 12,282 MiB (peak use ~11.1–11.2 GiB); PCIe gen4 x8.
- **CPU / RAM:** Intel i7-13650HX (14C / 20T); 31 GiB installed; NVMe (SK hynix PC711 512 GB).
- **OS / driver:** Linux 7.0.x; NVIDIA driver 595.112.07; CUDA 13.0 runtime.
- **Engines:**
  - poly.10 `v0.2.20-poly.10` (engine 0.1.66, `da0e075`)
  - poly.11 `v0.2.20-poly.11` (engine 0.1.66, commit `7cef952`)
  - poly.12 `v0.2.20-poly.12` (engine 0.1.66, commit `461eeed`) — `strata-poly-linux-x64-cuda13-7c16e2d38bef8f3b.tar.gz`, sha256 `ab51d267…`
- **Background / power:** CPU governor `performance`, NVIDIA persistence on; no browser during timed runs; GPU power limit 150 W (vBIOS-locked, cannot raise to 175 W).

## Model and configuration

- **Repo/quant:** `unsloth/Qwen4-35B-A3B-GGUF` **UD-Q3_K_XL** (30.9 GB, 2 shards) and **UD-Q4_K_XL** (36.2 GB, 2 shards). Shard 2 is the shared PLE n-gram table, **hardlinked** between Q3 and Q4. Vision `mmproj-BF16.gguf` (CPU encoder, unused here).
- **Drafting:** embedded MTP block (`blk.40`), no `--draft-model` (DFlash2 tested in the poly.10 row only).
- **Context:** 262144. Reasoning budget 8192, `answer_room` on.
- **Q3_K_XL key flag difference:** poly.10/11 used `--basinkv`; **poly.12 uses `--kv nvfp4` full KV (no BasinKV)** — `--kv nvfp4` is rejected together with `--basinkv`.
- **Q4_K_XL:** `--basinkv` throughout (frees VRAM for its larger experts).

```text
# Q3, poly.12 (daily)
strata-poly --serve \
  --model .../Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf --max-context 262144 \
  --expert-profile .../packs/qwen4-ud-q3_k_xl/expert-profile.txt \
  --cache-bias 1.0 --threads 14 --vram-pool --kv nvfp4
# Q3, poly.10 (DFlash2): same + --basinkv + --draft-model .../qwen4-dflash2/model.safetensors
# Q3/Q4, poly.11: same + --basinkv (embedded MTP)
# Q4, poly.12: same as Q4/poly.11 (--basinkv, embedded MTP)
```

## Method

- `terminal/tools/strata_bench.py --url http://127.0.0.1:8080 --runs 3` (suite defaults; 3 runs each; medians). Chat = 3 short questions (≤100 new tokens); 4K/16K = fresh word-list prompts; agent = 6-turn session with four tools. Engine timings (`prompt_per_second`, `predicted_per_second`).
- Long-context + needle: repeated-text prompt with a neutral needle at the midpoint, `reasoning_effort off`, `max_tokens 24`; prefill/decode read from the engine log; recall = answer contains the reference number.
- One engine at a time; model reloaded per configuration; DFlash2 vs MTP and poly versions differ only as noted.
- TTFT per request is in each run's `results.json` (not repeated here).

## Results — Qwen4-35B-A3B UD-Q3_K_XL

| Configuration | 4K read tok/s | 16K read tok/s | Decode tok/s (median, range) | Agent decode tok/s |
| --- | ---: | ---: | --- | ---: |
| poly.10, DFlash2, BasinKV (tuned) | 1620.4 (1553–1620) | 2126.5 (2107–2127) | 103.6 (88.9–200.8) | 111.6 (93.4–126.6) |
| poly.11, embedded MTP, BasinKV | 1732.8 (1722–1741) | 2314.7 (2269–2315) | 120.6 (107.6–141.0) | 124.7 (115.2–142.4) |
| poly.12, embedded MTP, BasinKV | 1728.3 | 2320.4 | 124.5 (110.4–138.2) | 131.0 (105.5–143.0) |
| **poly.12, embedded MTP, `--kv nvfp4`** | **1745.4** (1734–1746) | **2607.7** (2592–2616) | **130.7** (118.2–162.4) | **130.6** (123.6–146.2) |

poly.11 tuning variants (all embedded MTP, BasinKV): base 104.7 chat / 118.1 agent; `--vram-reserve-mib 512` 115.0 / 130.5; `--tail-skip 4 --defer-rank 4` 117.6 / 128.5; `--prompt-batch 2048 --cold-q2-lut` ("opt") 102.8 / 116.6. None beat the adopted default by more than noise.

Long-context + needle (poly.12, `--kv nvfp4`; 262144 ctx for ≤106K, 524288 ctx for 211K/496K). Recall 5/5 (raw data available on request).

| Actual prompt | Engine ctx | Prefill tok/s | Decode tok/s | Needle |
| ---: | ---: | ---: | ---: | --- |
| 21,978 | 262144 | 2726.5 | 72.3 | ✅ |
| 43,902 | 262144 | 2768.9 | 130.5 | ✅ |
| 87,750 | 262144 | 2544.5 | 127.2 | ✅ |
| 174,402 | 524288 | 2341.4 | 74.2 | ✅ |
| 409,998 | 524288 | 1433.0 | 68.7 | ✅ |

## Results — Qwen4-35B-A3B UD-Q4_K_XL (BasinKV, embedded MTP)

| Configuration | 4K read tok/s | 16K read tok/s | Decode tok/s | Agent decode tok/s | Experts in VRAM |
| --- | ---: | ---: | --- | ---: | ---: |
| poly.11 | 1439.7 | 2140.0 | 88.7 (79.4–114.2) | 109.0 (96.3–122.8) | 3309 / 10496 |
| poly.12 | 1438.6 | 2139.3 | 88.4 (77.3–107.9) | 106.6 (97.9–127.0) | 3684 / 10496 |

Q4 also benefits from embedded MTP over DFlash2 (chat 80.6 → 88.7 on poly.11). No OOM on 31 GiB with BasinKV (14.9 GiB experts pinned in RAM).

## Observations

- **Embedded MTP beats DFlash2** on Qwen4 here: draft acceptance 60–75 % vs 40–50 %, chat 105 → 121 tok/s.
- **`--kv nvfp4` full KV is a large prefill win** (576 B/row KV): 16K prefill +12 % vs poly.12 BasinKV (2608 vs 2320 tok/s), prefill stays ~2.3–2.8k tok/s out to ~88K and ~1.4k tok/s at ~410K, with no pinned KV RAM. Trade-off: full-KV decode is ~127–130 tok/s mid-context but drops to ~70–74 tok/s at very deep context (≥170K), so nvfp4 favors context loading / agents over deep-context chat.
- **poly.12 on its own (BasinKV, embedded MTP) is a small step over poly.11** (agent 131.0 vs 124.7); the larger 16K-prefill and decode gains come from switching to `--kv nvfp4`, not from the version bump alone.
- `--kv nvfp4` **cannot be combined with `--basinkv`** (engine rejects; uses its own KV).
- `--prompt-batch 2048` and `--cold-q2-lut` hurt Qwen4 here; `--stage-next`, `--pin-workers`, `--tail-skip`, `--defer-rank` gave no clear gain. `--vram-reserve-mib 512` put more experts in VRAM (5013 vs 4353) but decode was within noise.

## Correctness and limitations

- Needle recall is the only correctness check: **5/5** (21,978 / 43,902 / 87,750 / 174,402 / 409,998 prompt tokens) on nvfp4 (raw data available on request). No coding / tool-call quality suite was run here.
- Single machine; chat decode is noisy (ranges above). Agent numbers use the suite's 6-turn session.
- Peak VRAM ~11.1–11.2 GiB; nvfp4 uses full KV in VRAM, BasinKV uses pinned host RAM instead.
