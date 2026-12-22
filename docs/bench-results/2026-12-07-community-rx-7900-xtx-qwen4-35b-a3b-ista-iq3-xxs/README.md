# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-07 by @dontaskmeformyname. **Qwen4-35B-A3B ISTA GSQ-RCO IQ3_XXS** (the first ISTA GSQ-RCO
release of Qwen4, Apache-2.0) on **PolyStrata v0.2.20-poly.12** and on **llama.cpp 1.1.1-dev (b13041)**, both with the
model's embedded MTP draft layer, at 64K context, on one card. Measurement only; no engine change and no production
configuration change on this PC (the production stack stays on poly.11; the poly.12 binary here was built from source
in a test tree).

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB (24,560 MiB), `gfx1100`, PCIe 4.0 x16 (16 GT/s, width 16). The card
  drives the monitor only; the desktop renders on the CPU's integrated graphics (KWin with `KWIN_DRM_DEVICES`), so the
  full 24 GiB is uncontested.
- CPU / RAM: AMD Ryzen 7 7800X3D (8 cores, 16 threads); 90.0 GiB installed RAM.
- Storage: model files on a CT1000T700SSD3 NVMe.
- OS: CachyOS Linux, kernel 7.3.7-2-cachyos. ROCm 10.2.0 (`/opt/rocm/.info/version`); HIP backend.
- PolyStrata: **v0.2.20-poly.12** (`461eeedf3863208539302fe731624cfc2dbfd16e`), built from source for `gfx1100` with
  the project's HIP build recipe (`-DSTRATA_ENABLE_HIP=ON`, `-DSTRATA_ENABLE_CUDA=OFF`, `-DCMAKE_HIP_ARCHITECTURES=gfx1100`,
  `-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++`, Release, Ninja); engine reports `0.1.66`; binary SHA-256
  `ac07f156936bc6cd91561d03a08e316abc924a30069ca7f5e18f6421a2cf39a8`. The production installation on this PC is
  v0.2.20-poly.11 and was not touched.
- llama.cpp: **1.1.1-dev (build 13041, commit `56354d960f6da37d0de1d52f3cc5254b24298423`)**, HIP for `gfx1100`
  (`-DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA_QUANTS=q8_0-q8_0`, shared libs); binary
  SHA-256 `e238eeadc6bc7d2e643c11194d7d886dff24906347c1ad8be41d38ae350f9cc4`. Test build, not the production binary.
- Background load: desktop on the iGPU, `bge-m3` embedding server on the CPU (idle); nothing else on the discrete GPU.

## Model and configuration

- Model: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
  revision `59927ab1c064e8e822557d052bc92023ec7e26c3` (2026-12-06T22:47Z), Apache-2.0.
  `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 15,537,914,144 B, SHA-256
  `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`; 911 tensors, 40 trunk layers plus the
  embedded MTP layer (`blk.40.*`, 30 tensors), 256 experts top-8, hidden size 2,048, trained context 1,048,576.
- N-gram/PLE table: `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, 21,760,487,616 B, SHA-256
  `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`, one tensor `per_layer_token_embd.weight`,
  GGUF split metadata `split.no=1` of `split.count=2`. It is symlinked next to the model as
  `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf`, the layout both engines expect.
- Vision projector: `mmproj-Qwen4-35B-A3B-BF16.gguf`, 902,822,048 B, SHA-256
  `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a`.
- Context 65,536 tokens, one slot. PolyStrata: `--conversation-cache-mib 0` (see the finding below), 12 CPU threads,
  10,496 of 10,496 routed experts in VRAM (11.8 GiB), fp16 KV (engine default). llama.cpp: `-ngl 99 -fa on`,
  q8_0 KV cache, `--spec-type draft-mtp --spec-draft-n-max 3`, `--reasoning-effort high`, the model's recommended
  sampling (temp 1.0, top-p 0.95, top-k 20, min-p 0).
- Launch commands:

```text
strata-poly --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 65536 \
  --expert-profile pack/expert-profile.txt --conversation-cache-mib 0 --threads 12

llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -ngl 99 -fa on -c 65536 \
  -ctk q8_0 -ctv q8_0 --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --reasoning-effort high
```

Both engines load the 37.3 GB of model files quickly here: PolyStrata logs `loaded in 4.6 s`, llama.cpp needs about
3.4 s from process start to `/health` (page cache warm from the SHA-256 verification).

## Method

Three measurements, one card, nothing else on the GPU. Every suite runs the server for itself, one engine at a time;
loading is never timed.

1. **Official quick suite** — `python terminal/tools/strata_bench.py --config <cfg> --runs 3 --long`, the community
   guide's suite: 9 short chats (100 new tokens), 3 fresh 4K / 16K / 32K prompts (24 new tokens), 15 agent follow-up
   turns (64 new tokens); thinking off, temperature 0. Medians with ranges.
2. **`perf.py`** (the benchmark project used for this PC's other models) — 3 runs per size, 256 new tokens, same
   client and prompt text for both engines, so it is comparable across engines: 4K and 16K prompts.
3. **`tools/bench/bench_vs_llama.py run`** — head-to-head through both OpenAI endpoints: identical 4K and 32K
   prompt files (built with this model's tokenizer from the PolyStrata repo docs, 4,000 and 32,000 tokens), 256 new
   tokens, temperatures 0.0 and 0.7, two rounds with the engine order alternating; server-side timings
   (`prompt_per_second`, `predicted_per_second`), VRAM from the amdgpu sysfs counter, RSS from psutil. This is the
   only place where PolyStrata and llama.cpp numbers are compared directly.

The MTP check is the engines' own evidence: llama.cpp logs `creating MTP draft context` and prints `draft acceptance`
per request; PolyStrata logs `drafts accepted N of M` per request.

## Results

### 1. Official suite (`strata_bench.py --long`, PolyStrata)

| Configuration | Actual prompt tokens | Reused | Generated | Runs | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT s median (range) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 | 9 | not measured | 174.0 (159.3-205.7) | 0.53 (0.51-0.59) |
| 4K prompt, fresh | 4,020 | 0 | 24 cap | 3 | 3,505.4 (3,494.7-3,506.9) | not measured | 1.60 (1.59-1.62) |
| 16K prompt, fresh | 16,058 | 0 | 24 cap | 3 | 3,396.5 (3,393.4-3,398.0) | not measured | 5.19 (5.19-5.19) |
| 32K prompt, fresh | 32,049 | 0 | 24 cap | 3 | 3,267.2 (3,267.1-3,268.2) | not measured | 10.26 (10.25-10.26) |
| agent session, follow-up turns | 14,943 (14,919-14,982) at the last turn | 69.1 % hit | up to 64 | 15 | see below | 160.8 (148.8-170.0) | 1.52 (0.97-1.61) |

Suite time after loading: 95 s, zero failed or skipped requests. Per-request data: `results.json`.

Agent session: cache hit 69.1 % (69.1-69.2), earlier-turn tokens read again per session 5, first turn 0.68 s
(0.67-0.74). Turn 1 run 1: prompt 546 read in 217 ms (2,517 tok/s), 31 generated at 197.3 tok/s, drafts 17/20.

### 2. `perf.py` (same client, both engines)

| Engine | Size | Prompt tokens | Prefill tok/s (median) | TTFT ms | Decode tok/s (median) |
| --- | --- | ---: | ---: | ---: | ---: |
| llama.cpp | 4K | 4,470 | 3,034.6 | 1,473 | 103.1 (102.8-114.1) |
| llama.cpp | 16K | 17,629 | 2,880.1 | 6,121 | 100.7 (94.8-105.5) |
| PolyStrata | 4K | 4,470 | 2,462.8 | 1,815 | 145.2 (141.3-155.7) |
| PolyStrata | 16K | 17,629 | 3,032.7 | 5,813 | 155.8 (148.2-159.3) |

(`perf.py` uses its own German filler text; the absolute prefill values differ from the word-list suite above. Use it
only to compare the two engines with each other.)

### 3. Head-to-head (`bench_vs_llama.py`, identical prompts)

| Config | Cell | Temp | n | Prompt tok/s | Decode tok/s | TTFT s | Draft acceptance | VRAM peak MiB (delta) | RSS GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llama.cpp | 4K | 0.0 | 4 | 2,882.5 | 113.31 | 1.41 | 0.46 | 17,511 (+17,300) | 14.9 |
| llama.cpp | 4K | 0.7 | 4 | 2,873.1 | 117.53 | 1.42 | 0.50 | 17,543 (+17,332) | 14.9 |
| llama.cpp | 32K | 0.0 | 2 | 2,502.0 | 96.07 | 12.81 | 0.42 | 17,544 (+17,333) | 19.2 |
| llama.cpp | 32K | 0.7 | 2 | 2,493.1 | 94.96 | 12.86 | 0.41 | 17,544 (+17,333) | 20.0 |
| **PolyStrata** | 4K | 0.0 | 4 | **3,337.4** | **170.30** | **1.22** | 0.72 | 17,414 (+17,203) | 34.8 |
| **PolyStrata** | 4K | 0.7 | 4 | **3,332.2** | **169.65** | **1.22** | 0.74 | 17,414 (+17,203) | 34.8 |
| **PolyStrata** | 32K | 0.0 | 2 | **3,087.3** | **160.55** | **10.39** | 0.70 | 17,415 (+17,204) | 35.1 |
| **PolyStrata** | 32K | 0.7 | 2 | **3,085.7** | **156.25** | **10.39** | 0.68 | 17,415 (+17,204) | 35.1 |

Medians over the requests of both rounds. Relative to llama.cpp, PolyStrata reads the 4K prompt ~16 % and the 32K
prompt ~24 % faster, writes ~47 % faster after 4K and ~66 % faster after 32K, and reaches the first token 14-19 %
sooner, at the same peak VRAM. Its higher RSS (34.8-35.1 GiB vs 14.9-20.0 GiB) is the mapped 21.76 GB PLE table,
which llama.cpp keeps at a lower resident share of the same file.

Per-request data: `bench-vs-llama/raw/*.jsonl`, summary above in `bench-vs-llama/summary.md`, prompts and the machine
config beside them.

## MTP and vision checks

- **MTP (llama.cpp):** log line `common_speculative_init_result: creating MTP draft context against the target model`
  appears at load; every request prints `draft acceptance = 0.25-0.59` (mean draft length 1.8-2.8). Without
  `--spec-type draft-mtp` the engine does not create the draft context (checked in the earlier engine smoke test).
- **MTP (PolyStrata):** enabled by default for Qwen4; the engine log prints `drafts accepted N of M` per request,
  e.g. `30 of 34` on the first 48-token reply and `112-149 of 153-209` in the 4K cells. Acceptance is 68-74 % in the
  head-to-head. Telemetry quirk: `/health` → `engine_info.drafting` says `"off"` even though the per-request
  `timings.draft_n` / `draft_n_accepted` and the log show drafting is active (same quirk the RX 9070 XT report notes).
- **Vision:** a 720x240 PNG reading "QWEN4 VISION 4711 / ISTA GSQ-RCO Testbild" was answered correctly by both
  engines (`vision-probe-llamacpp.txt`, `vision-probe-polystrata.txt`). PolyStrata used its HIP vision binary through
  the CPU encoder (`qwen3vl_merger`, 27 layers, loaded in 0.4 s); llama.cpp used the same mmproj on the GPU.

## Finding: conversation cache + Qwen4 = broken requests (workaround: `--conversation-cache-mib 0`)

With the conversation cache enabled, every answer is followed by `native ERR save idx_pool: invalid argument`, and
every second request then fails with 0 generated tokens. Reproduced with the default sizing (`auto`, 8192 MiB / 4
parked conversations) and with a fixed 8192 MiB, and also with the **production v0.2.20-poly.11 binary**
(`<home>/models/bin/strata-poly`), so it is not a poly.12 regression. With `--conversation-cache-mib 0` the same requests
are clean (0 failures in 3+3+5 runs); the agent suite still reuses its own prompt checkpoints (69.1 % hit).

Suggested next step for the project: reproduce with any Qwen4 GGUF on HIP (`auto` cache, two requests in a row) and
check the Qwen4 QSA index-pool sizing in the snapshot save path. The full log lines are in `engine-log-excerpt.txt`.

## Correctness and limitations

- Speed only. No quality suite (GPQA/LCB/AIME), no NIAH/needle test, no long-context run beyond 64K.
- One card, one session, one model file. The two engines differ in KV quantization (PolyStrata fp16 default vs
  llama.cpp q8_0 here) and in draft depth (MTP n_max 3 vs the engine's own window); the head-to-head is therefore
  "as each engine is configured for this card", not a controlled kernel comparison.
- Not run: DFlash2 drafter, `--ple-direct`, `--basinkv`, `--kv nvfp4` (CUDA only), the Looped-Qwen4 sidecar, vision on
  the GPU encoder, `--batch > 1`.
- The production stack on this PC was not changed; the PolyStrata binary measured here is a test-tree build of
  poly.12, and the llama.cpp binary is the Qwen4 test build.

## Files

| File | What it is |
| --- | --- |
| `results.json` | `strata_bench.py --long`: every request, hardware, config, engine info |
| `engine-log-excerpt.txt` | Sanitized engine log: load, expert cache, per-request timings and draft counts, the idx_pool error |
| `bench-vs-llama/summary.md` | Head-to-head summary table (medians) |
| `bench-vs-llama/raw/*.jsonl` | Every head-to-head request, one JSON object per line |
| `bench-vs-llama/machine.json`, `prompt-4k.txt`, `prompt-32k.txt` | Machine config and the two prompt files used |
| `llama-perf-4k-16k.json`, `poly-perf-4k-16k.json` | `perf.py` raw results for both engines |
| `vision-probe-*.txt` | Vision probe request description and result for both engines |
