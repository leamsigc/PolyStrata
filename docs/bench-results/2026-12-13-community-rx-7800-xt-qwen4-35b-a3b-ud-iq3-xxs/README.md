# Community benchmark on AMD  Radeon RX 7800 XT

Measured on 2026-12-13 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD  Radeon RX 7800 XT, 16 GiB VRAM
- CPU: 13th Gen Intel(R) Core(TM) i5-13600KF (14 cores, 20 threads); installed RAM: 31.8 GiB; storage: CF600 1TB SSD/NVMe; SD Card Reader Unspecified/USB; LIO-ORG LUN-9c1575fc-a3 Unspecified/iSCSI
- OS: Windows 11 (10.0.26300); GPU driver: 32.0.32029.2010; CUDA (driver supports up to): not read
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-iq3_xxs
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 75.6 (56.2-87.1) | 0.34 (0.27-0.66) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1530.4 (1461.1-1551.3) | not measured | 2.64 (2.60-2.77) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1818.4 (1810.0-1832.1) | not measured | 8.89 (8.78-8.91) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1919.3 (1875.6-1921.7) | not measured | 16.73 (16.72-17.11) |
| agent session, follow-up turns | 14973 (14939-14973) at the last turn | see below | up to 64 | 3 | see below | 89.6 (65.8-103.0) | 2.57 (1.57-2.87) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.1 % (69.1-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14139 (14138-14139) new tokens of the files are read once); first turn (nothing cached) first token: 0.67 s (0.61-0.72). Corpus: `repo_docs` (7787e1a9c0f9) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 770.8 | 0.721 | 73.5 |
| 1 | 4067 | 577 | 3490 | 1289.1 | 2.733 | 65.8 |
| 2 | 5729 | 4130 | 1599 | 897.0 | 1.84 | 78.7 |
| 3 | 9098 | 5792 | 3306 | 1160.9 | 2.873 | 77.1 |
| 4 | 11961 | 9161 | 2800 | 1141.9 | 2.477 | 66.8 |
| 5 | 14973 | 12024 | 2949 | 1138.1 | 2.627 | 89.6 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 166 s.

## Notes from the submitter

First AMD (HIP) benchmark of `strata-poly` on the Qwen4 shape as far as I know, and a fresh one measured on PolyStrata itself — the earlier #438 was closed because it reported upstream `strata` numbers.

- **Build**: `setup.py --family qwen4 --model UD-Q2_K_XL --gguf-dir <existing shards> --build` compiled `strata-poly` for **gfx1101** with ROCm 10.2.0a20260930 from the TheRock wheels (engine 0.1.66). Model: Unsloth `Qwen4-35B-A3B-UD-IQ3_XXS`, whose size setup does not offer; it runs from a hand-written config that points `--model` at the shard 1 GGUF (shard 2 is mapped automatically).
- **Configuration**: `--kv q8_0 --vram-pool --vram-reserve-mib 256 --threads 16`, `STRATA_RAM_KEEP_GIB=4`, `STRATA_HIP_WMMA=1` plus the other 11 switches of `gfx11_discrete_wmma_env()` (they are off by default on Windows), `STRATA_POLY_PREFILL_FAST=1`, context 262,144, embedded MTP on.
- **What moved the numbers on this card** (8K fresh prompt, medians of 3, same engine):

| Change | Effect |
| --- | ---: |
| `--vram-pool` (default `--kv-whole`): experts 2,895 → **7,191** (9.4 GiB) | decode 76 → 93 |
| `--kv q8_0` (setup wrote no `--kv`, so fp16): expert-cache hit 39% → **95%** | — |
| `STRATA_HIP_WMMA=1` (off by default on Windows) | prefill +9.5% |
| `STRATA_POLY_PREFILL_FAST=1` (prompt batch 1024 → 2048) | prefill +1.5% |
| `--no-prompt-int8` | prefill 1650 → **561**: the int8 prompt kernels are essential here |
| DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, sha-verified) | decode 81.6 against MTP's 89.2 — slower on gfx1101 |
| `--basinkv` | 74K prompt prefill 1,688 → **604**: much slower; left off |
- **Against the upstream engine** on the same card, model and prompts: `strata-poly` read a 9,095-token fresh prompt at **1,680 tok/s** and wrote at **86.2 tok/s**, where upstream `strata` (the qwen4exp engine from #7774, the same IQ3_XXS pack) did 1,521 and 76.4. An earlier, less controlled comparison that suggested the opposite is the reason I re-ran it A/B.
- **MTP**: embedded `blk.40` is accepted 60–90% of the time here (the sidecar path on upstream `strata` is the 0%-acceptance bug #7852; this engine is unaffected).
- **Vision**: works on AMD with the CPU reader (`strata-vision`, built from `terminal/tools/vision`): a 640x480 test picture is 344 prompt tokens and 4.4 s, answered correctly. Setup leaves images off on AMD, so the `"vision"` block was added by hand.
- **Not run**: output parity against another runtime (checked by eye), `--batch`, a second card, and prompts above 74K tokens on this build.
