# Community benchmark: RTX 4080 Laptop 12 GB — Qwen4-35B-A3B ISTA GSQ-RCO IQ3_XXS on poly.12

Measured on 2026-12-08 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4080 Laptop GPU, 12 GiB VRAM
- CPU: 13th Gen Intel(R) Core(TM) i7-13650HX (14 cores, 20 threads); installed RAM: 31.0 GiB; storage: nvme0n1 PC711 NVMe SK hynix 512GB nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- PolyStrata: release **v0.2.20-poly.12** (engine 0.1.66, commit `461eeed`), prebuilt CUDA 13
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=112.95, pcie=gen4 x8, pstate=P0, temp_c=69
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` IQ3_XXS** (3.25 bpw, 15.54 GB) +
  its **Q8_0 n-gram (PLE) table** as shard 2 (21.76 GB). Non-uniform per-tensor quant; the vendor reports
  ~100 % of the base model's task average.
- Context: 262144 tokens; parallel slots: 1
- Settings: `--cache-bias 1.0 --threads 14 --vram-pool --kv nvfp4 --draft-vocab 65536`, **embedded MTP**
  (no DFlash2); **NVFP4 full KV** (576 B/row, no BasinKV); thinking off for the suite; temperature 0
- At load: 7109 / 10240 routed experts in VRAM (7.8 GiB); the 21.8 GB n-gram table stays in page cache

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 138.3 (112.0-164.2) | 0.21 (0.21-0.28) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2089.7 (2086.5-2092.7) | not measured | 1.93 (1.93-1.94) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2729.5 (2723.3-2733.3) | not measured | 5.91 (5.91-5.92) |
| agent session, follow-up turns | 14959 (14958-14960) at the last turn | see below | up to 64 | 3 | see below | 146.8 (133.3-172.5) | 1.95 (1.30-2.67) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.1 % (69.1-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14143 (14142-14143) new tokens of the files are read once); first turn (nothing cached) first token: 0.45 s (0.44-0.63). Corpus: `repo_docs` (53cd19872111) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 925.3 | 0.628 | 131.9 |
| 1 | 4070 | 574 | 3496 | 1314.9 | 2.669 | 144.2 |
| 2 | 5732 | 4133 | 1599 | 962.2 | 1.677 | 135.8 |
| 3 | 9101 | 5795 | 3306 | 1342.5 | 2.476 | 154.1 |
| 4 | 11958 | 9159 | 2799 | 1224.8 | 2.298 | 146.8 |
| 5 | 14959 | 12011 | 2948 | 1371.7 | 2.163 | 145.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 73 s.
