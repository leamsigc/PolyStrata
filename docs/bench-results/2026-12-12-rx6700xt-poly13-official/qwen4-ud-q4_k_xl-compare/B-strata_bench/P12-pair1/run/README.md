# Community benchmark on AMD Radeon

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon, 12 GiB VRAM
- CPU: AMD Ryzen 5 3600 6-Core Processor (6 cores, 10 threads); installed RAM: 56.0 GiB; storage: nvme0n1 INTEL SSDPEKNW010T8                      nvme
- OS: Linux 7.0.14-32-pve; GPU driver: not read; CUDA (driver supports up to): not read
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --clients 2 --long` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 65.6 (58.0-75.1) | 0.80 (0.76-0.84) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 923.7 (886.2-1002.2) | not measured | 4.47 (4.41-4.93) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1232.7 (1228.3-1246.4) | not measured | 13.52 (13.30-13.78) |
| agent session, follow-up turns | 14922 (14916-14938) at the last turn | see below | up to 64 | 3 | see below | 70.1 (61.2-77.8) | 4.49 (2.98-5.30) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.0 % (69.0-69.0); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14142 (14141-14143) new tokens of the files are read once); first turn (nothing cached) first token: 1.83 s (1.82-2.66). Corpus: `repo_docs` (53cd19872111) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 253.1 | 2.658 | 75.7 |
| 1 | 4055 | 559 | 3496 | 666.4 | 5.304 | 61.2 |
| 2 | 5713 | 4115 | 1598 | 637.8 | 2.981 | 69.2 |
| 3 | 9066 | 5761 | 3305 | 795.1 | 4.648 | 76.6 |
| 4 | 11915 | 9116 | 2799 | 794.0 | 4.033 | 69.0 |
| 5 | 14916 | 11968 | 2948 | 744.0 | 4.493 | 70.1 |

### Concurrency: 2 clients

Total 45.8 tok/s (40.5-48.0); first token p50 2.423 s, p95 4.087 s; request latency p50 4.223 s, p95 6.143 s; errors 0. Server parallel slots: 1 (requests beyond that wait their turn).

### Skipped and failed

- skipped 32K: the context is 32768 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 197 s.
