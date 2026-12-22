# Community benchmark on NVIDIA GeForce RTX 2060 SUPER

Measured on 2026-12-09 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 2060 SUPER, 8 GiB VRAM
- CPU: AMD Ryzen 5 5600G with Radeon Graphics (6 cores, 12 threads); installed RAM: 31.4 GiB; storage: WALRAM 1TB SSD/NVMe; WDC WD10EZEX-08WN4A0 HDD/SATA
- OS: Windows 11 (10.0.26200); GPU driver: 621.24; CUDA (driver supports up to): 13.5
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=175.00, power_draw_w=74.20, pcie=gen3 x16, pstate=P2, temp_c=74.50
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-iq2_xs
- Context: 131072 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 75.2 (64.0-87.2) | 0.70 (0.60-0.83) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 701.0 (699.1-711.1) | not measured | 5.76 (5.68-5.79) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 743.9 (742.9-747.5) | not measured | 21.65 (21.50-21.66) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 679.2 (666.5-685.4) | not measured | 47.29 (46.79-48.11) |
| agent session, follow-up turns | 14913 (14884-14915) at the last turn | see below | up to 64 | 3 | see below | 73.7 (69.7-82.7) | 7.28 (3.79-7.65) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.0 % (69.0-69.0); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14142 (14141-14142) new tokens of the files are read once); first turn (nothing cached) first token: 1.56 s (1.54-1.59). Corpus: `repo_docs` (53cd19872111) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 344.1 | 1.593 | 55.7 |
| 1 | 4052 | 556 | 3496 | 483.7 | 7.25 | 69.7 |
| 2 | 5714 | 4115 | 1599 | 355.5 | 4.546 | 72.4 |
| 3 | 9075 | 5770 | 3305 | 433.5 | 7.653 | 82.7 |
| 4 | 11921 | 9122 | 2799 | 418.9 | 6.708 | 76.8 |
| 5 | 14915 | 11967 | 2948 | 406.4 | 7.277 | 74.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 371 s.
