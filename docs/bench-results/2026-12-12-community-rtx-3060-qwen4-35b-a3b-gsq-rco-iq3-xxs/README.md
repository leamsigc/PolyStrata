# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060, 12 GiB VRAM
- CPU: Intel(R) Core(TM) i7-4930K CPU @ 3.40GHz (6 cores, 12 threads); installed RAM: 31.9 GiB; storage: ST2000DM008-2FR102 HDD/SATA; ST1000VX005-2EZ102 HDD/SATA; Storeva Unspecified/USB; CT240BX500SSD1 SSD/SATA
- OS: Windows 11 (10.0.26200); GPU driver: 610.88; CUDA (driver supports up to): 13.3
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=78.71, pcie=gen3 x16, pstate=P2, temp_c=63
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq3_xxs
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly.exe --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 65536 --expert-profile expert-profile.txt --kv q8_0 --vram-reserve-mib 960
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 13.1 (6.1-24.0) | 0.76 (0.46-2.83) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1360.8 (35.9-1379.0) | not measured | 2.97 (2.95-111.93) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1711.4 (92.6-1778.4) | not measured | 9.42 (9.08-173.45) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1716.3 (437.4-1731.8) | not measured | 18.78 (18.69-73.35) |
| agent session, follow-up turns | 14991 (14985-14991) at the last turn | see below | up to 64 | 3 | see below | 19.2 (7.8-44.4) | 3.34 (1.86-190.95) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.2 % (69.2-69.2); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14139 (14139-14139) new tokens of the files are read once); first turn (nothing cached) first token: 1.21 s (1.18-33.72). Corpus: `repo_docs` (7787e1a9c0f9) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 16.2 | 33.716 | 8.8 |
| 1 | 4079 | 589 | 3490 | 18.3 | 190.95 | 16.6 |
| 2 | 5741 | 4142 | 1599 | 14.4 | 111.365 | 7.8 |
| 3 | 9110 | 5804 | 3306 | 18.0 | 183.439 | 10.1 |
| 4 | 11973 | 9173 | 2800 | 15.6 | 179.954 | 10.4 |
| 5 | 14985 | 12036 | 2949 | 20.0 | 147.514 | 15.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 1564 s.
