# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-07 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB VRAM
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 90.0 GiB; storage: sda     Samsung SSD 860 PRO 2TB sata; zram0; nvme0n1 CT1000T700SSD3          nvme
- OS: Linux 7.3.7-2-cachyos; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.75.0, commit not a git checkout; engine strata-inkling-0.1.73
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: inkling-2-mini-sqv2-20
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata-inkling --native Inkling-2-Mini-SQv2-20.strata --max-context 65536 --vram-experts-gb 15.68 --ram-experts-gb 0.00
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 44 (43-50) | 0 | 100 (100-100) | 9 | not measured | 96.9 (93.7-164.8) | 0.13 (0.13-0.13) |
| 4K prompt, fresh | 4075 (4075-4075) | 0 (0-0) | 24 cap | 3 | 2591.7 (2584.2-2598.4) | not measured | 1.58 (1.58-1.59) |
| 16K prompt, fresh | 16128 (16128-16128) | 0 (0-0) | 24 cap | 3 | 2503.8 (2502.5-2506.1) | not measured | 6.46 (6.45-6.46) |
| 32K prompt, fresh | 32208 (32208-32208) | 0 (0-0) | 24 cap | 3 | 2326.4 (2324.1-2327.7) | not measured | 13.87 (13.86-13.88) |
| agent session, follow-up turns | 17003 (16982-17016) at the last turn | see below | up to 64 | 3 | see below | 82.1 (70.0-98.3) | 1.82 (0.98-2.95) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.4 % (71.3-71.5); earlier-turn tokens read again per session: 197 (197-260) (earlier turns that the cache did not hold; the 16150 (16130-16171) new tokens of the files are read once); first turn (nothing cached) first token: 0.40 s (0.39-0.40). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 556 | 0 | 556 | 1296.3 | 0.396 | 128.7 |
| 1 | 6582 | 555 | 6027 | 2017.9 | 2.937 | 89.0 |
| 2 | 8197 | 6581 | 1616 | 1716.2 | 0.985 | 83.8 |
| 3 | 11565 | 8196 | 3369 | 1891.7 | 1.828 | 77.6 |
| 4 | 13860 | 11564 | 2296 | 1782.1 | 1.367 | 98.3 |
| 5 | 16982 | 13900 | 3082 | 1748.6 | 1.835 | 73.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 119 s.
