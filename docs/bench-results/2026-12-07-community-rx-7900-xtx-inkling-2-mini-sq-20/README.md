# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-07 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB VRAM
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 90.0 GiB; storage: sda     Samsung SSD 860 PRO 2TB sata; zram0; nvme0n1 CT1000T700SSD3          nvme
- OS: Linux 7.3.7-2-cachyos; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.70, commit not a git checkout; engine strata-inkling-0.1.70
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: inkling-2-mini-sq-20
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata-inkling --native Inkling-2-Mini-SQ-20.strata --max-context 65536 --vram-experts-gb 15.68 --ram-experts-gb 0.00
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
| short chat | 44 (43-50) | 0 | 100 (100-100) | 9 | not measured | 83.8 (82.9-84.3) | 0.13 (0.12-0.13) |
| 4K prompt, fresh | 4075 (4075-4075) | 0 (0-0) | 24 cap | 3 | 2601.5 (2595.7-2615.9) | not measured | 1.57 (1.57-1.58) |
| 16K prompt, fresh | 16128 (16128-16128) | 0 (0-0) | 24 cap | 3 | 2511.6 (2504.6-2515.6) | not measured | 6.44 (6.42-6.46) |
| 32K prompt, fresh | 32208 (32208-32208) | 0 (0-0) | 24 cap | 3 | 2330.7 (2323.6-2330.8) | not measured | 13.84 (13.84-13.88) |
| agent session, follow-up turns | 16220 (16206-16254) at the last turn | see below | up to 64 | 3 | see below | 68.3 (65.5-73.8) | 1.77 (0.96-2.62) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.8); earlier-turn tokens read again per session: 261 (196-261) (earlier turns that the cache did not hold; the 15376 (15362-15422) new tokens of the files are read once); first turn (nothing cached) first token: 0.38 s (0.38-0.38). Corpus: `repo_docs` (a9fd55a499a7) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 556 | 0 | 556 | 1318.5 | 0.384 | 81.7 |
| 1 | 5837 | 555 | 5282 | 1976.4 | 2.62 | 73.7 |
| 2 | 7452 | 5836 | 1616 | 1750.2 | 0.963 | 70.6 |
| 3 | 10820 | 7451 | 3369 | 1806.5 | 1.797 | 70.2 |
| 4 | 13093 | 10819 | 2274 | 1809.5 | 1.298 | 67.9 |
| 5 | 16206 | 13124 | 3082 | 1783.2 | 1.772 | 65.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 122 s.
