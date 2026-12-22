# Community benchmark on NVIDIA GeForce RTX 3060 <host> GPU

Measured on 2026-12-15 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060 <host> GPU, 6 GiB VRAM
- CPU: AMD Ryzen 5 5600H with Radeon Graphics (6 cores, 12 threads); installed RAM: 30.2 GiB; storage: zram0; nvme0n1 INTEL SSDPEKNW512GZL nvme
- OS: Linux 7.3.4-202.nobara.fc44.x86_64; GPU driver: 620.70.06; CUDA (driver supports up to): 13.5
- PolyStrata: project 0.1.66, commit d729601e; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=60.91, pcie=gen3 x8, pstate=P0, temp_c=62.06
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: swift-qwen4-35b-a3b-iq4_xs
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 64.6 (58.3-76.0) | 0.69 (0.66-0.73) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 690.4 (689.8-691.4) | not measured | 5.84 (5.82-5.85) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1309.8 (1307.2-1314.6) | not measured | 12.33 (12.24-12.35) |
| agent session, follow-up turns | 14976 (14971-14985) at the last turn | see below | up to 64 | 3 | see below | 56.2 (27.4-74.6) | 5.16 (3.29-8.58) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.1 % (69.0-69.2); earlier-turn tokens read again per session: 5 (5-69) (earlier turns that the cache did not hold; the 14150 (14149-14151) new tokens of the files are read once); first turn (nothing cached) first token: 1.47 s (1.45-2.17). Corpus: `repo_docs` (385bf60361b7) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 259.4 | 2.166 | 43.2 |
| 1 | 4079 | 577 | 3502 | 590.4 | 5.938 | 27.4 |
| 2 | 5741 | 4142 | 1599 | 474.8 | 3.389 | 48.2 |
| 3 | 9110 | 5804 | 3306 | 634.3 | 5.22 | 33.9 |
| 4 | 11973 | 9173 | 2800 | 545.2 | 5.157 | 44.0 |
| 5 | 14985 | 12036 | 2949 | 582.6 | 5.081 | 69.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Notes on this machine

- This is the **laptop** RTX 3060 with 6 GiB, not the 12 GiB desktop card of the
  `2026-12-13-rtx3060-poly14-official` report. The model and its experts stream
  from RAM and the NVMe here, so the two are not comparable.
- On AC power, nothing else running, idle desktop. The laptop exposes no
  adjustable power limit (`nvidia-smi` reports N/A).
- Model files on the internal NVMe (INTEL SSDPEKNW512GZL); 30.2 GiB RAM, no swap
  used during the suite.
- The model is a community fine-tune (Swift-Qwen4-35B-A3B, IQ4_XS, two shards)
  with a Q8 engram table, not the base Qwen4 file.
- Engine flags: `--kv q8_0 --defer-rank -1 --threads 6 --ple-direct
  --prompt-batch 2048 --vram-reserve-mib 256 --vram-pool
  --conversation-cache-mib 4096`, context 131072, one slot. Drafting is at the
  engine's default; no drafting flag is set.
- The agent-session decode median has a wide range (27.4 to 74.6 tok/s) because
  the turns differ in how much of the prompt the conversation cache held. The
  short-chat figure is the steadier decode number.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 187 s.
