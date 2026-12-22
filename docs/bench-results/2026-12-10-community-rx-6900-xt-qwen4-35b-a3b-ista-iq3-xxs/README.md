# Community benchmark on AMD Radeon RX 6900 XT

Measured on 2026-12-10 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 6900 XT, 16 GiB VRAM
- CPU: AMD Ryzen 7 5800X 8-Core Processor (8 cores, 16 threads); installed RAM: 31.3 GiB; storage: sda     Samsung SSD 860 PRO 2TB sata; sdb     Samsung SSD 860 PRO 2TB sata; zram0; nvme0n1 WDC WDS100T2B0C-00PXH0  nvme; nvme1n1 WDC WDS100T2B0C-00PXH0  nvme
- OS: Linux 7.3.8-1-cachyos; GPU driver: not read; CUDA (driver supports up to): not read
- PolyStrata: **v0.2.20-poly.13** (tag commit `7c055a76967ea96006c82a996472f66daf0cad96`), the release's ready-made
  RDNA2 HIP package (`strata-poly` for gfx1030/gfx1031/gfx1032, ROCm 10.2.0a20260930 bundled); engine 0.1.66, binary
  75,913,680 bytes. Installed by `setup.py --family qwen4-gsq --model IQ3_XXS`; engine taken from `engine-poly/`.
- Background workloads: nothing else used the GPU. The server also serves the owner's agent session, so the run was
  repeated once with the server idle; the numbers below are that second run (the first, taken while a session was
  active, showed TTFT outliers of 62 s and 187 s on queueing alone).

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ista-iq3_xxs
- Context: 204800 tokens; parallel slots: 1
- Settings: setup's configuration for this PC, unchanged; thinking off for the suite; temperature 0. Engine arguments
  (from `engine-log-excerpt.txt`): `--max-context 204800 --kv q8_0 --kv-whole --vram-reserve-mib 2048
  --conversation-cache-mib 8192 --conversation-cache-slots 4 --conversation-cache-min-free-mib 4096 --threads 8
  --ram-experts-mib -1 --expert-profile …/packs/qwen4-gsq-iq3_xxs/expert-profile.txt --ple-direct
  --ple-gguf …/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --stage-ring 1 --stage-next 1 --pin-workers auto`. The PLE n-gram
  table (20.27 GiB) is read from disk (`direct`), not mapped; 5,467 of 10,496 routed experts were in VRAM at load
  (6.0 GiB), 5,581 (6.08 GiB) once the caches settled, with 2,035 MiB of VRAM left free; MTP ran at window 8
  (cumulative confidence threshold 0.44).

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 106.5 (98.0-132.2) | 0.51 (0.47-0.56) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1885.5 (1714.2-1895.7) | not measured | 2.40 (2.38-2.44) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2170.6 (2168.9-2180.0) | not measured | 7.66 (7.62-7.66) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 2181.9 (2160.5-2183.4) | not measured | 14.99 (14.98-15.13) |
| agent session, follow-up turns | 14956 (14940-14978) at the last turn | see below | up to 64 | 3 | see below | 110.6 (98.2-135.8) | 2.49 (1.54-2.65) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.1 % (69.1-69.2); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14137 (14137-14139) new tokens of the files are read once); first turn (nothing cached) first token: 0.91 s (0.90-0.93). Corpus: `repo_docs` (7787e1a9c0f9) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 815.7 | 0.932 | 104.5 |
| 1 | 4050 | 560 | 3490 | 1470.6 | 2.483 | 109.1 |
| 2 | 5712 | 4113 | 1599 | 1272.7 | 1.539 | 98.2 |
| 3 | 9081 | 5775 | 3306 | 1414.8 | 2.627 | 107.9 |
| 4 | 11937 | 9138 | 2799 | 1453.1 | 2.218 | 123.9 |
| 5 | 14940 | 11992 | 2948 | 1348.6 | 2.486 | 117.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Long-context decode (256+ tokens, not the 24-token rows above)

`tools/strata_bench.py` asks the 4K/16K/32K prompts for 24 new tokens only, so its summary marks decode as "not
measured" there — 24 tokens are three MTP windows and the first token after a long prefill dominates them. To get a
decode figure that means something at depth, these six requests were sent separately (the same live server, thinking
off, `temperature 0`, `max_tokens 320`). Every prompt starts with a unique tag, so no run reuses another's prefix:
`reused_tokens` was 0 in all six.

| Prompt | Prompt tokens | Prefill tok/s | Generated | Decode tok/s, median (runs) |
| --- | ---: | --- | ---: | --- |
| 24K | 23,991 (23,988-23,992) | 2,018 (1,998-2,054) | 320 (320-320) | 88.8 (87.6, 108.0, 87.6) |
| 47K | 46,888 (46,887-46,890) | 1,788 (1,198-1,873) | 320 (320-320) | 84.8 (104.3, 76.6, 84.8) |

Decode falls from 88.8 tok/s at about 24K to 84.8 at about 47K (-4.5%); prefill from 2,018 to 1,788 (-11%). The
spread inside a row is large (decode 76.6 to 104.3, prefill 1,198 to 1,873) — three runs on a card that also drives
the desktop, so treat a single number as indicative and the pair of rows as the finding. MTP accepted 60-83 % of its
drafts in these runs.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 141 s.
