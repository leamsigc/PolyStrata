# Strata standard benchmark: AMD Radeon RX 7900 XTX

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261212T023102Z-33447a4f`, started 2026-12-12T02:31:02Z. **Status: complete.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

## Hardware and software

- GPU: AMD Radeon RX 7900 XTX
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor; RAM: 91.9 GiB
- Storage of the model files: not measured
- OS: CachyOS 7.3.8-1-cachyos; drivers: gpu-driver 7.3.8-1-cachyos; runtime: rocm 10.2.0
- Strata commit: `7c055a76967ea96006c82a996472f66daf0cad96`; engine 0.1.66; release build
- Background work: desktop rendered on the iGPU (KWin), no display output on the RX 7900 XTX; nothing else on the card

## Model and configuration

- Model: qwen4-35b-a3b-ista-iq3_xxs; quantization IQ3_XXS; revision 59927ab1c064e8e822557d052bc92023ec7e26c3; source revision not measured
- Files: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` `6c9edd5ee7913f23...`; `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` `537fac733dd30320...`
- Track: **custom** (production llama-swap run config: 256K, --kv-whole, --vram-reserve-mib 0, --conversation-cache-mib auto, --expert-profile, STRATA_QWEN4_DRAFT_HEAD2=1)
- Context 262144 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 10 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 182.8 (182.0-194.5) n=3 | 0.51 (0.44-0.55) n=3 | not measured | 3.3 (3.1-3.3) n=3 | 3/3 |
| prompt-4k | 3484.8 (3483.6-3513.7) n=3 | 161.1 (149.5-176.3) n=3 | 1.52 (1.51-1.56) n=3 | not measured | 4.7 (4.5-4.9) n=3 | 3/3 |
| prompt-16k | 3448.5 (3438.4-3455.1) n=3 | 161.4 (161.1-167.7) n=3 | 5.12 (5.10-5.15) n=3 | not measured | 8.3 (8.2-8.3) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **10 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | pass | the expected JSON value |
| I2 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I3 | pass | the expected JSON value |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
