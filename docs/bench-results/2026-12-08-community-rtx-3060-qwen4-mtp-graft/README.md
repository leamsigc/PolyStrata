# Community benchmark on NVIDIA GeForce RTX 3060: Qwen4 MTP graft

Measured on 2026-12-08. **UNOFFICIAL:** PolyStrata main at `d7b01bb`, built from source on this PC. It is not a
release. This compares Unsloth's Qwen4-35B-A3B UD-Q4_K_XL as published (A) against the same file with Unsloth's new
MTP layer grafted in (B).

On this RTX 3060 12 GB (PCIe 3.0, Windows, 64 GB RAM), B drafts more: 2.07 tokens per verify round, against 1.81.
But fewer of its drafts are accepted: 68.9%, against 75.3%. So decode on long answers does not change measurably. Over
36 requests per arm, the median is 53.05 tok/s for A and 51.25 for B, and the mean is 47.92 and 48.11. Paired by
prompt, B is +1.0% and faster on 6 of 12 prompts. Prompt speed is unchanged. Recall is 9/9 needles and 27/27 ladder
cases on both. Main limitation: one PC, three loads per arm.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3060 12 GB (Ampere, sm_86), PCIe 3.0 x16, 170 W power limit.
- CPU: Intel Xeon W-2145, 8 cores and 16 threads, AVX2. RAM: 64 GB (63.6 GiB usable).
- Storage: model files on a local drive. The prewarm read them at 280-800 MB/s.
- OS: Windows 11 Pro (10.0.26300). NVIDIA driver 591.59 (CUDA 13.1).
- PolyStrata main at `d7b01bbf337f03a2e5c20bdeffaea25ace897a28`, **built from source** with the repo's own
  `setup.py --family qwen4 --build`. It is not a release.
- Engine: `strata-poly` 0.1.66, `BUILD.json` `"source": "local"`, archs `[86]`, CUDA 13.1
  ([`A1/setup/BUILD.json`](A1/setup/BUILD.json)). SHA-256 of `strata-poly.exe`: `6df771b9…a0d0`.
- Build toolchain: NVIDIA CUDA Toolkit 13.1.2 (nvcc V13.1.115), Visual Studio Community 2022 17.14
  (MSVC 14.44.35207) with the Windows 11 SDK 10.0.26100, Python 3.12.10. cmake and ninja came from pip in the
  PolyStrata venv.
- Background: the desktop was idle for the whole run, with nobody at the console. Steam and Meta Horizon were closed
  before. One engine was loaded at a time. No `STRATA_*` variables were set.

## Model and configuration

- Model: `unsloth/Qwen4-35B-A3B-GGUF` at `85a51187d937d87d799be9a10fa30732ee31432c`, UD-Q4_K_XL, two shards. This
  is setup's pin.
- **A (original):** shard 1 as downloaded, SHA-256 `c70ce391…7cb8`.
- **B (MTP graft):** a copy of the same shard 1, patched by Unsloth's `MTP/graft_mtp.py`, run unedited
  (`unsloth/Qwen4-35B-A3B-GGUF` main at `252c8a4e`). The result has SHA-256 `df7f699d…21e6`. That equals the shard 1
  Unsloth publishes now.
  - Only the blk.40 (MTP) tensors changed. Header, layout and size are the same.
  - Both arms use the original shard 2. The graft does not touch it.
  - Both shard 1 files were hashed again right before the first load, and both matched.
  - Hashes and the graft's own output: [`MTP-GRAFT/SHA256.txt`](MTP-GRAFT/SHA256.txt).
- Config: written by `setup.py --family qwen4`, unedited for A. B is the same config with `--model` pointing at the
  grafted shard 1 and its own log file.
  - Context 32,768 tokens and one slot. `--conversation-cache-mib auto` (8,192 MiB for up to 4 parked conversations).
    Setup's expert profile.
  - KV and prefill at engine defaults. No vision, no BasinKV.
  - MTP: the embedded layer, with no flag. The engine's per-request lines show drafts offered and accepted in every
    load.
  - 3,695 of 10,496 routed experts in VRAM (7.2 GiB), 11 CPU threads, in every load.
- Sampling: temperature 0 and thinking off in every tool.

Server launch, from the setup-written launcher ([`A1/setup/run-qwen4-ud-q4_k_xl.bat`](A1/setup/run-qwen4-ud-q4_k_xl.bat)),
with install paths replaced by placeholders:

```text
"<main>\terminal\.venv\Scripts\python.exe" "<main>\terminal\serve\server.py" --engine strata --config <config> --port 8099
```

The engine command the server started, from each `engine.log`:

```text
A: <main>\terminal\engine-poly\strata-poly.exe --serve --model <data>\models\qwen4-UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 32768 --expert-profile <data>\packs\qwen4-ud-q4_k_xl\expert-profile.txt --conversation-cache-mib auto
B: <main>\terminal\engine-poly\strata-poly.exe --serve --model <graft>\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 32768 --expert-profile <data>\packs\qwen4-ud-q4_k_xl\expert-profile.txt --conversation-cache-mib auto
```

The configs are in each load's `setup/` folder. The server bound to 127.0.0.1, and the clients ran on the same PC.

## Method

- **Six fresh loads, alternating:** A1, B1, A2, B2, A3, B3, from 10:55 to 12:34 local time. Before each load:
  - The arm's two model files are read once, so they sit in the page cache (`journal/prewarm.txt`). The experts that
    are not in VRAM are read from these files.
  - The same expert-profile snapshot (SHA-256 `48ebb1ac…55eb`) is copied back, and its hash is checked
    (`journal/expert-profile.txt`). The engine rewrites this file while it runs. Without the restore, each load
    would start from the one before.
  - A check that the server answers "ready" (`journal/card-check.txt`).
- **Tools, in this order, per load.** Each tool had a 10-minute limit.
  1. [`run/outcmp.py`](run/outcmp.py): 12 short prompts, temperature 0, top_k 1, up to 256 tokens.
  2. [`run/chatlong.py`](run/chatlong.py): the long-answer test. One warm-up request, which is discarded. Then
     12 streamed requests, one at a time, up to 512 new tokens each. The server has no ignore_eos, so each prompt asks
     for far more than 512 tokens (essays, tutorials, code). All 72 requests stopped at the 512-token cap.
     - Decode tok/s is the engine's own `timings.predicted_per_second`.
     - TTFT is measured at the client, from sending the request to the first piece of answer text.
     - Every prompt starts with a unique tag, so nothing is reused.
  3. `python -u tools/strata_bench.py --url http://127.0.0.1:8099 --clients 2 --long`, run from `terminal/`
     (`A/strata_bench.txt`).
  4. `python -u tools/needle_bench.py --url http://127.0.0.1:8099` (32K), and the same with
     `--lengths 8k,16k,32k --depths 10,50,90` (the ladder).
- **Draft statistics** come from the engine's per-request lines in `engine.log`. The chatlong figures use only the
  lines with at least 400 generated tokens. Those are the 12 chatlong requests of each load; nothing else in the
  suite generates that much. "Tokens per verify round" is generated / (generated − accepted).
- **Warm-up after a fresh load.** In every load, decode is slower on chatlong requests 1-5 and faster on 6-12:

  | Arm | Requests 1-5, median (range) | Requests 6-12, median (range) |
  | --- | --- | --- |
  | A | 31.5 (22.6-54.3) tok/s | 57.7 (49.3-62.3) tok/s |
  | B | 36.2 (24.2-40.9) tok/s | 57.7 (50.5-64.5) tok/s |

  This fits the engine's expert placement warming up after a load. Prompt position and prompt content are mixed, so
  a pooled median depends on both. Both arms start from the same profile and send the same 12 prompts in the same
  order. So the fairest comparison is **paired by prompt**: B's mean against A's mean for the same prompt, over the
  three loads each.
- **Memory:** VRAM in use after every load was 11,173 MiB. Free RAM after load was 43,857-47,884 MiB, and never
  below 44 GiB during the run (`loads.csv`, `metrics/`).
- **Earlier attempts.** This is a rerun of an earlier attempt on the same PC earlier that night (02:39-03:32), with the
  same build, launch line, prewarm and profile snapshot. That run had two loads per arm. Its only chat test was
  strata_bench's, about 100 tokens per answer, which was too short to settle decode. This rerun adds a third load per
  arm and chatlong. The attempts before that were not used:
  - Attempt 1 read the experts from a cold disk (about 7 tok/s). That led to the prewarm.
  - Attempt 2 found that the engine rewrites the expert profile during a run. That led to the snapshot restore.
  - Attempt 3 ran, but the restore had silently failed in every load. That led to the hash check.
  - Attempt 4 was stopped before any load.

## Results

Chatlong pooled over three loads per arm. The 4K and 16K rows are strata_bench's fresh prompts, 3 per load, pooled.

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| A, long answers (chatlong) | 47-62 | 0 | 512 | 36 | not reported (prompts under 64 tokens) | 53.05 (22.6-62.3) | 1.30 (0.71-11.31) |
| B, long answers (chatlong) | 47-62 | 0 | 512 | 36 | not reported (prompts under 64 tokens) | 51.25 (24.2-64.5) | 1.57 (0.75-7.34) |
| A, 4K prompt | 4,020 | 0 | 24 | 9 | 1,093.4 (1,063.2-1,102.9) | not measured | 3.75 (3.69-3.82) |
| B, 4K prompt | 4,020 | 0 | 24 | 9 | 1,092.9 (1,063.7-1,100.8) | not measured | 3.73 (3.69-3.82) |
| A, 16K prompt | 16,058 | 0 | 24 | 9 | 1,324.2 (1,119.1-1,336.9) | not measured | 12.26 (12.10-14.39) |
| B, 16K prompt | 16,058 | 0 | 24 | 9 | 1,333.4 (1,147.8-1,338.3) | not measured | 12.18 (12.08-14.02) |

Long-answer decode, mean over the 36 requests: A 47.92, B 48.11 tok/s.

Drafting during the chatlong requests:

| | A | B |
| --- | ---: | ---: |
| Tokens per verify round, pooled | 1.81 | 2.07 |
| Tokens per verify round, per load | 1.84 / 1.82 / 1.78 | 2.05 / 2.08 / 2.08 |
| Drafts offered per round, pooled | 1.08 | 1.55 |
| Draft acceptance, pooled | 75.3% | 68.9% |
| Draft acceptance, per load | 72.7 / 77.8 / 75.7% | 70.7 / 69.3 / 66.7% |
| Chatlong decode median, per load (tok/s) | 49.5 / 51.75 / 55.65 | 52.3 / 53.35 / 50.65 |

Paired by prompt (mean decode over the three loads of each arm, tok/s):

| Prompt | A | B | B vs A |
| ---: | ---: | ---: | ---: |
| 1 | 27.97 | 31.00 | +10.8% |
| 2 | 30.53 | 37.53 | +22.9% |
| 3 | 43.27 | 40.13 | −7.2% |
| 4 | 28.50 | 26.50 | −7.0% |
| 5 | 44.37 | 38.17 | −14.0% |
| 6 | 60.27 | 59.07 | −2.0% |
| 7 | 51.50 | 50.93 | −1.1% |
| 8 | 52.97 | 54.50 | +2.9% |
| 9 | 59.13 | 62.97 | +6.5% |
| 10 | 58.00 | 57.07 | −1.6% |
| 11 | 58.20 | 58.50 | +0.5% |
| 12 | 60.37 | 61.00 | +1.0% |
| Mean | | | +1.0% (B faster on 6 of 12) |

The large swings are on prompts 1-5, during the warm-up. On prompts 6-12, B is within −2.0% to +6.5% of A.

strata_bench's other tests, median of the three per-load medians (range of the per-load medians):

| | A | B |
| --- | --- | --- |
| Agent decode tok/s (prompts 546-14,948 tokens, 0-12,000 reused, up to 64 new) | 65.3 (64.5-68.1) | 66.8 (65.8-69.7) |
| Agent cache hit | 69.04% | 69.04% |
| 2 clients, total tok/s (128 new tokens each) | 45.88 (44.19-47.7) | 46.43 (46.04-48.54) |

Agent decode and the 2-client total differ by 1-2%, inside the load-to-load range.

Load time to a ready server: A 44-48 s, B 36 s. Every load had both shards in the page cache.

Files:

- [`SUMMARY.csv`](SUMMARY.csv): every number per load and pooled. [`CHATLONG.csv`](CHATLONG.csv): all 72 long-answer
  requests. [`NEEDLE.csv`](NEEDLE.csv), [`OUTPUT-COMPARE.csv`](OUTPUT-COMPARE.csv), [`loads.csv`](loads.csv).
- One folder per load (`A1` … `B3`):
  - `setup/`: config, launcher and `BUILD.json`.
  - `chatlong/`, `outcmp/`, `needle/`: each tool's output.
  - `A/`: strata_bench's console output, report and `results.json`.
  - `engine.log`: the engine's per-request lines.
  - `metrics/`: `/metrics` and `/health` before and after, VRAM and RAM samples.
  - `journal/`: server output, prewarm, profile restore and card check.
  - `experts-at-load.txt`, `loads.csv`, `tools-index.csv` (exit codes).
- [`journal/RunAll2.txt`](journal/RunAll2.txt): the sequence log. [`FAILURES.txt`](FAILURES.txt): incidents and
  notes.
- [`SHA256SUMS`](SHA256SUMS): hashes of every file here except this README, as exported from the run.
- Not included: the PowerShell harness, the expert profile after each load (its hash is in `journal/expert-profile.txt`)
  and Unsloth's `graft_mtp.py` (its hash is in `MTP-GRAFT/SHA256.txt`).

Failures: none. No stop rule triggered. Every tool exited 0 in every load. There were no OOM, CUDA or crash lines.
GPU max 48 °C.

## Correctness and limitations

- **Recall:** needle 32K (28,044-28,045 prompt tokens) at depths 10/50/90, 3/3 in every load. Ladder 8K/16K/32K
  (7,325-28,045 tokens) at depths 10/50/90, 9/9 in every load. That is 9/9 and 27/27 per arm.
- **Same answers?** Not settled. Greedy output is not reproducible across fresh loads of the same model on this
  build: A against A is identical on 2-6 of the 12 outcmp prompts, B against B on 3-5, and A against B on 2-6. So a
  difference between A and B cannot be put down to the graft. This neither confirms nor rules out "the output stays
  the same".
- **One PC.** One RTX 3060 with most experts outside VRAM, in one morning session of about two hours. Three loads
  per arm. A
  card that holds more experts, or a faster PCIe link, may give a different result.
- **The draft counters are not split.** The engine counts MTP drafts and prompt-lookup drafts together. Prompt-lookup
  drafts do not depend on the MTP weights, so the A/B change in drafting comes from the MTP layer. But the per-source
  acceptance is not measured.
- **Why the extra drafts do not help here is not measured.** A likely reason: each extra drafted token costs an MTP
  pass and a longer verify batch. With experts partly outside VRAM, that may cancel the extra accepted tokens.
- **strata_bench's 100-token chat** is 65.6-70.4 tok/s here and 42.9-53.6 in the earlier attempt. In this rerun it
  runs after outcmp and chatlong, about 4.5 minutes of generation, so the experts are warmer. The two runs' numbers
  are not comparable. The earlier attempt's data is not part of this folder.
- **Not tested:** thinking on, sampling above temperature 0, contexts above 32K, other quantizations, and Linux.
