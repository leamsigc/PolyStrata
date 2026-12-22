# Operator notes

The report beside this file is `strata bench run`'s own output, unmodified. These notes only add what the protocol
does not record.

## Engine, install and the run config

- `strata-poly` was built from source at the v0.2.20-poly.13 tag (`7c055a76`) for gfx1100 with the HIP backend
  (`-DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100`, ROCm 10.2.0 from the system). The report's
  "release build" means the tagged source, not the ready-made package.
- The server ran on `127.0.0.1:8095` with the same run config this PC uses every day; it is in
  [run-config.json](run-config.json) (home path shortened to `~`). In short: 256K context, `--kv-whole`,
  `--vram-reserve-mib 0`, `--conversation-cache-mib auto` (8,192 MiB for up to 4 parked conversations),
  `--expert-profile`, `--threads 12`, `STRATA_QWEN4_DRAFT_HEAD2=1`, no `--kv` option (the engine's default KV cache).
  All 10,496 of 10,496 routed experts were in VRAM; MTP window 8.
- The runner looks for the commit in `terminal/` (`bench_facts.ROOT` is `terminal/`, one level below the checkout's
  `.git`), so in a plain git checkout it reports the commit as unknown and marks the run nonconforming. My first run
  was nonconforming for exactly that reason; I added a `terminal/COMMIT` file with the tag's commit and ran the
  standard suite again on the same server config. That second run is this report. The first one is not submitted.

## Conditions the report does not see

- The desktop is rendered on the CPU's iGPU (Radeon 610M) and the monitor is plugged into the iGPU; the RX 7900 XTX
  drives no display and runs nothing else.

## Sanity checks: 10 of 12

| Run | Passed | Not passed |
| --- | ---: | --- |
| 1 (nonconforming, commit unknown) | 9/12 | I2, I3, R4 |
| 2 (this report) | 10/12 | I2, R4 |

Every failure is `the answer is not one strict JSON value`: the JSON answer is wrapped in a fenced code block, as in
#639 on an RX 6900 XT with the same file. Tool calls passed 8 of 8 across both runs.

## Decode is measured over reasoning tokens

All nine performance requests reached the 512-token cap while still reasoning (thinking on, `reasoning_effort xhigh`,
the protocol's sampling), so the decode figures are over reasoning tokens.

## Needle recall (not part of the protocol)

`terminal/tools/needle_bench.py --lengths 128k,200k,256k --depths 10,50,90`, through the same server config
(first server start, before the run above), found **9 of 9**. Raw data in [needle.json](needle.json).

| Label | Actual prompt tokens | Depth 10 % | Depth 50 % | Depth 90 % |
| --- | ---: | --- | --- | --- |
| 128k | 107,805 | found (34 s) | found (35 s) | found (19 s) |
| 200k | 167,729 | found (51 s) | found (33 s) | found (33 s) |
| 256k | 211,126 | found (67 s) | found (40 s) | found (32 s) |

The labels cut the text by characters and come out under the real prompt size; the table gives the measured tokens.

## Same-day `tools/strata_bench.py` runs (not part of the protocol)

[strata-bench/](strata-bench/) holds the summary of a `strata_bench.py --runs 3 --long` series on this PC the same
day (the same model, `--conversation-cache-mib 0`, two passes in mirrored order, medians). With the run config above
(arm "A MTP+HEAD2"), poly.13:

| Prompt 4K | Prompt 16K | Prompt 32K | Short chat | Agent session | Drafts kept |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3,630 | 3,587 | 3,548 | 175.1 | 175.7 | 70.8 % |

The summary also holds a drafter comparison on poly.13 (`--dmtp` with Piggy12/Qwen4-35B-A3B-dmtp, DFlash2 with
RadixArk/Qwen4-35B-A3B-Dflash2, MTP with `--draft-vocab-file` and `--draft-head-q4`); none was faster than the run
config above on this card. That is one card and one model; I report it, I did not look for the cause.

## What this run does not say

Speed and sanity only. No long-context quality beyond the nine needle probes, no comparison against another engine
on the same card. The conversation cache was on and not emptied between requests, so prefix reuse and a warm expert
cache are part of the numbers.
