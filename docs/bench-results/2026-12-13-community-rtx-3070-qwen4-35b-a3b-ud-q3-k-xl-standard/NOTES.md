# Operator notes

The report beside this file is `strata bench run`'s own output, unmodified, including `engine.log`. These notes only
add what the protocol does not record.

## Engine, install and the run config

- The engine is the ready-made `strata-poly` package that setup downloads for this PC (Windows, CUDA); the runner
  ran from a git checkout of the v0.2.20-poly.14 tag (`88dcc0ab1`).
- `strata bench run --profile` started the engine itself, so the run began on a freshly loaded engine (the report:
  "The server had answered no request before this run"). The run config is in [run-config.json](run-config.json)
  (home path shortened to `~`): 131,072-token context, `--expert-profile`, `--basinkv`, `--basinkv-kv-quant wht_int4`,
  `--tail-skip 4`, `--defer-rank 4`, `--ram-experts-mib -1`, `--vram-pool`, no `--threads` option. On Windows the
  server adds `--vram-reserve-mib 640` by default. `args_written` in that file is what setup first wrote; I changed
  the context and added the other options by hand.
- The engine log: "2353 of 10496 routed experts in VRAM (3.4 GiB), 17 CPU threads", a VRAM pool of 3,520 MiB,
  MTP window 8.
- The runner looks for the commit in `terminal/`, one level below the checkout's `.git`, so in a plain git checkout
  it reports the commit as unknown and marks the run nonconforming. I added a temporary `terminal/COMMIT` file with
  the tag's commit for this run. The same check is why the report says "release build". This is the workaround #639
  and #673 used; upstream Strata fixed the lookup in Niko1221/Strata#6312.

## Conditions the report does not see

- The RTX 3070 drives the desktop on two monitors (the Ryzen 9 5900X has no iGPU).
- Right before the run the card showed 4 to 5 % use and 852 MiB of memory in use (`nvidia-smi`); no game or other
  GPU work.

## Sanity checks: 11 of 12

R3 found the right value but answered `archive_code = DELTA-906` where the prompt asked for the value only. Tool
calls passed 4 of 4.

## Decode is measured over reasoning tokens

All nine performance requests reached the 512-token cap while still reasoning (thinking on, `reasoning_effort xhigh`,
the protocol's sampling), so the decode figures are over reasoning tokens.

## Needle recall (not part of the protocol)

`terminal/tools/needle_bench.py --url http://127.0.0.1:8080 --lengths 32k,128k --depths 10,50,90`, the command in
[COMMUNITY_BENCHMARKS.md](../../COMMUNITY_BENCHMARKS.md#optional-correctness-checks), through the same run config
(a fresh server start, after the run above), found **6 of 6**. Raw data in [needle.json](needle.json).

| Label | Actual prompt tokens | Depth 10 % | Depth 50 % | Depth 90 % |
| --- | ---: | --- | --- | --- |
| 32k | 27,998 | found (24.3 s) | found (14.6 s) | found (9.7 s) |
| 128k | 107,601 | found (144.0 s) | found (124.5 s) | found (80.0 s) |

The labels cut the text by characters and come out under the real prompt size; the table gives the measured tokens
(107,603 at depth 10 % of 128k, 27,999 at depth 90 % of 32k).

## What this run does not say

Speed and sanity only. No long-context quality beyond the six needle probes, no comparison against another engine
on the same card. The engine's cache was not emptied between the requests of the run, so prefix reuse and a warm
expert cache within the run are part of the numbers.
