# Operator notes

The report beside this file is `strata bench run`'s own output, unmodified. These notes only add what the protocol
does not record.

## Sanity checks: 10 of 12

| Run | Passed | Instruction | Retrieval | Tool calls | Not passed |
| --- | ---: | --- | --- | --- | --- |
| 1 | 9/12 | 1/4 | 4/4 | 4/4 | I1, I2, I3 |
| 2 | 10/12 | 2/4 | 4/4 | 4/4 | I2, I3 |
| 3 (this report) | 10/12 | 3/4 | 3/4 | 4/4 | I2, R4 |

Every failure is the same one: `the answer is not one strict JSON value`. The answers themselves are correct, but
wrapped in a fenced code block, which the protocol's strict single-value check rejects:

````text
```json
{"ok": true, "count": 3}
```
````

Tool calls passed 12 of 12 across the three runs and retrieval 11 of 12, so what varies is the formatting of JSON
answers, not the model's ability to follow the task. The failing set moved between runs (I1-I3, then I2-I3, then
I2+R4), which is why it is reported here rather than treated as a fixed defect. Runs 1 and 2 are not part of this
report.

## Engine and install

The run used the release's ready-made RDNA2 HIP package in `terminal/engine-poly/` — commit `7c055a76` (the
v0.2.20-poly.13 tag), engine 0.1.66, with its own bundled ROCm 10.2.0 libs. The git checkout beside it is that tag
plus the two documentation commits of this report, so `strata_commit` in `results.json` names the release the engine
came from, not a locally built binary.

`COMMIT` files were added to the checkout and to the engine package for the protocol to read them; the first two
attempts at this run were marked nonconforming for exactly that reason (no `COMMIT` file, and a skipped model hash in
the first), which is why they are not submitted.

## Decode is measured over reasoning tokens

All nine performance requests reached the 512-token cap while still reasoning (thinking on, `reasoning_effort xhigh`,
the protocol's sampling). The decode figures above are therefore measured over reasoning tokens; no request in the
performance phase produced a finished answer before the cap, which the report's `Capped 3/3` columns show.

## Needle recall (not part of the protocol)

`tools/needle_bench.py --lengths 128k,200k --depths 10,50,90` found **6 of 6** planted facts through the same running
server, 40 to 93 seconds per probe. Raw data in `needle.json`.

| Label | Actual prompt tokens | Depth 10 % | Depth 50 % | Depth 90 % |
| --- | ---: | --- | --- | --- |
| 128k | 107,805 | found (70 s) | found (67 s) | found (40 s) |
| 200k | 166,859 | found (93 s) | found (83 s) | found (61 s) |

The tool's `128k`/`200k` labels cut the text by characters and come out 14 to 18 % under the real prompt size, as its
documentation says; the table gives the measured token counts. Recall holds at about 167K tokens with the q8_0 KV
cache this configuration uses.

## What this run does not say

Speed and sanity only. No long-context quality beyond the six needle probes, no comparison against another engine on
the same card, and one machine. The conversation cache was not emptied between requests, so prefix reuse and a warm
expert cache are part of the numbers — these are not cold-model measurements.
