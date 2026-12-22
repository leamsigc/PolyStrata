# Community benchmark on AMD Radeon RX 6700 XT: poly.13 at setup defaults

Measured on 2026-12-12 (UTC) by @firetussin. Four models on PolyStrata **v0.2.20-poly.13** (`7c055a76`) with the
ready-made rdna2 HIP engine `strata-poly` 0.1.66, downloaded by `setup.py` itself. **Every config was written by
poly.13's own `setup.py` with its defaults for this PC, and nothing was edited by hand.** The method is the one of the
poly.10 baseline on this card ([#452](https://github.com/simplexai-labs/PolyStrata/pull/452)). The release notes say
the HIP packages were "not executed on physical AMD". **As far as we know, this is the first run of the poly.13 rdna2
package on a physical AMD card.** poly.12 was installed beside it and measured the same day, on the same models, for a
same-day comparison. Main limitation: one card, one attempt per config, speed only, and only 4 of the 10 standard
models (see [Models not run](#models-not-run)).

## Hardware and software

- GPU: AMD Radeon RX 6700 XT 12 GB (gfx1031), PCIe 4.0 x16, stock power cap.
- CPU: Ryzen 5 3600 (6 cores, 10 threads visible to the container). RAM: 56 GiB visible to the container. Storage:
  NVMe SSD.
- OS: Debian 13 in an LXC container on Proxmox VE 9. Driver: the in-tree amdgpu of kernel 7.0.14-32-pve. ROCm
  10.2.0a20260930, bundled with the engine. No kernel, driver or OS change was made for this run.
- PolyStrata v0.2.20-poly.13, tag commit `7c055a76967ea96006c82a996472f66daf0cad96`: a fresh checkout, with the server
  venv from its `requirements.txt` (the same packages as poly.12's venv, `PACKAGE/pip-freeze-vs-p12.diff` is empty).
- Engine: release binary `strata-poly-linux-x64-hip-rdna2-71eddb27e6111acd.tar.gz` (183,100,795 bytes, SHA-256
  `90b33f22…55e8`), equal to the GitHub asset digest and the release notes. `BUILD.json`: engine 0.1.66, source
  `71eddb27e6111acd`, archs gfx1030/1031/1032, bundled ROCm 10.2.0a20260930, vision none.
- Package check (`PACKAGE/package-check.txt`): the installed `engine-poly/` is identical to the tarball (460 files),
  `strata-poly --help` exits 2 as expected, and `ldd` finds 0 missing libraries.
- Comparison build: v0.2.20-poly.12 (`461eeed`, rdna2 package `12b1aa6e`, engine 0.1.66), as installed for
  [#574](https://github.com/simplexai-labs/PolyStrata/pull/574), with configs written by poly.12's own `setup.py`.
- Background workloads: this PC's own PolyStrata server was stopped for the whole run (07:30:14Z to 08:54:01Z), and
  nothing else used the GPU.

## Model and configuration

Four configs, in run order:

- Qwen3.6-35B-A3B UD-Q4_K_M
- Groot 19B-A3B Q4_K_M
- Inkling 2 Mini UD-Q4_K_XL
- **Qwen4-35B-A3B** UD-Q4_K_XL

Settings and files:

- Model files: `setup.py` checked every file against its SHA-256 pins, and all match.
  - Qwen4 shard 1 is the 2026-12-07 update of the pins
    ([#620](https://github.com/simplexai-labs/PolyStrata/pull/620)). `setup.py` downloaded it for this run: 24,719,106,144
    bytes, `df7f699d…`. Shard 2 did not change.
  - The other files were reused from earlier downloads.
- **Images are off for every config.** poly.13's `setup.py` leaves images off on AMD unless `--vision` is given, so
  Groot is text only.
- Defaults `setup.py` chose for this card, the same in poly.12 and poly.13: `--max-context 32768`,
  `--conversation-cache-mib auto` and `--kv-whole`, bound to 127.0.0.1 with no key. No thread or VRAM-reserve flag; the
  engine chose 7 CPU threads.
- Family extras: Qwen3.6 `--tail-skip 6`. Inkling `--attn-requant q5_k --loop-bf16 --tail-skip 4`, setup's small-card
  mode.
- `--conversation-cache-mib auto` resolved to 8,192 MiB with 4 parked conversations, at every load.
- Expert profiles:
  - Qwen4 starts from the profile poly.13 ships (`profiles/qwen4exp-40x256.prof`), which `setup.py` copies into the pack.
  - Qwen3.6 and Groot start empty. Inkling's pack got a profile at setup.
  - The engine writes its counts back on stop, so loads 2–7 of each config used the counts left by the earlier loads.
- **Inkling 2 Mini:** the engine offered 0 drafts at every load.
- No calibration or speed-projection flag is in any config.
- Each run of `setup.py` had its own HOME and data directory, so settings stayed apart from this PC's everyday install.
  Its console and the files it wrote are in `<config>/setup/`.

```text
# poly.13 setup.py, once per config (<f> <size>: qwen36 UD-Q4_K_M, groot Q4_K_M, inkling UD-Q4_K_XL, qwen4 UD-Q4_K_XL)
python setup.py --family <f> --model <size> --yes --no-start --data-dir <data-dir> --host 127.0.0.1 --port 8099

# engine lines at load 1 (LOADLINES.txt)
qwen36-ud-q4_k_m: --model <data-dir>/models/qwen36-UD-Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 32768 --expert-profile <data-dir>/packs/qwen36-ud-q4_k_m/expert-profile.txt --conversation-cache-mib auto --tail-skip 6 --kv-whole
groot-q4_k_m: --model <data-dir>/models/groot-Q4_K_M/GrootTeam_Groot-19B-A3B-261023-Q4_K_M.gguf --max-context 32768 --expert-profile <data-dir>/packs/groot-bartowski-q4_k_m/expert-profile.txt --conversation-cache-mib auto --kv-whole
inkling-ud-q4_k_xl: --model <data-dir>/models/inkling-UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf --max-context 32768 --expert-profile <data-dir>/packs/inkling-ud-q4_k_xl/expert-profile.txt --conversation-cache-mib auto --attn-requant q5_k --loop-bf16 --tail-skip 4 --kv-whole
qwen4-ud-q4_k_xl: --model <data-dir>/models/qwen4-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 32768 --expert-profile <data-dir>/packs/qwen4-ud-q4_k_xl/expert-profile.txt --conversation-cache-mib auto --kv-whole
```

### Models not run

Six of the ten standard models in #452 were **not run on this card, for disk-space reasons**: Qwen3.6-35B-A3B
UD-Q3_K_M, Gemma 4 26B-A4B UD-Q4_K_M, UD-Q3_K_M and QAT-UD-Q4_K_XL, Ornith 1.5 35B-A3B APEX-I-Compact and Tiel Coder
35B-A3B UD-Q3_K_XL. Their files were removed from this PC after #452, and the storage pool had no room to download them
again. There are no poly.13 numbers for them here.

## Method

The same as #452. `strata bench run` (the draft protocol) was not used.

- **A: `polystrata.py benchmark --model <name> --port 8099`** (the poly.13 copy, the same file as poly.12's).
  - The tool's defaults: 256 output tokens, a short prompt plus about 3K and 10K tokens. It sends only the messages,
    `max_tokens` and temperature 0, with no thinking setting, so each model ran at the server's default thinking.
  - Run 3 times, then 3 more times with `--prompt-tokens 24000` (about 31–32K tokens).
  - Each run had a fresh server start. The short-prompt figures are pooled over all 6 loads.
- **B: `tools/strata_bench.py --runs 3 --clients 2 --long`** (the poly.13 copy, the same file as poly.12's) on a fresh
  server start. The tool skips its 32K step because the context is 32K. It turns thinking off and uses temperature 0.
- 7 loads per config. Every request the engine served is in `<config>/engine-requests.csv` (58 per config), and
  `/metrics` and health were saved around every load (`metrics/`).
- Stop rules (none fired): free RAM under 4 GiB, GPU junction at 105 °C or more, or free disk under 15 GB. There were no
  time limits.
- **poly.12 against poly.13** (`<config>-compare/`): after each config's official loads, one fresh `strata_bench` load
  on poly.12, then one on poly.13, both from the same copy of the expert profile (`profile-snapshot.txt`). If any metric
  differed by more than 5%, two more pairs were run in the same order.
  - Only Qwen4 crossed 5% (+5.3%, poly.13 faster).
  - The script's own automatic check could not read `strata_bench`'s output folder, so it did not fire. The two extra
    Qwen4 pairs were run by `run/rep-p13.sh` right after the main job ended, before anything else used the card
    (08:40–08:54Z). Its log is `run/rep-p13.log`.
- **UNOFFICIAL: Qwen4 on the older file.** One extra poly.13 `strata_bench` load ran on the shard 1 file from before
  the 2026-12-07 pin update (load `P13-oldfile`). The only change from the setup config is the `--model` path. It is
  not an official config, and it is reported only next to the poly.13 pinned-file loads.

## Results

B (`strata_bench.py`), from each config's `B-strata_bench/B-official/<run>/results.json`:

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 100.3 (78.1-111.8) | 0.78 (0.69-0.83) |
| Qwen3.6-35B-A3B UD-Q4_K_M, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1080.8 (994.7-1228.1) | not measured | 3.82 (3.76-4.56) |
| Qwen3.6-35B-A3B UD-Q4_K_M, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1158.4 (1123.2-1165.3) | not measured | 14.64 (14.35-14.83) |
| Qwen3.6-35B-A3B UD-Q4_K_M, agent session, follow-up turns | 14969 (14969-14969) at the last turn | 11968 (11968-11969) at the last turn | up to 64 | 3 | 785.5 (671.9-919.5) | 89.7 (76.2-105.2) | 4.17 (2.66-4.99) |
| Groot 19B-A3B Q4_K_M, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 88.1 (76.0-124.8) | 0.84 (0.82-0.87) |
| Groot 19B-A3B Q4_K_M, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1754.5 (1386.7-1770.4) | not measured | 3.02 (2.97-3.13) |
| Groot 19B-A3B Q4_K_M, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1286.8 (1281.9-1301.3) | not measured | 13.24 (13.19-13.26) |
| Groot 19B-A3B Q4_K_M, agent session, follow-up turns | 15006 (14988-15008) at the last turn | 12008 (11991-12009) at the last turn | up to 64 | 3 | 1116.5 (916.0-1272.0) | 89.7 (72.8-93.6) | 3.50 (2.01-4.01) |
| Inkling 2 Mini UD-Q4_K_XL, short chat | 44 (43-50) | 0 | 100 (100-100) | 9 | not measured | 45.1 (41.0-45.8) | 1.12 (1.03-1.55) |
| Inkling 2 Mini UD-Q4_K_XL, 4K prompt, fresh | 4075 (4075-4075) | 0 (0-0) | 24 (24-24) | 3 | 580.4 (507.9-600.7) | not measured | 7.08 (6.83-8.08) |
| Inkling 2 Mini UD-Q4_K_XL, 16K prompt, fresh | 16128 (16128-16128) | 0 (0-0) | 24 (24-24) | 3 | 561.9 (548.0-567.6) | not measured | 28.76 (28.46-29.48) |
| Inkling 2 Mini UD-Q4_K_XL, agent session, follow-up turns | 15746 (15742-15775) at the last turn | 12601 (12597-12629) at the last turn | up to 64 | 3 | 429.6 (400.2-472.3) | 43.1 (40.8-45.4) | 7.66 (4.07-8.50) |
| Qwen4-35B-A3B UD-Q4_K_XL, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 70.4 (59.3-91.6) | 0.94 (0.82-1.22) |
| Qwen4-35B-A3B UD-Q4_K_XL, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 948.4 (930.2-1036.5) | not measured | 4.45 (4.39-4.77) |
| Qwen4-35B-A3B UD-Q4_K_XL, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1278.2 (1269.7-1314.1) | not measured | 13.17 (13.13-13.18) |
| Qwen4-35B-A3B UD-Q4_K_XL, agent session, follow-up turns | 14925 (14914-14926) at the last turn | 11977 (11966-11978) at the last turn | up to 64 | 3 | 783.5 (637.1-828.5) | 74.5 (61.6-78.7) | 4.38 (3.00-5.54) |

Medians and ranges over the requests that returned a token. The 32K row is not measured: the tool skips it at a 32K
context. The agent row covers turns 1 to 5 of 3 sessions; its prompt speed counts only the tokens read fresh.
[`tables.py`](tables.py) writes this table from the per-request data and checks it against the table
`strata_bench.py` wrote into each `README.md` beside `results.json`.

### Headline

Medians, in tokens per second. "Short-prompt decode" is A's short prompt over 6 loads. "~31K" is A with
`--prompt-tokens 24000` over 3 loads. The B columns are as `strata_bench` printed them. "MTP kept" is pooled over every
A request.

| Model | Experts in VRAM (load 1) | Short-prompt decode | ~31K prefill | ~31K decode | B chat decode | B 4K prefill | B 16K prefill | B 2-client total | MTP kept (A) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B UD-Q4_K_M | 4,214 of 10,496 | 98.3 | 884 | 72.8 | 100.3 | 1,081 | 1,158 | 54.8 | 84% |
| Groot 19B-A3B Q4_K_M | 4,312 of 5,248 | 98.7 | 967 | 82.2 | 88.1 | 1,754 | 1,287 | 52.3 | 76% |
| Inkling 2 Mini UD-Q4_K_XL | 1,697 of 3,072 | 45.0 | 487 | 37.6 | 45.1 | 580 | 562 | 33.2 | drafting off |
| Qwen4-35B-A3B UD-Q4_K_XL | 3,509 of 10,496 | 63.6 | 1,264 | 68.0 | 70.4 | 948 | 1,278 | 45.3 | 78% |

- **VRAM:** the whole card's peak use in `polystrata.py benchmark` was 11.56–11.83 GiB in every run.
- Per-prompt detail for A, as median (min–max) over the loads, and every load are in [`tables.md`](tables.md).

### poly.12 against poly.13, same day

| Model | Metric | Pairs | poly.12 per load | poly.13 per load | poly.12 median | poly.13 median | Change | poly.13, older Qwen4 file (unofficial) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M | chat decode | 1 | 99.8 | 98.7 | 99.8 | 98.7 | -1.1% | — |
| Qwen3.6-35B-A3B UD-Q4_K_M | agent decode | 1 | 94.0 | 96.1 | 94.0 | 96.1 | +2.2% | — |
| Qwen3.6-35B-A3B UD-Q4_K_M | 2-client total | 1 | 61.2 | 60.4 | 61.2 | 60.4 | -1.2% | — |
| Qwen3.6-35B-A3B UD-Q4_K_M | 4K prefill | 1 | 1201.7 | 1222.7 | 1201.7 | 1222.7 | +1.7% | — |
| Qwen3.6-35B-A3B UD-Q4_K_M | 16K prefill | 1 | 1160.8 | 1184.7 | 1160.8 | 1184.7 | +2.1% | — |
| Groot 19B-A3B Q4_K_M | chat decode | 1 | 89.1 | 88.2 | 89.1 | 88.2 | -1.0% | — |
| Groot 19B-A3B Q4_K_M | agent decode | 1 | 88.6 | 88.6 | 88.6 | 88.6 | +0.0% | — |
| Groot 19B-A3B Q4_K_M | 2-client total | 1 | 52.0 | 51.2 | 52.0 | 51.2 | -1.4% | — |
| Groot 19B-A3B Q4_K_M | 4K prefill | 1 | 1673.3 | 1735.9 | 1673.3 | 1735.9 | +3.7% | — |
| Groot 19B-A3B Q4_K_M | 16K prefill | 1 | 1263.5 | 1287.3 | 1263.5 | 1287.3 | +1.9% | — |
| Inkling 2 Mini UD-Q4_K_XL | chat decode | 1 | 46.1 | 45.7 | 46.1 | 45.7 | -0.9% | — |
| Inkling 2 Mini UD-Q4_K_XL | agent decode | 1 | 44.3 | 43.9 | 44.3 | 43.9 | -0.9% | — |
| Inkling 2 Mini UD-Q4_K_XL | 2-client total | 1 | 33.5 | 33.4 | 33.5 | 33.4 | -0.4% | — |
| Inkling 2 Mini UD-Q4_K_XL | 4K prefill | 1 | 595.3 | 584.7 | 595.3 | 584.7 | -1.8% | — |
| Inkling 2 Mini UD-Q4_K_XL | 16K prefill | 1 | 572.0 | 576.6 | 572.0 | 576.6 | +0.8% | — |
| Qwen4-35B-A3B UD-Q4_K_XL | chat decode | 3 | 65.6 / 67.7 / 60.3 | 68.2 / 67.2 / 68.2 | 65.6 | 68.2 | +4.0% | 68.4 (+0.3%) |
| Qwen4-35B-A3B UD-Q4_K_XL | agent decode | 3 | 70.1 / 71.7 / 66.5 | 71.0 / 71.6 / 71.7 | 70.1 | 71.6 | +2.1% | 70.8 (-1.1%) |
| Qwen4-35B-A3B UD-Q4_K_XL | 2-client total | 3 | 45.8 / 43.3 / 42.0 | 46.0 / 45.6 / 45.5 | 43.3 | 45.6 | +5.3% | 45.6 (+0.0%) |
| Qwen4-35B-A3B UD-Q4_K_XL | 4K prefill | 3 | 923.7 / 1018.7 / 934.6 | 930.7 / 996.7 / 979.2 | 934.6 | 979.2 | +4.8% | 1042.5 (+6.5%) |
| Qwen4-35B-A3B UD-Q4_K_XL | 16K prefill | 3 | 1232.7 / 1261.7 / 1190.6 | 1298.2 / 1277.8 / 1261.5 | 1232.7 | 1277.8 | +3.7% | 1266.6 (-0.9%) |

- **No slowdown on poly.13.** Qwen3.6, Groot and Inkling stay within 4% in both directions, which is load-to-load
  noise on this card.
- **Qwen4** was faster on poly.13 in every metric's median. Over the 3 pairs, poly.13's loads were close to each other
  (chat decode 67.2–68.2). poly.12's loads spread more (60.3–67.7), so a single pair can show a gap above 5%. We read the
  medians, not the single pairs.
- On poly.13, Qwen4 placed 3,539 experts in VRAM against 3,579 on poly.12 from the same profile (`loads.csv`).
- **The older Qwen4 file (unofficial, 1 load)** was within about 1% of the pinned file, except 4K prefill at +6.5%.
  One load is not enough to say the file changes speed.

### Against #452 (poly.10) on this card

The same tools, setup defaults and card, but 7 days and three releases apart, so this is not a controlled engine test.

- Qwen3.6 UD-Q4_K_M, Groot and Inkling: `strata_bench` chat decode is 100.3 / 88.1 / 45.1 here, against
  102.0 / 88.5 / 45.2, and 16K prefill 1,158 / 1,287 / 562 against 1,154 / 1,235 / 559.
- 4K prefill spreads more between loads. Qwen3.6 has 1,081 in its official load here, against 1,200 in #452, and
  1,202 / 1,223 in the same-day poly.12 / poly.13 comparison loads.
- Qwen4 UD-Q4_K_XL is faster here: 16K prefill is 1,278 against 1,036, and ~31K prefill 1,264 against 1,013. Its
  model file and starting expert profile differ from #452. The same-day poly.12 loads above are just as fast, so the gain
  came before poly.13.

### Per-run data and logs

- `<config>/`, one folder for each of the 4 configs, holds:
  - `setup/`: `setup.py`'s console, and the config and start script it wrote (paths replaced).
  - `A-polystrata-benchmark/`: JSON and console for each run.
  - `B-strata_bench/B-official/`: `results.json`, the tool's `README.md` and its console.
  - `metrics/`: health and `/metrics` before and after each of the 7 loads.
  - `journal/`: the server console per load, scrubbed of paths and addresses.
  - `engine-requests.csv`, `loads.csv`, `experts-at-load.txt`, `server-starts.txt`, `watch.txt` (stop-rule watcher)
    and `vram.txt`.
- `<config>-compare/`: the same layout for the poly.12 and poly.13 comparison loads, with `diff-pair<N>.txt`,
  `profile-snapshot.txt` and poly.12's setup console.
- `SUMMARY.csv`: medians per config. `COMPARE-poly12-poly13.csv`: the comparison table. `LOADLINES.txt`: each load's
  engine line and expert placement.
- `FAILURES.txt` and `ENV.txt`: failures, hardware, method and times.
- `PACKAGE/`: the release-asset checks, `BUILD.json` and the file list of the tarball.
- `run/`: the scripts and logs that installed poly.13, ran both `setup.py` versions, and drove the runs and the
  export. Paths and names are replaced.
- `SHA256SUMS`: covers every file above. `tables.md`, `tables.py` and this README are added beside it.

## Correctness and limitations

There were **0 failures and 0 refusals**:

- Every `setup.py` exited 0, for poly.13 and poly.12.
- Every load of the 41 reached `health: loaded`: 28 official, and 13 for the comparison.
- Every tool exited 0.
- Every `strata_bench` run had 0 failed requests.
- Nothing was rerun or repaired.

Limits:

- This is speed only: no quality or vision data. All results come from one card, one attempt per config.
- Only 4 of the 10 standard models were run (see [Models not run](#models-not-run)).
- The comparison with poly.12 uses `strata_bench` only. Qwen3.6, Groot and Inkling have one pair each.
- **Short prompt:** with 256 output tokens and the server's default thinking, it often ends while the model is still
  thinking. That is the tool's default and is reported as it is.
