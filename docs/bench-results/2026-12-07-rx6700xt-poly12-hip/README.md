# Community benchmark on AMD Radeon RX 6700 XT

Measured on 2026-12-07 (UTC) by @firetussin. This runs the ready-made Linux HIP engine for RDNA2 from PolyStrata
v0.2.20-poly.12 on a physical RX 6700 XT, and compares Qwen4 and Qwen3.6 at 64K with poly.11 on the same PC, the same
day. The poly.12 release notes say the HIP packages were "Not re-executed on physical AMD or Intel SYCL GPU hardware".
All configs are the ones each version's `setup.py` writes, with no hand edits and no opt-in flags. The method is the
same as #505. Main limitation: one PC, one day; Qwen4 has three loads per version, Qwen3.6 one.

## Hardware and software

- GPU: AMD Radeon RX 6700 XT 12 GB (Navi 22, gfx1031), PCIe 4.0 x16, power limit 211 W (the card's maximum, not
  changed). `strata_bench.py` names it only "AMD Radeon", so its result folders are called `...-community-unknown-...`
  (see [Correctness and limitations](#correctness-and-limitations)).
- CPU: AMD Ryzen 5 3600, 6 cores (10 threads given to the container). RAM: 56 GiB given to the container. Storage:
  Intel SSDPEKNW010T8 NVMe.
- OS: Debian 13.8 Linux container on Proxmox VE 9.3.1 (kernel 7.0.14). GPU driver: the kernel's own amdgpu. No ROCm
  is installed on the system: each engine uses the ROCm 10.2.0a20260930 bundled in its package.
- PolyStrata v0.2.20-poly.12, source commit `461eeedf3`, installed beside poly.11 with its own folders. Engine 0.1.66
  (the version string did not change), release binary `strata-poly-linux-x64-hip-rdna2-12b1aa6eb62bc3af.tar.gz` (src
  `12b1aa6eb62bc3af`), downloaded from the release.
- Reference: poly.11, tag `7cef9524a`, rdna2 package src `e46c569f3d3b738d`. This is the same install #505 measured.
  Its engine folder was compared before and after this job: unchanged, 465 files
  ([poly11-engine-unchanged.txt](PACKAGE/poly11-engine-unchanged.txt)).
- `terminal/tools/strata_bench.py`, `terminal/tools/needle_bench.py` and `terminal/polystrata.py` are byte-identical
  in the two tags.
- Background workloads: the PC's own inference service was stopped for the whole job, and nothing else used the GPU.
  VRAM in use was 15 MiB before every load ([gpu-idle-checks.txt](run/gpu-idle-checks.txt)).

**Why setup prints "NOT verified".** The setup logs ([setup-console-qwen4.txt](PACKAGE/setup-console-qwen4.txt))
contain: "could not get a SHA-256 for strata-poly-linux-x64-hip-rdna2-12b1aa6eb62bc3af.tar.gz from GitHub (offline,
rate limited, or not a release URL), so it was NOT verified." This is expected here, as in #505. Setup was pointed at
a local folder holding the tarball we had already checked (`STRATA_POLY_PREBUILT_URL`, which `setup.py` allows to be
"another folder, a local one too"). For a folder, setup has no published digest to compare with, so it warns and
installs the file anyway (`terminal/setup.py`, the "no published digest" branch). We checked the SHA-256 ourselves
before, and compared the installed files with the tarball after.

## Model and configuration

- Models: Qwen4-35B-A3B UD-Q4_K_XL (`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` and its second part) and
  Qwen3.6-35B-A3B UD-Q4_K_M (`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`). These are the same files #505 used, shared by both
  versions. Their SHA-256s equal setup's pinned ones ([model-sha256.txt](PACKAGE/model-sha256.txt)).
- Vision: none (the package is built without it). Expert profile: the engine writes this file back while it runs, so
  every load started from the same saved copy, the start copy of #505, for both versions
  ([run/profiles.sha256](run/profiles.sha256), [run/profile-resets.txt](run/profile-resets.txt)).
- Context 65,536 tokens; whole KV on the GPU (`--kv-whole`, which setup adds when the engine's `BUILD.json` says
  `hip`); conversation cache `auto` (8,192 MiB for up to 4 parked conversations); 7 CPU threads, chosen by the engine.
- Qwen3.6 also gets `--tail-skip 6`, setup's default for Qwen3.6 (`"tail_skip": 6` in the qwen36 family in
  `setup.py`). Tail skip leaves out a few low-ranked experts that are not in VRAM. This is setup's default config,
  not a tuned one.
- MTP: the embedded drafter was on (the engine default) in every load; the engine logs show accepted drafts.
  poly.12 accepted 4,810 of 6,260 drafts on Qwen4 load 1 (77%) and 10,799 of 12,968 on Qwen3.6 (83%).
- No opt-in flags. poly.12's new options are not used: `setup.py` offers no `--kv nvfp4` (its `--kv` choices are
  `int8`, `q4_0`, `k8v4`, `fp16`, `q8_0`, `int8k` and `fp8`), and it never writes `--draft-vocab-file`,
  `--draft-head-q4`, `--ple-direct` or `--stage-next`.
- Both versions' `setup.py` wrote the same flags for the same arguments (the launch lines in
  [LOADLINES.txt](LOADLINES.txt)). The only `setup.py` change between the tags is how a shared vision projector is
  found (#503; [setup-diff-poly11-poly12.txt](PACKAGE/setup-diff-poly11-poly12.txt)).

```text
# setup.py of each version, once per config
python setup.py --family qwen4 --model UD-Q4_K_XL --context 65536 --yes --no-start --data-dir <that version's data> --host 127.0.0.1 --port 8099
python setup.py --family qwen36 --model UD-Q4_K_M --context 65536 --yes --no-start --data-dir <that version's data> --host 127.0.0.1 --port 8099

# the engine commands the server started (LOADLINES.txt), the same for both versions
<checkout>/terminal/engine-poly/strata-poly --serve --model <data>/models/qwen4-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --max-context 65536 --expert-profile <data>/packs/qwen4-ud-q4_k_xl/expert-profile.txt --conversation-cache-mib auto --kv-whole
<checkout>/terminal/engine-poly/strata-poly --serve --model <data>/models/qwen36-UD-Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 65536 --expert-profile <data>/packs/qwen36-ud-q4_k_m/expert-profile.txt --conversation-cache-mib auto --tail-skip 6 --kv-whole
```

## Method

One server load per config, started with the `run-*.sh` that setup wrote, in this order: poly.12 Qwen4, poly.12
Qwen3.6, poly.11 Qwen4, poly.11 Qwen3.6. All tools ran against each load in this order, and every tool exited 0:

1. `terminal/tools/strata_bench.py --runs 3 --clients 2 --long`. Order inside: chat, 4K, 16K, agent session (6
   turns, four tools), two clients at once, 32K. One warm-up chat and a 1K prompt are discarded first. Speeds are the
   engine's own timings; the first token is timed by the client over HTTP; loading is not timed. This tool turns
   thinking off in every request (`reasoning_effort: "none"` and `enable_thinking: false`; see `chat()` in the file)
   and uses temperature 0.
2. `mirror.py`, a host script that sends the same prompts and request body as `polystrata.py benchmark` (it only adds
   `stream_options` to get token counts) and times them: 3 times with 2,000- and 8,000-token prompts, 3 times with a
   24,000-token prompt. Run 1 is cold, runs 2 and 3 reuse the cached prompt. Like `polystrata.py benchmark`, it sends
   no thinking setting and asks for 256 new tokens. The script is not in this folder; it is the same file #505 used.
3. `terminal/tools/needle_bench.py`: 32k at depths 10%, 50% and 90%, then a ladder of 8k, 16k, 32k, 48k and 60k. It
   sizes the text by characters, so the steps are shorter in tokens (60k is about 51K tokens; see `prompt_tokens`).
   Thinking is off in its requests.
4. `run/demo.py`: 5 fixed prompts at temperature 0, with no thinking field (the server default). Replies are in
   `*/demo/`; [DEMO-DIFF.csv](DEMO-DIFF.csv) compares them.

**Repeat loads.** poly.12's first Qwen4 load wrote more slowly in the short chat than poly.11 (51.8 against 66.1
tok/s), while its other writing numbers did not. So Qwen4 got two more loads per version, `strata_bench.py` only,
alternating poly.11, poly.12, poly.11, poly.12. Each started from a fresh copy of the same expert profile, with VRAM
back at 15 MiB ([run/run-rep.sh](run/run-rep.sh); folders `P11-qwen4-rep1/` to `P12-qwen4-rep2/`).

The `thinking` column in `SUMMARY.csv` describes what the server does when a request sends no thinking setting. That
applies to `mirror.py` and `demo.py`. `strata_bench.py` and `needle_bench.py` turn thinking off themselves.

Memory: peak RAM is the container's (memory in use at its highest, from `MemAvailable` in `memavail.txt`); peak VRAM
is from `vram.txt` (the card's `mem_info_vram_used`, every 2 s). Guards during the runs: free RAM below 4 GiB, low
disk, and engine error lines would have stopped the job. None triggered ([FAILURES.txt](FAILURES.txt)).

## Results

poly.12 runs, from `strata_bench.py`'s `results.json`:

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 51.8 (44.2-59.7) | 0.78 (0.68-10.52) |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 947.4 (737.9-952.0) | not measured | 4.49 (4.47-5.48) |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1231.8 (1206.1-1231.9) | not measured | 13.49 (13.35-13.55) |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 1256.8 (1252.7-1261.1) | not measured | 25.97 (25.46-26.02) |
| Qwen4 UD-Q4_K_XL, poly.12, load 1, agent session, follow-up turns | 14920 (14919-14946) at the last turn | 11972 (11971-11998) at the last turn | up to 64 | 3 | 728.5 (487.7-800.1) | 70.4 (50.5-73.5) | 4.44 (2.97-4.91) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 1, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 64.5 (56.1-70.8) | 0.71 (0.66-1.01) |
| Qwen4 UD-Q4_K_XL, poly.12, repeat load 2, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 63.7 (57.9-71.7) | 0.70 (0.66-0.75) |
| Qwen3.6 UD-Q4_K_M, poly.12, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 97.5 (74.5-114.4) | 0.61 (0.58-0.70) |
| Qwen3.6 UD-Q4_K_M, poly.12, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1157.4 (1103.0-1160.4) | not measured | 3.71 (3.69-3.75) |
| Qwen3.6 UD-Q4_K_M, poly.12, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1151.6 (1129.9-1154.7) | not measured | 14.30 (14.20-14.49) |
| Qwen3.6 UD-Q4_K_M, poly.12, 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 (24-24) | 3 | 890.1 (876.8-891.7) | not measured | 36.30 (35.97-36.84) |
| Qwen3.6 UD-Q4_K_M, poly.12, agent session, follow-up turns | 14969 (14965-14975) at the last turn | 11968 (11960-11972) at the last turn | up to 64 | 3 | 768.5 (661.6-938.9) | 88.8 (75.3-109.6) | 4.17 (2.52-4.83) |

Medians and ranges over the requests that returned a token. The agent rows cover turns 1 to 5 of 3 sessions; their
prompt speed counts only the tokens read fresh. [tables.py](tables.py) writes this table from the per-request data and
checks it against the table `strata_bench.py` wrote into `A/*/README.md`. The poly.11 rows are in
[tables.md](tables.md).

### Against poly.11

Medians of 3 runs (chat: 9 requests). tok/s = tokens per second. "Median of 3 loads" is the median of the three
loads' medians.

| Qwen4-35B-A3B UD-Q4_K_XL, 64K | poly.12 load 1 | poly.11 load 1 | Change | poly.12, median of 3 loads | poly.11, median of 3 loads | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat, writing (tok/s) | 51.8 | 66.1 | -21.6% | 63.7 | 66.1 | -3.6% |
| 4K prompt, reading (tok/s) | 947 | 961 | -1.4% | 992 | 976 | +1.7% |
| 16K prompt, reading (tok/s) | 1,232 | 1,178 | +4.6% | 1,251 | 1,230 | +1.7% |
| 32K prompt, reading (tok/s) | 1,257 | 1,252 | +0.4% | 1,257 | 1,256 | +0.1% |
| Agent session, writing (tok/s) | 70.4 | 70.1 | +0.4% | 69.9 | 70.7 | -1.1% |
| 2 clients, total writing (tok/s) | 45.9 | 46.7 | -1.7% | 47.8 | 46.7 | +2.4% |
| 24K prompt (`mirror.py`), reading (tok/s) | 1,122 | 1,124 | -0.1% | not run | not run | |
| Short prompt (`mirror.py`), writing, cold (tok/s) | 64.2 | 65.8 | -2.4% | not run | not run | |

| Qwen3.6-35B-A3B UD-Q4_K_M, 64K, tail skip 6 | poly.12 | poly.11 | Change | poly.11 in #505 | poly.11 against #505 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat, writing (tok/s) | 97.5 | 101.1 | -3.6% | 95.7 | +5.6% |
| 4K prompt, reading (tok/s) | 1,157 | 1,177 | -1.6% | 1,070 | +9.9% |
| 16K prompt, reading (tok/s) | 1,152 | 1,160 | -0.7% | 1,143 | +1.5% |
| 32K prompt, reading (tok/s) | 890 | 892 | -0.2% | 888 | +0.4% |
| Agent session, writing (tok/s) | 88.8 | 90.7 | -2.1% | 91.3 | -0.7% |
| 2 clients, total writing (tok/s) | 64.8 | 60.5 | +7.1% | 59.5 | +1.7% |
| 24K prompt (`mirror.py`), reading (tok/s) | 749 | 752 | -0.3% | 748 | +0.5% |

How big is the noise? poly.11 here and poly.11 in #505 are the same binary, one day apart. They differ by up to 5.7%
on Qwen4 (16K prompt) and 9.9% on Qwen3.6 (4K prompt). poly.11's own three Qwen4 loads today wrote at 63.9 to 68.9
tok/s in the chat. We treat a difference under about 6% as no change.

- **Qwen4: no regression.** The first poly.12 load's chat was 21.6% slower, but the two repeat loads wrote at 64.5 and
  63.7 tok/s. That is inside poly.11's own range (63.9 to 68.9). Over the three loads, poly.12 is within 3.6% of
  poly.11 on every `strata_bench.py` row.
- **Qwen4 prompt reading did not change.** 4K, 16K and 32K are within 1.7% on the medians of three loads, and the
  24K `mirror.py` prompt is 0.1% slower on load 1.
- **Qwen3.6 did not change** within the noise. Its two-client total is 7.1% higher on poly.12, but that is one load
  per version, and we do not count it as a gain.
- **poly.12 keeps more experts in VRAM after loading, and uses 0.17 to 0.19 GiB more VRAM.** Right after loading,
  poly.12 grew the expert cache to 3,278 to 3,284 experts on Qwen4 (3,962 on Qwen3.6) and left 176 to 180 MiB of VRAM
  free. poly.11 shrank it to 3,182 (3,850) and left 388 to 391 MiB, and printed two "VRAM pressure guard" lines per
  load. Peak VRAM was 11.82 GiB on poly.12 against 11.63 to 11.65 GiB on poly.11, of 11.98 GiB. This fits the reserve
  change in `Engine::vram_budget_config()` (`engine/src/poly/engine.cpp`), which the release notes describe under
  #422 (the VRAM guard's dead-band). When no `--vram-reserve-mib` is given and RAM is not tight, poly.12 grows the
  cache until half the reserve (at least 128 MiB) is left, where poly.11 kept the whole reserve. That code has no HIP
  guard. The reserve here is 383 MiB (`reserve_mib` in `results.json`). We did not test it further. The extra experts
  did not show up as a speed change.

Every table, with all rows and all eight loads, is in [tables.md](tables.md). `tables.py` writes it from the raw files
and checks it against `SUMMARY.csv`, `COMPARE-poly11-poly12.csv`, `COMPARE-qwen4-repeat-loads.csv` and `DEMO-DIFF.csv`
(600 checks, all match), against the tool's own tables, and against #505's `SUMMARY.csv` for the #505 column.

### Package check

Files in [PACKAGE/](PACKAGE/). The package works on the card.

| Check | Result |
| --- | --- |
| Asset | `strata-poly-linux-x64-hip-rdna2-12b1aa6eb62bc3af.tar.gz`, 178,996,373 bytes |
| SHA-256 | `c4e6cb0d…f332`, the same as the release asset's digest and the release notes ([asset-sha256.txt](PACKAGE/asset-sha256.txt)) |
| Installed engine against the tarball | identical, 462 files ([engine-vs-asset.txt](PACKAGE/engine-vs-asset.txt)) |
| `BUILD.json` | version 0.1.66, src `12b1aa6eb62bc3af`, gfx1030 / gfx1031 / gfx1032, ROCm 10.2.0a20260930 bundled, hipBLASLt 100500, vision none |
| `strata-poly --help` | exit 2, which setup's start check accepts as "starts" |
| Missing libraries (`ldd`) | 0; the container's glibc is 2.41 |
| First load on the card | `/health` ok; 3,197 of 10,496 experts in VRAM; a short chat at temperature 0 answered "ready"; no errors in the engine log ([card-check.txt](PACKAGE/card-check.txt)) |
| Every load | 8 loads, no OOM, HIP error or crash lines in any log; every tool exited 0 |

### Per-run data and logs

- `PACKAGE/`: source commit, asset SHA-256, `BUILD.json`, the 462-file comparison, `--help` and `ldd` results, setup
  logs, model SHA-256s, the `setup.py` diff, the first load on the card, the poly.11 engine check.
- `P12-qwen4-q4kxl/`, `P12-qwen36-q4km/`, `P11-qwen4-q4kxl/`, `P11-qwen36-q4km/`: one folder per config: `setup/`
  (setup log, the config it wrote, the launch script), `A/` (`strata_bench.py` output and `results.json`), `mirror/`,
  `needle/`, `demo/`, `metrics/`, `journal/`, `engine.log`, `loads.csv`, `memavail.txt`, `vram.txt`, `LABEL.txt`.
- `P11-qwen4-rep1/`, `P12-qwen4-rep1/`, `P11-qwen4-rep2/`, `P12-qwen4-rep2/`: the repeat loads, the same files with
  `A/` as the only tool output.
- `SUMMARY.csv` (all 8 loads), `COMPARE-poly11-poly12.csv` (first loads, with #505's poly.11 as the drift reference),
  `COMPARE-qwen4-repeat-loads.csv`, `MIRROR.csv`, `NEEDLE.csv`, `NEEDLE-LADDER.csv`, `DEMO.csv`, `DEMO-DIFF.csv`,
  `LOADLINES.txt`, `ENV.txt`, `FAILURES.txt`.
- `run/`: the job scripts, guards, GPU memory log and `demo.py`; `demo/`: the five prompts.
- `SHA256SUMS`: covers every file of the export. `README.md`, `tables.md` and `tables.py` were added after.
- Paths, host names and addresses are replaced with placeholders such as `<poly12-checkout>`.

## Correctness and limitations

- **Recall:** every needle was found on all four configs (3 of 3 at 32k, and 15 of 15 on the 8k to 60k ladder).
- **Demo replies are not byte-identical to poly.11's, and that is normal here.** poly.12 against poly.11 (same day):
  8 of 10 reasoning texts and 8 of 10 answers differ, and the tool call is identical in all 10. poly.11 today against
  poly.11 in #505, the same binary, differs at exactly the same rate. Some experts run on the CPU, and the results are
  not bit-for-bit repeatable on this PC.
- **One PC, one day.** Qwen4 has three loads per version; Qwen3.6 has one. A Qwen3.6 change under about 10% is not
  confirmed by this report.
- **The slow first poly.12 Qwen4 load is not explained.** It was the first engine load of the job, right after the
  PC's service was stopped and the package was installed and checked. It loaded in 11.5 s; poly.12's repeat loads
  took 5.4 and 5.3 s, and poly.11's loads 5.2 to 9.1 s. Of its nine chat requests, the first four wrote at 44 to 49
  tok/s and the last four at 54 to 60, and one waited 10.5 s for its first token (all in [tables.md](tables.md)). We
  did not test whether being the first load is the reason.
- **MTP acceptance varies between loads,** 74% to 79% on Qwen4 on both versions, so its -3.3% on load 1 is not a
  change.
- **`mirror.py` replies may stop while still thinking.** It asks for 256 new tokens and sends no thinking setting, so
  some replies end inside the thinking part. Its writing speed counts those tokens all the same; its reading speed is
  not affected.
- **Peak RAM** is the container's, not the engine's alone.
- **The engine's `/info` says `drafting: off`** (`results.json`, `engine_info`) while its logs show accepted drafts.
  The MTP numbers here come from the engine logs.
- **The `strata_bench.py` result folders are named `...-community-unknown-...`.** The server named the card only
  "AMD Radeon" (`machine.gpu` in `results.json`), and `gpu_slug()` in `strata_bench.py` drops vendor words, which
  leaves an empty name that `slug()` writes as `unknown`. The card is the RX 6700 XT above. The folders are kept as
  the tool wrote them.
- **The server changed.** `terminal/serve/server.py` is the same in both tags, but `terminal/serve/server_parts/core.py`
  has poly.12's inline `<tool_call>` retry fix. The demo's tool call was identical on both versions.
- Not tested: poly.12's opt-in features (`--kv nvfp4`, the draft vocabulary and 4-bit draft head; the release notes
  describe them as CUDA), other models, contexts above 64K, vision, and the other HIP packages.
