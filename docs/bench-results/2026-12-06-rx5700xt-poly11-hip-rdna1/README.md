# Community benchmark on AMD Radeon RX 5700 XT

Measured on 2026-12-06 by @firetussin. The shipped PolyStrata v0.2.20-poly.11 Windows HIP RDNA1 package ran Qwen4-35B-A3B UD-Q4_K_XL on a physical gfx1010 card. At the installer’s 32,768-token default, the largest fresh speed probe used 16,058 input tokens and the largest recall probe used 28,045.

## Hardware and software

- AMD Radeon RX 5700 XT (gfx1010), 8 GB VRAM (8,176 MiB reported by the engine). Intel Xeon W-2145, 8 cores and 16 threads. 256 GiB installed DDR4-2400 ECC (255.6 GiB visible). NVMe system storage. The server reported PCIe Gen 4 ×16. Negotiated speed and transfer bandwidth were not independently measured.
- Windows 11 Pro 26H2, build 26300.9974. AMD Software Adrenalin 26.11.2, driver 32.0.21045.29003. TdrDelay and TdrDdiDelay were already set to 60 seconds. The GPU was idle before launch with 565 MiB dedicated memory in use. Power limit was not measured. [Environment](export/ENV.txt) · [GPU idle samples](export/run/gpu-idle-checks.txt)
- PolyStrata v0.2.20-poly.11 source archive at tag commit `7cef9524a6e938cc12a62da17e0380333938b05d`. Engine `0.1.66`, build `e46c569f3d3b738d`, bundled ROCm `10.2.0a20260930`. Setup ran in a CPython 3.12.15 virtual environment.
- The release ZIP `strata-poly-windows-x64-hip-rdna1-e46c569f3d3b738d.zip` matched SHA-256 `5e11da5c5dcae9f9cb846caaa69dc723713a1fd61d20a54bf60e6e258888fe85`. All 252 installed engine files matched the ZIP. The import scan found zero missing DLLs across 21 PE files. The help command exited 2 with the configured ROCm library directory on PATH, an exit status accepted by setup. [Build metadata](export/PACKAGE/BUILD.json) · [Package check](export/PACKAGE/package-check.txt) · [File comparison](export/PACKAGE/engine-vs-asset.txt) · [Import scan](export/PACKAGE/dll-check.txt)

## Model and configuration

- Unsloth Qwen4-35B-A3B-GGUF, revision `85a51187d937d87d799be9a10fa30732ee31432c`, UD-Q4_K_XL. Setup verified the existing `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` and `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` against its pinned hashes. Together they were 36.24 GB. [Model files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c) · [Setup transcript](export/PACKAGE/setup-console-qwen4.txt) · [Shard hashes](export/ENV.txt)
- Unedited setup configuration. Context 32,768, default FP16 attention KV allocated at load with `--kv-whole`, one server slot, and an 8,192 MiB automatic conversation cache sized for four parked conversations at load. The text-only package had no vision binary. The expert profile started empty and was written during the run. [Runtime configuration](export/P11-qwen4-ud-q4kxl/setup/strata-qwen4-ud-q4_k_xl.json) · [Load record](export/P11-qwen4-ud-q4kxl/loads.csv)
- Embedded MTP was active in engine request logs. The quick suite and needle tool requested temperature 0 and thinking off. The separate CLI benchmark sent temperature 0 with no explicit thinking setting. [Engine log](export/P11-qwen4-ud-q4kxl/engine.log)

Setup used `--family qwen4 --model UD-Q4_K_XL --yes --no-start` and the default context. The generated batch file started the server from the release’s `terminal` directory. The commands preserve the captured arguments with local paths replaced by placeholders.

```text
"<polystrata-checkout>\terminal\.venv\Scripts\python.exe" "<polystrata-checkout>\terminal\serve\server.py" "--engine" "strata" "--config" "<polystrata-checkout>\terminal\strata-qwen4-ud-q4_k_xl.json" "--port" "8099"

"<polystrata-checkout>\terminal\engine-poly\strata-poly.exe" --serve --model "<polystrata-data>\models\qwen4-UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" --max-context 32768 --expert-profile "<polystrata-data>\packs\qwen4-ud-q4_k_xl\expert-profile.txt" --conversation-cache-mib auto --kv-whole
```

## Method

All tools used one server load on the local loopback port 8099. After two smoke requests, the quick suite ran a chat warm-up, two calibration requests and a 1K warm-up. Its measured runs began after warm-up. Model loading is outside the reported timings. The commands omit output paths, which are in the job script. [Run script](export/run/bench-job.ps1)

```text
python -u tools\strata_bench.py --url <loopback-url> --runs 3 --clients 2 --long
python -u tools\needle_bench.py --url <loopback-url>
python -u polystrata.py benchmark --model qwen4-35b-a3b-ud-q4_k_xl --port 8099
python -u tools\needle_bench.py --url <loopback-url> --lengths 8k,16k,32k,48k,60k --depths 10,50,90
```

- The quick suite used three short questions over three repeats (100 output tokens each), and three fresh tagged requests per feasible long prompt (24 output tokens each). The 4K and 16K requests had zero reused tokens. Prompt and decode rates use engine timings. TTFT is elapsed client time to the first nonempty streamed piece. [Quick-suite source](../../../terminal/tools/strata_bench.py)
- Three agent sessions each had a setup turn and five follow-ups (64-token cap per turn), with four tool definitions and excerpts from five repository documents recorded in the raw results. Follow-up speed and TTFT pool the 15 follow-up turns. Cache percentage uses the median of the three session ratios. Two-client throughput uses output tokens divided by the wall time of each of three bursts, with 128 tokens per request and one server slot.
- The CLI benchmark ran three times between the dedicated needle run and the ladder, with a 256-token cap per request. Its `long-2000` and `long-8000` labels corresponded to 2,959 and 10,326 input tokens here. The first `long-8000` reused 2,048 tokens. On runs 2 and 3, each long prompt reused all but one token. [CLI source](../../../terminal/polystrata.py)
- Windows adapter counters sampled dedicated and shared GPU memory about every three seconds. Available host RAM was sampled about every five seconds. These are machine readings. [VRAM samples](export/P11-qwen4-ud-q4kxl/vram.txt) · [RAM samples](export/P11-qwen4-ud-q4kxl/memavail.txt)

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 44.4 (40.9-50.3) | 0.84 (0.80-0.88) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 258.1 (257.8-259.1) | not measured | 15.59 (15.53-15.62) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 293.1 (292.5-293.3) | not measured | 54.82 (54.81-54.91) |
| agent session, follow-up turns | 14925 (14924-14936) at the last turn | see details | up to 64 | 3 | see details | 46.6 (43.1-52.6) | 15.47 (9.11-16.73) |

Short and fresh prompt rows count successful requests. The agent row counts sessions. Ranges show the minimum and maximum.

- Two clients reached 33.41 tok/s combined (31.70–34.04), with 2.779 s p50 and 4.993 s p95 TTFT, and zero request errors.
- The engine loaded 545 of 10,496 routed experts into a 1,086 MiB VRAM cache. The Windows budget started at 7,383 MiB with a 1,024 MiB margin in the engine’s accounting. The pressure guard logged several cache reductions, including a temporary drop to 311 experts during the first needle run and a later reduction to 501 during the ladder.
- Peak dedicated GPU memory was 6.46 GiB and peak shared GPU memory was 2.28 GiB. The peaks reflect independent samples. Peak host RAM use was about 46.95 GiB from the free-memory samples and total RAM in bytes. Engine logs and aggregate metrics agree that 2,483 of 3,287 drafts were accepted (75.5%) across the full run. No MTP-off comparison was run.

[Raw quick-suite results](export/P11-qwen4-ud-q4kxl/A/2026-12-06-community-rx-5700-xt-qwen4-35b-a3b-ud-q4-k-xl/results.json) · [Recomputed tables and raw-data checks](tables.md) · [Summary CSV](export/SUMMARY.csv) · [Manifest](export/SHA256SUMS)

## Correctness and limitations

- The two startup checks returned the requested “ready” and “391” for 17 × 23. The needle tool scored by substring match. The recorded answers also exactly matched each expected code word after trimming whitespace, 3/3 at nominal 32K and 9/9 in the ladder at 8K, 16K and 32K. The largest actual input was 28,045 tokens. Several probes reused prefixes, so their wall times include that benefit. [Startup checks](export/P11-qwen4-ud-q4kxl/verify/card-check.txt) · [Recall results](tables.md#dedicated-32k-needle-run) · [Needle tool source](../../../terminal/tools/needle_bench.py)
- The quick suite skipped its 32K speed case before sending requests because the nominal input, 24-token output cap and 256-token margin exceeded the configured window. The needle tool separately skipped 48K and 60K. No higher context, BasinKV, other release, or general model quality was tested.
- All six tool invocations exited 0. The export records two corrected preflight harness failures before GPU model load, a Windows memory-growth diagnostic during the run, and a queued report from an older GPU timeout. No new driver-reset event or engine failure was observed during the measured run. The existing 60-second TDR settings limit conclusions about behavior under the Windows defaults. [Failure and event notes](export/FAILURES.txt)
