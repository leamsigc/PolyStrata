# PolyStrata poly.11 on <host> (RX 5700 XT, gfx1010, 8 GB; Windows HIP rdna1 package). owner via coordinator, 2026-12-06.
# Config: the one poly.11 setup.py wrote (--family qwen4 --model UD-Q4_K_XL --yes; default context), unedited, server on 127.0.0.1:8099.
# Order: package check (no GPU) -> one load -> card check (/health, load lines, short chat, error scan) -> official tools:
#   A/ strata_bench.py --runs 3 --clients 2 --long; needle_bench.py 32K (10/50/90); polystrata.py benchmark x3 (run 1 cold, 2-3 warm);
#   needle_bench.py ladder 8k,16k,32k,48k,60k (steps the context cannot hold are skipped by the tool itself).
# Stop rules (end the job): no load, card check fails, server not loaded after a tool (crash), OOM/HIP/crash lines in the engine log,
#   free RAM < 4 GiB, garbage output. A tool over 90 min is stopped (that tool only).
$ErrorActionPreference = 'Continue'
$J = '<job-dir>'; $PT = "$J\PolyStrata\terminal"; $PY = "$PT\.venv\Scripts\python.exe"
$R = "$J\results"; $D = "$R\P11-qwen4-ud-q4kxl"; $URL = 'http://127.0.0.1:8099'
$env:PYTHONUTF8 = '1'; $env:PYTHONUNBUFFERED = '1'; $env:PYTHONNOUSERSITE = '1'; $env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force $R, $D, "$D\setup", "$D\A", "$D\needle", "$D\pbench", "$D\metrics", "$D\journal", "$D\verify", "$R\PACKAGE" | Out-Null
$script:STOP = $false
$t0 = Get-Date
function Log($m) { $l = "$(Get-Date -Format 'HH:mm:ss') $m"; Add-Content "$R\run.log" $l -Encoding utf8 }
function Fail($m) { Add-Content "$R\FAILURES-raw.txt" $m -Encoding utf8; Log $m }
function Health { try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 "$URL/health").Content } catch { '' } }
function Loaded { (Health) -match '"loaded":\s*true' }
function VramMiB { try { [int](((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Maximum).Maximum / 1MB) } catch { -1 } }

Log "== start (job $J)"
# ---------------------------------------------------------------- package check (no GPU use)
$cfg = Get-ChildItem $PT -Filter 'strata-qwen4-*.json' | Select-Object -First 1
$bat = Get-ChildItem $PT -Filter 'run-qwen4-*.bat' | Select-Object -First 1
if (-not $cfg -or -not $bat) { Fail "FAILED: setup wrote no run config/script (no load)"; exit 2 }
Copy-Item $cfg.FullName, $bat.FullName "$D\setup\"
Copy-Item "$J\logs\setup-console.txt" "$D\setup\setup-console.txt"
$C = Get-Content $cfg.FullName -Raw | ConvertFrom-Json
$EL = $C.log
$E = "$PT\engine-poly"
$pk = "$R\PACKAGE"
Copy-Item "$E\BUILD.json" "$pk\BUILD.json"
$asset = Get-ChildItem "$J\pkg" -Filter '*.zip' | Select-Object -First 1
"$($asset.Name) $($asset.Length) sha256 $((Get-FileHash $asset.FullName).Hash.ToLower())" | Set-Content "$pk\asset-sha256.txt" -Encoding utf8
$libs0 = @($C.lib_dirs | ForEach-Object { $_ }); $env:PATH = (($libs0 -join ';') + ';' + $env:PATH)   # as the server does: the config's lib_dirs first
$p = Start-Process -FilePath "$E\strata-poly.exe" -ArgumentList '--help' -RedirectStandardOutput "$pk\help.out" -RedirectStandardError "$pk\help.err" -NoNewWindow -PassThru
$null = $p.Handle; $null = $p.WaitForExit(60000); $helpExit = $p.ExitCode
$libs = @($C.lib_dirs | ForEach-Object { $_ })
& $PY -I "$J\pe_deps.py" $E @libs *> "$pk\dll-check.txt"
# engine-poly vs the verified asset, file by file
$U = "$J\pkgcheck-unzip"; Remove-Item -Recurse -Force $U -ErrorAction SilentlyContinue; Expand-Archive $asset.FullName $U
$zf = Get-ChildItem $U -Recurse -File; $same = 0; $diff = @(); $extra = @()
foreach ($f in $zf) { $rel = $f.FullName.Substring($U.Length + 1); $g = Join-Path $E $rel
  if (-not (Test-Path $g)) { $diff += "missing in engine-poly: $rel" } elseif ((Get-FileHash $g).Hash -eq (Get-FileHash $f.FullName).Hash) { $same++ } else { $diff += "differs: $rel" } }
$relz = $zf | ForEach-Object { $_.FullName.Substring($U.Length + 1) }
Get-ChildItem $E -Recurse -File | ForEach-Object { $rel = $_.FullName.Substring($E.Length + 1); if ($relz -notcontains $rel) { $extra += $rel } }
@("asset files: $($zf.Count); identical in engine-poly: $same; missing/different: $($diff.Count)") + $diff + @("files in engine-poly not in the asset (setup's own): $($extra.Count)") + ($extra | ForEach-Object { "  $_" }) | Set-Content "$pk\engine-vs-asset.txt" -Encoding utf8
Remove-Item -Recurse -Force $U
@("# poly.11 package verification (no GPU use): $(Get-Date -Format o)",
  "BUILD.json: $((Get-Content "$E\BUILD.json" -Raw) -replace '\s+', ' ')",
  "strata-poly.exe sha256: $((Get-FileHash "$E\strata-poly.exe").Hash.ToLower())",
  "strata-poly --help exit: $helpExit (setup's poly_will_not_start accepts 0 or 2)",
  "DLL check: see dll-check.txt",
  "strata-vision present: $(Test-Path "$E\strata-vision.exe") (setup: images off on AMD)") | Set-Content "$pk\package-check.txt" -Encoding utf8
Log "package check: help exit $helpExit; $(Select-String -Path "$pk\dll-check.txt" -Pattern 'missing DLLs' | ForEach-Object Line); same $same/$($zf.Count)"
if ($helpExit -ne 0 -and $helpExit -ne 2) { Fail "FAILED: strata-poly --help exit $helpExit (package does not start)"; $script:STOP = $true }
if ((Select-String -Path "$pk\dll-check.txt" -Pattern 'missing DLLs: 0' -Quiet) -ne $true) { Fail "FAILED: missing DLLs (see PACKAGE/dll-check.txt)"; $script:STOP = $true }
if ($script:STOP) { Log "== stopped before load"; exit 3 }

# ---------------------------------------------------------------- GPU idle, then load
for ($i = 0; $i -lt 60; $i++) { $v = VramMiB; if ($v -ge 0 -and $v -lt 1024) { break }; Start-Sleep 3 }
Log "GPU idle check: dedicated VRAM in use $v MiB"; "$(Get-Date -Format o) $v MiB" | Add-Content "$R\gpu-idle-checks.txt"
$empty = "$J\empty.txt"; if (-not (Test-Path $empty)) { New-Item -ItemType File $empty | Out-Null }
if (Test-Path $EL) { Remove-Item $EL }
$memjob = Start-Job -ArgumentList $D, $R { param($D, $R)
  while ($true) { $os = Get-CimInstance Win32_OperatingSystem; $m = [int]($os.FreePhysicalMemory / 1024)
    Add-Content "$D\memavail.txt" "$(Get-Date -Format 'HH:mm:ss') $m"
    if ($m -lt 4096) { Set-Content "$D\LOWMEM.txt" "$(Get-Date -Format 'HH:mm:ss') free RAM $m MiB < 4096"
      Get-Process strata-poly -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '<job-dir>\*' } | Stop-Process -Force; break }
    Start-Sleep 5 } }
$vjob = Start-Job -ArgumentList $D { param($D)
  while ($true) { try { $s = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage').CounterSamples
      $ded = ($s | Where-Object Path -like '*dedicated usage' | Measure-Object CookedValue -Maximum).Maximum
      $sh = ($s | Where-Object Path -like '*shared usage' | Measure-Object CookedValue -Maximum).Maximum
      Add-Content "$D\vram.txt" "$(Get-Date -Format 'HH:mm:ss') dedicated $([int]($ded/1MB)) MiB shared $([int]($sh/1MB)) MiB" } catch {}
    Start-Sleep 2 } }
Log "== load: $($bat.Name)"
$srv = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', "`"$($bat.FullName)`"" -RedirectStandardOutput "$D\journal\server.out" -RedirectStandardError "$D\journal\server.err" -RedirectStandardInput $empty -WindowStyle Hidden -PassThru
$null = $srv.Handle
$ok = $false; $tl = Get-Date
for ($i = 0; $i -lt 600; $i++) { if (Loaded) { $ok = $true; break }; if ($srv.HasExited) { break }; Start-Sleep 2 }
$loadS = [int]((Get-Date) - $tl).TotalSeconds
function ErrScan { if (Test-Path $EL) { Select-String -Path $EL -Pattern 'out of memory|hipError|HIP error|segmentation|access violation|abort|fatal|device lost|illegal memory|Memory Fault' | Where-Object { $_.Line -notmatch 'no out of memory' } | Select-Object -First 8 | ForEach-Object Line } }
if (-not $ok) { Fail "FAILED: did not reach /health loaded in $loadS s (no load; server exited: $($srv.HasExited))"; $script:STOP = $true }
else {
  Log "loaded in $loadS s (wall, from start of the run script)"
  (Health) | Set-Content "$D\metrics\health.json" -Encoding utf8
  try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 "$URL/metrics").Content | Set-Content "$D\metrics\before.json" -Encoding utf8 } catch {}
  Copy-Item "$D\metrics\before.json" "$D\experts-at-load.txt" -ErrorAction SilentlyContinue
  # ------------------------------------------------------------ card check
  $body = '{"messages":[{"role":"user","content":"Reply with exactly the word: ready"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
  try { $chat = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 300 -Method Post -ContentType 'application/json' -Body $body "$URL/v1/chat/completions").Content } catch { $chat = "ERROR: $($_.Exception.Message)" }
  $body2 = '{"messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
  try { $chat2 = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 300 -Method Post -ContentType 'application/json' -Body $body2 "$URL/v1/chat/completions").Content } catch { $chat2 = "ERROR: $($_.Exception.Message)" }
  $errs = ErrScan
  @("# card-level package check, $(Get-Date -Format o), first load of the poly.11 Windows HIP rdna1 engine on a physical RX 5700 XT (gfx1010, 8 GB)",
    "engine: $((Get-Content "$E\BUILD.json" -Raw) -replace '\s+', '')",
    "load: /health loaded after $loadS s",
    "health: $(Health)",
    "--- engine log, load lines:") + (Select-String -Path $EL -Pattern 'engine started|loaded in|routed experts|HIP|hip|gfx|ROCm|device|VRAM|expert cache|conversation cache|engine=' | Select-Object -First 25 | ForEach-Object Line) +
  @("--- short chat 1 (temperature 0, max_tokens 64, thinking off):", $chat, "--- short chat 2 (17*23, expect 391):", $chat2,
    "--- error scan of the engine log so far:") + $errs + @("--- vision: none in this package (setup: images off on AMD)") | Set-Content "$D\verify\card-check.txt" -Encoding utf8
  if ($chat -notmatch '"content":\s*"[^"]*ready' -or $chat2 -notmatch '391') { Fail "FAILED: card check chat did not answer correctly (see verify/card-check.txt) (stop rule)"; $script:STOP = $true }
  elseif ($errs) { Fail "FAILED: OOM/HIP/crash line in the engine log at card check (stop rule)"; $script:STOP = $true }
  else { Log "card check: chat answered (ready, 391)" }
  # ------------------------------------------------------------ official tools
  function Tool($name, $out, [string[]]$argv) {
    if ($script:STOP) { return }
    Log "== $name"
    $p = Start-Process -FilePath $PY -ArgumentList $argv -WorkingDirectory $PT -RedirectStandardOutput $out -RedirectStandardError "$out.err" -NoNewWindow -PassThru
    $null = $p.Handle
    if (-not $p.WaitForExit(5400000)) { & taskkill.exe /PID $p.Id /T /F | Out-Null; Fail "TIMEOUT: $name over 90 min (that tool stopped; job continues)"; $rc = 124 } else { $rc = $p.ExitCode }
    if ((Test-Path "$out.err") -and (Get-Item "$out.err").Length -gt 0) { Add-Content $out "`n--- stderr ---"; Get-Content "$out.err" | Add-Content $out }
    Remove-Item "$out.err" -ErrorAction SilentlyContinue
    Log "$name exit $rc"; Add-Content "$D\tools-index.csv" "$name,$rc"
    if ($rc -ne 0 -and $rc -ne 124) { Fail "NOTE: $name exit $rc (recorded; job continues)" }
    if (-not (Loaded)) { Fail "FAILED: server not loaded after $name (crash) (stop rule)"; $script:STOP = $true; return }
    if (Test-Path "$D\LOWMEM.txt") { Fail "FAILED: $(Get-Content "$D\LOWMEM.txt") (stop rule)"; $script:STOP = $true; return }
    $e = ErrScan; if ($e) { Fail "FAILED: OOM/HIP/crash line in the engine log after $name (stop rule)"; $script:STOP = $true }
  }
  Set-Content "$D\tools-index.csv" "tool,exit" -Encoding utf8
  Tool 'strata_bench' "$D\A\strata_bench.txt" @('-u', 'tools\strata_bench.py', '--url', $URL, '--runs', '3', '--clients', '2', '--long', '--out', "$D\A")
  Tool 'needle-32k' "$D\needle\needle.txt" @('-u', 'tools\needle_bench.py', '--url', $URL, '--out', "$D\needle\needle.json")
  foreach ($k in 1, 2, 3) { Tool "polystrata-benchmark-run$k" "$D\pbench\benchmark-run$k.txt" @('-u', 'polystrata.py', 'benchmark', '--model', $C.model_name, '--port', '8099', '--json', "$D\pbench\benchmark-run$k.json") }
  Tool 'needle-ladder' "$D\needle\ladder.txt" @('-u', 'tools\needle_bench.py', '--url', $URL, '--lengths', '8k,16k,32k,48k,60k', '--depths', '10,50,90', '--out', "$D\needle\ladder.json")
  try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 "$URL/metrics").Content | Set-Content "$D\metrics\after.json" -Encoding utf8 } catch {}
}
# ---------------------------------------------------------------- stop and collect
Stop-Job $memjob, $vjob -ErrorAction SilentlyContinue; Remove-Job $memjob, $vjob -Force -ErrorAction SilentlyContinue
if (-not $srv.HasExited) { & taskkill.exe /PID $srv.Id /T /F *> "$D\journal\stop.txt" }
Start-Sleep 5
$left = Get-Process strata-poly -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '<job-dir>\*' }
if ($left) { $left | Stop-Process -Force; Log "stopped leftover strata-poly pid(s) $($left.Id -join ',')" }
Copy-Item $EL "$D\engine.log" -ErrorAction SilentlyContinue
Get-Content "$D\journal\server.out", "$D\journal\server.err" -ErrorAction SilentlyContinue | Set-Content "$D\journal\server.txt" -Encoding utf8
Get-WinEvent -FilterHashtable @{LogName = 'System'; StartTime = $t0 } -ErrorAction SilentlyContinue |
  Where-Object { $_.ProviderName -match 'amdkmdag|Display|WHEA|Kernel-LiveDump|Resource-Exhaustion|Kernel-Power' -or $_.Id -in 4101, 141 } |
  ForEach-Object { "$($_.TimeCreated.ToString('o')) $($_.ProviderName) $($_.Id) $($_.LevelDisplayName): $(($_.Message -split "`n")[0])" } | Set-Content "$D\journal\system.txt" -Encoding utf8
Get-WinEvent -FilterHashtable @{LogName = 'Application'; StartTime = $t0; ProviderName = 'Application Error', 'Windows Error Reporting' } -ErrorAction SilentlyContinue |
  ForEach-Object { "$($_.TimeCreated.ToString('o')) $($_.ProviderName) $($_.Id): $(($_.Message -split "`n")[0..2] -join ' | ')" } | Add-Content "$D\journal\system.txt"
$prof = Get-ChildItem "$J\data\packs" -Recurse -Filter 'expert-profile.txt' -ErrorAction SilentlyContinue | Select-Object -First 1
if ($prof) { Copy-Item $prof.FullName "$D\setup\expert-profile-after.txt" }
$e = ErrScan; $e | Set-Content "$D\error-scan.txt" -Encoding utf8
for ($i = 0; $i -lt 30; $i++) { $v = VramMiB; if ($v -ge 0 -and $v -lt 1024) { break }; Start-Sleep 3 }
"$(Get-Date -Format o) after stop $v MiB" | Add-Content "$R\gpu-idle-checks.txt"
Log "== job finished (stop=$($script:STOP)); server stopped; VRAM after $v MiB"
