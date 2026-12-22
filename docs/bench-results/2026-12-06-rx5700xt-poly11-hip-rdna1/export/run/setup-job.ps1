# poly.11 install on <host> (owner via coordinator, 2026-12-06). Official setup.py, unedited.
# Python: setup needs a Python >= 3.10 in terminal\.venv (START-HERE.bat's :venv path); the PC has no system Python,
# so the venv is made from the bundled CPython 3.12.15 of StrataTerminal 0.1.58 (nothing installed system-wide).
# Model: the Qwen4 UD-Q4_K_XL shards already on disk (sha256 = setup's pins = HF rev 85a51187) are hard-linked into
# setup's own models folder; setup hashes them itself before use. No download unless setup decides one is needed.
$ErrorActionPreference = 'Continue'
$J = '<job-dir>'; $PT = "$J\PolyStrata\terminal"; $L = "$J\logs"
$env:PYTHONUTF8 = '1'; $env:PYTHONUNBUFFERED = '1'; $env:PYTHONNOUSERSITE = '1'
"start $(Get-Date -Format o)" | Out-File "$L\setup-job.log" -Encoding utf8
if (-not (Test-Path "$PT\.venv\Scripts\python.exe")) {
  & '<strata-terminal-0.1.58>\python\python.exe' -m venv "$PT\.venv" *>> "$L\setup-job.log"
}
$M = "$J\data\models\qwen4-UD-Q4_K_XL"; New-Item -ItemType Directory -Force $M | Out-Null
foreach ($i in 1, 2) {
  $n = "Qwen4-35B-A3B-UD-Q4_K_XL-0000$i-of-00002.gguf"
  if (-not (Test-Path "$M\$n")) { New-Item -ItemType HardLink -Path "$M\$n" -Target "<qwen4-llamacpp-dir>\models\UD-Q4_K_XL\$n" | Out-Null }
}
Set-Location $PT
& "$PT\.venv\Scripts\python.exe" -u setup.py --family qwen4 --model UD-Q4_K_XL --yes --no-start --data-dir "$J\data" --host 127.0.0.1 --port 8099 *> "$L\setup-console.txt"
"setup exit $LASTEXITCODE $(Get-Date -Format o)" | Out-File "$L\setup-job.log" -Append -Encoding utf8
