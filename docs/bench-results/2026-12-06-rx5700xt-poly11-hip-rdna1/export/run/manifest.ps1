# Read-only: relative path, size and SHA-256 of every file in the listed folders (for the cleanup copy check).
param([string]$Out = '<job-dir>\cleanup-manifest.tsv')
$folders = @(
  '<user-home>\Benchmarks\flashnext-20261029',
  '<user-home>\Benchmarks\flashnext-20261030',
  '<user-home>\Benchmarks\storage-review-20261029',
  '<user-home>\Benchmarks\office-v4-20261030-a1',
  'C:\Inf\flashnext-0211-20261105',
  'C:\Inf\flashnext-20261105-night',
  'C:\Inf\speed-20261105',
  'C:\Inf\speed-results-pull-20261106'
)
$lines = New-Object System.Collections.Generic.List[string]
foreach ($f in $folders) {
  Get-ChildItem $f -Recurse -File -Force -ErrorAction SilentlyContinue | ForEach-Object {
    $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName -ErrorAction SilentlyContinue).Hash
    $lines.Add("$f`t$($_.FullName.Substring($f.Length + 1))`t$($_.Length)`t$h")
  }
}
[IO.File]::WriteAllLines($Out, $lines)
"rows $($lines.Count)"
