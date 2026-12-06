# Score one unit's saved outputs with the unit's own checks, the way the platform does (checks at /tests, the task at
# /input, outputs at /app/output, no network), in the competition sandbox image finance-bench-sandbox:latest.
# Usage: powershell -File tools\check_unit.ps1 -Unit t1-<name> -Out <outputs dir> [-Repo <competition repo>]
# -Repo defaults to $env:T1_REPO (the competition repo that holds units\).
param([Parameter(Mandatory=$true)][string]$Unit, [Parameter(Mandatory=$true)][string]$Out, [string]$Repo = $env:T1_REPO)
if (-not $Repo) { Write-Error "set -Repo or T1_REPO to the competition repo (the folder with units\)"; exit 2 }
$env:Path = [Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [Environment]::GetEnvironmentVariable("Path","User")
$unitDir = Join-Path $Repo "units\$Unit"
$data = "$unitDir\environment\data"
# A file the unit's Dockerfile copies under another name must also exist under that name, as in the platform image. A
# file mount cannot be created inside the read-only /app/data mount, so such units get a staged copy of their data
# folder (in TEMP) with the renamed copy added.
$renames = @()
$dockerfile = "$unitDir\environment\Dockerfile"
if (Test-Path $dockerfile) {
  foreach ($line in Get-Content $dockerfile) {
    if ($line -match '^COPY\s+(\S+)\s+/app/data/([^/\s]+\.\w+)\s*$') {
      $src = Join-Path "$unitDir\environment" ($Matches[1] -replace '/', '\')
      $name = $Matches[2]
      if ((Test-Path $src -PathType Leaf) -and ((Split-Path $src -Leaf) -ne $name)) { $renames += ,@($src, $name) }
    }
  }
}
if ((Test-Path $data) -and $renames.Count -gt 0) {
  $stage = Join-Path $env:TEMP "t1chk_data_$Unit"
  if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
  Copy-Item -Recurse $data $stage
  foreach ($r in $renames) { Copy-Item $r[0] (Join-Path $stage $r[1]) }
  $dataMount = $stage
} else {
  $dataMount = $data
}
# /tests as Harbor mounts it: some units' checks read /tests/reference_data
$mounts = @("-v", "${unitDir}:/input:ro", "-v", "${unitDir}\checks:/tests:ro", "-v", "${Out}:/app/output", "-v", "${Out}:/output")
if (Test-Path $data) {
  $mounts += @("-v", "${dataMount}:/app/data:ro")
  Get-ChildItem $data -File | ForEach-Object { $mounts += @("-v", "$($_.FullName):/app/$($_.Name):ro") }
}
$log = docker run --rm --network=none -e OUTPUT_DIR=/app/output -e PYTHONDONTWRITEBYTECODE=1 @mounts finance-bench-sandbox:latest bash -c "cp -r /input/checks /tmp/checks && sed -i 's/\r$//' /tmp/checks/test.sh && bash /tmp/checks/test.sh" 2>&1
$summary = ($log | Select-String -Pattern "passed|failed|error" | Select-Object -Last 1).Line
$reward = ($log | Select-String -Pattern "reward=([0-9.]+)").Matches | Select-Object -Last 1
$fails = ($log | Select-String -Pattern "^FAILED " | ForEach-Object { ($_.Line -replace "^FAILED \S*::", "") -replace " - .*$", "" }) -join "; "
$rv = if ($reward) { $reward.Groups[1].Value } else { "?" }
"{0,-40} reward={1}  [{2}]  {3}" -f $Unit, $rv, $summary, $fails
