<#
.SYNOPSIS
  Runs a full generation: plays games with the current network, trains a new network
  with all the data and plays a match between the new one and the previous one.

.DESCRIPTION
  Each generation needs a new name and trains with all the data\*.bin files.
  -Threads limits both the data generation and the training.

  To decide, look at the final result. If SPRT does not reach a verdict, the new network is
  better when its Elo minus the margin is still positive; if the margin crosses zero,
  repeat the match with more games (-MatchGames).

.EXAMPLE
  .\scripts\new_generation.ps1 -Name gen5 -Minutes 60

  Saves data\gen5.bin and nets\gen5-*.nnue. If the new network wins the match, copy it to
  nets\default.nnue and rebuild to embed it in the executable.
#>
param(
  [Parameter(Mandatory = $true)][ValidatePattern('^[\w-]+$')][string]$Name,
  [ValidateRange(1, 100000)][int]$Minutes = 60,
  [ValidateRange(1, 1024)][int]$Threads = 10,
  [ValidateRange(1, 100000000)][int]$Nodes = 5000,
  [ValidateRange(1, 1000)][int]$Epochs = 20,
  [ValidateRange(1, 1000000)][int]$Batch = 4096,
  [ValidateRange(0.0, 1.0)][double]$Wdl = 0,
  [ValidateRange(1, 2000)][int]$Scale = 200,
  [string]$CurrentNet = "nets\default.nnue",
  [ValidateRange(2, 100000)][int]$MatchGames = 400
)

$ErrorActionPreference = "Stop"
$bin = "build\release"

Push-Location (Join-Path $PSScriptRoot "..")
try {
  foreach ($tool in "datagen", "train", "match", "ayano") {
    if (-not (Test-Path "$bin\$tool.exe")) { throw "$tool.exe not found: run scripts\build.cmd" }
  }
  if (-not (Test-Path $CurrentNet)) { throw "The network $CurrentNet does not exist" }
  if ((Test-Path "data\$Name.bin") -or (Test-Path "nets\$Name-*.nnue")) {
    throw "A generation called ${Name} already exists: choose another name"
  }

  # The folder is not in the repository, and datagen does not create it.
  New-Item -ItemType Directory -Force data | Out-Null

  $seed = Get-Random -Maximum 1000000
  Write-Host "== 1/3 Generating data for $Minutes minutes with $CurrentNet"
  & "$bin\datagen.exe" --out "data\$Name.bin" --threads $Threads --nodes $Nodes `
    --seed $seed --minutes $Minutes --net $CurrentNet
  if ($LASTEXITCODE -ne 0) { throw "datagen failed" }

  Write-Host "== 2/3 Training with all the data in data\"
  $dataArgs = Get-ChildItem data\*.bin | ForEach-Object { "--data"; $_.FullName }
  & "$bin\train.exe" @dataArgs --out "nets\$Name" --epochs $Epochs --threads $Threads `
    --batch $Batch --wdl $Wdl --scale $Scale --seed $seed
  if ($LASTEXITCODE -ne 0) { throw "train failed" }

  $candidate = "nets\$Name-$Epochs.nnue"
  Write-Host "== 3/3 Playing $candidate against $CurrentNet"
  & "$bin\match.exe" --engine1 "$bin\ayano.exe" --engine2 "$bin\ayano.exe" `
    --opt1 "EvalFile=$candidate" --opt2 "EvalFile=$CurrentNet" `
    --games $MatchGames --concurrency 5 --tc 8+0.08 --sprt 0 10 --seed $seed
  if ($LASTEXITCODE -ne 0) { throw "match failed: the result is not valid" }
}
finally {
  Pop-Location
}
