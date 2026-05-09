# Minimal RL sanity check: paint shaping vs weak bot on smallest stock map (no custom .map25).
# Repo root:  .\scripts\smoke_paint_grid_desktop.ps1
# Optional:    $env:SMOKE_MAP_NAME = "SomeOtherStockMap"

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ScaffoldPy = Join-Path $RepoRoot "battlecode25-scaffold\python"
if (-not (Test-Path $ScaffoldPy)) { Write-Error "Not found: $ScaffoldPy" }
Set-Location $ScaffoldPy
$env:PYTHONPATH = $RepoRoot

$MAP_NAME = if ($env:SMOKE_MAP_NAME) { $env:SMOKE_MAP_NAME } else { "DefaultSmall" }
$TOTAL_ITERS = 24
$WORKERS = 2
$GAMES = 2

python -m rl.train `
  --run-name smoke_paint `
  --reward paint_coverage_micro `
  --maps $MAP_NAME `
  --opponent examplefuncsplayer `
  --games-per-batch $GAMES `
  --total-iterations $TOTAL_ITERS `
  --workers $WORKERS `
  --log-interval 1 `
  --save-interval 9999 `
  --dense-reward-weight 0.12
