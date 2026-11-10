[CmdletBinding()]
param(
    [int]$Port = 8787,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VisualizationDirectory = Join-Path $ProjectRoot "visualization"

# ── Python discovery ──────────────────────────────────────────────
function Find-Python {
    # Prefer a .venv in the project root
    $venvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        Write-Host "Using project virtual environment: $venvPython" -ForegroundColor Cyan
        return $venvPython
    }

    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        Write-Host "Using system Python: $($cmd.Source)" -ForegroundColor Cyan
        return $cmd.Source
    }

    throw "Python was not found. Install Python 3.10+ from https://www.python.org/downloads/"
}

# ── Guards ────────────────────────────────────────────────────────
if (-not (Test-Path $VisualizationDirectory)) {
    throw "The frontend directory was not found: $VisualizationDirectory"
}
if ($Port -lt 1 -or $Port -gt 65535) {
    throw "Port must be between 1 and 65535."
}

$Python = Find-Python
Write-Host "Project directory: $ProjectRoot" -ForegroundColor Cyan

# ── Install project (editable) if needed ──────────────────────────
if (-not $SkipInstall) {
    Write-Host "Installing project dependencies..." -ForegroundColor Yellow
    & $Python -m pip install --editable $ProjectRoot --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Dependency installation had issues; the static server may still work."
    }
}

# ── Check if port is already in use ───────────────────────────────
$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
$url = "http://127.0.0.1:`$Port/"
if ($listener) {
    Write-Host "Port $Port is already in use. Opening the existing service: $url" -ForegroundColor Yellow
    try {
        Start-Process $url -ErrorAction Stop
    }
    catch {
        Write-Warning "Could not open a browser automatically. Open this address manually: $url"
    }
    exit 0
}

# ── Start server ──────────────────────────────────────────────────
Write-Host "Starting frontend: $url" -ForegroundColor Green
Write-Host "Close this window to stop the local server." -ForegroundColor DarkGray
try {
    Start-Process $url -ErrorAction Stop
}
catch {
    Write-Warning "Could not open a browser automatically. Open this address manually: $url"
}
& $Python -m http.server $Port --directory $VisualizationDirectory
