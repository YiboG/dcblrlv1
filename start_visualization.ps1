[CmdletBinding()]
param(
    [ValidateRange(1, 65535)][int]$Port = 8787,
    [switch]$SkipInstall,
    [switch]$NoBrowser,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot
$VisualizationDirectory = Join-Path $ProjectRoot 'visualization'
. (Join-Path $ProjectRoot 'tools\startup_common.ps1')

function Test-DeckFrontend {
    param([string]$Url)
    try {
        $response = Invoke-WebRequest -Uri ($Url + 'index.html') -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        $expected = [System.IO.File]::ReadAllBytes((Join-Path $VisualizationDirectory 'index.html'))
        return ([Convert]::ToBase64String($response.RawContentStream.ToArray()) -eq [Convert]::ToBase64String($expected))
    } catch { return $false }
}

try {
    if (-not (Test-Path -LiteralPath (Join-Path $VisualizationDirectory 'index.html') -PathType Leaf)) {
        throw "The frontend was not found: $VisualizationDirectory"
    }
    $Python = Get-DeckPython -ProjectRoot $ProjectRoot
    # The static frontend uses Python's standard library; no pip install is needed.
    # Keep -SkipInstall accepted for compatibility with existing shortcuts.
    & $Python -I -c 'import http.server'
    if ($LASTEXITCODE -ne 0) { throw 'Python cannot import http.server.' }
    $url = 'http://127.0.0.1:{0}/' -f $Port
    Write-Host "Using Python: $Python"
    Write-Host "Frontend address: $url"
    if ($CheckOnly) { Write-Host 'Frontend check passed.'; exit 0 }
    $listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($listener) {
        if (-not (Test-DeckFrontend -Url $url)) {
            throw "Port $Port is used by another service. Choose a free port with -Port."
        }
        Write-Host "Frontend already running: $url"
    } else {
        $logs = New-DeckStartupLogs -ProjectRoot $ProjectRoot -Name 'visualization'
        $process = Start-Process -FilePath $Python -ArgumentList @('-I', '-m', 'http.server', "$Port", '--bind', '127.0.0.1', '--directory', 'visualization') -WorkingDirectory $ProjectRoot -WindowStyle Hidden -RedirectStandardOutput $logs.Out -RedirectStandardError $logs.Err -PassThru
        $deadline = (Get-Date).AddSeconds(12)
        $ready = $false
        while ((Get-Date) -lt $deadline) {
            if ($process.HasExited) { break }
            if (Test-DeckFrontend -Url $url) { $ready = $true; break }
            Start-Sleep -Milliseconds 150
        }
        if (-not $ready) {
            if (-not $process.HasExited) { Stop-Process -Id $process.Id -ErrorAction SilentlyContinue }
            throw "Frontend failed to start. Error log: $($logs.Err)"
        }
        Write-Host "Frontend started (PID $($process.Id)). Error log: $($logs.Err)"
    }
    if (-not $NoBrowser) {
        try { Start-Process $url -ErrorAction Stop }
        catch { Write-Warning "Open this address in your browser: $url" }
    }
    exit 0
} catch {
    Write-Host ("Startup failed: " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
