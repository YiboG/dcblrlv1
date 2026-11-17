[CmdletBinding()]
param(
    [ValidateSet('v2', 'route-json-interface', 'layout-editor')]
    [string]$Demo = 'v2',
    [Parameter(Position=0)][string]$Scene,
    [switch]$CheckOnly,
    [switch]$Foreground
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'startup_common.ps1')
try {
    $Python = Get-DeckPython -ProjectRoot $ProjectRoot
    Set-DeckPythonPath -ProjectRoot $ProjectRoot -Python $Python
    if ($Demo -eq 'layout-editor') {
        $module = 'deck_rl_v2.layout_editor'
        $moduleArgs = @('-m', $module)
        if ($Scene) {
            $scenePath = (Resolve-Path -LiteralPath $Scene -ErrorAction Stop).Path
            if (-not (Test-Path -LiteralPath $scenePath -PathType Leaf)) { throw 'Scene must be a layout JSON or YAML file.' }
            $moduleArgs += $scenePath
        }
    } else {
        if ($Scene) { throw '-Scene is only supported for layout-editor.' }
        $module = 'deck_rl_v2.gui'
        $moduleArgs = @('-m', $module, '--demo', $Demo)
    }
    Write-Host "Using Python: $Python"
    # Test the actual imports before starting a console-free process.
    $probeCode = "import importlib, tkinter; importlib.import_module('$module')"
    if ($Demo -eq 'route-json-interface') { $probeCode += "; importlib.import_module('deck_rl_v2.route_gui')" }
    & $Python -c $probeCode
    if ($LASTEXITCODE -ne 0) { throw 'Cannot import the desktop application. See the dependency error above.' }
    if ($CheckOnly) {
        Write-Host ('Check passed: ' + ($moduleArgs -join ' '))
        exit 0
    }
    if ($Foreground) {
        & $Python @moduleArgs
        exit $LASTEXITCODE
    }
    $logs = New-DeckStartupLogs -ProjectRoot $ProjectRoot -Name $Demo
    # Each argument is quoted for Windows Start-Process; scene paths may contain spaces.
    $quotedArgs = ($moduleArgs | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $process = Start-Process -FilePath $Python -ArgumentList $quotedArgs -WorkingDirectory $ProjectRoot -WindowStyle Hidden -RedirectStandardOutput $logs.Out -RedirectStandardError $logs.Err -PassThru
    Start-Sleep -Milliseconds 700
    if ($process.HasExited -and $process.ExitCode -ne 0) {
        Get-Content -LiteralPath $logs.Err -ErrorAction SilentlyContinue | Write-Host
        throw "Application exited early. Error log: $($logs.Err)"
    }
    Write-Host "Started $Demo (PID $($process.Id)). Error log: $($logs.Err)"
} catch {
    Write-Host ("Startup failed: " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
