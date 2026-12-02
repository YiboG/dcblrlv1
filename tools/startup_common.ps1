# Shared helpers for launchers. All paths are resolved from the current repository.
function Get-DeckPython {
    param([Parameter(Mandatory=$true)][string]$ProjectRoot)
    $candidates = @(
        (Join-Path $ProjectRoot '.runtime\python\python.exe'),
        (Join-Path $ProjectRoot '.venv\Scripts\python.exe')
    )
    $systemPython = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($systemPython -and $systemPython.Source -notlike '*\WindowsApps\*') {
        $candidates += $systemPython.Source
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
        $previousPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            $probe = & $candidate -I -c 'import sys; assert sys.version_info >= (3, 10)' 2>&1
            $probeExit = $LASTEXITCODE
        } catch { $probeExit = 1 }
        finally { $ErrorActionPreference = $previousPreference }
        if ($probeExit -eq 0) { return $candidate }
    }
    throw 'No working Python 3.10+ was found in .runtime, .venv, or PATH.'
}

function Set-DeckPythonPath {
    param([string]$ProjectRoot, [string]$Python)
    $paths = @((Join-Path $ProjectRoot 'src'))
    $bundled = Join-Path $ProjectRoot '.runtime\python\python.exe'
    if ($Python -eq $bundled) {
        $packages = Join-Path $ProjectRoot '.venv\Lib\site-packages'
        if (Test-Path -LiteralPath $packages -PathType Container) { $paths += $packages }
    }
    if ($env:PYTHONPATH) { $paths += $env:PYTHONPATH }
    $env:PYTHONPATH = $paths -join ';'
}

function New-DeckStartupLogs {
    param([string]$ProjectRoot, [string]$Name)
    $directory = Join-Path $ProjectRoot '.bawooha-docs\experiments\launchers\artifacts\runs'
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    $suffix = [Guid]::NewGuid().ToString('N').Substring(0, 8)
    $stem = '{0}-{1}-{2}' -f $Name, (Get-Date -Format 'yyyyMMdd-HHmmss'), $suffix
    return @{
        Out = (Join-Path $directory ($stem + '.out.log'))
        Err = (Join-Path $directory ($stem + '.err.log'))
    }
}
