param(
    [switch]$WithRegression
)

$ErrorActionPreference = 'Stop'
$repositoryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
$runtimePython = Join-Path $repositoryRoot '.runtime\python\python.exe'
$venvSitePackages = Join-Path $repositoryRoot '.venv\Lib\site-packages'
$sourceRoot = Join-Path $repositoryRoot 'src'

if (-not (Test-Path -LiteralPath $runtimePython)) {
    throw "Repository Python runtime not found: $runtimePython"
}

$pythonPathParts = @($sourceRoot)
if (Test-Path -LiteralPath $venvSitePackages) {
    $pythonPathParts = @($venvSitePackages) + $pythonPathParts
}
if ($env:PYTHONPATH) {
    $pythonPathParts += $env:PYTHONPATH
}
$env:PYTHONPATH = $pythonPathParts -join ';'

Push-Location $repositoryRoot
try {
    $targets = @('.\.bawooha-docs\test\four-stage-end-to-end-rl')
    if ($WithRegression) {
        $targets = @(
            '.\tests\test_environment.py',
            '.\tests\test_training_protocol.py'
        ) + $targets
    }
    & $runtimePython -m pytest @targets -q
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
