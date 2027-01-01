Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = if ($env:CAUSET_PYTHON) { $env:CAUSET_PYTHON } else { "python" }

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable not found: $Python"
}

$PreviousPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = $RepoRoot

function Invoke-PythonStep {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    Write-Host ""
    Write-Host ("=== [{0}] START ===" -f $Name)
    $ExitCode = 1
    Push-Location -LiteralPath $RepoRoot
    try {
        & $Python -u @Arguments
        $ExitCode = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }

    if ($ExitCode -ne 0) {
        throw ("[{0}] failed with exit code {1}" -f $Name, $ExitCode)
    }
    Write-Host ("=== [{0}] OK ===" -f $Name)
}

try {
    Invoke-PythonStep -Name "weak-wave 24-diamond detection" -Arguments @(
        "scripts\v2_weak_wave_variance.py",
        "--detect-omega", "0.50",
        "--n-diamonds", "24",
        "--output-dir", "v2_outputs\weak_wave_detect"
    )

    Invoke-PythonStep -Name "8-seed production SdS/RN" -Arguments @(
        "scripts\v2_mixed_curvature_audit.py",
        "--preset", "production",
        "--n-seeds", "8",
        "--n-bg", "10000",
        "--m-w", "2000",
        "--workers", "1"
    )

    Invoke-PythonStep -Name "render Task 2.2 report" -Arguments @(
        "scripts\v2_render_step2_report.py"
    )

    Invoke-PythonStep -Name "generate publication figures and tables" -Arguments @(
        "scripts\v2_make_figures_and_tables.py"
    )
}
finally {
    if ($null -eq $PreviousPythonPath) {
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    }
    else {
        $env:PYTHONPATH = $PreviousPythonPath
    }
}

Write-Host ""
Write-Host "v2 production queue completed successfully."
$DonePath = Join-Path $RepoRoot "v2_outputs\queue.done"
Set-Content -LiteralPath $DonePath -Value (Get-Date -Format "o") -Encoding UTF8
