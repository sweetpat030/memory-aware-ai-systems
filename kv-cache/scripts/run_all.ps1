param(
    [string]$Python = "python",
    [switch]$RunFullBench,
    [switch]$SkipBench
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not (Test-Path $Python)) {
    $Python = (Get-Command python -ErrorAction Stop).Source
}

# Locate CMake (PATH first, then Visual Studio 2022 Build Tools)
$CMake = (Get-Command cmake.exe -CommandType Application -ErrorAction SilentlyContinue).Source
$CTest = (Get-Command ctest.exe -CommandType Application -ErrorAction SilentlyContinue).Source
if (-not $CMake) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -version "[17.0,18.0)" -products "*" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) {
            $cmakeDir = Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
            if (Test-Path (Join-Path $cmakeDir "cmake.exe")) {
                $CMake = Join-Path $cmakeDir "cmake.exe"
                $CTest = Join-Path $cmakeDir "ctest.exe"
            }
        }
    }
}

Write-Host "=== [1/5] Build & Test C++17 Targets (Release x64) ===" -ForegroundColor Cyan
if ($CMake) {
    & $CMake -S $RepoRoot -B (Join-Path $RepoRoot "build")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $CMake --build (Join-Path $RepoRoot "build") --config Release
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $CTest --test-dir (Join-Path $RepoRoot "build") -C Release --output-on-failure
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Warning "CMake not found; skipping C++ build."
}

Write-Host "`n=== [2/5] Run Python Unit & Integration Tests (pytest) ===" -ForegroundColor Cyan
& $Python -m pytest -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [3/5] Phase 1 & Phase 2 Quick CLI Demos ===" -ForegroundColor Cyan
& $Python -m python.kv_calculator --model llama3_8b_gqa_24g --compare-attention
$CliExe = Join-Path $RepoRoot "build\Release\kv_block_manager_cli.exe"
if (Test-Path $CliExe) {
    Write-Host ""
    & $CliExe
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [4/5] Phase 5 Experiments A-D Simulator & Figure Generation ===" -ForegroundColor Cyan
& $Python -m python.simulator
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python -m python.plot_results
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [5/5] Phase 6 Real Host CPU Microbenchmark ===" -ForegroundColor Cyan
if ($SkipBench) {
    Write-Host "Skipped CPU microbenchmark (preserving existing results/measured/*)."
} elseif ($RunFullBench) {
    & $Python (Join-Path $RepoRoot "benchmarks\run_benchmarks.py") --warmups 3 --repeats 11
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Python -m python.plot_results
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "Running quick mode (pass -RunFullBench for 3 warmup + 11 repeat, or -SkipBench to preserve saved CSV)."
    & $Python (Join-Path $RepoRoot "benchmarks\run_benchmarks.py") --quick
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
