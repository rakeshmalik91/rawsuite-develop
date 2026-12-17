@echo off
setlocal enabledelayedexpansion

set "RUN_PERF=0"
set "SKIP_RELEASE=0"
for %%A in (%*) do (
    if /I "%%~A"=="--perf" set "RUN_PERF=1"
    if /I "%%~A"=="--quick" set "SKIP_RELEASE=1"
)

echo === RawSuite: Develop - Clippy ===
cargo clippy --workspace --all-targets -- -D warnings
if errorlevel 1 exit /b %errorlevel%

echo.
echo === RawSuite: Develop - Workspace Unit and Integration Tests ===
cargo test --workspace
if errorlevel 1 exit /b %errorlevel%

echo.
echo === RawSuite: Develop - Check All Targets ===
cargo check --workspace --all-targets
if errorlevel 1 exit /b %errorlevel%

if "!SKIP_RELEASE!"=="0" (
    echo.
    echo === RawSuite: Develop - Release Build ===
    cargo build --release --workspace
    if errorlevel 1 exit /b %errorlevel%
)

where wsl >nul 2>nul
if not errorlevel 1 (
    wsl -d Ubuntu-24.04 -- bash -lc "command -v cargo >/dev/null 2>&1" >nul 2>nul
    if not errorlevel 1 (
        echo.
        echo === RawSuite: Develop - Linux Clippy ^(WSL Ubuntu-24.04^) ===
        for /f "delims=" %%P in ('wsl -d Ubuntu-24.04 wslpath -a "%CD%"') do set "WSL_REPO=%%P"
        wsl -d Ubuntu-24.04 -- bash -lc "cd '!WSL_REPO!' && cargo clippy --workspace --all-targets -- -D warnings"
        if errorlevel 1 exit /b %errorlevel%
    )
)

if defined CC_aarch64_apple_darwin (
    echo.
    echo === RawSuite: Develop - macOS Clippy ^(aarch64-apple-darwin^) ===
    cargo clippy --workspace --all-targets --target aarch64-apple-darwin -- -D warnings
    if errorlevel 1 exit /b %errorlevel%
)

if "!RUN_PERF!"=="1" (
    echo.
    echo === RawSuite: Develop - AI Model Performance and Quality Benchmarks ===
    cargo test --release -p rawsuite-develop-ai --test perf_models -- --ignored --nocapture
    if errorlevel 1 exit /b %errorlevel%
) else (
    echo.
    echo Tip: Pass --perf for AI benchmarks ^(perf_models^), or --quick to skip the release build.
)

echo.
echo All checks passed!
