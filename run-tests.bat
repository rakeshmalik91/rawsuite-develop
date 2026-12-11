@echo off
setlocal enabledelayedexpansion

echo === RawSuite: Develop - Clippy ===
cargo clippy --all-targets -- -D warnings
if errorlevel 1 exit /b %errorlevel%

echo.
echo === RawSuite: Develop - Workspace Unit and Integration Tests ===
cargo test --workspace
if errorlevel 1 exit /b %errorlevel%

if /I "%~1"=="--perf" (
    echo.
    echo === RawSuite: Develop - AI Model Performance and Quality Benchmarks ===
    cargo test --release -p rawsuite-develop-ai --test perf_models -- --ignored --nocapture
    if errorlevel 1 exit /b %errorlevel%
) else (
    echo.
    echo Tip: Pass --perf to also run the release AI CPU vs DirectML GPU benchmark ^(perf_models^).
)

echo.
echo All checks passed!
