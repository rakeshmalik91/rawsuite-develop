@echo off
setlocal

for %%I in ("%~dp0..") do set "RAWSUITE_ROOT=%%~fI"
set "RAWSUITE_PICK_DIR=%RAWSUITE_ROOT%\rawsuite-pick"
set "RAWSUITE_DEVELOP_DIR=%RAWSUITE_ROOT%\rawsuite-develop"
set "RAWSUITE_STARSTACKER_DIR=%RAWSUITE_ROOT%\rawsuite-starstacker"

where cargo >nul 2>&1
if errorlevel 1 (
    if exist "%USERPROFILE%\.cargo\bin\cargo.exe" (
        set "CARGO_BIN=%USERPROFILE%\.cargo\bin\cargo.exe"
    ) else (
        echo [ERROR] cargo not found in PATH or "%USERPROFILE%\.cargo\bin\cargo.exe".
        exit /b 1
    )
) else (
    set "CARGO_BIN=cargo"
)

if not exist "%RAWSUITE_PICK_DIR%\Cargo.toml" (
    echo [ERROR] RawSuite: Pick repo not found at "%RAWSUITE_PICK_DIR%".
    exit /b 1
)
if not exist "%RAWSUITE_DEVELOP_DIR%\Cargo.toml" (
    echo [ERROR] RawSuite: Develop repo not found at "%RAWSUITE_DEVELOP_DIR%".
    exit /b 1
)
if not exist "%RAWSUITE_STARSTACKER_DIR%\Cargo.toml" (
    echo [ERROR] RawSuite - StarStacker repo not found at "%RAWSUITE_STARSTACKER_DIR%".
    exit /b 1
)

call :build_app "%RAWSUITE_PICK_DIR%\Cargo.toml" "rawsuite-pick-app" "RawSuite: Pick"
if errorlevel 1 exit /b 1

call :build_app "%RAWSUITE_DEVELOP_DIR%\Cargo.toml" "rawsuite-develop-app" "RawSuite: Develop"
if errorlevel 1 exit /b 1
call :copy_develop_ai_assets "%RAWSUITE_DEVELOP_DIR%"
if errorlevel 1 exit /b 1

call :build_app "%RAWSUITE_STARSTACKER_DIR%\Cargo.toml" "" "RawSuite - StarStacker"
if errorlevel 1 exit /b 1

echo.
echo ============================================
echo  All three release builds succeeded!
echo  - "%RAWSUITE_PICK_DIR%\target\release\rawsuite-pick.exe"
echo  - "%RAWSUITE_DEVELOP_DIR%\target\release\rawsuite-develop.exe"
echo  - "%RAWSUITE_STARSTACKER_DIR%\target\release\rawsuite-starstacker.exe"
echo  - "%RAWSUITE_STARSTACKER_DIR%\target\release\rawsuite-starstacker-cli.exe"
echo ============================================
exit /b 0

:copy_develop_ai_assets
set "AI_SOURCE=%~1\rawsuite-develop-app\resources\ai"
set "AI_DEST=%~1\target\release\resources\ai"
if not exist "%AI_SOURCE%\ivme-denoise-v1.onnx" (
    echo [ERROR] AI Denoise model asset not found in "%AI_SOURCE%".
    exit /b 1
)
if not exist "%AI_DEST%" mkdir "%AI_DEST%"
if errorlevel 1 (
    echo [ERROR] Could not create AI Denoise output directory "%AI_DEST%".
    exit /b 1
)
for %%F in (ivme-denoise-v1.onnx onnxruntime.dll onnxruntime_providers_shared.dll ONNXRUNTIME-LICENSE.txt ONNXRUNTIME-THIRD-PARTY-NOTICES.txt MODEL-LICENSE-APACHE-2.0.txt MODEL-NOTICE.txt) do (
    if not exist "%AI_SOURCE%\%%F" (
        echo [ERROR] AI Denoise asset missing: "%AI_SOURCE%\%%F".
        exit /b 1
    )
    copy /Y "%AI_SOURCE%\%%F" "%AI_DEST%\%%F" >nul
    if errorlevel 1 (
        echo [ERROR] Could not copy AI Denoise asset "%%F".
        exit /b 1
    )
)
echo AI Denoise model and CPU runtime copied to "%AI_DEST%".
exit /b 0

:build_app
echo.
echo ============================================
echo  Building %~3 (release)
echo ============================================
if "%~2"=="" (
    "%CARGO_BIN%" build --release --manifest-path "%~1"
) else (
    "%CARGO_BIN%" build --release --manifest-path "%~1" -p %~2
)
if errorlevel 1 (
    echo [ERROR] %~3 build failed.
    exit /b 1
)
exit /b 0
