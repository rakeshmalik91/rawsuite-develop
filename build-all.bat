@echo off
setlocal enabledelayedexpansion

set "RAWSUITE_DEVELOP_DIR=%~dp0"
if "%RAWSUITE_DEVELOP_DIR:~-1%"=="\" set "RAWSUITE_DEVELOP_DIR=%RAWSUITE_DEVELOP_DIR:~0,-1%"
for %%I in ("%RAWSUITE_DEVELOP_DIR%\..\rawsuite-pick") do set "RAWSUITE_PICK_DIR=%%~fI"

where cargo >nul 2>&1
if %ERRORLEVEL%==0 (
    set "CARGO_BIN=cargo"
) else if exist "%USERPROFILE%\.cargo\bin\cargo.exe" (
    set "CARGO_BIN=%USERPROFILE%\.cargo\bin\cargo.exe"
) else (
    echo [ERROR] cargo not found in PATH or "%USERPROFILE%\.cargo\bin\cargo.exe".
    exit /b 1
)

echo ============================================
echo  Building RawSuite: Pick (release)
echo ============================================
if not exist "%RAWSUITE_PICK_DIR%\Cargo.toml" (
    echo [ERROR] RawSuite: Pick repo not found at "%RAWSUITE_PICK_DIR%".
    exit /b 1
)
pushd "%RAWSUITE_PICK_DIR%"
"%CARGO_BIN%" build --release -p rawsuite-pick-app
if errorlevel 1 (
    popd
    echo [ERROR] RawSuite: Pick build failed.
    exit /b 1
)
popd

echo.
echo ============================================
echo  Building RawSuite: Develop (release)
echo ============================================
pushd "%RAWSUITE_DEVELOP_DIR%"
"%CARGO_BIN%" build --release -p rawsuite-develop-app
if errorlevel 1 (
    popd
    echo [ERROR] RawSuite: Develop build failed.
    exit /b 1
)
popd

echo.
echo ============================================
echo  Both release builds succeeded!
echo  - "%RAWSUITE_PICK_DIR%\target\release\rawsuite-pick.exe"
echo  - "%RAWSUITE_DEVELOP_DIR%\target\release\rawsuite-develop.exe"
echo ============================================
exit /b 0
