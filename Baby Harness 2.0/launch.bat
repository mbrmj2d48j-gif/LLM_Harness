@echo off
setlocal
title BABY HARNESS 2 - Simple Harness

rem Always run from the folder this script lives in, so relative paths
rem (settings, SIM memory, report/crash logs) resolve correctly.
cd /d "%~dp0"

rem Prefer a plain "python" on PATH; fall back to the "py" launcher.
where python >nul 2>nul
if %errorlevel%==0 (
    python simple_harness.py
    goto :end
)

where py >nul 2>nul
if %errorlevel%==0 (
    py simple_harness.py
    goto :end
)

echo [!] Python was not found on PATH.
echo     Install it from https://python.org (tick "Add to PATH") and try again.

:end
echo.
pause
