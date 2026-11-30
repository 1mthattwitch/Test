@echo off
setlocal
REM Pose Finder launcher (Windows). Double-click to run. It checks GitHub for updates first.
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3.10 or newer was not found.
  echo Install it with:  winget install Python.Python.3.12   ^(then run this again^)
  echo or see START-HERE.txt
  pause
  exit /b 1
)
%PY% scripts\bootstrap.py %*
if errorlevel 1 (
  echo.
  echo Something went wrong. Details are in logs\launch.log
  pause
  exit /b 1
)
endlocal
