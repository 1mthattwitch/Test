@echo off
REM Pose Finder launcher (Windows). Double-click to run.
cd /d "%~dp0"
where python >nul 2>nul || (echo Python 3.11+ is required. Install it from python.org and tick "Add to PATH". & pause & exit /b 1)
if not exist .venv (
  echo First run: creating environment and installing packages...
  python -m venv .venv || (pause & exit /b 1)
  call .venv\Scripts\python -m pip install --upgrade pip
  call .venv\Scripts\python -m pip install -r requirements.txt || (pause & exit /b 1)
)
if "%1"=="--fetch-models" (
  call .venv\Scripts\python -m posefinder.analysis.models
  exit /b
)
call .venv\Scripts\python -m posefinder
pause
