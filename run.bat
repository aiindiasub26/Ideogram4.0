@echo off
setlocal
cd /d "%~dp0"

title GGF Ideogram 4 FP8

set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "HF_HOME=%~dp0hf_home"
set "HF_HUB_CACHE=%~dp0hf_cache"
set "TRANSFORMERS_CACHE=%~dp0hf_cache"
set "HF_XET_CACHE=%~dp0hf_xet_cache"

if not exist "%~dp0.venv\Scripts\python.exe" (
  echo [ERROR] Local venv not found.
  echo Run the installer first:
  echo %~dp0..\Install-Ideogram4.bat
  pause
  exit /b 1
)

if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%HF_HUB_CACHE%" mkdir "%HF_HUB_CACHE%"
if not exist "%HF_XET_CACHE%" mkdir "%HF_XET_CACHE%"
if not exist "%~dp0outputs" mkdir "%~dp0outputs"

call "%~dp0.venv\Scripts\activate.bat"
"%~dp0.venv\Scripts\python.exe" "%~dp0app\app.py"
pause
