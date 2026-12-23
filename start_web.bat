@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ROOT=%~dp0"
set "PY=%ROOT%.venv-win\Scripts\python.exe"
if not exist "%PY%" (
  echo [start_web] Virtualenv python not found: "%PY%"
  pause
  exit /b 1
)
cd /d "%ROOT%"
echo [start_web] Starting local AI web visualizer ^(http://127.0.0.1:8765^)...
"%PY%" -u -m web_tool.server --host 127.0.0.1 --port 8765 --open %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo [start_web] Server exited with code %RC%
  pause
)
exit /b %RC%
