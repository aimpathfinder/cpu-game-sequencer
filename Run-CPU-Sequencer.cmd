@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
  echo Usage: Run-CPU-Sequencer.cmd "your-recording.mp4" [--detect --pace] [other options]
  echo Experimental procedural suggestions only; no game controls are executed.
  exit /b 2
)
set "PY=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
set "VIDEO=%~1"
shift
set "OPTIONS="
:collect
if "%~1"=="" goto run
set OPTIONS=%OPTIONS% %1
shift
goto collect
:run
"%PY%" sequencer.py --video "%VIDEO%" %OPTIONS%
exit /b %errorlevel%
