@echo off
cd /d "%~dp0"
set "PY="
for /f "delims=" %%i in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%i"
if not defined PY for /f "delims=" %%i in ('where python 2^>nul ^| findstr /v /i WindowsApps') do if not defined PY set "PY=%%i"
if not defined PY (
  echo Python 3.10+ was not found. Install it from python.org, tick "Add python.exe to PATH", then run this again.
  pause
  exit /b 1
)
echo Using %PY%
"%PY%" install.py
pause
