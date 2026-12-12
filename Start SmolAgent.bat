@echo off
rem SmolAgent launcher: double-click to start. The first run sets everything up (a few minutes); later runs
rem start straight away. Needs Python 3.12 (installed for you with winget when it's missing).
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title SmolAgent
set "LOG=%~dp0launcher.log"
echo [%date% %time%] launcher start > "%LOG%"

rem ---- 1. Python 3.12 ----
set "PY="
py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12"
if not defined PY (
  python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo Python 3.12 not found. Installing it with winget...
  winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements >>"%LOG%" 2>&1
  py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12"
)
if not defined PY (
  echo.
  echo Could not find or install Python 3.12.
  echo Install it from https://www.python.org/downloads/release/python-3120/ ^(tick "Add to PATH"^), then run this again.
  echo See launcher.log for details.
  pause
  exit /b 1
)
echo Using %PY% >>"%LOG%"

rem ---- 2. Private environment in .venv (only made once) ----
if not exist ".venv\Scripts\python.exe" (
  echo First run: creating the app's own Python environment...
  %PY% -m venv .venv >>"%LOG%" 2>&1
  if errorlevel 1 (
    echo Could not create .venv. See launcher.log.
    pause
    exit /b 1
  )
)
set "VPY=%~dp0.venv\Scripts\python.exe"
set "VPYW=%~dp0.venv\Scripts\pythonw.exe"

rem ---- 3. Packages: installed again only when requirements.txt changes ----
set "NEED=1"
if exist ".venv\requirements.installed" (
  fc /b "requirements.txt" ".venv\requirements.installed" >nul 2>&1 && set "NEED="
)
if defined NEED (
  echo Installing the app's packages ^(first run or after an update; this takes a few minutes^)...
  "%VPY%" -m pip install --upgrade pip >>"%LOG%" 2>&1
  rem Docling's 2B document model needs PyTorch with CUDA; plain pip gives the CPU-only build on Windows
  nvidia-smi >nul 2>&1 && (
    echo NVIDIA GPU found: installing PyTorch with CUDA for the Docling 2B model...
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 >>"%LOG%" 2>&1
  )
  "%VPY%" -m pip install -r requirements.txt >>"%LOG%" 2>&1
  if errorlevel 1 (
    echo Package install failed. See launcher.log.
    pause
    exit /b 1
  )
  copy /y "requirements.txt" ".venv\requirements.installed" >nul
  echo Warming up ^(loads every module and the search model once^)...
  "%VPY%" app.py --prewarm >>"%LOG%" 2>&1
)

rem ---- 4. Desktop shortcut (made once) ----
if not exist ".venv\shortcut.done" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\SmolAgent.lnk');" ^
    "$s.TargetPath='%~f0'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0packaging\icon.ico'; $s.WindowStyle=7; $s.Save()" >>"%LOG%" 2>&1
  echo.> ".venv\shortcut.done"
)

rem ---- 5. Start (no console window); --console keeps the console for debugging ----
if /i "%~1"=="--console" (
  "%VPY%" app.py
  pause
  exit /b
)
echo Starting SmolAgent... >>"%LOG%"
start "" "%VPYW%" app.py
exit /b 0
