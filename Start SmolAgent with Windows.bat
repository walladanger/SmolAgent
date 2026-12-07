@echo off
rem Turns "start SmolAgent when I log in to Windows" on or off (run it again to switch).
set "SMOL_LNK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\SmolAgent.lnk"
set "SMOL_DIR=%~dp0"
if exist "%SMOL_LNK%" (
  del "%SMOL_LNK%"
  echo SmolAgent will no longer start with Windows.
) else (
  powershell -NoProfile -Command ^
    "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:SMOL_LNK);" ^
    "$s.TargetPath=(Join-Path $env:SMOL_DIR 'Start SmolAgent.bat'); $s.WorkingDirectory=$env:SMOL_DIR; $s.IconLocation=(Join-Path $env:SMOL_DIR 'packaging\icon.ico'); $s.WindowStyle=7; $s.Save()"
  echo SmolAgent will now start when you log in to Windows. Run this again to turn it off.
)
pause
