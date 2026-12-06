@echo off
rem Turns "start SmolAgent when I log in to Windows" on or off (run it again to switch).
set "LNK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\SmolAgent.lnk"
if exist "%LNK%" (
  del "%LNK%"
  echo SmolAgent will no longer start with Windows.
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$s=(New-Object -ComObject WScript.Shell).CreateShortcut('%LNK%');" ^
    "$s.TargetPath='%~dp0Start SmolAgent.bat'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0packaging\icon.ico'; $s.WindowStyle=7; $s.Save()"
  echo SmolAgent will now start when you log in to Windows. Run this again to turn it off.
)
pause
