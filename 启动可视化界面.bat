@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_visualization.ps1" %*
if errorlevel 1 (
  echo.
  echo Startup failed. Review the error above.
  pause
)
