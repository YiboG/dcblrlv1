@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_visualization.ps1" %*
set "launch_exit=%errorlevel%"
if not "%launch_exit%"=="0" (
  echo.
  echo Startup failed. Review the error above.
  pause
)
exit /b %launch_exit%
