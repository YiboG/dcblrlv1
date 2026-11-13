@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\start_desktop.ps1" -Demo route-json-interface %*
set "launch_exit=%errorlevel%"
if not "%launch_exit%"=="0" (
  echo.
  echo Startup failed. Review the error above.
  pause
)
exit /b %launch_exit%
