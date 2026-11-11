@echo off
setlocal
cd /d "%~dp0"

set "ROUTE_PYTHON=%~dp0.venv\Scripts\python.exe"
set "ROUTE_PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%ROUTE_PYTHONW%" (
    echo [ERROR] Missing .venv\Scripts\pythonw.exe
    pause
    exit /b 1
)
"%ROUTE_PYTHON%" -c "import deck_rl_v2.route_gui" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Cannot import route JSON demo. Install project dependencies first.
    pause
    exit /b 1
)
start "" "%ROUTE_PYTHONW%" -m deck_rl_v2.gui --demo route-json-interface
exit /b 0
