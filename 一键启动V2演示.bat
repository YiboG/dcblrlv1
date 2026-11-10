@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
set "PYTHONW=%~dp0.venv\Scripts\pythonw.exe"

if not exist "%PYTHONW%" (
    echo [ERROR] Missing .venv\Scripts\pythonw.exe
    echo Create the project .venv and install dependencies first.
    pause
    exit /b 1
)

rem Import check so pythonw cannot fail silently.
"%PYTHON%" -c "import deck_rl_v2.gui" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Cannot import deck_rl_v2.gui
    echo Run: .venv\Scripts\python.exe -m pip install -e .
    pause
    exit /b 1
)

start "" "%PYTHONW%" -m deck_rl_v2.gui
exit /b 0
