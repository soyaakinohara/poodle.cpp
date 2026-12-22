@echo off
chcp 65001 >nul
set "SCRIPT_DIR=%~dp0"
if defined POODLE_PYTHON (
    set "PY_EXE=%POODLE_PYTHON%"
) else if exist "%SCRIPT_DIR%.venv\Scripts\python.exe" (
    set "PY_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)
"%PY_EXE%" "%SCRIPT_DIR%poodle_launcher.py" %*
pause
