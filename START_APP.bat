@echo off
setlocal enabledelayedexpansion

echo ===============================================================================
echo                Quantum EEG Signal Classifier - Application Launcher
echo ===============================================================================
echo.
echo Model: Quantum EEG Classifier v2.1.0 (Real VQC ^& SamplerV2)
echo.

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

set "PYTHON_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Python virtual environment not found at:
    echo         "%PYTHON_EXE%"
    echo Please ensure the .venv is installed properly.
    pause
    exit /b 1
)

echo [1/2] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "Quantum EEG Backend (FastAPI)" cmd /k "cd /d "%SCRIPT_DIR%" && "%PYTHON_EXE%" -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload"

echo Waiting 3 seconds for backend initialization...
timeout /t 3 /nobreak >nul

echo [2/2] Starting React frontend on http://localhost:5173 ...
start "Quantum EEG Frontend (Vite)" cmd /k "cd /d "%SCRIPT_DIR%frontend" && npm run dev"

echo.
echo ===============================================================================
echo All services launched!
echo.
echo   * Backend API:       http://127.0.0.1:8000
echo   * API Docs:          http://127.0.0.1:8000/docs
echo   * v2.1.0 Health:     http://127.0.0.1:8000/api/v2.1.0/health
echo   * Frontend Web UI:   http://localhost:5173
echo ===============================================================================
echo.
echo Leave the opened terminal windows running to keep the services active.
echo Press any key to close this launcher window...
pause >nul
