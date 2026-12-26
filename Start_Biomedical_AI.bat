@echo off
setlocal
title Biomedical AI Offline Server (http://127.0.0.1:8000)
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo ERROR: .venv not found. Please run setup_windows.bat once first!
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
echo Starting Biomedical AI Offline Ecosystem at http://127.0.0.1:8000 ...
echo Keep this window open during the presentation. Press Ctrl+C to stop.
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
