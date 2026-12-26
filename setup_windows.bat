@echo off
setlocal
echo ============================================================
echo   BIOMEDICAL AI OFFLINE ECOSYSTEM - ONE-TIME SETUP
echo   (Run once with internet ON; after this it runs 100%% offline)
echo ============================================================
cd /d "%~dp0"

if not exist ".venv" (
    echo [1/4] Creating Python virtual environment (.venv)...
    python -m venv .venv || (
        echo ERROR: Python not found in PATH! Install Python 3.10 or 3.11 first.
        pause
        exit /b 1
    )
)

echo [2/4] Installing Python backend packages...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements.txt || (
    echo ERROR: pip install failed. Check internet connection and retry.
    pause
    exit /b 1
)

echo [3/4] Building React offline frontend (frontend\dist)...
cd frontend
call npm install || (
    echo ERROR: Node.js / npm not found! Install Node.js LTS first.
    pause
    exit /b 1
)
call npm run build || (
    echo ERROR: Frontend build failed.
    pause
    exit /b 1
)
cd ..

echo [4/4] Verifying models in backend\models_store\ ...
python -m backend.verify_models

echo.
echo ============================================================
echo   SETUP COMPLETE! Now double-click Start_Biomedical_AI.bat
echo ============================================================
pause
