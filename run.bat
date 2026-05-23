@echo off
cd /d "%~dp0"

echo ========================================
echo   Temperament Music - Windows
echo ========================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10+ from python.org
    pause
    exit /b 1
)

python -c "import librosa" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies, please wait...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] pip install failed
        pause
        exit /b 1
    )
    echo.
)

if not exist "temperament_model.h5" (
    echo [WARNING] temperament_model.h5 not found in this folder.
    echo Train in Colab or locally via IiT.ipynb
    echo.
)

python app_windows.py
if errorlevel 1 pause
