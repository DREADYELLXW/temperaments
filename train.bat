@echo off
cd /d "%~dp0"
echo Training model - this may take a long time on CPU.
echo.
python train_local.py
pause
