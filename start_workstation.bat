@echo off
title BrainVision 3D - Medical Neuro-Imaging Workstation
echo ======================================================================
echo   BrainVision 3D - Clinical Neuro-Imaging & AI Segmentation Platform
echo   Hardware Acceleration: NVIDIA GeForce RTX 3050 (6 GB VRAM)
echo ======================================================================
echo.
echo [1/2] Verifying Python environment and GPU connectivity...
python backend\check_env.py
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python environment check failed. Please ensure dependencies are installed.
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo [2/2] Launching BrainVision 3D Production Server at http://localhost:8000 ...
timeout /t 2 /nobreak > nul
start "" http://localhost:8000/

python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
pause
