@echo off
title BrainVision 3D - Clinical Benchmark Evaluator
echo ======================================================================
echo   BrainVision 3D - Validation & Benchmark Evaluation Runner
echo   Computes DSC (Dice), HD95 (mm), Sensitivity, and Latency
echo ======================================================================
echo.
python backend\evaluate.py %*
echo.
echo Evaluation complete! Detailed metrics saved to backend\checkpoints\eval_results.json
pause
