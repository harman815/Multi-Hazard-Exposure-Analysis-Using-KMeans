@echo off
cd /d "%~dp0"
title Diabetic Retinopathy Feature Visualization
echo ======================================================================
echo Starting Explainable Diabetic Retinopathy Screening Server...
echo PCA ^& t-SNE High-Dimensional Retinal Feature Space
echo ======================================================================

set PYTHON_CMD="C:\Users\Harman\AppData\Local\Programs\Python\Python312\python.exe"

if exist %PYTHON_CMD% (
    %PYTHON_CMD% main.py
) else (
    py -3 main.py
)

pause
