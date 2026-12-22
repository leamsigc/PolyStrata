@echo off
title PolyStrata qwen4-UD-Q4_K_XL
cd /d "D:<inference>/PolyStrata-main-d7b01bb\terminal"
"D:<inference>/PolyStrata-main-d7b01bb\terminal\.venv\Scripts\python.exe" "D:<inference>/PolyStrata-main-d7b01bb\terminal\serve\server.py" "--engine" "strata" "--config" "D:<inference>/PolyStrata-main-d7b01bb\terminal\strata-qwen4-ud-q4_k_xl.json" "--port" "8099"
if errorlevel 1 pause
