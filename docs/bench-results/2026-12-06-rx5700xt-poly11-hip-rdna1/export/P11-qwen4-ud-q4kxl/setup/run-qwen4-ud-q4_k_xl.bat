@echo off
title PolyStrata qwen4-UD-Q4_K_XL
cd /d "<polystrata-checkout>\terminal"
"<polystrata-checkout>\terminal\.venv\Scripts\python.exe" "<polystrata-checkout>\terminal\serve\server.py" "--engine" "strata" "--config" "<polystrata-checkout>\terminal\strata-qwen4-ud-q4_k_xl.json" "--port" "8099"
if errorlevel 1 pause
