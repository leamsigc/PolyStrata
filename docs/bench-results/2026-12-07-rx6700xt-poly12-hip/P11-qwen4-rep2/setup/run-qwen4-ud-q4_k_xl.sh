#!/bin/sh
cd "<poly11-checkout>/terminal"
exec "<poly11-checkout>/terminal/.venv/bin/python" "<poly11-checkout>/terminal/serve/server.py" "--engine" "strata" "--config" "<poly11-checkout>/terminal/strata-qwen4-ud-q4_k_xl.json" "--port" "8099"
