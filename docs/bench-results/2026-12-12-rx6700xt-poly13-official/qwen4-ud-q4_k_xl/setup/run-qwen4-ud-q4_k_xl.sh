#!/bin/sh
cd "<poly13-checkout>/terminal"
exec "<poly13-checkout>/terminal/.venv/bin/python" "<poly13-checkout>/terminal/serve/server.py" "--engine" "strata" "--config" "<poly13-checkout>/terminal/strata-qwen4-ud-q4_k_xl.json" "--port" "8099"
