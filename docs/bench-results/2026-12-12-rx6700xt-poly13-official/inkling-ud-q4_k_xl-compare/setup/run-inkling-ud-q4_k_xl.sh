#!/bin/sh
cd "<poly12-checkout>/terminal"
exec "<poly12-checkout>/terminal/.venv/bin/python" "<poly12-checkout>/terminal/serve/server.py" "--engine" "strata" "--config" "<poly12-checkout>/terminal/strata-inkling-ud-q4_k_xl.json" "--port" "8099"
