#!/usr/bin/env bash
# One command: set up the venv (first run only) and run the whole pipeline.
# Pass --bout <id> to select a bout from src/fencing_cv/bouts.py (default: tokyo).
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x venv/bin/python ]; then
  python3 -m venv venv
  venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
  venv/bin/pip install -q -r requirements.txt
fi
cd src && ../venv/bin/python -m fencing_cv.run "$@"
