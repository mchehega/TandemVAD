#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-.venv/bin/python}
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:-metrics}" in
  replay) OPENBLAS_NUM_THREADS="${THREADS:-5}" "$PYTHON" -u r7_replay.py ;;
  dev) "$PYTHON" -u r7_dev.py ;;
  metrics) ;;
  *) echo 'Usage: bash run_r7.sh [metrics | replay | dev]' >&2; exit 2 ;;
esac
"$PYTHON" -u r7_eval.py
"$PYTHON" -m unittest discover -s tests -p test_r7.py -v
