#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
PYTHON=${PYTHON:-.venv/bin/python}
case "${1:-metrics}" in
    full)
        "$PYTHON" -u three_infer.py --batch 3
        "$PYTHON" -u three_views.py
        "$PYTHON" -u three_any.py --batch 16
        ;;
    fit|metrics) ;;
    *) echo "Usage: bash run_three.sh [metrics | fit | full]" >&2; exit 2 ;;
esac
if [[ "${1:-metrics}" != metrics ]]; then
    "$PYTHON" -u three_heads.py
    "$PYTHON" -u three_heads.py --within
fi
"$PYTHON" -u three_eval.py
"$PYTHON" -m unittest discover -s tests -p "test_three.py" -v
