#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p runs/stage23
for model in wavlm xlsr; do
    if [ ! -f "runs/stage23/$model.npz" ]; then
        .venv/bin/python stage23_features.py "$model"
    fi
done
.venv/bin/python test_stage23.py -v
.venv/bin/python stage23.py
.venv/bin/python stage23_eval.py
.venv/bin/python verify_stage23.py
