#!/bin/sh
set -eu
cd "$(dirname "$0")"
for model in wavlm xlsr; do
    if [ ! -f "runs/stage22/$model.npz" ]; then
        .venv/bin/python stage22_features.py "$model"
    fi
done
.venv/bin/python test_stage22.py -v
.venv/bin/python stage22.py
.venv/bin/python stage22_svm.py
.venv/bin/python verify_stage22.py
.venv/bin/python stage22_tune.py
if [ ! -f runs/stage22/large_original.npz ]; then
    .venv/bin/python stage22_raw.py
fi
.venv/bin/python stage22_tune.py --original
.venv/bin/python verify_stage22_tune.py
