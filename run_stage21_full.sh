#!/bin/sh
# From the existing stage 21 pilot, preserve all pilot outputs.
set -eu
cd "$(dirname "$0")"
export MPLCONFIGDIR="$PWD/runs/stage21/expanded/mpl"
mkdir -p "$MPLCONFIGDIR"
.venv/bin/python stage21_expand.py
.venv/bin/python test_stage21_full.py -v
.venv/bin/python stage21_full.py
.venv/bin/python stage21_calibration.py
.venv/bin/python stage21_transfer.py
.venv/bin/python stage21_svm.py
.venv/bin/python verify_stage21_full.py
