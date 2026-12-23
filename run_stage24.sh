#!/bin/sh
set -eu
cd "$(dirname "$0")"
.venv/bin/python test_stage24.py -v
.venv/bin/python stage24_features.py
.venv/bin/python stage24.py
.venv/bin/python verify_stage24.py
.venv/bin/python stage24_tta.py
.venv/bin/python verify_stage24_tta.py
