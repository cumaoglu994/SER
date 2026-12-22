#!/bin/sh
set -eu
cd "$(dirname "$0")"
export MPLCONFIGDIR="$PWD/runs/.mpl"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=4
if [ "$(uname)" = Darwin ]; then
  omp=$(.venv/bin/python -c 'import importlib.util; print(next(iter(importlib.util.find_spec("sklearn").submodule_search_locations)) + "/.dylibs")')
  if [ -f "$omp/libomp.dylib" ]; then
    export DYLD_LIBRARY_PATH="$omp${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
  fi
fi
exec .venv/bin/python "$@"
