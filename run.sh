#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=${PYTHON:-$HOME/.pyenv/versions/3.11.8/bin/python}
if [ "$(uname -s)" = Darwin ]; then
  { /usr/sbin/system_profiler SPHardwareDataType 2>/dev/null | grep -E "Model (Name|Identifier):|Chip:|Total Number of Cores:|Memory:"; sw_vers; } > hardware.log
else
  { uname -smr; lscpu; } > hardware.log
fi
"$PYTHON" -B -m unittest -v 2>&1 | tee tests.log
"$PYTHON" -B -u pilot.py 2>&1 | tee run.log
