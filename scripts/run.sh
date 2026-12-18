#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUTPUT=${OUTPUT:-replication}
P=${PYTHON:-python3}
mkdir -p "$OUTPUT"
if [[ -f "$OUTPUT/serial-947.json" ]]; then echo 'Use a fresh OUTPUT directory.'; exit 1; fi
if [[ $(uname) == Darwin ]]; then /usr/sbin/system_profiler SPHardwareDataType | grep -E 'Model Identifier:|Chip:|Total Number of Cores:|Memory:' > "$OUTPUT/hardware.txt"; sw_vers >> "$OUTPUT/hardware.txt"; else lscpu > "$OUTPUT/hardware.txt"; fi
for spec in '947 serial batch reuse workers' '948 workers reuse batch serial' '949 batch serial workers reuse'; do
  set -- $spec; seed=$1; shift
  for mode in "$@"; do "$P" -B src/experiment.py "$mode" "$seed"; done
done
"$P" -B src/analyze.py
