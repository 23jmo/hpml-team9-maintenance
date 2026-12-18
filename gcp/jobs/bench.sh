#!/usr/bin/env bash
# The HPML measurements: GPU equivalence, simulator speed ladder, profiles.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/venv/bin/python}
mkdir -p runs/bench
$PY -m bench.gpu_equivalence --device cuda | tee runs/bench/gpu_equivalence.txt
$PY -m bench.env_throughput --devices cpu cuda --compile --procs 12 \
  --batches 1 64 1024 4096 16384 65536 262144 --out runs/bench/throughput.json
$PY -m bench.profile_step --device cuda --batch 16384 --out runs/bench/profile
$PY -m bench.profile_step --device cpu --batch 4096 --out runs/bench/profile
echo BENCH DONE
