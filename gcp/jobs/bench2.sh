#!/usr/bin/env bash
# CUDA-graph simulator and PPO training-speed ablation.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/venv/bin/python}
export PYTHONUNBUFFERED=1
mkdir -p runs/bench
$PY -m pytest -q simulation/tests/test_vector.py -k cuda_graph
$PY -m bench.graph_speed --batches 1024 4096 16384 65536 262144 --out runs/bench/graph.json
$PY -m bench.ppo_speed --updates 8 --out runs/bench/ppo_speed.json
echo BENCH2 DONE
