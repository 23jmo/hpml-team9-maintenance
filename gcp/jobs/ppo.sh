#!/usr/bin/env bash
# PPO on both apps at once on the GPU; resumes after a preemption.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/venv/bin/python}
export PYTHONUNBUFFERED=1
$PY -m training.ppo --device cuda --topologies online_boutique hotel_reservation \
  --envs 4096 --horizon 32 --updates ${UPDATES:-400} --bank 8192 --bank_refresh 50 \
  --bc_episodes 6000 --bc_epochs 8 --hidden 256 --rounds 3 --minibatches 16 \
  --eval_every 25 --eval_episodes 1000 --save_every 10 --out runs/ppo-gpu --resume
echo PPO DONE
