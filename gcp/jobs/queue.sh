#!/usr/bin/env bash
# Run after whatever benchmark is on the GPU: then GRPO.
cd "$(dirname "$0")/../.."
while pgrep -f "bench.ppo_speed|bench.graph_speed|gcp/jobs/bench2" >/dev/null; do sleep 60; done
echo grpo > ~/current_job
bash gcp/jobs/grpo.sh > ~/grpo.log 2>&1
