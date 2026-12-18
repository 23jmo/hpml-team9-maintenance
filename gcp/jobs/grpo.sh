#!/usr/bin/env bash
# GRPO with LoRA on an open model, vLLM for rollouts; resumes after a preemption.
# On a 40 GB A100, a 4B model leaves room for the vLLM engine next to training.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-$HOME/venv/bin/python}
MODEL=${MODEL:-Qwen/Qwen3-4B}
$PY -m llm.grpo --model "$MODEL" --device cuda --bf16 true --lora true --lora_rank 32 \
  --vllm true --grad_ckpt true --attn flex_attention --sft_steps ${SFT_STEPS:-200} --sft_episodes 300 \
  --steps ${STEPS:-30} --incidents 4 --group 8 --max_turns 24 --keep 4 --result_chars 800 \
  --microbatch 8 --lr ${LR:-2e-5} --save_every 5 --out runs/grpo-$(basename "$MODEL") --resume
echo GRPO DONE
