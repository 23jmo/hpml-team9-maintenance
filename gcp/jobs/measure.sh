#!/usr/bin/env bash
# Measure LLM tiers on simulated handoffs (Gemini on Vertex AI; billed to the project).
# Prices are ASSUMED (upper-end guesses) and only used for the spending cap and the
# dollar column; tokens and seconds are measured.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/venv/bin/python}
export PYTHONUNBUFFERED=1
mkdir -p runs/profiles
$PY -m llm.measure --client gemini:gemini-3.8-flash --project hpml-510801 --allow_paid \
  --price 0.5 3 --max_usd 5 --episodes 40 --mode handoff --out runs/profiles/gemini-3.8-flash.json \
  > runs/profiles/gemini-3.8-flash.log 2>&1
$PY -m llm.measure --client gemini:gemini-4-neon --project hpml-510801 --allow_paid \
  --price 4 24 --max_usd 15 --episodes 40 --mode handoff --out runs/profiles/gemini-4-neon.json \
  > runs/profiles/gemini-4-neon.log 2>&1
echo MEASURE DONE
