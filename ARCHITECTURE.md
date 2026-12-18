# Incident triage: system guide

Train IT-incident agents in a fast, calibrated simulator, then run the same
agents on a real Kubernetes cluster through the same tools.

Three tiers handle an incident:

1. a small RL policy (PPO, a graph network over the service graph), which
   fixes routine incidents in microseconds per decision and escalates the rest;
2. a small open LLM trained with GRPO and LoRA, self-hosted;
3. a frontier LLM (Claude or Gemini) as the last resort.

## Components

| Directory | What it does |
|---|---|
| `simulation/` | The simulator: hidden world, noisy tool readings, tool catalog, reference env, batched PyTorch env, baselines. See `simulation/README.md` |
| `training/` | PPO (behavior-cloning warm start, KL to the cloned policy, multi-app training, checkpoint/resume), the graph policy, evaluation |
| `llm/` | The LLM tier: text protocol, clients (scripted, local text model, Claude, Gemini), agent loop and handoff, measurement of escalation profiles, GRPO with LoRA and vLLM |
| `sre_mcp/` | MCP server exposing the tool catalog over the simulator or a real cluster |
| `realcluster/` | Kubernetes backend (Prometheus via Linkerd, kubectl), fault injection (Chaos Mesh and Kubernetes edits), recorder, calibration and fidelity comparison, `BackendEnv` to run any agent on any backend |
| `cluster/` | Scripts to create, set up and delete the GKE cluster |
| `gcp/` | Scripts for the spot A100 VM and its jobs (PPO, GRPO, benchmarks) |
| `bench/` | HPML measurements: simulator speed ladder, profiler traces, tier comparison |
| `src/`, `configs/`, `results/`, `report/` | The original six-service draft, unchanged |

## How the pieces connect

- One tool catalog (`simulation/tools.py`) is used everywhere: RL action ids,
  Claude tool definitions, Gemini function declarations, MCP tools, and the
  text protocol for small models.
- One JSON shape for tool results: the simulator renders it, the Kubernetes
  backend produces it, and `simulation/jsonenc.py` turns it back into the RL
  observation. A policy trained in the simulator therefore runs unchanged on
  the cluster (`realcluster/runner.py`).
- The RL policy learns when to escalate from an LLM profile (success rate per
  fault, dollars, seconds). `llm/measure.py` measures that profile by running
  a real model on simulated incidents, usually as a handoff from the triage
  policy.
- `realcluster/record.py` records labeled data from fault injections on the
  cluster and from the simulator in the same format; `realcluster/calibrate.py`
  fits the simulator's ranges to the real data and reports how often the
  simulator's evidence agrees with the real evidence.
- In replay mode (`simulation/replay.py`, `simulation/vector_replay.py`) the
  simulator's rules decide what is broken, and tool results are sampled from
  those recordings of a service in the same condition.

## Running it

Everything below runs on a laptop CPU unless it says otherwise.

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt -r requirements-llm.txt
.venv/bin/python -m pytest simulation training llm realcluster sre_mcp

# Baselines on test incidents
.venv/bin/python -m training.evaluate --topology online_boutique --baselines --episodes 500

# PPO (CPU: small; GPU: gcp/jobs/ppo.sh)
.venv/bin/python -m training.ppo --out runs/ppo-cpu --envs 512 --updates 200

# Evaluate a policy, and compare tiers
.venv/bin/python -m training.evaluate --policy runs/ppo-cpu/best.pt --split test
.venv/bin/python -m bench.tiers --policies runs/ppo-cpu/best.pt

# LLM tier, free dry run, then a real model (paid: needs --allow_paid and --max_usd)
.venv/bin/python -m llm.measure --client scripted --episodes 20
.venv/bin/python -m llm.measure --client claude:claude-opus-5-5 --project <gcp-project> \
    --allow_paid --max_usd 10 --episodes 100 --mode handoff --out profiles/opus.json

# GRPO smoke test (GPU run: gcp/jobs/grpo.sh)
.venv/bin/python -m llm.grpo --model tiny --steps 2 --group 2 --incidents 2 --max_turns 3

# Speed ladder and profiles
.venv/bin/python -m bench.env_throughput --devices cpu
.venv/bin/python -m bench.profile_step --device cpu

# MCP server over a simulated incident (stdio)
.venv/bin/python -m sre_mcp.server --backend sim --topology online_boutique --seed 3
```

Real cluster: `cluster/README.md`. GPU: `gcp/README.md`. Numbers from the
December 2026 runs: `RESULTS_LOG.md`.

## Safety switches

- Paid model clients refuse to start without `allow_paid=True`
  (`--allow_paid`), and measurement stops at `--max_usd`.
- The Kubernetes backend's write tools do nothing unless it was started
  with `allow_writes=True` (`--allow_writes`).
- Cluster and VM scripts ask before creating or deleting anything.

## Status

| Piece | State |
|---|---|
| Simulator (reference and batched, both apps) | Built; batched matches reference step for step in tests |
| Scripted baseline, PPO with behavior cloning | Built; trained briefly on CPU |
| JSON-only encoder, `BackendEnv` | Built; tested against the simulator |
| LLM clients, agent loop, measurement | Built; Claude loop tested with a mocked API; no paid calls made |
| GRPO with LoRA | Built; smoke-tested on CPU with a tiny model; vLLM path untested (GPU only) |
| MCP server | Built; tested over the simulator |
| CUDA-graph simulator step (`simulation/vector_graph.py`) | Built; checked against eager on the A100 by `bench/graph_speed.py` |
| Kubernetes backend, injector, recorder | Run against GKE (Online Boutique, Linkerd, Chaos Mesh) |
| Calibration and fidelity comparison | Run on real and simulated recordings |
| Sim-to-real evaluation (`realcluster/evaluate_real.py`) | Run on GKE: each episode starts from the saved Deployment specs, and only changes made during the episode appear in the change log |
| Fault injectors with the simulator's remedies (`realcluster/faults.py`, `realcluster/validate_faults.py`) | Built; tested on fakes and with the runbook on the simulator; not yet run on GKE (see `cluster/README.md`) |
| Calibrated simulator (`Variation.calibrated()`) | Fitted to the recordings; batched version checked against the reference with it |
| Robust simulator (`Variation.robust()`) | Wide ranges and signature variants against sim-only shortcuts; batched version checked against the reference with it; PPO smoke-tested on CPU only |
| Measured LLM profile (`llm/measure.py`) | Gemini on Vertex AI, handoff mode; PPO trained against it (`--llm_profile`) |
| GPU runs (A100), Gemini measurements | Run in December 2026; outputs in `runs/` (synced to Cloud Storage) |
