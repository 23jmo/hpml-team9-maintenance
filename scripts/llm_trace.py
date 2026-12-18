"""Print what an LLM agent did on one simulated incident (debugging aid).

    python3 scripts/llm_trace.py --client gemini:gemini-3.8-flash --project P --allow_paid --seed 3
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.agent import handoff, run_agent, triage_notes  # noqa: E402
from llm.clients import make_client  # noqa: E402
from llm.measure import run_until_escalation  # noqa: E402
from simulation.env import EnvConfig, IncidentEnv  # noqa: E402
from simulation.faults import NAME  # noqa: E402
from simulation.policies import ScriptedSRE  # noqa: E402
from simulation.topologies import TOPOLOGIES  # noqa: E402
from simulation.world import sample_spec  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--client", required=True)
p.add_argument("--project")
p.add_argument("--allow_paid", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mode", default="handoff")
a = p.parse_args()
topo = TOPOLOGIES["online_boutique"]
client = make_client(a.client, a.project, a.allow_paid)
for s in range(a.seed, a.seed + 200):
    env = IncidentEnv(topo, sample_spec(topo, "test", 2026 + s), EnvConfig(max_steps=60))
    if a.mode != "handoff" or run_until_escalation(env, ScriptedSRE()):
        break
print("faults:", {topo.nodes[i]: NAME[c] for i, c in enumerate(env.world.fault) if c})
tr = handoff(env, client, triage_notes(env)) if a.mode == "handoff" else run_agent(env, client)
for name, args in tr.calls:
    print(" ", name, json.dumps(args))
print("resolved:", tr.resolved, "gave_up:", tr.gave_up, "steps:", tr.steps, "invalid:", tr.invalid,
      "refused:", tr.refused, "faults left:", {topo.nodes[i]: NAME[c] for i, c in enumerate(env.world.fault) if c})
