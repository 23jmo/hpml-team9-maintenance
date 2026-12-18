"""Cheap pre-screen for sim-to-real transfer: score agents on the faults the real
cluster can test, with the simulator in several modes, before spending cluster time.

The real evaluation (realcluster/evaluate_real.py) injects one fault at a time,
from the types whose real injector has the simulator's remedy (realcluster.faults:
SUPPORTED minus UNMATCHED). This script draws incidents of exactly that kind and
evaluates each agent with tool readings from:

| Mode | Readings |
|---|---|
| default | the simulator's formulas, default ranges |
| calibrated | the formulas, with ranges fitted to the real cluster |
| replay | real recorded readings where a recording covers the condition, formulas elsewhere (calibrated ranges) |

Replay is the closest stand-in for the cluster, but it is optimistic for agents
trained with the same recordings: they have seen these exact readings.

    python -m bench.transfer_proxy --replay recordings/real_all.jsonl \
        --policies runs/a/best.pt runs/b/best.pt --scripted --out results/proxy.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from realcluster.faults import SUPPORTED, UNMATCHED
from simulation.env import IncidentEnv
from simulation.faults import ScenarioConfig
from simulation.policies import ScriptedSRE
from simulation.topologies import TOPOLOGIES
from simulation.world import Variation
from training.data import sample_specs
from training.evaluate import evaluate_policy, run_episode, summarize


def matched(topology: str) -> tuple[str, ...]:
    return tuple(f for f in SUPPORTED[topology] if f not in UNMATCHED)


def single_fault_specs(topology: str, episodes: int, seed: int, var: Variation):
    sc = ScenarioConfig(count_weights=(1.0,), type_weights={f: 1.0 for f in matched(topology)},
                        val_percent=0, test_percent=0, no_fault_rate=0.0)
    return sample_specs(topology, "train", range(seed, seed + episodes), var, sc)


def scripted(topology, specs, replay):
    rows = []
    for sp in specs:
        res = run_episode(IncidentEnv(TOPOLOGIES[topology], sp, replay=replay), ScriptedSRE())
        rows.append({**res["stats"], "return": res["return"]})
    return summarize(rows, specs)


def brief(r: dict) -> dict:
    return {"resolved_without_llm": round(r["resolved_without_llm"], 3),
            "resolved": round(r["resolved"], 3), "escalated": round(r["escalated"], 3),
            "premature_close": round(r.get("premature_close", 0.0), 3),
            "per_fault": {k: {"resolved": round(v["resolved"], 2),
                              "escalated": round(v["escalated"], 2)}
                          for k, v in r["per_fault"].items()}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--policies", nargs="*", type=Path, default=[])
    p.add_argument("--scripted", action="store_true")
    p.add_argument("--replay", nargs="*", type=Path, default=[])
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--seed", type=int, default=31_000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    from training.ppo import load_policy
    bank = None
    if a.replay:
        from simulation.replay import ObservationBank
        bank = ObservationBank.load(*a.replay)
    modes = {"default": (Variation(), None), "calibrated": (Variation.calibrated(), None)}
    if bank is not None:
        modes["replay"] = (Variation.calibrated(), bank)
    results = {"faults": list(matched(a.topology)), "episodes": a.episodes}
    for mode, (var, rp) in modes.items():
        specs = single_fault_specs(a.topology, a.episodes, a.seed, var)
        res = {}
        if a.scripted:
            res["scripted"] = brief(scripted(a.topology, specs, rp))
        tables = None
        if rp is not None:
            from simulation.replay import as_tables
            tables = as_tables(rp, TOPOLOGIES[a.topology])
        for path in a.policies:
            policy, _ = load_policy(path, a.device)
            r = evaluate_policy(policy, a.topology, specs, device=a.device, replay=tables)
            res[str(path)] = brief(r)
        results[mode] = res
        for name, r in res.items():
            print(f"{mode:10s} {name:50s} fixed-without-LLM {r['resolved_without_llm']:.3f}  "
                  f"resolved {r['resolved']:.3f}  escalated {r['escalated']:.3f}  "
                  f"premature {r['premature_close']:.3f}", flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
