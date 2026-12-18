"""Score policies on a fixed set of incidents.

Learned policies run on the vectorized simulator; the hand-written baselines
run on the reference simulator. Both see exactly the same incidents (the same
EpisodeSpecs), and the two simulators are checked to be step-for-step
identical, so the numbers are directly comparable.

    python3 -m training.evaluate --topology online_boutique --split test --baselines
    python3 -m training.evaluate --policy runs/ob/policy.pt --split test
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from simulation.env import STAT_KEYS, EnvConfig, IncidentEnv
from simulation.faults import NAME, ScenarioConfig
from simulation.policies import AlwaysEscalate, RandomPolicy, ScriptedSRE, run_episode
from simulation.topologies import TOPOLOGIES
from simulation.vector import VecIncidentEnv
from simulation.world import Variation

from .data import sample_specs


def fault_key(spec) -> str:
    names = sorted(NAME[c] for _, c, _ in spec.faults)
    if not names:
        return "none"
    return names[0] if len(names) == 1 else "multi"


def summarize(rows: list[dict], specs) -> dict:
    """rows: one dict per episode with 'return' and the STAT_KEYS."""
    n = len(rows)
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    out = {"episodes": n, "return": mean("return"), "resolved": mean("resolved"),
           "resolved_without_llm": float(np.mean([r["resolved"] and not r["escalated"]
                                                  for r in rows])),
           "escalated": mean("escalated")}
    for k in STAT_KEYS:
        if k not in ("resolved", "escalated"):
            out[k] = mean(k)
    mit = [r["mitigated_step"] for r in rows if r["mitigated_step"] >= 0]
    out["minutes_to_mitigate"] = float(np.mean(mit)) * 0.5 if mit else None
    per = defaultdict(list)
    for r, sp in zip(rows, specs):
        per[fault_key(sp)].append(r)
    out["per_fault"] = {k: {"n": len(v), "resolved": float(np.mean([r["resolved"] for r in v])),
                            "escalated": float(np.mean([r["escalated"] for r in v])),
                            "return": float(np.mean([r["return"] for r in v]))}
                        for k, v in sorted(per.items())}
    return out


@torch.no_grad()
def evaluate_policy(policy, topo_name: str, specs, cfg: EnvConfig = EnvConfig(),
                    device="cpu", greedy: bool = True, batch: int = 2048, replay=None) -> dict:
    topo = TOPOLOGIES[topo_name]
    policy.eval()
    policy.set_topology(topo)
    rows = []
    for k in range(0, len(specs), batch):
        chunk = specs[k:k + batch]
        if replay is not None:
            from simulation.vector_replay import ReplayVecEnv
            env = ReplayVecEnv(topo, chunk, len(chunk), replay, cfg=cfg, device=device,
                               autoreset=False, initial=list(range(len(chunk))))
        else:
            env = VecIncidentEnv(topo, chunk, len(chunk), cfg, device=device, autoreset=False,
                                 initial=list(range(len(chunk))))
        obs = env.encode()
        ret = torch.zeros(len(chunk), dtype=torch.float64, device=env.device)
        finished = torch.zeros(len(chunk), dtype=torch.bool, device=env.device)
        final = {}
        for _ in range(cfg.max_steps + 1):
            a = policy.act(obs.to(device), greedy=greedy)
            obs, r, d, info = env.step(a)
            ret += torch.where(finished, 0.0, r.to(ret.dtype))
            new = d & ~finished
            for key, v in info["final_stats"].items():
                final[key] = torch.where(new, v, final.get(key, torch.zeros_like(v)))
            finished |= d
            if bool(finished.all()):
                break
        for b in range(len(chunk)):
            row = {key: final[key][b].item() for key in STAT_KEYS}
            row["return"] = ret[b].item()
            rows.append(row)
    return summarize(rows, specs)


def evaluate_baseline(make, topo_name: str, specs, cfg: EnvConfig = EnvConfig()) -> dict:
    topo = TOPOLOGIES[topo_name]
    rows = []
    for k, sp in enumerate(specs):
        res = run_episode(IncidentEnv(topo, sp, cfg), make(k))
        rows.append({**res["stats"], "return": res["return"]})
    return summarize(rows, specs)


BASELINES = {
    "scripted": lambda k: ScriptedSRE(),
    "always_escalate": lambda k: AlwaysEscalate(),
    "random": lambda k: RandomPolicy(k),
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", type=Path, help="checkpoint from training.ppo")
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--split", default="test", choices=("train", "val", "test", "ood"))
    p.add_argument("--holdout", nargs="*", default=[])
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--device", default="cpu")
    p.add_argument("--baselines", action="store_true")
    p.add_argument("--variation", default="default", choices=Variation.PRESETS,
                   help="simulator ranges the test incidents are drawn from")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    scenario = ScenarioConfig(holdout_types=tuple(a.holdout))
    specs = sample_specs(a.topology, a.split, range(a.seed, a.seed + a.episodes),
                         Variation.named(a.variation), scenario)
    results = {"topology": a.topology, "split": a.split, "episodes": a.episodes,
               "variation": a.variation}
    if a.policy:
        from .ppo import load_policy
        policy, ck = load_policy(a.policy, a.device)
        results["policy"] = evaluate_policy(policy, a.topology, specs, device=a.device)
    if a.baselines:
        for name, make in BASELINES.items():
            results[name] = evaluate_baseline(make, a.topology, specs)
    text = json.dumps(results, indent=2)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)


if __name__ == "__main__":
    main()
