"""Where do the agent's real observations differ from the simulator's?

For each real episode logged with observations (realcluster/evaluate_real.py
writes them for learned policies), replay the same incident in the simulator:
the same fault on the same service, the same actions in the same order, with
tool readings from the formulas or from recordings (--replay). Then compare
the encoded observations the policy saw, step by step, and rank the features
by how far apart they are. A policy acts on these numbers alone, so the top of
the list is where transfer breaks first.

    python -m bench.obs_gap --real results_real/v3_boutique2_control.jsonl \
        --replay recordings/real_v3_a.jsonl recordings/real_v3_b.jsonl --seeds 20

Each line: the feature (block.index, on the target, its callers, or the rest),
the mean |real - sim| over steps and simulated seeds, and the two means.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from simulation import encoding as E
from simulation.env import IncidentEnv
from simulation.topologies import TOPOLOGIES
from simulation.world import Variation, sample_spec
from simulation import tools as T

from simulation import model as M

LABELS = {   # from the layout comments in simulation/encoding.py
    "static": ["is_store", "is_entry", "depth/3", "callers/5", "callees/7"],
    "alert": ["known", "age"] + list(M.ALERTS),
    "health": ["known", "age", "down", "missing", "err", "lat ratio", "rps ratio"],
    "metric": ["known", "age", "cpu", "mem", "io", "cpu slope", "mem slope", "io slope",
               "missing share", "down share"],
    "status": ["known", "age"] + list(M.STATUS) + ["ready", "restarts", "replicas"]
              + list(M.TERMINATION),
    "logs": ["known", "age", "unavailable"] + list(M.LOG_OWN) + ["clutter"],
    "inbound": ["known", "age"] + list(M.LOG_CALL),
    "trace": ["known", "age", "client err", "client/normal", "client/server", "server missing"],
    "change": ["known", "age", "deploy", "deploy age", "config", "config age", "scale",
               "by agent"],
    "mine": ["wrote here", "since/5", "restart", "scale", "rollback", "revert"],
}
NAMES = []
for name, size in E.BLOCKS:
    lab = LABELS.get(name, [])
    NAMES += [f"{name}.{lab[k] if len(lab) == size else k}" for k in range(size)]
GLOBAL = ["t/max", "alerts known", "alerts age", "changes known", "alert count/10"]


def sim_observations(topo, fault, target, actions, seed, var, replay):
    spec = sample_spec(topo, "train", seed, var, faults={target: fault})
    env = IncidentEnv(topo, spec, replay=replay)
    obs = [env.encode()]
    for name in actions[:-1]:
        tool, _, svc = name.partition(" ")
        a = T.action_id(topo.n, tool, topo.index(svc) if svc else None)
        o, _, done, _ = env.step(a)
        obs.append(o)
        if done:
            break
    return obs


def role(topo, i, target):
    t = topo.index(target)
    if i == t:
        return "target"
    if t in topo.callees(i):
        return "caller"
    return "other"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", nargs="+", type=Path, required=True)
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--replay", nargs="*", type=Path, default=[])
    p.add_argument("--variation", default="calibrated")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--first_step_only", action="store_true")
    a = p.parse_args(argv)
    topo = TOPOLOGIES[a.topology]
    bank = None
    if a.replay:
        from simulation.replay import ObservationBank
        bank = ObservationBank.load(*a.replay)
    var = Variation.named(a.variation)
    gap = defaultdict(list)
    vals = defaultdict(lambda: ([], []))
    episodes = 0
    for path in a.real:
        for line in open(path):
            r = json.loads(line)
            if "observations" not in r:
                continue
            episodes += 1
            real = np.asarray(r["observations"], dtype=np.float64)
            for s in range(a.seeds):
                sim = sim_observations(topo, r["fault"], r["target"], r["actions"], 50_000 + s,
                                       var, bank)
                steps = 1 if a.first_step_only else min(len(sim), len(real))
                for t in range(steps):
                    ro, so = real[t], np.asarray(sim[t], dtype=np.float64)
                    for g in range(E.G):
                        key = ("global", GLOBAL[g])
                        gap[key].append(abs(ro[g] - so[g]))
                        vals[key][0].append(ro[g]), vals[key][1].append(so[g])
                    for i in range(topo.n):
                        rr = ro[E.G + i * E.F: E.G + (i + 1) * E.F]
                        ss = so[E.G + i * E.F: E.G + (i + 1) * E.F]
                        who = role(topo, i, r["target"])
                        for f in range(E.F):
                            key = (who, NAMES[f])
                            gap[key].append(abs(rr[f] - ss[f]))
                            vals[key][0].append(rr[f]), vals[key][1].append(ss[f])
    print(f"{episodes} real episodes x {a.seeds} simulated seeds "
          f"({'replay' if bank else 'formulas'}, {a.variation})")
    ranked = sorted(gap, key=lambda k: -float(np.mean(gap[k])))
    print(f"{'where':8s} {'feature':18s} {'|gap|':>7s} {'real':>8s} {'sim':>8s}")
    for k in ranked[:a.top]:
        print(f"{k[0]:8s} {k[1]:18s} {np.mean(gap[k]):7.3f} {np.mean(vals[k][0]):8.3f} "
              f"{np.mean(vals[k][1]):8.3f}")


if __name__ == "__main__":
    main()
