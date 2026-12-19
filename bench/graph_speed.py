"""Eager vs CUDA-graph simulator steps on the GPU, with an equivalence check.

    python3 -m bench.graph_speed --batches 1024 4096 16384 65536 --out runs/bench/graph.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

import torch

from simulation.topologies import TOPOLOGIES
from simulation.vector import VecIncidentEnv
from simulation.vector_graph import GraphEnv
from training.data import sample_specs


def rate(step, B, n_actions, steps=30, repeats=3):
    g = torch.Generator(device="cuda").manual_seed(0)
    acts = [torch.randint(0, n_actions, (B,), generator=g, device="cuda") for _ in range(steps)]
    for a in acts[:3]:
        step(a)
    torch.cuda.synchronize()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for a in acts:
            step(a)
        torch.cuda.synchronize()
        out.append(steps * B / (time.perf_counter() - t0))
    return st.median(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--batches", nargs="*", type=int, default=[1024, 4096, 16384, 65536])
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    topo = TOPOLOGIES[a.topology]
    specs = sample_specs(a.topology, "train", range(4096))
    # Equivalence: same start, same actions, graph-safe resets in both.
    B = 512
    e1 = VecIncidentEnv(topo, specs, B, device="cuda", lazy=False, initial=list(range(B)))
    e2 = VecIncidentEnv(topo, specs, B, device="cuda", lazy=False, initial=list(range(B)))
    e1.graph_safe = True
    ge = GraphEnv(e2, warmup=0)
    g = torch.Generator(device="cuda").manual_seed(1)
    worst = 0.0
    for _ in range(80):
        act = torch.randint(0, e1.n_actions, (B,), generator=g, device="cuda")
        o1, r1, d1, _ = e1.step(act)
        o2, r2, d2, _ = ge.step(act)
        worst = max(worst, (o1 - o2).abs().max().item(), (r1 - r2).abs().max().item())
        assert torch.equal(d1, d2)
    print(f"graph vs eager: max difference over 80 steps = {worst:.2e}")
    res = {"topology": a.topology, "gpu": torch.cuda.get_device_name(0), "equivalence_max_diff": worst,
           "rows": []}
    for B in a.batches:
        env = VecIncidentEnv(topo, specs, B, device="cuda", lazy=False)
        env.graph_safe = True
        eager = rate(env.step, B, env.n_actions)
        genv = GraphEnv(VecIncidentEnv(topo, specs, B, device="cuda", lazy=False))
        graph = rate(genv.step, B, genv.n_actions)
        row = {"batch": B, "eager_steps_per_s": eager, "graph_steps_per_s": graph,
               "speedup": graph / eager}
        res["rows"].append(row)
        print(json.dumps(row))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
