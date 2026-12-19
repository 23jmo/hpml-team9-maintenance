"""Profile the batched simulator's step (and one policy forward/backward).

Writes the top operators by self time and a Chrome trace (open it in
chrome://tracing or https://ui.perfetto.dev).

    python3 -m bench.profile_step --device cpu --batch 4096 --out runs/bench/profile
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from simulation.topologies import TOPOLOGIES
from simulation.vector import VecIncidentEnv
from training.data import sample_specs
from training.policy import GraphPolicy


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("runs/bench/profile"))
    a = p.parse_args(argv)
    topo = TOPOLOGIES[a.topology]
    env = VecIncidentEnv(topo, sample_specs(a.topology, "train", range(2048)), a.batch, device=a.device)
    net = GraphPolicy(128, 2, topo).to(a.device)
    opt = torch.optim.Adam(net.parameters(), 1e-4)
    obs = env.encode()
    for _ in range(3):
        obs, *_ = env.step(net.act(obs))
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if a.device.startswith("cuda") else [])
    with profile(activities=acts, record_shapes=True) as prof:
        for _ in range(a.steps):
            with record_function("policy_forward"):
                with torch.no_grad():
                    act = net.act(obs)
            with record_function("env_step"):
                obs, r, d, _ = env.step(act)
        with record_function("policy_update"):
            logits, v = net(obs)
            loss = logits.logsumexp(-1).mean() + v.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    a.out.mkdir(parents=True, exist_ok=True)
    key = "self_cuda_time_total" if a.device.startswith("cuda") else "self_cpu_time_total"
    table = prof.key_averages().table(sort_by=key, row_limit=30)
    (a.out / f"top_ops_{a.device}.txt").write_text(table)
    prof.export_chrome_trace(str(a.out / f"trace_{a.device}.json"))
    print(table)


if __name__ == "__main__":
    main()
