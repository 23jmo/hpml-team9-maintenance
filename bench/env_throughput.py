"""Simulator speed ladder: environment steps per second at each level.

1. reference simulator, one process (the readable spec);
2. reference simulator, one process per CPU core (the usual way to scale RL envs);
3. batched PyTorch simulator on CPU, over batch sizes;
4. batched simulator on GPU, over batch sizes, eager and with torch.compile;
5. (optional) the real cluster, from a recording's wall-clock timestamps.

Random actions; incidents from the training distribution. Each point is the
median of `--repeats` timed runs after a warm-up.

    python3 -m bench.env_throughput --devices cpu --out runs/bench/throughput.json
    python3 -m bench.env_throughput --devices cpu cuda --compile --out ...
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import random
import statistics as st
import time
from pathlib import Path

import torch

from simulation.env import IncidentEnv
from simulation.topologies import TOPOLOGIES
from simulation.vector import VecIncidentEnv
from training.data import sample_specs


def _ref_worker(args):
    topo_name, specs, seconds, seed = args
    topo = TOPOLOGIES[topo_name]
    rng = random.Random(seed)
    steps, k = 0, 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        env = IncidentEnv(topo, specs[k % len(specs)])
        k += 1
        while not env.done and time.perf_counter() - t0 < seconds:
            env.step(rng.randrange(env.n_actions - 2))
            steps += 1
    return steps, time.perf_counter() - t0


def reference(topo_name, specs, seconds, procs):
    if procs == 1:
        steps, dt = _ref_worker((topo_name, specs, seconds, 0))
        return steps / dt
    with mp.get_context("spawn").Pool(procs) as pool:
        out = pool.map(_ref_worker, [(topo_name, specs, seconds, k) for k in range(procs)])
    return sum(s for s, _ in out) / max(dt for _, dt in out)


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def vector(topo_name, specs, B, device, steps, repeats, compile_=False, lazy=None):
    topo = TOPOLOGIES[topo_name]
    env = VecIncidentEnv(topo, specs, B, device=device, lazy=lazy)
    if compile_:
        env._propagate = torch.compile(env._propagate, dynamic=False)
        env._signals = torch.compile(env._signals, dynamic=False)
    g = torch.Generator(device=device).manual_seed(0)
    act = lambda: torch.randint(0, env.n_actions, (B,), generator=g, device=device)
    for _ in range(5):
        env.step(act())
    sync(device)
    rates = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(steps):
            env.step(act())
        sync(device)
        rates.append(steps * B / (time.perf_counter() - t0))
    return st.median(rates)


def real_cluster(recording: Path):
    """Seconds per step on the real cluster, from a recording made by realcluster.record."""
    walls = sorted({json.loads(l)["wall"] for l in open(recording) if '"wall"' in l})
    if len(walls) < 2:
        return None
    gaps = [b - a for a, b in zip(walls, walls[1:]) if b - a < 120]
    return {"seconds_per_snapshot": st.median(gaps), "steps_per_s": 1.0 / st.median(gaps)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--devices", nargs="*", default=["cpu"])
    p.add_argument("--batches", nargs="*", type=int, default=[1, 64, 1024, 4096, 16384, 65536])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--procs", type=int, default=os.cpu_count() or 4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--recording", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    specs = sample_specs(a.topology, "train", range(4096))
    res = {"topology": a.topology, "host": platform.platform(), "cpu_count": os.cpu_count(),
           "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "ladder": []}
    add = lambda **kw: (res["ladder"].append(kw), print(json.dumps(kw)))
    add(level="reference, 1 process", steps_per_s=reference(a.topology, specs, a.seconds, 1))
    add(level=f"reference, {a.procs} processes",
        steps_per_s=reference(a.topology, specs, a.seconds, a.procs))
    for dev in a.devices:
        if dev.startswith("cuda") and not torch.cuda.is_available():
            continue
        for B in a.batches:
            if dev == "cpu" and B > 16384:
                continue
            add(level=f"vector {dev}", batch=B,
                steps_per_s=vector(a.topology, specs, B, dev, a.steps, a.repeats))
            if a.compile and dev.startswith("cuda") and B >= 1024:
                add(level=f"vector {dev} compiled", batch=B,
                    steps_per_s=vector(a.topology, specs, B, dev, a.steps, a.repeats, True))
    if a.recording:
        add(level="real cluster", **(real_cluster(a.recording) or {}))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
