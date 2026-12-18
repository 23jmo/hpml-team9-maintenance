"""Check that the batched simulator gives the same results on GPU as on CPU (float64).

The CPU version is checked against the reference simulator by the test suite;
this closes the loop for CUDA.

    python3 -m bench.gpu_equivalence --device cuda
"""
from __future__ import annotations

import argparse

import torch

from simulation.topologies import TOPOLOGIES
from simulation.vector import VecIncidentEnv
from simulation.world import sample_spec


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--steps", type=int, default=60)
    a = p.parse_args(argv)
    for name, topo in TOPOLOGIES.items():
        specs = [sample_spec(topo, "train", s) for s in range(a.envs)]
        cpu = VecIncidentEnv(topo, specs, a.envs, dtype=torch.float64, autoreset=False,
                             initial=list(range(a.envs)))
        gpu = VecIncidentEnv(topo, specs, a.envs, dtype=torch.float64, autoreset=False,
                             initial=list(range(a.envs)), device=a.device)
        g = torch.Generator().manual_seed(0)
        worst = 0.0
        for _ in range(a.steps):
            act = torch.randint(0, cpu.n_actions, (a.envs,), generator=g)
            oc, rc, dc, _ = cpu.step(act)
            og, rg, dg, _ = gpu.step(act.to(a.device))
            worst = max(worst, (oc - og.cpu()).abs().max().item(), (rc - rg.cpu()).abs().max().item())
            assert torch.equal(dc, dg.cpu()), "terminations differ"
        print(f"{name}: max |cpu - {a.device}| over {a.steps} steps x {a.envs} envs = {worst:.2e}")
        assert worst < 1e-6


if __name__ == "__main__":
    main()
