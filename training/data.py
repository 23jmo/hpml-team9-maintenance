"""Incident banks and scripted demonstrations, built in parallel on CPU.

- `sample_specs`: draw EpisodeSpecs with the reference sampler (each needs a
  short simulation to find when its page fires), spread over processes.
- `demonstrations`: run the scripted SRE policy on the reference simulator and
  record (observation, action, discounted return) for behavior cloning; the
  returns also pretrain the critic, so PPO does not start from a random value
  function.
"""
from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np

from simulation.env import EnvConfig, IncidentEnv
from simulation.faults import ScenarioConfig
from simulation.policies import ScriptedSRE
from simulation.topologies import TOPOLOGIES
from simulation.world import EpisodeSpec, Variation, sample_spec


def _workers(n: int | None) -> int:
    return n if n else max(1, min(8, (os.cpu_count() or 2) - 1))


def _spec_chunk(args):
    topo_name, split, seeds, var, scenario = args
    topo = TOPOLOGIES[topo_name]
    return [sample_spec(topo, split, s, var, scenario) for s in seeds]


def sample_specs(topo_name: str, split: str, seeds, var: Variation = Variation(),
                 scenario: ScenarioConfig = ScenarioConfig(), workers: int | None = None
                 ) -> list[EpisodeSpec]:
    seeds = list(seeds)
    w = _workers(workers)
    if w == 1 or len(seeds) < 64:
        return _spec_chunk((topo_name, split, seeds, var, scenario))
    chunks = [seeds[k::w] for k in range(w)]
    with mp.get_context("spawn").Pool(w) as pool:
        parts = pool.map(_spec_chunk, [(topo_name, split, c, var, scenario) for c in chunks])
    out = [None] * len(seeds)
    for k, part in enumerate(parts):
        out[k::w] = part
    return out


def mixed_specs(topo_name: str, split: str, seeds, presets: str,
                scenario: ScenarioConfig = ScenarioConfig(), workers: int | None = None):
    """Incidents drawn from one or more Variation presets ("calibrated+robust"): seed k
    uses preset k mod len(presets), so the mix is even and reproducible."""
    names = presets.split("+")
    seeds = list(seeds)
    out = [None] * len(seeds)
    for j, name in enumerate(names):
        part = sample_specs(topo_name, split, seeds[j::len(names)], Variation.named(name),
                            scenario, workers)
        out[j::len(names)] = part
    return out


def _demo_chunk(args):
    topo_name, specs, cfg, gamma, replay = args
    topo = TOPOLOGIES[topo_name]
    obs, acts, rets, eps = [], [], [], []
    for k, sp in enumerate(specs):
        env = IncidentEnv(topo, sp, cfg, replay=replay)
        pol = ScriptedSRE()
        pol.reset(env)
        o = env.encode()
        rewards = []
        while not env.done:
            a = pol.act(env)
            obs.append(o)
            acts.append(a)
            eps.append(k)
            o, r, _, info = env.step(a)
            rewards.append(r)
            pol.observe(env, a, info["result"])
        g = 0.0
        out = []
        for r in reversed(rewards):
            g = r + gamma * g
            out.append(g)
        rets.extend(reversed(out))
    return (np.asarray(obs, dtype=np.float32), np.asarray(acts, dtype=np.int64),
            np.asarray(rets, dtype=np.float32), np.asarray(eps, dtype=np.int64))


def demonstrations(topo_name: str, specs: list[EpisodeSpec], cfg: EnvConfig = EnvConfig(),
                   gamma: float = 0.99, workers: int | None = None, replay=None):
    """(obs [N, D], actions [N], returns [N]) from the scripted SRE on `specs`. With
    `replay` (an ObservationBank), the playbook acts on replayed real readings."""
    w = _workers(workers)
    chunks = [specs[k::w] for k in range(w)] if w > 1 else [specs]
    if w == 1:
        parts = [_demo_chunk((topo_name, specs, cfg, gamma, replay))]
    else:
        with mp.get_context("spawn").Pool(w) as pool:
            parts = pool.map(_demo_chunk, [(topo_name, c, cfg, gamma, replay) for c in chunks])
    obs = np.concatenate([p[0] for p in parts])
    acts = np.concatenate([p[1] for p in parts])
    rets = np.concatenate([p[2] for p in parts])
    return obs, acts, rets
