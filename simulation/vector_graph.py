"""CUDA-graph capture of the vectorized simulator's step.

A step of VecIncidentEnv launches a few thousand small kernels; at moderate
batch sizes the GPU waits on the CPU to launch them (see bench/profile_step).
Capturing one step in a CUDA graph and replaying it launches the whole step at
once. Requirements met by VecIncidentEnv in graph_safe, eager mode: no host
synchronization, no stateful random generator, fixed shapes.

    env = VecIncidentEnv(topo, specs, B, device="cuda", lazy=False)
    genv = GraphEnv(env)
    obs, reward, done, info = genv.step(actions)       # same results, fewer launches

The state lives in fixed buffers: after each replay the new state is copied
back into them, so the graph's inputs and outputs never move.
"""
from __future__ import annotations

import torch

from .vector import STAT_KEYS, VecIncidentEnv


class GraphEnv:
    def __init__(self, env: VecIncidentEnv, warmup: int = 3):
        if env.device.type != "cuda":
            raise ValueError("CUDA graphs need a CUDA device")
        env.lazy = False
        env.graph_safe = True
        self.env = env
        self.B, self.n_actions, self.obs_dim = env.B, env.n_actions, env.obs_dim
        self.actions = torch.zeros(env.B, dtype=torch.long, device=env.device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                    # warm up allocations off the capture
            for _ in range(warmup):
                self._step_inplace()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._step_inplace()

    def _step_inplace(self):
        env = self.env
        before = env.S
        env.S = dict(before)
        obs, reward, done, info = env.step(self.actions)
        for k, v in before.items():
            new = env.S[k]
            if new is not v:
                v.copy_(new)
        env.S = before
        stats = {k: info["final_stats"][k] for k in STAT_KEYS}
        return obs, reward, done, {"final_stats": stats, "escalated": info["escalated"],
                                   "wasted": info["wasted"]}

    def step(self, actions: torch.Tensor):
        self.actions.copy_(actions)
        self.graph.replay()
        return self.out

    def encode(self):
        return self.env.encode()
