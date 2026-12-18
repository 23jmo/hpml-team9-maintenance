"""PPO training speed ablation on the GPU: eager vs CUDA-graph simulator, fp32 vs bf16,
the policy's concatenating mixing layer vs the fused one, and torch.compile.

Each variant trains for a few updates from scratch (no behavior cloning, no
evaluation) and reports transitions per second and the time split between
simulating, acting and learning.

    python3 -m bench.ppo_speed --updates 8 --out runs/bench/ppo_speed.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from training.policy import GraphPolicy
from training.ppo import PPOConfig, Trainer

FUSED = GraphPolicy.forward
VARIANTS = {
    "eager fp32": dict(graph_env=False, amp="none"),
    "graph fp32": dict(graph_env=True, amp="none"),
    "eager bf16": dict(graph_env=False, amp="bf16"),
    "graph bf16 concat": dict(graph_env=True, amp="bf16", _concat=True),
    "graph bf16": dict(graph_env=True, amp="bf16"),
    "graph bf16 compile": dict(graph_env=True, amp="bf16", compile=True),
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--updates", type=int, default=8)
    p.add_argument("--envs", nargs="*", type=int, default=[4096, 16384])
    p.add_argument("--variants", nargs="*", default=list(VARIANTS))
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    rows = []
    for envs in a.envs:
        for name in a.variants:
            kw = dict(VARIANTS[name])
            # "concat": the mixing layer as first written (concatenate, then one linear).
            GraphPolicy.forward = GraphPolicy.forward_reference if kw.pop("_concat", False) \
                else FUSED
            cfg = PPOConfig(topologies=("online_boutique",), envs=envs, horizon=32,
                            updates=a.updates, bank=4096, bank_refresh=10**6, bc_episodes=0,
                            eval_every=0, hidden=256, rounds=3, minibatches=16, device="cuda",
                            **kw)
            tr = Trainer(cfg, None, log=lambda *x: None)
            _, hist = tr.train()
            h = [r for r in hist if "transitions" in r][2:]          # skip warm-up updates
            row = {"variant": name, "envs": envs,
                   "train_steps_per_s": st.median(r["train_steps_per_s"] for r in h),
                   "sim_s": st.median(r["sim_s"] for r in h),
                   "policy_s": st.median(r["policy_s"] for r in h),
                   "learn_s": st.median(r["learn_s"] for r in h)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"rows": rows}, indent=2))


if __name__ == "__main__":
    main()
