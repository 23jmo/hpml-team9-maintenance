"""How far packed log-probs are from padded ones, against the bf16 noise floor.

In bf16, the same completion's log-probs already differ between two padded
layouts (micro-batch of 8 vs one sample at a time), because the sums inside
the model run in a different order and every rounding step is coarse. This
compares, on a subset of the turns `bench.grpo_pack` builds:
- bf16: padded (8) vs padded (1): the noise floor of padding alone,
- bf16: packed (FlexAttention) vs padded (8),
- fp32: packed (FlexAttention, and dense SDPA) vs padded (8): should be near zero.
Differences are per completion token: max, mean and 99th percentile, in nats.

    python3 -m bench.grpo_pack_check --model Qwen/Qwen3-4B --turns 48 --out runs/bench/grpo_pack_check.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from llm.grpo import GRPOConfig, completion_logprobs, load_model
from llm.packing import packed_logprobs

from .grpo_pack import grpo_turns


def stats(a, b):
    d = torch.cat([(x - y).abs() for x, y in zip(a, b)])
    return {"max": d.max().item(), "mean": d.mean().item(), "p99": d.quantile(0.99).item(),
            "tokens": d.numel()}


@torch.no_grad()
def logps(model, samples, pad, mode, mb=8, budget=12288):
    if mode == "padded":
        out = []
        for k in range(0, len(samples), mb):
            out += [lp.float().cpu() for lp in completion_logprobs(model, samples[k:k + mb], pad, "cuda")]
        return out
    model.config._attn_implementation = "flex_attention" if mode == "flex" else "sdpa"
    try:
        return [lp.float().cpu() for lp in packed_logprobs(model, samples, budget, "cuda", pad)]
    finally:
        model.config._attn_implementation = "sdpa"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--turns", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    res = {}
    samples = None
    for prec in ("bf16", "fp32"):
        cfg = GRPOConfig(model=a.model, device="cuda", bf16=prec == "bf16", group=4, incidents=2,
                         max_turns=12, keep=4, result_chars=800)
        model, tok = load_model(cfg)
        model.eval()
        if samples is None:
            rng = random.Random(a.seed)
            samples = grpo_turns(tok, cfg, [rng.randrange(2**31) for _ in range(2)], 0.3, rng)
            samples = samples[:a.turns]
        pad = tok.pad_token_id
        base = logps(model, samples, pad, "padded", 8)
        if prec == "bf16":
            res["bf16 padded(1) vs padded(8)"] = stats(logps(model, samples, pad, "padded", 1), base)
            res["bf16 flex vs padded(8)"] = stats(logps(model, samples, pad, "flex"), base)
        else:
            res["fp32 flex vs padded(8)"] = stats(logps(model, samples, pad, "flex"), base)
            res["fp32 dense vs padded(8)"] = stats(logps(model, samples, pad, "dense"), base)
        for k, v in res.items():
            print(k, json.dumps(v), flush=True)
        del model
        torch.cuda.empty_cache()
    if a.out:
        a.out.write_text(json.dumps({"model": a.model, "turns": len(samples), "results": res}, indent=2))


if __name__ == "__main__":
    main()
