"""Shared-prefix packing vs padded micro-batches for GRPO's log-prob passes.

Builds the turns of realistic GRPO steps (incidents x rollouts x turns, the
prompts GRPO would send), then times the passes one GRPO step makes over
them, both ways:
- reference log-probs (no gradient, adapters off),
- policy forward and backward (LoRA, gradient checkpointing as in training).
Modes: `padded` (left-padded micro-batches, SDPA), `packed` (shared-prefix
packs, dense mask, SDPA) and `flex` (shared-prefix packs, FlexAttention block
mask that skips empty blocks; GPU only).

The rollouts come from the scripted SRE with some random actions, so the
rollouts of an incident diverge like sampled ones do. Reports tokens each way
(the work), seconds, peak memory, and the largest log-prob difference.

    python3 -m bench.grpo_pack --model Qwen/Qwen3-4B --device cuda --out runs/bench/grpo_pack.json
    python3 -m bench.grpo_pack --model tiny            # CPU smoke run
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import torch

from llm import protocol as P
from llm.grpo import GRPOConfig, completion_logprobs, load_model
from llm.packing import pack_logprobs, plan_packs
from simulation.env import IncidentEnv
from simulation.policies import ScriptedSRE
from simulation.tools import decode_action
from simulation.topologies import TOPOLOGIES
from simulation.world import sample_spec


def grpo_turns(tok, cfg: GRPOConfig, seeds, eps: float, rng: random.Random):
    """(prompt, completion) pairs as one GRPO step would produce them."""
    topo = TOPOLOGIES[cfg.topology]
    system = P.system_prompt()
    out = []
    for s in seeds:
        spec = sample_spec(topo, cfg.split, s)
        for _ in range(cfg.group):
            env = IncidentEnv(topo, spec)
            pol = ScriptedSRE()
            pol.reset(env)
            hist = []
            while not env.done and len(hist) < cfg.max_turns:
                a = pol.act(env)
                if rng.random() < eps:
                    a = rng.randrange(env.n_actions)
                tool, i = decode_action(env.n, a)
                args = {"service": env.names[i]} if i is not None else {}
                prompt = tok.prompt_ids(system, P.turn_prompt(env.briefing(), hist, len(hist) + 1,
                                                              cfg.max_turns, cfg.keep,
                                                              limit=cfg.result_chars))
                out.append((prompt, tok.encode(P.format_call(tool, args)) + [tok.eos_token_id]))
                if tool == "escalate":
                    break
                _, _, _, info = env.step(a)
                pol.observe(env, a, info["result"])
                hist.append((tool, args, info["result"]))
    return out


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def run(model, samples, cfg, pad, mode, backward):
    """One pass over all samples; returns (seconds, tokens run, log-probs in sample order)."""
    device = cfg.device
    res = [None] * len(samples)
    tokens = 0
    sync(device)
    t0 = time.perf_counter()
    if mode in ("packed", "flex"):
        for pack in plan_packs(samples, cfg.pack_tokens):
            tokens += len(pack)
            lps = pack_logprobs(model, pack, device, pad)
            if backward:
                torch.stack([lp.mean() for lp in lps]).sum().backward()
            for k, lp in zip(pack.members, lps):
                res[k] = lp.detach().float().cpu()
    else:
        for k in range(0, len(samples), cfg.microbatch):
            chunk = samples[k:k + cfg.microbatch]
            tokens += len(chunk) * max(len(p) + len(c) for p, c in chunk)
            lps = completion_logprobs(model, chunk, pad, device)
            if backward:
                torch.stack([lp.mean() for lp in lps]).sum().backward()
            for j, lp in enumerate(lps):
                res[k + j] = lp.detach().float().cpu()
    sync(device)
    return time.perf_counter() - t0, tokens, res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="tiny")
    p.add_argument("--device", default="cpu")
    p.add_argument("--incidents", type=int, default=4)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--max_turns", type=int, default=24)
    p.add_argument("--keep", type=int, default=4)
    p.add_argument("--result_chars", type=int, default=800)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--pack_tokens", nargs="*", type=int, default=[12288])
    p.add_argument("--modes", nargs="*", default=["padded", "packed", "flex"])
    p.add_argument("--eps", type=float, default=0.3, help="share of random actions in the rollouts")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    cuda = a.device.startswith("cuda")
    cfg = GRPOConfig(model=a.model, device=a.device, bf16=cuda, lora=True, lora_rank=32,
                     grad_ckpt=True, group=a.group, incidents=a.incidents, max_turns=a.max_turns,
                     keep=a.keep, result_chars=a.result_chars, microbatch=a.microbatch)
    model, tok = load_model(cfg)
    rng = random.Random(a.seed)
    samples = grpo_turns(tok, cfg, [rng.randrange(2**31) for _ in range(a.incidents)], a.eps, rng)
    seq_tokens = sum(len(x) + len(y) for x, y in samples)
    rows = []
    print(f"{len(samples)} turns, {seq_tokens} tokens, "
          f"mean prompt {seq_tokens / len(samples):.0f}", flush=True)
    for budget in a.pack_tokens:
        c = replace(cfg, pack_tokens=budget)
        for mode in a.modes:
            if mode == "padded" and any(r["mode"] == "padded" for r in rows):
                continue                                   # does not depend on the budget
            model.config._attn_implementation = "flex_attention" if mode == "flex" else "sdpa"
            for phase, backward in (("reference", False), ("policy", True)):
                times = []
                for _ in range(a.repeats):
                    model.zero_grad(set_to_none=True)
                    if cuda:
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                    if backward:
                        model.train()
                        s, tokens, lps = run(model, samples, c, tok.pad_token_id, mode, True)
                    else:
                        model.eval()
                        with torch.no_grad(), model.disable_adapter():
                            s, tokens, lps = run(model, samples, c, tok.pad_token_id, mode, False)
                    times.append(s)
                row = {"mode": mode, "phase": phase, "pack_tokens": budget if mode != "padded" else None,
                       "seconds": min(times), "tokens_run": tokens, "seq_tokens": seq_tokens,
                       "turns": len(samples),
                       "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None}
                if mode in ("packed", "flex"):
                    base = next(r for r in rows if r["mode"] == "padded" and r["phase"] == phase)
                    row["speedup"] = base["seconds"] / row["seconds"]
                    row["max_logp_diff"] = max((x - y).abs().max().item()
                                               for x, y in zip(base["_lps"], lps))
                row["_lps"] = lps
                rows.append(row)
                print(json.dumps({k: v for k, v in row.items() if k != "_lps"}), flush=True)
    for r in rows:
        r.pop("_lps")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"model": a.model, "device": a.device, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
