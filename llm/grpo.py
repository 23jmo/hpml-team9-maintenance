"""GRPO fine-tuning of a language model as the incident agent (the middle tier).

For each incident, G rollouts run the same incident (same EpisodeSpec, so the
same hidden faults and noise). Every turn, the live rollouts' prompts are
generated as one batch. An episode's score is its environment return plus
format penalties; scores are normalized within each group, and every
completion in the episode gets the episode's advantage. The loss is the
clipped ratio against the sampling-time log-probs plus a k3 KL penalty to the
reference model, averaged per token.

Memory and speed (the HPML part):
- LoRA adapters (peft): only the adapters train, and the reference model is
  the same weights with the adapters switched off, so no second copy of the
  model is kept.
- Generation by Hugging Face `generate`, or by vLLM (`--vllm true`, GPU only),
  which reloads the latest adapter every step.
- bf16, gradient checkpointing, micro-batching with gradient accumulation.
- Shared-prefix packing (`--pack true`, the default; `llm.packing`): the
  log-prob passes (reference, policy forward and backward, warm start) run
  each micro-batch as a token trie, so the system prompt and each incident's
  briefing, about three quarters of every prompt, are computed once per pack
  instead of once per prompt. Exact: same log-probs and gradients as padded
  micro-batches (tests). vLLM reuses the same prefixes through its prefix cache.
- Every step logs time spent generating, in the simulator, computing
  log-probs, and updating, plus tokens generated per second.

Spot GPUs can vanish: `--resume` continues from OUT/latest (adapter,
optimizer, step, RNG). A short supervised warm start on scripted-SRE traces
teaches the tool format first.

CPU smoke test (random tiny model, no downloads):
    python3 -m llm.grpo --model tiny --steps 2 --group 2 --incidents 2 --max_turns 3
A100:
    python3 -m llm.grpo --model Qwen/Qwen3-8B --device cuda --bf16 true --lora true \\
        --vllm true --sft_steps 200 --steps 300 --out runs/grpo-qwen8b
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from simulation.env import EnvConfig, IncidentEnv
from simulation.policies import ScriptedSRE
from simulation.tools import WRITE_TOOLS, decode_action
from simulation.topologies import TOPOLOGIES
from simulation.world import Variation, sample_spec

from . import protocol as P
from .packing import pack_logprobs, plan_packs


@dataclass
class GRPOConfig:
    model: str = "tiny"
    topology: str = "online_boutique"
    variation: str = "default"        # simulator ranges (Variation.named): default, calibrated, robust,
                                      # fitted, or several joined by "+" (seed k uses preset k mod n)
    replay: str = ""                  # real recordings (comma-separated) whose readings the tools return
    replay_holdout: str = ""          # fault:service pairs (comma-separated) to drop from the recordings
    premature_penalty: float = 0.0    # extra cost of closing an incident that is still broken
    giveup_penalty: float = 0.0       # extra cost of escalating while a fixable fault is left
    human_cost: str = "now"           # "now": impact when the agent stops x the human's time (round 1);
                                      # "forward": impact summed over the human's time, world left alone
    split: str = "train"
    steps: int = 100
    incidents: int = 4                # incidents per step
    group: int = 8                    # rollouts per incident
    max_turns: int = 20
    keep: int = 6                     # tool results kept in each prompt
    result_chars: int = 1200          # each tool result is cut to this many characters
    max_new_tokens: int = 96
    temperature: float = 1.0
    lr: float = 1e-5
    clip: float = 0.2
    kl_coef: float = 0.02
    microbatch: int = 8
    pack: bool = True                 # shared-prefix packing for log-prob passes
    pack_tokens: int = 12288          # distinct tokens per pack
    attn: str = "sdpa"                # or flex_attention (packs skip empty mask blocks; GPU)
    invalid_penalty: float = 0.2
    sft_steps: int = 0
    sft_lr: float = 1e-4
    sft_episodes: int = 64
    lora: bool = False
    lora_rank: int = 16
    bf16: bool = False
    grad_ckpt: bool = False
    vllm: bool = False
    vllm_gpu_memory: float = 0.35
    max_model_len: int = 8192
    seed: int = 0
    device: str = "cpu"
    save_every: int = 10


# ----- models ----------------------------------------------------------------------------

class ByteTokenizer:
    """Bytes as tokens. Only for the random tiny model in smoke tests."""

    def __init__(self):
        self.eos_token_id, self.pad_token_id, self.vocab_size = 256, 257, 258

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")

    def prompt_ids(self, system, user):
        return self.encode(f"{system}\n\n{user}\n\n")


class HFTokenizer:
    def __init__(self, tok):
        self.tok = tok
        self.eos_token_id = tok.eos_token_id
        self.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def prompt_ids(self, system, user):
        if getattr(self.tok, "chat_template", None):
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            kw = {"enable_thinking": False} if "enable_thinking" in str(self.tok.chat_template) else {}
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw)
            if not isinstance(ids, list):
                ids = ids["input_ids"]
            return list(ids)
        return self.encode(f"{system}\n\n{user}\n\n")


def load_model(cfg: GRPOConfig):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    if cfg.model == "tiny":
        tok = ByteTokenizer()
        model = GPT2LMHeadModel(GPT2Config(
            vocab_size=tok.vocab_size, n_positions=16384, n_embd=64, n_layer=2, n_head=2,
            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, bos_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    else:
        tok = HFTokenizer(AutoTokenizer.from_pretrained(cfg.model))
        model = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype,
                                                     attn_implementation=cfg.attn)
    if cfg.grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if cfg.lora:
        model = add_lora(model, cfg)
    return model.to(cfg.device, dtype), tok


def add_lora(model, cfg: GRPOConfig):
    from peft import LoraConfig, get_peft_model
    target = ["c_attn", "c_proj"] if cfg.model == "tiny" else "all-linear"
    return get_peft_model(model, LoraConfig(r=cfg.lora_rank, lora_alpha=2 * cfg.lora_rank,
                                            lora_dropout=0.0, target_modules=target,
                                            task_type="CAUSAL_LM"))


class Reference:
    """Log-probs under the reference policy: adapters off (LoRA) or a frozen copy."""

    def __init__(self, model, cfg):
        self.model, self.copy = model, None
        if not cfg.lora and cfg.kl_coef > 0:
            import copy
            self.copy = copy.deepcopy(model).eval()
            for p in self.copy.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def logprobs(self, pairs, pad, device, pack=None):
        """Log-probs of each pair's completion; with `pack` (an llm.packing.Pack over
        `pairs`), one packed pass, returned in the pack's member order."""
        fn = (lambda m: completion_logprobs(m, pairs, pad, device)) if pack is None else \
             (lambda m: pack_logprobs(m, pack, device, pad))
        if self.copy is not None:
            return fn(self.copy)
        with self.model.disable_adapter():
            return fn(self.model)


# ----- generation ------------------------------------------------------------------------

def _left_pad(seqs, pad, device):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for k, s in enumerate(seqs):
        ids[k, n - len(s):] = torch.tensor(s)
        mask[k, n - len(s):] = 1
    return ids.to(device), mask.to(device)


class HFGenerator:
    def __init__(self, model, tok, cfg):
        self.model, self.tok, self.cfg = model, tok, cfg

    @torch.no_grad()
    def __call__(self, prompts: list[list[int]]) -> list[list[int]]:
        cfg, tok = self.cfg, self.tok
        self.model.eval()
        out = []
        for k in range(0, len(prompts), cfg.microbatch):
            ids, mask = _left_pad(prompts[k:k + cfg.microbatch], tok.pad_token_id, cfg.device)
            gen = self.model.generate(input_ids=ids, attention_mask=mask, do_sample=True,
                                      temperature=cfg.temperature, top_k=0, top_p=1.0,
                                      max_new_tokens=cfg.max_new_tokens,
                                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for row in gen[:, ids.shape[1]:].tolist():
                if tok.eos_token_id in row:
                    row = row[:row.index(tok.eos_token_id) + 1]
                else:
                    row = [t for t in row if t != tok.pad_token_id] or row[:1]
                out.append(row)
        return out

    def sync(self, step, out):
        pass


class VLLMGenerator:
    """vLLM engine on the same GPU; the newest LoRA adapter is loaded every step."""

    def __init__(self, cfg: GRPOConfig, tok):
        from vllm import LLM, SamplingParams
        self.cfg, self.tok = cfg, tok
        self.llm = LLM(model=cfg.model, enable_lora=cfg.lora, max_lora_rank=cfg.lora_rank,
                       gpu_memory_utilization=cfg.vllm_gpu_memory, dtype="bfloat16",
                       max_model_len=cfg.max_model_len, enable_prefix_caching=True)
        self.params = SamplingParams(temperature=cfg.temperature, max_tokens=cfg.max_new_tokens)
        self.lora = None

    def __call__(self, prompts):
        from vllm.inputs import TokensPrompt
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], self.params,
                                 lora_request=self.lora, use_tqdm=False)
        res = []
        for o in outs:
            ids = list(o.outputs[0].token_ids)
            if self.tok.eos_token_id not in ids:
                ids = ids or [self.tok.eos_token_id]
            res.append(ids)
        return res

    def sync(self, step, out):
        if not self.cfg.lora or out is None:
            return
        from vllm.lora.request import LoRARequest
        self.lora = LoRARequest(f"step{step}", step + 1, str(out / "live_adapter"))


def completion_logprobs(model, samples, pad, device):
    """Per-token log-probs of each completion given its prompt (list of 1-D tensors).

    Sequences are left-padded so every completion ends at the last position, and the
    model is asked for logits of only the last (longest completion + 1) positions
    (`logits_to_keep`). With a 150k-token vocabulary, full-sequence logits in fp32 cost
    gigabytes per micro-batch; the completions need a few hundred positions.
    """
    seqs = [p + c for p, c in samples]
    n = max(len(s) for s in seqs)
    keep = max(len(c) for _, c in samples) + 1
    ids = torch.full((len(seqs), n), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for k, s in enumerate(seqs):
        ids[k, n - len(s):] = torch.tensor(s)
        mask[k, n - len(s):] = 1
    ids, mask = ids.to(device), mask.to(device)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)          # positions ignore the left padding
    try:
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                       logits_to_keep=keep).logits
    except TypeError:                                 # models without logits_to_keep
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -keep:]
    logits = logits[:, :-1].float()                   # predictions for the last keep-1 tokens
    target = ids[:, -(keep - 1):]
    logp = torch.log_softmax(logits, -1).gather(2, target.unsqueeze(2)).squeeze(2)
    return [logp[k, logp.shape[1] - len(c):] for k, (_, c) in enumerate(samples)]


# ----- rollouts ----------------------------------------------------------------------------

@dataclass
class Turn:
    prompt: list[int]
    completion: list[int]
    episode: int
    old_logp: torch.Tensor | None = None
    ref_logp: torch.Tensor | None = None


_BANKS: dict = {}


def replay_bank(cfg: GRPOConfig):
    """The observation bank for cfg.replay, without the held-out (fault, service) pairs."""
    if not cfg.replay:
        return None
    key = (cfg.replay, cfg.replay_holdout, cfg.topology)
    if key not in _BANKS:
        from simulation.replay import ObservationBank, load_rows
        hold = {tuple(x.split(":")) for x in cfg.replay_holdout.split(",") if x}
        rows = [r for r in load_rows(*cfg.replay.split(","))
                if (r.get("fault"), r.get("target")) not in hold]
        _BANKS[key] = ObservationBank(rows, topology=cfg.topology)
    return _BANKS[key]


def _variation(cfg: GRPOConfig, seed: int = 0):
    """The simulator preset for an incident: presets joined by "+" alternate by seed."""
    presets = cfg.variation.split("+")
    return Variation.named(presets[seed % len(presets)])


def rollout(generate, tok, cfg: GRPOConfig, seeds: list[int], system: str, ecfg=EnvConfig()):
    """cfg.group episodes per seed in lockstep. Returns turns, scores, owners, info."""
    topo = TOPOLOGIES[cfg.topology]
    bank = replay_bank(cfg)
    envs, owner, hist = [], [], []
    for s in seeds:
        spec = sample_spec(topo, cfg.split, s, _variation(cfg, s))
        for _ in range(cfg.group):
            envs.append(IncidentEnv(topo, spec, ecfg, replay=bank))
            owner.append(s)
            hist.append([])
    score = [0.0] * len(envs)
    invalid = [0] * len(envs)
    gave_up = [False] * len(envs)
    premature = [False] * len(envs)
    wrote = [False] * len(envs)            # at least one write
    wrote_faulty = [False] * len(envs)     # a write on a service that had a fault at the time
    live = list(range(len(envs)))
    turns: list[Turn] = []
    t_gen = t_env = 0.0
    n_tokens = 0
    for _ in range(cfg.max_turns):
        if not live:
            break
        prompts = [tok.prompt_ids(system, P.turn_prompt(envs[e].briefing(), hist[e], len(hist[e]) + 1,
                                                       cfg.max_turns, cfg.keep,
                                                       limit=cfg.result_chars)) for e in live]
        t0 = time.perf_counter()
        comps = generate(prompts)
        t_gen += time.perf_counter() - t0
        n_tokens += sum(len(c) for c in comps)
        t0 = time.perf_counter()
        still = []
        for e, p, c in zip(live, prompts, comps):
            env = envs[e]
            turns.append(Turn(p, c, e))
            call = P.parse_tool_call(tok.decode(c), env.names)
            if call is None:
                invalid[e] += 1
                score[e] -= cfg.invalid_penalty
                call = ("wait", {})
            if call[0] == "escalate":
                gave_up[e] = True
                score[e] -= human_cost(env, ecfg, cfg.human_cost)
                if cfg.giveup_penalty and fixable_left(env):
                    # Escalating is right for faults no tool can fix (network); for the rest
                    # it must not be cheaper than trying, or training collapses to it.
                    score[e] -= cfg.giveup_penalty
                continue
            if call[0] in WRITE_TOOLS:
                wrote[e] = True
                svc = call[1].get("service")
                if svc in env.names and env.world.fault[env.names.index(svc)]:
                    wrote_faulty[e] = True
            result, r, done, _ = env.call(call[0], **call[1])
            hist[e].append((call[0], call[1], result))
            score[e] += r
            if call[0] == "resolve_incident" and done and not env.resolved:
                # Closing while still broken must cost more than any other ending (escalating,
                # timing out); otherwise an early close is a cheap exit (round 1 on the real
                # cluster closed after one read).
                premature[e] = True
                score[e] -= cfg.premature_penalty
            if done and not env.resolved:
                # Closed while still broken (or timed out): the environment charged the
                # unresolved penalty; users also suffer until a human fixes it. Without
                # this, closing at once is the cheapest way out and training collapses to it.
                score[e] -= human_cost(env, ecfg, cfg.human_cost) - ecfg.reward.unresolved
            if not done:
                still.append(e)
        t_env += time.perf_counter() - t0
        live = still
    for e in live:                                  # ran out of turns: a human takes over
        score[e] -= human_cost(envs[e], ecfg, cfg.human_cost)
    info = {"score": float(np.mean(score)),
            "resolved": float(np.mean([env.resolved for env in envs])),
            "gave_up": float(np.mean(gave_up)), "premature_close": float(np.mean(premature)),
            "wrote": float(np.mean(wrote)), "wrote_faulty": float(np.mean(wrote_faulty)),
            "invalid_rate": sum(invalid) / max(len(turns), 1),
            "turns": len(turns) / len(envs), "gen_s": t_gen, "env_s": t_env,
            "gen_tokens": n_tokens, "gen_tokens_per_s": n_tokens / max(t_gen, 1e-9)}
    return turns, score, owner, info


def fixable_left(env) -> bool:
    """Some fault is still there that a tool could fix (not network, not a leak without a
    deploy to roll back)."""
    w = env.world
    return any(w.fault[i] and not w.unfixable(i) for i in range(w.n))


def human_cost(env, ecfg, mode: str = "now") -> float:
    """Handing an unresolved incident to a human: the unresolved penalty plus the harm users
    suffer while the human works (llm.measure.HUMAN_SECONDS). Without the second part,
    giving up at once scores better than trying and failing, and training collapses to it.

    mode "now" (round 1): the impact at the moment the agent stops, times the human's
    time. A fault whose impact grows (a leak, an early page) then costs little if the
    agent stops before it has grown: round 2 on replayed real readings collapsed to
    closing after one read. mode "forward": the impact summed step by step over the
    human's time with the world left alone, so stopping early saves nothing.
    """
    from .measure import HUMAN_SECONDS
    from simulation.model import STEP_SECONDS
    if env.world.resolved():
        return ecfg.reward.unresolved
    steps = int(HUMAN_SECONDS / STEP_SECONDS)
    if mode == "forward":
        import copy
        w = copy.deepcopy(env.world)
        harm = 0.0
        for _ in range(steps):
            w.advance()
            harm += w.impact()
    else:
        harm = env.world.impact() * steps
    return ecfg.reward.unresolved + ecfg.reward.impact * harm


def group_advantages(score, owner, eps=1e-6):
    groups: dict = {}
    for k, o in enumerate(owner):
        groups.setdefault(o, []).append(k)
    adv = [0.0] * len(score)
    for idx in groups.values():
        vals = torch.tensor([score[k] for k in idx], dtype=torch.float64)
        z = (vals - vals.mean()) / (vals.std(unbiased=False) + eps)
        for k, v in zip(idx, z.tolist()):
            adv[k] = v
    return adv


def _batches(cfg, samples, shuffle: bool):
    """Micro-batches as (indices into samples, pack or None)."""
    if cfg.pack:
        return [(p.members, p) for p in plan_packs(samples, cfg.pack_tokens)]
    order = list(range(len(samples)))
    if shuffle:
        random.shuffle(order)
    return [(order[k:k + cfg.microbatch], None) for k in range(0, len(order), cfg.microbatch)]


def _logprobs(model, samples, idx, pack, cfg, pad):
    if pack is not None:
        return pack_logprobs(model, pack, cfg.device, pad)
    return completion_logprobs(model, [samples[i] for i in idx], pad, cfg.device)


def grpo_step(model, ref: Reference, opt, tok, cfg, turns, adv):
    t0 = time.perf_counter()
    samples = [(t.prompt, t.completion) for t in turns]
    batches = _batches(cfg, samples, shuffle=True)
    pad = tok.pad_token_id
    # One update pass per batch of rollouts, so the policy that sampled them is the current
    # one: its log-probs are the detached current ones (ratio 1, same gradient) and need no
    # separate forward pass. Only the reference's log-probs are computed up front.
    with torch.no_grad():
        model.eval()
        if cfg.kl_coef > 0:
            for idx, pack in batches:
                pairs = None if pack is not None else [samples[i] for i in idx]
                for i, lp in zip(idx, ref.logprobs(pairs, pad, cfg.device, pack)):
                    turns[i].ref_logp = lp
    t1 = time.perf_counter()
    model.train()
    stats = {"loss": 0.0, "kl": 0.0, "clipped": 0.0}
    for idx, pack in batches:
        lps = _logprobs(model, samples, idx, pack, cfg, pad)
        loss = 0.0
        for i, lp in zip(idx, lps):
            t = turns[i]
            a = adv[t.episode]
            ratio = (lp - lp.detach()).exp()
            per_tok = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
            if t.ref_logp is not None:
                d = t.ref_logp - lp
                kl = d.exp() - d - 1
                per_tok = per_tok + cfg.kl_coef * kl
                stats["kl"] += kl.mean().item()
            stats["clipped"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
            loss = loss + per_tok.mean()
        loss = loss / len(turns)
        loss.backward()
        stats["loss"] += loss.item() * len(turns)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    n = max(len(turns), 1)
    out = {k: v / n for k, v in stats.items()}
    seq_tokens = sum(len(p) + len(c) for p, c in samples)
    run_tokens = sum(len(p) for _, p in batches) if cfg.pack else \
        sum(len(idx) * max(len(samples[i][0]) + len(samples[i][1]) for i in idx) for idx, _ in batches)
    out.update({"logp_s": t1 - t0, "update_s": time.perf_counter() - t1,
                "seq_tokens": seq_tokens, "run_tokens": run_tokens, "micro_batches": len(batches)})
    return out


# ----- supervised warm start ------------------------------------------------------------

def scripted_examples(tok, cfg, system, n_episodes, seed):
    """(prompt, completion) pairs from the scripted SRE, in the text protocol."""
    topo = TOPOLOGIES[cfg.topology]
    out = []
    for k in range(n_episodes):
        env = IncidentEnv(topo, sample_spec(topo, cfg.split, seed + k, _variation(cfg, seed + k)))
        pol = ScriptedSRE()
        pol.reset(env)
        hist = []
        while not env.done and len(hist) < cfg.max_turns:
            a = pol.act(env)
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


def sft_warmstart(model, tok, cfg, system, log=print):
    if cfg.sft_steps <= 0:
        return {}
    data = scripted_examples(tok, cfg, system, cfg.sft_episodes, 10_000 + cfg.seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.sft_lr)
    model.train()
    rng = random.Random(cfg.seed)
    loss = torch.zeros(())
    for step in range(1, cfg.sft_steps + 1):
        batch = rng.sample(data, min(cfg.microbatch, len(data)))
        lps = []
        for idx, pack in _batches(cfg, batch, shuffle=False):
            # Backward per pack: the loss is a sum over examples, so the gradient is the same.
            part = _logprobs(model, batch, idx, pack, cfg, tok.pad_token_id)
            loss = -torch.stack([lp.mean() for lp in part]).sum() / len(batch)
            loss.backward()
            lps.extend(part)
        loss = -torch.stack([lp.mean() for lp in lps]).mean().detach()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % max(1, cfg.sft_steps // 10) == 0 or step == cfg.sft_steps:
            log(f"sft {step:4d}  nll {loss.item():.3f}")
    return {"sft_examples": len(data), "sft_final_nll": loss.item()}


# ----- training loop -----------------------------------------------------------------------

def _save(model, opt, step, out: Path, name: str, cfg):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(d)
    else:
        torch.save(model.state_dict(), d / "model.pt")
    torch.save({"optimizer": opt.state_dict(), "step": step, "config": asdict(cfg),
                "rng": {"python": random.getstate(), "torch": torch.get_rng_state()}},
               d / "trainer.pt")


def train(cfg: GRPOConfig, out: Path | None = None, resume: bool = False, log=print):
    from dataclasses import replace
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    system = P.system_prompt()
    resuming = bool(resume and out and (out / "latest" / "trainer.pt").exists())
    merged = out / "sft_merged" if out else None
    base = cfg
    if cfg.lora and merged is not None and (merged / "config.json").exists():
        base = replace(cfg, model=str(merged))         # the warm start is already in these weights
    model, tok = load_model(replace(base, lora=False) if cfg.lora else base)
    if not resuming and cfg.sft_steps and base is cfg:
        if cfg.lora:
            model = add_lora(model, cfg)
        sft_warmstart(model, tok, cfg, system, log)
        if cfg.lora:
            # Fold the warm start into the weights. GRPO then trains a fresh adapter, and the
            # reference policy (adapters switched off) is the warm-started model, at no extra
            # memory. vLLM serves the merged weights.
            model = model.merge_and_unload()
            if merged is not None and cfg.model != "tiny":
                model.save_pretrained(merged)
                tok.tok.save_pretrained(merged)
                base = replace(cfg, model=str(merged))
    if cfg.lora:
        model = add_lora(model, cfg).to(cfg.device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    start = 0
    if resuming:
        state = torch.load(out / "latest" / "trainer.pt", weights_only=False)
        if cfg.lora:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(str(out / "latest" / "adapter_model.safetensors")))
        else:
            model.load_state_dict(torch.load(out / "latest" / "model.pt"))
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        random.setstate(state["rng"]["python"])
        torch.set_rng_state(state["rng"]["torch"])
        log(f"resumed at step {start}")
    generate = VLLMGenerator(base, tok) if cfg.vllm else HFGenerator(model, tok, cfg)
    ref = Reference(model, cfg)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    rng = random.Random(cfg.seed + start)
    history = []
    for step in range(start + 1, cfg.steps + 1):
        if cfg.vllm and out is not None and cfg.lora:
            model.save_pretrained(out / "live_adapter")
            generate.sync(step, out)
        t0 = time.perf_counter()
        seeds = [rng.randrange(2**31) for _ in range(cfg.incidents)]
        turns, score, owner, info = rollout(generate, tok, cfg, seeds, system)
        adv = group_advantages(score, owner)
        stats = grpo_step(model, ref, opt, tok, cfg, turns, adv)
        row = {"step": step, **info, **stats, "step_s": time.perf_counter() - t0,
               "samples": len(turns),
               "peak_mem_gb": (torch.cuda.max_memory_allocated() / 2**30
                               if torch.cuda.is_available() else None)}
        history.append(row)
        log(f"step {step:4d}  score {row['score']:+.2f}  resolved {row['resolved']:.2f}  "
            f"invalid {row['invalid_rate']:.2f}  kl {row['kl']:.4f}  "
            f"gen {row['gen_s']:.1f}s ({row['gen_tokens_per_s']:.0f} tok/s)  "
            f"logp {row['logp_s']:.1f}s  update {row['update_s']:.1f}s  "
            f"tokens {row['run_tokens']}/{row['seq_tokens']}  {row['step_s']:.1f}s")
        if out:
            with open(out / "grpo.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            if step % cfg.save_every == 0 or step == cfg.steps:
                _save(model, opt, step, out, "latest", cfg)
    if out:
        _save(model, opt, cfg.steps, out, "final", cfg)
    return model, tok, history


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f, default in asdict(GRPOConfig()).items():
        if isinstance(default, bool):
            p.add_argument(f"--{f}", type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            p.add_argument(f"--{f}", type=type(default), default=default)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    args = vars(p.parse_args(argv))
    out, resume = args.pop("out"), args.pop("resume")
    train(GRPOConfig(**args), out, resume)


if __name__ == "__main__":
    main()
