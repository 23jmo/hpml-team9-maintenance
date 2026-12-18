"""PPO for the triage policy on the vectorized incident simulator.

The policy chooses among 9 tools x services plus list_alerts,
get_recent_changes, wait, escalate (hand off to the LLM tier) and resolve.
Escalation success and cost come from the LLM profile, so the policy learns
when escalating is worth it.

Training recipe:
1. Behavior cloning on scripted-SRE demonstrations (actor: cross-entropy;
   critic: Monte Carlo returns). Exploring 100+ actions from scratch mostly
   finds the one-step "escalate everything" shortcut; starting from a
   competent policy avoids that.
2. PPO with GAE, starting from the cloned policy, with a KL penalty toward
   it that decays to zero, so early updates cannot wreck what was cloned.

One GraphPolicy can train on several apps at once (--topologies a b).

Checkpoints (latest.pt every --save_every updates, best.pt by validation
return) hold the model, optimizer, RNG states and history, and --resume
continues from latest.pt, so a preempted spot VM loses at most a few updates.

    python3 -m training.ppo --out runs/ob --updates 300
    python3 -m training.ppo --device cuda --envs 8192 --topologies online_boutique hotel_reservation
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from simulation.env import EnvConfig
from simulation.faults import LLMProfile, ScenarioConfig
from simulation.topologies import TOPOLOGIES
from simulation.vector import VecIncidentEnv
from simulation.world import Variation

from .data import demonstrations, mixed_specs, sample_specs
from .evaluate import evaluate_policy
from .policy import make_policy


@dataclass
class PPOConfig:
    topologies: tuple[str, ...] = ("online_boutique",)
    policy: str = "graph"             # graph | flat
    hidden: int = 128
    rounds: int = 2
    envs: int = 1024                  # per topology
    horizon: int = 32
    updates: int = 200
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 3
    minibatches: int = 8
    entropy: float = 0.003
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    bank: int = 4096                  # incidents per topology per bank
    bank_refresh: int = 50            # draw a new bank every this many updates
    holdout: tuple[str, ...] = ()     # fault types kept out of training
    bc_episodes: int = 3000           # scripted demonstrations per topology (0 = no BC)
    bc_epochs: int = 8
    bc_kl: float = 0.5                # KL penalty toward the cloned policy at update 0...
    bc_kl_updates: int = 100          # ...decaying linearly to 0 over this many updates
    eval_every: int = 20
    eval_episodes: int = 500
    save_every: int = 10
    seed: int = 0
    device: str = "cpu"
    compile: bool = False
    amp: str = "none"                 # none | bf16 (mixed precision for the policy, CUDA)
    graph_env: bool = False           # step the simulator through a CUDA graph (CUDA)
    variation: str = "default"        # a preset, or several joined by "+" (e.g. calibrated+robust)
    replay: str = ""                  # recordings (comma-separated) to replay tool readings from
    premature_penalty: float = 0.0    # extra cost of closing a live incident (RewardConfig.premature)
    llm_profile: str = ""             # JSON from llm/measure.py; empty = placeholder
    llm_usd_weight: float = 1.0       # reward units per dollar of LLM spend


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def env_config(cfg: PPOConfig) -> EnvConfig:
    from simulation.env import RewardConfig
    llm = LLMProfile()
    if cfg.llm_profile:
        from llm.measure import load_profile
        llm = load_profile(cfg.llm_profile)
    return EnvConfig(reward=RewardConfig(usd=cfg.llm_usd_weight, premature=cfg.premature_penalty),
                     llm=llm)


class Trainer:
    def __init__(self, cfg: PPOConfig, out: Path | None = None, log=print):
        self.cfg, self.out, self.log = cfg, out, log
        self.dev = torch.device(cfg.device)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.scenario = ScenarioConfig(holdout_types=tuple(cfg.holdout))
        self.bank, self.tables = None, {}
        if cfg.replay:
            from simulation.replay import ObservationBank, as_tables
            self.bank = ObservationBank.load(*cfg.replay.split(","))
            self.tables = {t: as_tables(self.bank, TOPOLOGIES[t]) for t in cfg.topologies}
        self.ecfg = env_config(cfg)
        first = TOPOLOGIES[cfg.topologies[0]]
        self.policy = make_policy(cfg.policy, first, cfg.hidden, cfg.rounds).to(self.dev)
        self.policy.set_topology(first)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr, eps=1e-5)
        self.anchor = None                 # the cloned policy, for the KL penalty
        self.update = 0
        self.history: list[dict] = []
        self.best = -1e9
        self.envs: dict[str, VecIncidentEnv] = {}
        self.val_specs = {t: mixed_specs(t, "val", range(900_000, 900_000 + cfg.eval_episodes),
                                         cfg.variation, self.scenario) for t in cfg.topologies}
        self.forward = self.policy
        if cfg.compile:
            self.forward = torch.compile(self.policy)
        self.autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) \
            if cfg.amp == "bf16" and self.dev.type == "cuda" else (lambda: _nullctx())

    # ----- environments -------------------------------------------------------------
    def _bank(self, topo: str, k: int):
        base = 1_000_000 * (1 + self.cfg.topologies.index(topo)) + k * self.cfg.bank
        return mixed_specs(topo, "train", range(base, base + self.cfg.bank), self.cfg.variation,
                           self.scenario)

    def refresh(self):
        k = self.update // max(1, self.cfg.bank_refresh)
        for t in self.cfg.topologies:
            specs = self._bank(t, k)
            kw = dict(device=self.dev, seed=self.cfg.seed + 7919 * k,
                      lazy=False if self.cfg.graph_env else None)
            if self.bank is not None:
                from simulation.vector_replay import ReplayVecEnv
                env = ReplayVecEnv(TOPOLOGIES[t], specs, self.cfg.envs, self.tables[t],
                                   cfg=self.ecfg, **kw)
            else:
                env = VecIncidentEnv(TOPOLOGIES[t], specs, self.cfg.envs, self.ecfg, **kw)
            old = self.envs.get(t)
            if old is not None:                    # keep the episodes in progress
                old_state = old.env.S if hasattr(old, "graph") else old.S
                for key, v in old_state.items():
                    if key in env.S and env.S[key].shape == v.shape:
                        env.S[key].copy_(v)
            if self.cfg.graph_env:
                from simulation.vector_graph import GraphEnv
                env = GraphEnv(env, warmup=1)
            self.envs[t] = env

    # ----- behavior cloning -------------------------------------------------------------
    def clone(self):
        cfg = self.cfg
        if cfg.bc_episodes <= 0:
            return
        data = {}
        t0 = time.perf_counter()
        for t in cfg.topologies:
            specs = mixed_specs(t, "train", range(5_000_000, 5_000_000 + cfg.bc_episodes),
                                cfg.variation, self.scenario)
            obs, act, ret = demonstrations(t, specs, self.ecfg, cfg.gamma, replay=self.bank)
            data[t] = (torch.from_numpy(obs), torch.from_numpy(act), torch.from_numpy(ret))
        self.log(f"bc: {sum(len(v[1]) for v in data.values())} demonstration steps "
                 f"in {time.perf_counter() - t0:.1f}s")
        opt = torch.optim.Adam(self.policy.parameters(), lr=1e-3)
        for epoch in range(cfg.bc_epochs):
            tot, acc, n = 0.0, 0.0, 0
            perms = {t: torch.randperm(len(v[1])) for t, v in data.items()}
            steps = max(len(v[1]) for v in data.values()) // 512 + 1
            for s in range(steps):
                opt.zero_grad(set_to_none=True)
                for t, (o, a, r) in data.items():
                    idx = perms[t][(s * 512) % len(a):(s * 512) % len(a) + 512]
                    if len(idx) == 0:
                        continue
                    self.policy.set_topology(TOPOLOGIES[t])
                    logits, v = self.policy(o[idx].to(self.dev))
                    ce = F.cross_entropy(logits, a[idx].to(self.dev))
                    vl = F.mse_loss(v, r[idx].to(self.dev))
                    (ce + 0.5 * vl).backward()
                    tot += ce.item() * len(idx)
                    acc += (logits.argmax(-1).cpu() == a[idx]).float().sum().item()
                    n += len(idx)
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                opt.step()
            self.log(f"bc epoch {epoch + 1}: loss {tot / n:.3f}  accuracy {acc / n:.3f}")
        self.anchor = copy.deepcopy(self.policy).eval()
        for p in self.anchor.parameters():
            p.requires_grad_(False)
        self.history.append({"update": 0, "bc_accuracy": acc / n})

    # ----- PPO --------------------------------------------------------------------------
    def rollout(self, topo: str):
        cfg, env = self.cfg, self.envs[topo]
        self.policy.set_topology(TOPOLOGIES[topo])
        T, B = cfg.horizon, env.B
        dev = self.dev
        obs_buf = torch.zeros(T, B, env.obs_dim, device=dev)
        act_buf = torch.zeros(T, B, dtype=torch.long, device=dev)
        logp_buf, val_buf, rew_buf, done_buf = (torch.zeros(T, B, device=dev) for _ in range(4))
        ended = {"episodes": 0, "resolved": 0.0, "escalated": 0.0, "steps": 0.0,
                 "premature_close": 0.0, "wasted_writes": 0.0, "blast_radius": 0.0}
        t_sim = t_pol = 0.0
        obs = env.encode().to(dev)
        self.policy.eval()
        for t in range(T):
            t0 = time.perf_counter()
            with torch.no_grad(), self.autocast():
                logits, value = self.forward(obs)
                logits, value = logits.float(), value.float()
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            t1 = time.perf_counter()
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, a, dist.log_prob(a), value
            obs, r, done, info = env.step(a)
            obs = obs.to(dev)
            rew_buf[t], done_buf[t] = r.to(dev, torch.float32), done.to(dev, torch.float32)
            fs = info["final_stats"]
            ended["episodes"] += done.sum()
            for k in ("resolved", "escalated", "steps", "premature_close", "wasted_writes",
                      "blast_radius"):
                ended[k] += (fs[k] * done).sum()
            t_pol += t1 - t0
            t_sim += time.perf_counter() - t1
        with torch.no_grad(), self.autocast():
            _, next_v = self.forward(obs)
        with torch.no_grad():
            next_v = next_v.float()
            adv = torch.zeros_like(rew_buf)
            carry = torch.zeros(B, device=dev)
            for t in reversed(range(T)):
                mask = 1.0 - done_buf[t]
                delta = rew_buf[t] + cfg.gamma * next_v * mask - val_buf[t]
                carry = delta + cfg.gamma * cfg.lam * mask * carry
                adv[t] = carry
                next_v = val_buf[t]
            ret = adv + val_buf
        e = max(float(ended["episodes"]), 1.0)
        summary = {k: float(v) / e for k, v in ended.items() if k != "episodes"}
        summary["episodes"] = int(ended["episodes"])
        batch = {"obs": obs_buf.flatten(0, 1), "act": act_buf.flatten(), "logp": logp_buf.flatten(),
                 "adv": adv.flatten(), "ret": ret.flatten()}
        return batch, summary, t_sim, t_pol

    def learn(self, batches: dict):
        cfg = self.cfg
        self.policy.train()
        kl_coef = cfg.bc_kl * max(0.0, 1.0 - self.update / max(1, cfg.bc_kl_updates)) \
            if self.anchor is not None else 0.0
        stats = []
        for _ in range(cfg.epochs):
            perms = {t: torch.randperm(len(b["act"]), device=self.dev) for t, b in batches.items()}
            for k in range(cfg.minibatches):
                self.opt.zero_grad(set_to_none=True)
                parts = []
                for t, b in batches.items():
                    self.policy.set_topology(TOPOLOGIES[t])
                    if self.anchor is not None:
                        self.anchor.set_topology(TOPOLOGIES[t])
                    mb = len(b["act"]) // cfg.minibatches
                    idx = perms[t][k * mb:(k + 1) * mb]
                    with self.autocast():
                        logits, v = self.forward(b["obs"][idx])     # compiled with --compile
                    logits, v = logits.float(), v.float()
                    dist = torch.distributions.Categorical(logits=logits)
                    logp = dist.log_prob(b["act"][idx])
                    ratio = (logp - b["logp"][idx]).exp()
                    a_n = b["adv"][idx]
                    a_n = (a_n - a_n.mean()) / (a_n.std() + 1e-8)
                    pg = -torch.min(ratio * a_n, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a_n).mean()
                    vloss = (v - b["ret"][idx]).square().mean()
                    ent = dist.entropy().mean()
                    loss = pg + cfg.value_coef * vloss - cfg.entropy * ent
                    akl = torch.zeros((), device=self.dev)
                    if kl_coef > 0:
                        with torch.no_grad(), self.autocast():
                            ref_logits, _ = self.anchor(b["obs"][idx])
                        ref_logits = ref_logits.float()
                        akl = F.kl_div(F.log_softmax(logits, -1), F.log_softmax(ref_logits, -1),
                                       log_target=True, reduction="batchmean")
                        loss = loss + kl_coef * akl
                    (loss / len(batches)).backward()
                    with torch.no_grad():
                        kl = (b["logp"][idx] - logp).mean()
                        # Kept on the GPU: an .item() here would wait for the GPU every
                        # minibatch; the stats are read once, after the last one.
                        parts.append(torch.stack([pg, vloss, ent, kl, akl]).float())
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.opt.step()
                stats.append(torch.stack(parts).mean(0))
        s = torch.stack(stats).mean(0).tolist()
        return {"pg": s[0], "value_loss": s[1], "entropy": s[2], "approx_kl": s[3],
                "bc_kl": s[4], "bc_kl_coef": kl_coef}

    def evaluate(self):
        res = {}
        for t in self.cfg.topologies:
            r = evaluate_policy(self.policy, t, self.val_specs[t], self.ecfg, device=self.dev,
                                replay=self.tables.get(t))
            res[t] = {k: r[k] for k in ("return", "resolved", "resolved_without_llm", "escalated",
                                       "premature_close", "wasted_writes", "blast_radius",
                                       "steps", "minutes_to_mitigate")}
        return res

    def train(self):
        cfg = self.cfg
        if self.update == 0 and self.anchor is None:
            self.clone()
            if cfg.eval_every:
                ev = self.evaluate()
                self.log(f"after bc: {json.dumps(ev)}")
                self.history.append({"update": 0, "eval": ev})
        while self.update < cfg.updates:
            if self.update % max(1, cfg.bank_refresh) == 0 or not self.envs:
                self.refresh()
            t0 = time.perf_counter()
            batches, summaries, t_sim, t_pol = {}, {}, 0.0, 0.0
            for t in cfg.topologies:
                batches[t], summaries[t], ts, tp = self.rollout(t)
                t_sim += ts
                t_pol += tp
            t1 = time.perf_counter()
            stats = self.learn(batches)
            t2 = time.perf_counter()
            self.update += 1
            frac = 1.0 - self.update / cfg.updates
            for g in self.opt.param_groups:
                g["lr"] = cfg.lr * max(frac, 0.05)
            n_steps = sum(len(b["act"]) for b in batches.values())
            row = {"update": self.update, "transitions": n_steps, "sim_s": t_sim,
                   "policy_s": t_pol, "learn_s": t2 - t1, "update_s": t2 - t0,
                   "env_steps_per_s": n_steps / max(t_sim, 1e-9),
                   "train_steps_per_s": n_steps / (t2 - t0), **stats, "rollout": summaries}
            if cfg.eval_every and self.update % cfg.eval_every == 0:
                row["eval"] = self.evaluate()
                score = float(np.mean([v["return"] for v in row["eval"].values()]))
                if score > self.best:
                    self.best = score
                    self.save("best.pt")
            self.history.append(row)
            if self.out:
                with open(self.out / "train.jsonl", "a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
            first = summaries[cfg.topologies[0]]
            msg = (f"update {self.update:4d}  resolved {first['resolved']:.3f}  esc {first['escalated']:.3f}"
                   f"  len {first['steps']:.1f}  ent {stats['entropy']:.2f}  bckl {stats['bc_kl']:.3f}"
                   f"  {row['train_steps_per_s']:,.0f} steps/s")
            if "eval" in row:
                msg += "  val " + " ".join(f"{t}:{v['return']:+.2f}/{v['resolved']:.2f}"
                                           for t, v in row["eval"].items())
            self.log(msg)
            if self.out and (self.update % cfg.save_every == 0 or self.update == cfg.updates):
                self.save("latest.pt")
        if self.out:
            self.save("final.pt")
        return self.policy, self.history

    # ----- checkpoints ----------------------------------------------------------------------
    def state(self) -> dict:
        return {"model": self.policy.state_dict(), "optimizer": self.opt.state_dict(),
                "anchor": None if self.anchor is None else self.anchor.state_dict(),
                "config": asdict(self.cfg), "update": self.update, "best": self.best,
                "history": self.history,
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state()}}

    def save(self, name: str):
        if not self.out:
            return
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / (name + ".tmp")
        torch.save(self.state(), tmp)
        os.replace(tmp, self.out / name)

    def restore(self, path: Path):
        ck = torch.load(path, map_location=self.dev, weights_only=False)
        self.policy.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        if ck["anchor"] is not None:
            self.anchor = copy.deepcopy(self.policy)
            self.anchor.load_state_dict(ck["anchor"])
            self.anchor.eval()
        self.update, self.best, self.history = ck["update"], ck["best"], ck["history"]
        random.setstate(ck["rng"]["python"])
        np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"].cpu())    # map_location may have moved it
        self.log(f"resumed from {path} at update {self.update}")


def load_policy(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["config"]
    topo = TOPOLOGIES[c["topologies"][0]]
    policy = make_policy(c["policy"], topo, c["hidden"], c["rounds"]).to(device)
    policy.load_state_dict(ck["model"])
    return policy.eval(), ck


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f, default in asdict(PPOConfig()).items():
        if isinstance(default, bool):
            p.add_argument(f"--{f}", type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        elif isinstance(default, tuple):
            p.add_argument(f"--{f}", nargs="*", default=list(default))
        elif f == "variation":
            p.add_argument(f"--{f}", default=default,
                           help="simulator ranges: default, calibrated (fitted to the real "
                                "cluster), robust (wide ranges and signature variants), or "
                                "several joined by '+'")
        else:
            p.add_argument(f"--{f}", type=type(default), default=default)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--resume", action="store_true", help="continue from OUT/latest.pt")
    args = vars(p.parse_args(argv))
    out, resume = args.pop("out"), args.pop("resume")
    for k in ("topologies", "holdout"):
        args[k] = tuple(args[k])
    cfg = PPOConfig(**args)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    tr = Trainer(cfg, out)
    if resume and out and (out / "latest.pt").exists():
        tr.restore(out / "latest.pt")
    tr.train()


if __name__ == "__main__":
    main()
