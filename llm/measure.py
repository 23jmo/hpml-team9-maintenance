"""Measure an LLM tier on simulated incidents and write its escalation profile.

The profile (per-fault success rate, dollars and seconds per incident) is what
the RL triage policy trains against: it decides when escalating is worth the
cost. Two modes:

- scratch: the model handles whole incidents from the page;
- handoff: the scripted triage policy works each incident and, when it would
  escalate, the model takes over the same incident (the realistic setting).

Paid models need --allow_paid and stop at --max_usd.

    python3 -m llm.measure --client scripted --episodes 50 --out profiles/scripted.json
    python3 -m llm.measure --client claude:claude-opus-5-5 --project <gcp-project> \\
        --allow_paid --max_usd 20 --episodes 200 --mode handoff --out profiles/opus.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from simulation.env import EnvConfig, IncidentEnv
from simulation.faults import FAULTS, NAME, UNFIXABLE, LLMProfile
from simulation.policies import ScriptedSRE
from simulation.topologies import TOPOLOGIES
from simulation.world import sample_spec

from .agent import handoff, run_agent, triage_notes
from .clients import make_client


def run_until_escalation(env: IncidentEnv, policy) -> bool:
    """Play the triage policy until it would escalate. True if it escalated."""
    policy.reset(env)
    while not env.done:
        a = policy.act(env)
        if a == env.action_id("escalate"):
            return True
        _, _, _, info = env.step(a)
        policy.observe(env, a, info["result"])
    return False


def measure(client, topology: str, split: str, episodes: int, seed: int = 0,
            mode: str = "scratch", max_usd: float | None = None, log=print) -> dict:
    topo = TOPOLOGIES[topology]
    per = defaultdict(lambda: {"n": 0, "resolved": 0})
    totals = defaultdict(float)
    done = 0
    for k in range(episodes * 20):
        if done >= episodes:
            break
        if max_usd is not None and totals["usd"] >= max_usd:
            log(f"stopping: spent ${totals['usd']:.2f} of the ${max_usd:.2f} budget")
            break
        spec = sample_spec(topo, split, seed + k)
        env = IncidentEnv(topo, spec, EnvConfig(max_steps=60))
        remaining = None if max_usd is None else max_usd - totals["usd"]
        try:
            if mode == "handoff":
                if not run_until_escalation(env, ScriptedSRE()):
                    continue                   # triage handled it; nothing to hand off
                faults = [NAME[c] for c in env.world.fault if c]
                tr = handoff(env, client, triage_notes(env), max_usd=remaining)
            else:
                faults = [NAME[c] for _, c, _ in spec.faults]
                tr = run_agent(env, client, max_usd=remaining)
        except Exception as e:                 # an API failure loses one incident, not the run
            totals["errors"] += 1
            log(f"incident {seed + k} failed: {type(e).__name__}: {str(e)[:200]}")
            continue
        done += 1
        # No tool fixes a network fault, so for the LLM tier the right outcome there is to
        # fix everything else and hand the rest to a human: count that as handled.
        left = [NAME[c] for c in env.world.fault if c]
        handed_off = tr.gave_up and bool(left) and all(f in UNFIXABLE for f in left)
        handled = tr.resolved or handed_off
        totals["handed_off"] += handed_off
        for f in set(faults) or {"none"}:
            per[f]["n"] += 1
            per[f]["resolved"] += int(handled)
        for key in ("input_tokens", "output_tokens", "seconds", "usd", "steps", "turns",
                    "invalid"):
            totals[key] += getattr(tr, key)
        totals["resolved"] += handled
        totals["gave_up"] += tr.gave_up
        totals["refused"] += tr.refused
        log(f"[{done}/{episodes}] {','.join(faults) or 'none'}: "
            f"{'resolved' if tr.resolved else 'not resolved'} in {tr.steps} steps, "
            f"{tr.input_tokens + tr.output_tokens} tokens, ${tr.usd:.3f}")
    n = max(done, 1)
    return {
        "client": client.name, "topology": topology, "split": split, "mode": mode,
        "episodes": done, "resolved": totals["resolved"] / n, "gave_up": totals["gave_up"] / n,
        "handed_off_to_human": totals["handed_off"] / n, "api_errors": int(totals["errors"]),
        "refused": totals["refused"] / n,
        "per_fault": {f: {"n": v["n"], "resolved": v["resolved"] / max(v["n"], 1)}
                      for f, v in sorted(per.items())},
        **{f"mean_{k}": totals[k] / n for k in ("input_tokens", "output_tokens", "seconds",
                                               "usd", "steps", "turns", "invalid")},
        "total_usd": totals["usd"],
    }


HUMAN_SECONDS = 1800.0      # assumption: a human takes 30 minutes on a handed-off network fault


def to_profile(result: dict, default_success: float | None = None) -> LLMProfile:
    """Per-fault success from a measurement. Faults it never saw get the overall rate."""
    fallback = result["resolved"] if default_success is None else default_success
    success = {f: result["per_fault"].get(f, {}).get("resolved", fallback) for f in FAULTS}
    # Time the LLM spends: its own latency plus 30 s of simulated time per tool step,
    # plus a human's time on the incidents it hands off.
    seconds = result["mean_seconds"] + 30.0 * result["mean_steps"] + \
        HUMAN_SECONDS * result.get("handed_off_to_human", 0.0)
    return LLMProfile(success=success, usd=result["mean_usd"], seconds=seconds, measured=True)


def load_profile(path) -> LLMProfile:
    data = json.loads(Path(path).read_text())
    if "profile" in data:
        p = data["profile"]
        return LLMProfile(success=p["success"], usd=p["usd"], seconds=p["seconds"], measured=True)
    return to_profile(data)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--client", default="scripted")
    p.add_argument("--project", default=None, help="GCP project for Vertex AI")
    p.add_argument("--allow_paid", action="store_true")
    p.add_argument("--max_usd", type=float, default=None)
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--split", default="test")
    p.add_argument("--mode", default="handoff", choices=("scratch", "handoff"))
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--effort", default=None, help="Claude effort level")
    p.add_argument("--price", nargs=2, type=float, metavar=("IN", "OUT"),
                   help="USD per million input and output tokens (for models without a "
                        "built-in price; also what --max_usd is enforced with)")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.client != "scripted" and not a.allow_paid:
        p.error(f"{a.client} is a paid model: pass --allow_paid (and set --max_usd)")
    if a.client != "scripted" and a.max_usd is None:
        p.error("set --max_usd for paid models")
    kw = {"effort": a.effort} if a.effort and a.client.startswith("claude") else {}
    if a.price:
        kw["prices"] = {a.client.partition(":")[2].partition("@")[0]: tuple(a.price)}
    client = make_client(a.client, a.project, a.allow_paid, **kw)
    result = measure(client, a.topology, a.split, a.episodes, a.seed, a.mode, a.max_usd)
    result["price_per_million"] = a.price
    prof = to_profile(result)
    result["profile"] = {"success": prof.success, "usd": prof.usd, "seconds": prof.seconds}
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)


if __name__ == "__main__":
    main()
