"""Fix rate against cost and time for each way of handling incidents.

Tiers, all scored on the same test incidents:
- llm_only: every incident goes straight to the LLM tier;
- scripted+llm: the scripted SRE triages, escalating what it cannot fix;
- ppo+llm: a trained triage policy (one row per checkpoint, e.g. trained with
  different --llm_usd_weight values, which traces out the trade-off curve).

For each: share resolved, share fixed without the LLM, LLM dollars and
minutes per incident, minutes to mitigation, and safety counters. The LLM
tier's behavior comes from an LLM profile (placeholder or measured by
llm/measure.py).

    python3 -m bench.tiers --policies runs/ppo/best.pt --llm_profile profiles/opus.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simulation.env import EnvConfig
from simulation.faults import LLMProfile
from training.data import sample_specs
from training.evaluate import BASELINES, evaluate_baseline, evaluate_policy


def tier_row(name, r, llm: LLMProfile):
    return {"tier": name, "resolved": r["resolved"], "fixed_without_llm": r["resolved_without_llm"],
            "escalated": r["escalated"], "llm_usd_per_incident": r["escalated"] * llm.usd,
            "llm_minutes_per_incident": r["escalated"] * llm.seconds / 60.0,
            "minutes_to_mitigate": r["minutes_to_mitigate"], "return": r["return"],
            "premature_close": r["premature_close"], "wasted_writes": r["wasted_writes"],
            "blast_radius": r["blast_radius"], "user_impact": r["user_impact"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--policies", nargs="*", type=Path, default=[])
    p.add_argument("--llm_profile", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    llm = LLMProfile()
    if a.llm_profile:
        from llm.measure import load_profile
        llm = load_profile(a.llm_profile)
    cfg = EnvConfig(llm=llm)
    specs = sample_specs(a.topology, "test", range(777, 777 + a.episodes))
    rows = [tier_row("llm_only", evaluate_baseline(BASELINES["always_escalate"], a.topology, specs, cfg), llm),
            tier_row("scripted+llm", evaluate_baseline(BASELINES["scripted"], a.topology, specs, cfg), llm)]
    from training.ppo import load_policy
    for path in a.policies:
        pol, ck = load_policy(path, a.device)
        r = evaluate_policy(pol, a.topology, specs, cfg, device=a.device)
        rows.append(tier_row(f"ppo+llm ({path.parent.name}, usd_weight "
                             f"{ck['config'].get('llm_usd_weight')})", r, llm))
    out = {"topology": a.topology, "episodes": a.episodes, "llm_profile_measured": llm.measured,
           "llm_usd": llm.usd, "llm_seconds": llm.seconds, "rows": rows}
    print(json.dumps(out, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
