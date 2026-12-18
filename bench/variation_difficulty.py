"""How hard each simulator preset is for the hand-written baselines.

Scores the scripted SRE, always-escalate and random policies on the same
number of held-out test incidents per app, drawn from each `Variation`
preset: default (broad guesses), calibrated (fitted to the real cluster) and
robust (much wider ranges plus signature variants). The scripted SRE is
expected to do worse under robust settings: its playbook relies on the crisp
signatures that the robust preset blurs.

    python3 -m bench.variation_difficulty --episodes 300 --out runs/bench/variation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simulation.world import Variation
from training.data import sample_specs
from training.evaluate import BASELINES, evaluate_baseline

COLUMNS = (("resolved", "Resolved"), ("resolved_without_llm", "Without LLM"),
           ("escalated", "Escalated"), ("return", "Return"), ("steps", "Steps"),
           ("wasted_writes", "Wasted writes"), ("premature_close", "Premature close"),
           ("over_escalation", "Over-escalation"), ("under_escalation", "Under-escalation"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topologies", nargs="*", default=["online_boutique", "hotel_reservation"])
    p.add_argument("--variations", nargs="*", default=list(Variation.PRESETS),
                   choices=Variation.PRESETS)
    p.add_argument("--policies", nargs="*", default=list(BASELINES), choices=list(BASELINES))
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)

    rows = []
    for topo in a.topologies:
        for vname in a.variations:
            specs = sample_specs(topo, "test", range(a.seed, a.seed + a.episodes),
                                 Variation.named(vname))
            for pol in a.policies:
                r = evaluate_baseline(BASELINES[pol], topo, specs)
                rows.append({"topology": topo, "variation": vname, "policy": pol,
                             **{k: r[k] for k, _ in COLUMNS}, "per_fault": r["per_fault"]})

    head = ["App", "Variation", "Policy"] + [h for _, h in COLUMNS]
    print(f"Test incidents per app and preset: {a.episodes} (seeds {a.seed}..."
          f"{a.seed + a.episodes - 1})\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        vals = [f"{r[k]:+.3f}" if k == "return" else f"{r[k]:.1f}" if k == "steps"
                else f"{r[k]:.3f}" for k, _ in COLUMNS]
        print("| " + " | ".join([r["topology"], r["variation"], r["policy"]] + vals) + " |")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"episodes": a.episodes, "seed": a.seed, "rows": rows},
                                    indent=2))


if __name__ == "__main__":
    main()
