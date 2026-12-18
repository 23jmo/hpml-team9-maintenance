"""Summarize real-cluster evaluation files into per-agent and per-fault tables.

    python3 -m realcluster.summarize results_real/eval_pass2.jsonl results_real/eval_pass3.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict


def short(agent: str) -> str:
    if agent.startswith("ppo:"):
        name = agent[4:].split("/")[-2]
        return name + (" +shield" if agent.endswith("+shield") else "")
    return agent


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args(argv)
    rows = [json.loads(l) for f in a.files for l in open(f) if l.strip()]
    rows = [r for r in rows if r.get("paged")]
    by = defaultdict(list)
    for r in rows:
        by[short(r["agent"])].append(r)
    print("| Agent | Episodes | Resolved | Escalated | Escalated while already healthy | Writes per episode | Steps per episode |")
    print("|---|---|---|---|---|---|---|")
    for agent, rs in by.items():
        n = len(rs)
        esc = [r for r in rs if r.get("escalated")]
        healthy_esc = sum(1 for r in esc if r.get("healthy_at_end"))
        known = sum(1 for r in esc if "healthy_at_end" in r)
        print(f"| {agent} | {n} | {sum(bool(r.get('resolved')) for r in rs)} | {len(esc)} | "
              f"{healthy_esc if known else 'n/a'}{'' if known == len(esc) else f' (of {known} known)'} | "
              f"{sum(len(r.get('writes', [])) for r in rs) / n:.1f} | {sum(r.get('steps', 0) for r in rs) / n:.1f} |")
    print()
    faults = sorted({r["fault"] for r in rows})
    agents = list(by)
    print("| Fault | " + " | ".join(agents) + " |")
    print("|---|" + "---|" * len(agents))
    for f in faults:
        cells = []
        for ag in agents:
            r = next((x for x in by[ag] if x["fault"] == f), None)
            if r is None:
                cells.append("-")
            else:
                tag = "resolved" if r.get("resolved") else ("escalated" if r.get("escalated") else "failed")
                w = r.get("writes", [])
                cells.append(f"{tag} ({r.get('steps')} steps" + (f", {len(w)} writes" if w else "") + ")")
        print(f"| {f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
