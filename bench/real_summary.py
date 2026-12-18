"""Summarize real-cluster evaluation episodes (realcluster/evaluate_real.py output).

Each episode gets one outcome:

| Outcome | Meaning |
|---|---|
| fixed | the agent closed the incident and the app then stayed healthy; and still healthy when re-checked after the agent stopped; split into "fixed by own action" (an accepted write on the faulty service with a tool that repairs that fault, from simulation.faults.fixed_by) and "healthy, no fixing write" (self-healed or waited out) |
| handed off | the agent escalated (to the LLM tier or a human) |
| closed early | the agent closed the incident while it was still live |
| repaired, not closed | out of steps after an accepted fixing write on the faulty service, app healthy at the end (not counted as correct) |
| ran out | 25 steps without closing or escalating, and no such repair |
| error | the episode failed (agent or harness error) |

"Correct" is the outcome the simulator counts as right for the fault: fixed for
a fault that a write (or waiting) can fix, handed off for the network faults,
which no write fixes.

    python -m bench.real_summary results_real/v3_*.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from simulation.faults import WRITES, fixed_by

UNFIXABLE = {f for f in ("network_delay", "network_loss") if not fixed_by(f)}


DEPLOY_FAULTS = ("bad_image", "memory_leak")


def fix_available(r: dict) -> bool:
    """Could the right fix (rollback of the injected deploy) be accepted in this episode?
    Rows from the harness with revision-based deploy detection record injected_deploys.
    Older rows: only if evidence shows it (the target's deploy listed by get_recent_changes,
    or a rollback of the target accepted); before that fix, Kubernetes reused the broken
    ReplicaSet on a copy's second and later injections and the backend refused the rollback."""
    if r["fault"] not in DEPLOY_FAULTS:
        return True
    if "injected_deploys" in r:
        return r["target"] in r["injected_deploys"]
    for name, res in zip(r.get("actions") or [], r.get("results") or []):
        if name == "get_recent_changes" and any(
                c.get("service") == r["target"] and c.get("kind") == "deploy" and c.get("by") != "you"
                for c in (res or {}).get("changes", [])):
            return True
        if name == f"rollback {r['target']}" and (res or {}).get("status") == "accepted":
            return True
    return False


def accepted_writes(r: dict) -> list[str]:
    """Writes the backend accepted ("restart cartservice", ...): a rejected write did nothing."""
    if "writes_accepted" in r:
        return list(r["writes_accepted"])
    out = []
    for name, res in zip(r.get("actions") or [], r.get("results") or []):
        if name.split(" ")[0] in WRITES and (res or {}).get("status") == "accepted":
            out.append(name)
    return out


def own_fix(r: dict) -> bool:
    """An accepted write on the faulty service with a tool that repairs this fault type."""
    return any(w.split(" ")[0] in fixed_by(r["fault"]) and w.endswith(" " + r["target"])
               for w in accepted_writes(r))


def outcome(r: dict) -> str:
    if "agent_error" in r:
        return "error"
    if not r.get("paged", True):
        return "not paged"
    if not fix_available(r):
        return "fix unavailable"
    # Closed and verified healthy, and still healthy when re-checked after the agent stopped
    # (a leak between two OOM kills can pass the close-time check and come back).
    if r.get("resolved") and r.get("healthy_at_end") is not False:
        return "fixed"
    if r.get("resolved"):
        return "closed early"
    if r.get("escalated"):
        return "handed off"
    acts = r.get("actions") or []
    if acts and acts[-1] == "resolve_incident":
        return "closed early"
    # Out of steps: did it repair the fault (an accepted fixing write, app healthy at the end)
    # and only fail to close? A different, more fixable failure than not repairing at all.
    if r["fault"] not in UNFIXABLE and own_fix(r) and r.get("healthy_at_end"):
        return "repaired, not closed"
    return "ran out"


def correct(r: dict) -> bool:
    o = outcome(r)
    return o == "handed off" if r["fault"] in UNFIXABLE else o == "fixed"


QWEN_NAMES = {"round1": "Qwen round 1", "round2": "Qwen round 2 (step 50)",
              "round2b": "Qwen round 2b (step 110)",
              "ctrl110": "Qwen control (round-2 reward, default simulator)",
              "warm_start": "Qwen warm start"}


def short(agent: str) -> str:
    if agent.startswith("vllm:"):
        model = agent[5:].split("@")[0]
        return QWEN_NAMES.get(model, f"Qwen {model}")
    a = agent.removeprefix("ppo:runs/")
    for prefix in ("final/", "sweep1/", "a100/"):
        a = a.removeprefix(prefix)
    return a.replace("/best.pt", "")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args(argv)
    rows = []
    for f in a.files:
        for line in f.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    by_agent = defaultdict(list)
    for r in rows:
        by_agent[short(r["agent"])].append(r)
    faults = sorted({r["fault"] for r in rows})
    print(f"{len(rows)} episodes; correct = fixed, or handed off for {sorted(UNFIXABLE)}\n")
    head = ["agent", "n", "correct", "fixed by own action", "healthy, no fixing write",
            "correctly escalated", "repaired, not closed (not correct)", "handed off",
            "closed early", "ran out", "error", "excluded: fix unavailable",
            "excluded: not paged (rerun)"]
    print(" | ".join(head) if a.markdown else "  ".join(f"{h:>12s}" for h in head))
    for agent, rs in sorted(by_agent.items()):
        c = defaultdict(int)
        for r in rs:
            c[outcome(r)] += 1
        ok = sum(correct(r) for r in rs)
        # correct = fixed alone (a fixable fault, closed and healthy) + correctly escalated
        # (a network fault, which no tool fixes, handed off); the same rule for every agent.
        # correct, fixable fault: split by whether the agent wrote to the faulty service
        # (fixed by its own action) or not (self-healed, e.g. container_kill, or waited out).
        own = sum(correct(r) and r["fault"] not in UNFIXABLE and own_fix(r) for r in rs)
        nowrite = sum(correct(r) and r["fault"] not in UNFIXABLE and not own_fix(r) for r in rs)
        esc_ok = sum(correct(r) and r["fault"] in UNFIXABLE for r in rs)
        n = len(rs) - c["fix unavailable"] - c["not paged"]   # episodes the agent could act on
        vals = [agent, str(n), f"{ok}/{n}", f"{own}/{n}", f"{nowrite}/{n}", f"{esc_ok}/{n}",
                *(str(c[k]) for k in ("repaired, not closed", "handed off", "closed early",
                                      "ran out", "error", "fix unavailable", "not paged"))]
        print(" | ".join(vals) if a.markdown else "  ".join(f"{v:>12s}" for v in vals))
    print("\nper fault (correct/episodes):")
    print(f"{'agent':34s} " + " ".join(f"{f[:13]:>13s}" for f in faults))
    for agent, rs in sorted(by_agent.items()):
        cells = []
        for f in faults:
            fr = [r for r in rs if r["fault"] == f
                  and outcome(r) not in ("fix unavailable", "not paged")]
            cells.append(f"{sum(correct(r) for r in fr)}/{len(fr)}" if fr else "-")
        print(f"{agent:34s} " + " ".join(f"{c:>13s}" for c in cells))


if __name__ == "__main__":
    main()
