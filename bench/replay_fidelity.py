"""How faithful is replay mode? Agreement with the real cluster, as in RESULTS_LOG.md section 4.

Records the simulator on the same plan as the real recording (same faults,
targets, steps and seeds as `realcluster.record --backend sim`) and runs
`realcluster.calibrate.compare` against the real recording, for:

| Setting | What it is |
|---|---|
| default, calibrated | the formula simulator (`Variation()`, `Variation.calibrated()`) |
| replay in-sample | replay from a bank built from the same real recording it is compared with |
| replay leave-one-fault-out | for each fault X, a bank built without X's recording, evaluated on X |

In-sample replay is optimistic: with one recording per fault, the readings it
replays for fault X are the very readings it is scored against (only the
choice among steps differs). Leave-one-fault-out shows what replay does for a
fault type it has no recording of: the broken service and its callers fall
back to the formula, and only unrelated services are replayed.

    python -m bench.replay_fidelity --real recordings/real_all.jsonl --out results/replay_fidelity.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import tempfile
from collections import Counter
from pathlib import Path

from realcluster.calibrate import compare
from realcluster.record import record_sim
from simulation.replay import ObservationBank, load_rows
from simulation.topologies import TOPOLOGIES
from simulation.world import Variation

LOW_QUALITY = ("config_error",)   # no visible effect behind Linkerd in the real recording


def plan_of(rows) -> list[tuple[str, str]]:
    plan = []
    for r in rows:
        if r["phase"] == "fault" and (r["fault"], r["target"]) not in plan:
            plan.append((r["fault"], r["target"]))
    return plan


def fault_steps(rows) -> int:
    return len({r["t"] for r in rows if r["phase"] == "fault"})


def healthy_steps(rows) -> int:
    return len({r["t"] for r in rows if r["phase"] == "healthy"})


def record(topology, plan, steps, healthy, var, replay=None, seed=0) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "sim.jsonl"
        record_sim(topology, plan, steps, healthy, path, seed=seed, var=var, replay=replay)
        return load_rows(path)


def score(sim, real, topology, drop=()) -> dict:
    keep = lambda rows: [r for r in rows if r.get("fault") not in drop]
    res = compare(keep(sim), keep(real), topology)
    per_fault = {}
    for key, row in res["detail"].items():
        vals = [float(v[2]) if isinstance(v, tuple) else float(v) for v in row.values()]
        per_fault[key] = round(st.mean(vals), 3)
    return {"pairs": res["pairs"], "overall": round(res["overall"], 3),
            "agreement": res["agreement"], "per_fault": per_fault}


def formula_share(usage: Counter) -> float:
    total = sum(usage.values())
    return round(sum(v for (_, lvl), v in usage.items() if lvl == "formula") / max(total, 1), 3)


def run(real_path: Path, topology: str = "online_boutique") -> dict:
    real = load_rows(real_path)
    plan, steps, healthy = plan_of(real), fault_steps(real), healthy_steps(real)
    topo = TOPOLOGIES[topology]
    out = {"real": str(real_path), "plan": [f"{f}:{t}" for f, t in plan], "steps": steps,
           "settings": {}}
    variations = {"default": Variation(), "calibrated": Variation.calibrated()}

    def add(name, sim, note, usage=None):
        entry = {"note": note, "all": score(sim, real, topology),
                 "without_low_quality": score(sim, real, topology, LOW_QUALITY)}
        if usage is not None:
            entry["formula_read_share"] = formula_share(usage)
            entry["reads_by_level"] = {f"{p}:{lvl}": v for (p, lvl), v in sorted(usage.items())}
        out["settings"][name] = entry

    for vname, var in variations.items():
        add(vname, record(topology, plan, steps, healthy, var), f"formula simulator, {vname} ranges")
    for vname, var in variations.items():
        bank = ObservationBank(real, topology=topology)
        sim = record(topology, plan, steps, healthy, var, replay=bank)
        add(f"replay_in_sample_{vname}", sim,
            f"replay from all real recordings (optimistic), {vname} world ranges",
            bank.tables(topo).usage)
        rows, usage = [], Counter()
        for k, (fault, target) in enumerate(plan):
            bank = ObservationBank(real, topology=topology, exclude_faults={fault})
            # Same seed as fault k in the full plan (record_sim uses seed + 1 + k).
            rows += record(topology, [(fault, target)], steps, 0, var, replay=bank, seed=k)
            usage += bank.tables(topo).usage
        add(f"replay_leave_one_fault_out_{vname}", rows,
            f"replay without the evaluated fault's recording, {vname} world ranges", usage)
    return out


def table(res) -> str:
    fields = sorted({f for s in res["settings"].values() for f in s["all"]["agreement"]})
    head = ["setting", "all", f"without {', '.join(LOW_QUALITY)}", "formula reads"] + fields
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, s in res["settings"].items():
        a = s["all"]["agreement"]
        lines.append("| " + " | ".join(
            [name, f"{s['all']['overall']:.3f}", f"{s['without_low_quality']['overall']:.3f}",
             f"{s['formula_read_share']:.2f}" if "formula_read_share" in s else "all"]
            + [f"{a[f]:.2f}" if f in a else "-" for f in fields]) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", type=Path, default=Path("recordings/real_all.jsonl"))
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    res = run(a.real, a.topology)
    print(table(res))
    print()
    faults = sorted({k for s in res["settings"].values() for k in s["all"]["per_fault"]})
    names = list(res["settings"])
    print("| fault | " + " | ".join(names) + " |")
    print("|" + "---|" * (len(names) + 1))
    for f in faults:
        print(f"| {f} | " + " | ".join(f"{res['settings'][n]['all']['per_fault'].get(f, float('nan')):.2f}"
                                       for n in names) + " |")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2, default=str))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
