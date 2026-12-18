"""Refit the simulator to a collection of real recordings, and measure fidelity.

Input: a merged collection (realcluster/collect.py), with several recordings
of every fault (`repeat` on every line). Output:

  - the `fitted` preset (simulation/fitted/online_boutique.json): normal
    behavior from every healthy phase, fault physics from a random search that
    maximizes signature agreement with every recording (fit_curve.fit_parametric);
  - a fidelity table in the form of RESULTS_LOG.md section 4, for the presets,
    the fitted settings and replay, in three columns:
      all       every recording (in-sample for fitted and replay)
      held-out recordings   fitted on the other repeats, scored on --test_repeats
      held-out faults       k-fold over fault types: fitted without a fold's
                            faults, scored on them (mean over folds)

    python3 -m realcluster.refit recordings/collect1/merged.jsonl \\
        --out results_real/refit.json --write_preset simulation/fitted/online_boutique.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

from simulation.world import Variation

from . import calibrate
from .fit_curve import SEARCH, by_repeat, fit_parametric, pairs_of, score, simulate


def folds_of(faults: list[str], k: int) -> list[list[str]]:
    """k folds of fault types, as even as possible, in a fixed order."""
    faults = sorted(faults)
    return [faults[i::k] for i in range(k)]


def evaluate(name, make_sim, rows, topology, test_repeats, folds, seeds, steps, log):
    """Agreement for one simulator family. make_sim(train_rows) -> (Variation, replay)
    builds a simulator from training recordings (presets ignore them)."""
    out = {}
    t0 = time.time()
    var, rep = make_sim(rows)                                   # all: in-sample
    out["all"] = score(simulate(topology, pairs_of(rows), var, seeds, steps, rep),
                       rows, topology)
    byr = by_repeat(rows)
    train = [r for j, rs in byr.items() if j not in test_repeats for r in rs]
    test = [r for j in test_repeats for r in byr.get(j, [])]
    var, rep = make_sim(train)
    out["heldout_recordings"] = score(simulate(topology, pairs_of(test), var, seeds, steps, rep),
                                      test, topology)
    per_fold = []
    for fold in folds:
        train = [r for r in rows if r.get("fault") not in fold]
        test = [r for r in rows if r.get("fault") in fold or r["phase"] == "healthy"]
        var, rep = make_sim(train)
        s = score(simulate(topology, pairs_of([r for r in test if r.get("fault") in fold]),
                           var, seeds, steps, rep), test, topology)
        s["faults"] = fold
        per_fold.append(s)
    out["heldout_faults"] = {"overall": st.mean(f["overall"] for f in per_fold),
                             "folds": per_fold}
    out["seconds"] = round(time.time() - t0)
    log(f"{name:12s} all {out['all']['overall']:.3f}  held-out recordings "
        f"{out['heldout_recordings']['overall']:.3f}  held-out faults "
        f"{out['heldout_faults']['overall']:.3f}  ({out['seconds']} s)")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", type=Path, nargs="+")
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--test_repeats", type=int, nargs="+", default=[6, 7])
    p.add_argument("--fault_folds", type=int, default=4)
    p.add_argument("--candidates", type=int, default=32)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--write_preset", type=Path,
                   help="write the fitted Variation (fitted on every recording) here")
    a = p.parse_args(argv)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)   # noqa: E731
    rows = [r for path in a.recording for r in calibrate.load(path)]
    seeds = list(range(1000, 1000 + a.seeds))
    faults = sorted({r["fault"] for r in rows if r.get("fault")})
    folds = folds_of(faults, a.fault_folds)
    log(f"{len(rows)} lines, {len(faults)} faults, repeats {sorted(by_repeat(rows))}, "
        f"folds {folds}")

    results, fits = {}, {}
    for name in Variation.PRESETS:
        if name == "fitted":
            continue
        results[name] = evaluate(name, lambda tr, n=name: (Variation.named(n), None), rows,
                                 a.topology, a.test_repeats, folds, seeds, a.steps, log)

    rng = random.Random(a.seed)

    def fitted(train):
        var, train_s, trace = fit_parametric(train, a.topology, a.candidates, seeds, a.steps, rng)
        fits[len(fits)] = {"train_lines": len(train), "train_agreement": round(train_s, 4),
                           "search": trace, "physics": {k: getattr(var, k) for k in SEARCH}}
        return var, None
    results["fitted"] = evaluate("fitted", fitted, rows, a.topology, a.test_repeats, folds,
                                 seeds, a.steps, log)

    def replay(train):
        from simulation.replay import ObservationBank
        return Variation.calibrated(), ObservationBank(train, a.topology)
    results["replay"] = evaluate("replay", replay, rows, a.topology, a.test_repeats, folds,
                                 seeds, a.steps, log)

    out = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
           "recordings": len({r["run"] for r in rows if r.get("fault")}),
           "faults": faults, "folds": folds, "results": results, "fits": fits}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=str))

    if a.write_preset:                        # the preset trains on everything we have
        var, train_s, trace = fit_parametric(rows, a.topology, a.candidates, seeds, a.steps,
                                             random.Random(a.seed + 1))
        a.write_preset.parent.mkdir(parents=True, exist_ok=True)
        a.write_preset.write_text(json.dumps({
            "variation": var.to_dict(),
            "fitted_on": {"recordings": out["recordings"], "faults": faults,
                          "files": [str(x) for x in a.recording],
                          "train_agreement": round(train_s, 4), "search": trace},
            "made_by": "python -m realcluster.refit " + " ".join(
                str(x) for x in (argv if argv is not None else sys.argv[1:]))}, indent=1))
        log(f"wrote {a.write_preset} (train agreement {train_s:.3f})")

    print(f"\n| Simulator | All recordings | Held-out recordings (repeats "
          f"{' '.join(map(str, a.test_repeats))}) | Held-out faults ({a.fault_folds}-fold) |")
    print("|---|---|---|---|")
    for name, r in results.items():
        print(f"| {name} | {r['all']['overall']:.3f} | {r['heldout_recordings']['overall']:.3f} "
              f"| {r['heldout_faults']['overall']:.3f} |")


if __name__ == "__main__":
    main()
