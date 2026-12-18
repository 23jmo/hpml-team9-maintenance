"""How much real data does the simulator need? Fidelity against recordings per fault.

Takes a collection with several recordings of every fault (realcluster/collect.py,
merged.jsonl: unique run names, a `repeat` on every line). Some repeats of every
fault are held out for testing. The simulator is then fitted on k of the
remaining recordings per fault, for several k and several random draws, in
two ways:

  fit     parametric: normal behavior (latency, traffic, CPU and memory ranges,
          jitter, missing data) from the healthy phases (calibrate.fit), plus a
          random search over the fault-physics knobs (overload slope, slow failed
          calls, probe thresholds, mesh overhead, self-healing) that maximizes
          signature agreement with the training recordings.
  replay  tool results sampled from the training recordings
          (simulation/replay.py), on top of the calibrated preset.

Every fitted simulator records the held-out (fault, service) pairs and is scored
by its signature agreement with the held-out real recordings (calibrate.compare).
The presets (default, calibrated, robust) are the k = 0 reference points.

    python3 -m realcluster.fit_curve recordings/collect1/merged.jsonl \\
        --test_repeats 6 7 --ks 1 2 4 6 --draws 3 --out results_real/fit_curve.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from simulation.world import Variation

from . import calibrate
from .record import record_sim

# Fault-physics knobs searched by `fit`: (low, high) of the range a candidate's
# center is drawn from. Integer knobs are drawn as integers.
SEARCH = {
    "sat_lat_slope": (1.5, 15.0),
    "sat_err_scale": (0.0, 1.5),
    "fail_lat_ms": (0.0, 3000.0),
    "probe_delay_ms": (400.0, 3000.0),
    "probe_loss": (0.35, 1.2),
    "mesh_overhead_ms": (0.0, 3.0),
    "pod_kill_heal": (1, 4),
    "cont_kill_heal": (1, 3),
}
HEALTHY_KNOBS = ("service_latency_ms", "store_latency_ms", "entry_rps", "rps_share", "cpu",
                 "mem", "sigma", "p_missing")


def by_repeat(rows: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in rows:
        out.setdefault(r["repeat"], []).append(r)
    return out


def pairs_of(rows: list[dict]) -> list[tuple[str, str]]:
    return sorted({(r["fault"], r["target"]) for r in rows if r["phase"] == "fault"})


def simulate(topology: str, pairs, var: Variation, seeds, steps: int, replay=None) -> list[dict]:
    """The simulator's recording of `pairs`, once per seed (pooled, like the real
    repeats of a pair)."""
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for seed in seeds:
            path = Path(d) / f"sim{seed}.jsonl"
            record_sim(topology, list(pairs), steps, 1, path, seed=seed, var=var, replay=replay)
            rows += calibrate.load(path)
    return rows


def score(sim_rows, real_rows, topology) -> dict:
    c = calibrate.compare(sim_rows, real_rows, topology)
    return {"overall": c["overall"], "pairs": c["pairs"], "agreement": c["agreement"]}


def healthy_fit(rows: list[dict], topology: str, base: Variation) -> Variation:
    """`base` with its normal-behavior ranges replaced by the recordings' (where the
    recordings have enough data for the knob)."""
    fitted = calibrate.fit(rows, topology)["variation"]
    upd = {}
    for k in HEALTHY_KNOBS:
        v = fitted.get(k)
        if v and v[0] is not None and v[1] is not None:
            lo, hi = float(v[0]), float(v[1])
            if k == "p_missing" or hi > lo or k == "sigma":
                upd[k] = (lo, max(hi, lo))
    return replace(base, **upd)


def candidate(rng: random.Random, base: Variation, width: float = 0.15) -> Variation:
    """`base` with every searched knob set to a narrow range around a random center."""
    upd = {}
    for k, (lo, hi) in SEARCH.items():
        if isinstance(lo, int):
            c = rng.randint(lo, hi)
            upd[k] = (c, c)
        else:
            c = rng.uniform(lo, hi)
            d = max(c * width, (hi - lo) * 0.01)
            upd[k] = (max(lo, c - d), min(hi, c + d))
    return replace(base, **upd)


def fit_parametric(train: list[dict], topology: str, n_candidates: int, seeds, steps: int,
                   rng: random.Random) -> tuple[Variation, float, list[float]]:
    """Random search on the training recordings, over two bases: the calibrated preset
    and the calibrated preset with normal behavior refitted from the healthy phases
    (which is not always better: a caller's p99 includes its callees' time). Both bases
    are candidates themselves, so the result is never worse in-sample than calibrated;
    the other candidates alternate between the bases, with random fault physics."""
    bases = [Variation.calibrated(), healthy_fit(train, topology, Variation.calibrated())]
    pairs = pairs_of(train)
    cands = bases + [candidate(rng, bases[i % 2]) for i in range(max(0, n_candidates - 2))]
    best, best_s, trace = bases[0], -1.0, []
    for v in cands:
        s = score(simulate(topology, pairs, v, seeds, steps), train, topology)["overall"] or 0.0
        trace.append(round(s, 4))
        if s > best_s:
            best, best_s = v, s
    return best, best_s, trace


def run(rows: list[dict], topology: str, test_repeats, ks, draws: int, n_candidates: int,
        seeds, steps: int, seed: int = 0, methods=("fit", "replay"), log=print) -> dict:
    rep = by_repeat(rows)
    test = [r for j in test_repeats for r in rep.get(j, [])]
    pool = sorted(j for j in rep if j not in test_repeats)
    test_pairs = pairs_of(test)
    log(f"{len(pool)} training repeats {pool}, test repeats {list(test_repeats)} "
        f"({len(test_pairs)} held-out pairs)")
    out = {"test_repeats": list(test_repeats), "pool": pool, "test_pairs": test_pairs,
           "presets": {}, "curve": []}
    for name in Variation.PRESETS:
        if name == "fitted":              # what this experiment builds, not a reference point
            continue
        t0 = time.time()
        out["presets"][name] = score(simulate(topology, test_pairs, Variation.named(name),
                                              seeds, steps), test, topology)
        log(f"preset {name}: {out['presets'][name]['overall']:.3f} ({time.time() - t0:.0f} s)")
    rng = random.Random(seed)
    for k in ks:
        if k > len(pool):
            continue
        n_draws = 1 if k == len(pool) else draws
        for d in range(n_draws):
            chosen = sorted(rng.sample(pool, k))
            train = [r for j in chosen for r in rep[j]]
            for method in methods:
                t0 = time.time()
                row = {"k": k, "draw": d, "repeats": chosen, "method": method}
                if method == "fit":
                    var, train_s, trace = fit_parametric(train, topology, n_candidates, seeds,
                                                         steps, rng)
                    row["train_agreement"], row["search"] = round(train_s, 4), trace
                    row["physics"] = {kk: getattr(var, kk) for kk in SEARCH}
                    sim = simulate(topology, test_pairs, var, seeds, steps)
                else:
                    from simulation.replay import ObservationBank
                    bank = ObservationBank(train, topology)
                    sim = simulate(topology, test_pairs, Variation.calibrated(), seeds, steps,
                                   replay=bank)
                row.update(score(sim, test, topology))
                row["seconds"] = round(time.time() - t0, 1)
                out["curve"].append(row)
                log(f"k={k} draw={d} {method}: held-out {row['overall']:.3f} "
                    f"({row['seconds']:.0f} s)")
    out["summary"] = summarize(out)
    return out


def summarize(out: dict) -> dict:
    """Mean and spread of held-out agreement per (method, k)."""
    groups: dict[tuple, list[float]] = {}
    for r in out["curve"]:
        if r["overall"] is not None:
            groups.setdefault((r["method"], r["k"]), []).append(r["overall"])
    summ = {f"{m}@{k}": {"mean": round(st.mean(v), 4),
                         "sd": round(st.pstdev(v), 4) if len(v) > 1 else 0.0, "n": len(v)}
            for (m, k), v in sorted(groups.items())}
    for name, s in out["presets"].items():
        summ[f"preset:{name}"] = {"mean": round(s["overall"], 4), "sd": 0.0, "n": 1}
    return summ


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", type=Path, nargs="+", help="merged collection(s)")
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--test_repeats", type=int, nargs="+", default=[6, 7])
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 6])
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--candidates", type=int, default=24)
    p.add_argument("--seeds", type=int, default=2, help="simulator recordings per pair")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--methods", nargs="+", default=["fit", "replay"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    rows = [r for path in a.recording for r in calibrate.load(path)]
    if any("repeat" not in r for r in rows):
        raise SystemExit("every line needs a `repeat` (use collect.py's merged.jsonl)")
    out = run(rows, a.topology, a.test_repeats, a.ks, a.draws, a.candidates,
              list(range(1000, 1000 + a.seeds)), a.steps, a.seed, a.methods,
              log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    out["args"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=str))
    for k, v in out["summary"].items():
        print(f"{k:22s} {v['mean']:.3f} ± {v['sd']:.3f} (n={v['n']})")


if __name__ == "__main__":
    main()
