"""The recordings-per-fault experiment, on simulator recordings standing in for real ones."""
import json
import random

from realcluster import fit_curve as FC
from realcluster.record import record_sim
from simulation.world import Variation

PAIRS = [("pod_kill", "cartservice"), ("bad_image", "currencyservice")]


def fake_collection(tmp_path, repeats=3):
    rows = []
    for rep in range(repeats):
        path = tmp_path / f"r{rep}.jsonl"
        record_sim("online_boutique", PAIRS, 4, 2, path, seed=50 + rep,
                   var=Variation.calibrated())
        for line in path.read_text().splitlines():
            r = json.loads(line)
            r["run"] = f"{r['run']}#r{rep}"
            r["repeat"] = rep
            rows.append(r)
    return rows


def test_candidates_stay_in_the_search_box():
    rng = random.Random(0)
    for _ in range(50):
        v = FC.candidate(rng, Variation.calibrated())
        for k, (lo, hi) in FC.SEARCH.items():
            a, b = getattr(v, k)
            assert lo <= a <= b <= hi


def test_healthy_fit_uses_the_recordings(tmp_path):
    rows = fake_collection(tmp_path, repeats=1)
    v = FC.healthy_fit(rows, "online_boutique", Variation.calibrated())
    assert v.sat_lat_slope == Variation.calibrated().sat_lat_slope   # physics untouched
    assert v.service_latency_ms != Variation().service_latency_ms


def test_curve_runs_end_to_end(tmp_path):
    rows = fake_collection(tmp_path)
    out = FC.run(rows, "online_boutique", test_repeats=[2], ks=[1, 2], draws=2,
                 n_candidates=2, seeds=[1], steps=4, log=lambda *_: None)
    assert out["pool"] == [0, 1] and out["test_pairs"] == [list(p) for p in PAIRS] or \
        out["test_pairs"] == sorted(PAIRS)
    ks = [(r["method"], r["k"]) for r in out["curve"]]
    assert ks.count(("fit", 1)) == 2 and ks.count(("fit", 2)) == 1      # one draw when k = pool
    assert ks.count(("replay", 1)) == 2 and ks.count(("replay", 2)) == 1
    for r in out["curve"]:
        assert 0.0 <= r["overall"] <= 1.0 and r["pairs"] == len(PAIRS)
    assert {"fit@1", "replay@2", "preset:calibrated"} <= set(out["summary"])


def test_variation_dict_round_trip_and_fitted_file(tmp_path):
    for name in ("default", "calibrated", "robust"):
        v = Variation.named(name)
        assert Variation.from_dict(v.to_dict()) == v
    v = FC.candidate(random.Random(1), Variation.calibrated())
    path = tmp_path / "fitted.json"
    path.write_text(json.dumps({"variation": v.to_dict()}))
    assert Variation.fitted(path) == v
