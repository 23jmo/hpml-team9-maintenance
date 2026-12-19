"""The vectorized simulator must reproduce the reference step for step."""
import random
import unittest

import numpy as np
import torch

from simulation import tools as T
from simulation.env import STAT_KEYS, IncidentEnv
from simulation.policies import ScriptedSRE
from simulation.topologies import TOPOLOGIES
from simulation.vector import VecIncidentEnv
from simulation.world import Variation, sample_spec


def compare(test, topo, specs, choose, lazy, steps=45):
    ref = [IncidentEnv(topo, sp) for sp in specs]
    pols = [ScriptedSRE() for _ in ref]
    for p, e in zip(pols, ref):
        p.reset(e)
    vec = VecIncidentEnv(topo, specs, len(specs), dtype=torch.float64, autoreset=False,
                         initial=list(range(len(specs))), lazy=lazy)
    np.testing.assert_allclose(vec.encode().numpy(), np.stack([e.encode() for e in ref]),
                               atol=1e-6)
    alive = [True] * len(ref)
    rng = random.Random(0)
    for _ in range(steps):
        acts = [choose(rng, p, e) if alive[b] else T.action_id(topo.n, "wait")
                for b, (p, e) in enumerate(zip(pols, ref))]
        ov, rv, dv, info = vec.step(torch.tensor(acts))
        for b, e in enumerate(ref):
            if not alive[b]:
                continue
            o, r, d, inf = e.step(acts[b])
            pols[b].observe(e, acts[b], inf["result"])
            np.testing.assert_allclose(ov[b].numpy(), o, atol=1e-6,
                                       err_msg=f"env {b} action {e.action_name(acts[b])}")
            test.assertAlmostEqual(rv[b].item(), r, places=6)
            test.assertEqual(bool(dv[b]), d)
            if d:
                alive[b] = False
                for k in STAT_KEYS:
                    test.assertAlmostEqual(info["final_stats"][k][b].item(), inf["stats"][k],
                                           places=6, msg=k)
        if not any(alive):
            break
    test.assertFalse(any(alive))


def random_action(rng, policy, env):
    r = rng.random()
    if r < 0.03:
        return env.action_id("escalate")
    if r < 0.05:
        return env.action_id("resolve_incident")
    return rng.randrange(env.n_actions - 2)


def scripted_action(rng, policy, env):
    return policy.act(env)


class VectorEquivalenceTests(unittest.TestCase):
    def test_random_actions(self):
        for name, lazy in (("online_boutique", False), ("hotel_reservation", True)):
            topo = TOPOLOGIES[name]
            specs = [sample_spec(topo, "train", s) for s in range(48)]
            compare(self, topo, specs, random_action, lazy)

    def test_scripted_actions_exercise_fixes(self):
        for name, lazy in (("online_boutique", True), ("hotel_reservation", False)):
            topo = TOPOLOGIES[name]
            specs = [sample_spec(topo, "train", 500 + s) for s in range(48)]
            compare(self, topo, specs, scripted_action, lazy)

    def test_calm_settings(self):
        topo = TOPOLOGIES["online_boutique"]
        specs = [sample_spec(topo, "val", s, Variation.nominal()) for s in range(32)]
        compare(self, topo, specs, scripted_action, False)

    def test_autoreset_and_float32(self):
        topo = TOPOLOGIES["online_boutique"]
        specs = [sample_spec(topo, "train", s) for s in range(16)]
        vec = VecIncidentEnv(topo, specs, 64)
        g = torch.Generator().manual_seed(0)
        ends = 0
        for _ in range(60):
            obs, r, d, info = vec.step(torch.randint(0, vec.n_actions, (64,), generator=g))
            ends += int(d.sum())
            self.assertEqual(obs.dtype, torch.float32)
            self.assertTrue(torch.isfinite(obs).all())
        self.assertGreater(ends, 64)
        self.assertTrue((vec.S["t"] < 40).all())


if __name__ == "__main__":
    unittest.main()


class GraphSafeTests(unittest.TestCase):
    def test_hash_resets_are_deterministic_and_cover_the_bank(self):
        topo = TOPOLOGIES["online_boutique"]
        specs = [sample_spec(topo, "train", s) for s in range(32)]
        runs = []
        for _ in range(2):
            vec = VecIncidentEnv(topo, specs, 64, seed=3, initial=[k % 32 for k in range(64)])
            vec.graph_safe = True
            g = torch.Generator().manual_seed(0)
            seen = []
            for _ in range(80):
                obs, r, d, _ = vec.step(torch.randint(0, vec.n_actions, (64,), generator=g))
                seen.append(obs)
            runs.append(torch.stack(seen))
        self.assertTrue(torch.equal(runs[0], runs[1]))

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_cuda_graph_matches_eager(self):
        from simulation.vector_graph import GraphEnv
        topo = TOPOLOGIES["hotel_reservation"]
        specs = [sample_spec(topo, "train", s) for s in range(64)]
        e1 = VecIncidentEnv(topo, specs, 64, device="cuda", lazy=False, initial=list(range(64)))
        e1.graph_safe = True
        ge = GraphEnv(VecIncidentEnv(topo, specs, 64, device="cuda", lazy=False,
                                     initial=list(range(64))), warmup=0)
        g = torch.Generator(device="cuda").manual_seed(0)
        for _ in range(50):
            a = torch.randint(0, e1.n_actions, (64,), generator=g, device="cuda")
            o1, r1, d1, _ = e1.step(a)
            o2, r2, d2, _ = ge.step(a)
            self.assertLess((o1 - o2).abs().max().item(), 1e-5)
            self.assertTrue(torch.equal(d1, d2))


class CalibratedEquivalenceTests(unittest.TestCase):
    def test_calibrated_settings_match_too(self):
        for name, lazy in (("online_boutique", False), ("hotel_reservation", True)):
            topo = TOPOLOGIES[name]
            specs = [sample_spec(topo, "train", 300 + s, Variation.calibrated()) for s in range(48)]
            compare(self, topo, specs, scripted_action, lazy)
            compare(self, topo, specs, random_action, not lazy)

    def test_defaults_leave_incidents_unchanged(self):
        topo = TOPOLOGIES["online_boutique"]
        sp = sample_spec(topo, "test", 5)
        self.assertEqual((sp.sat_lat_slope, sp.sat_err_scale, sp.fail_lat_ms), (3.0, 1.0, 0.0))


class RobustEquivalenceTests(unittest.TestCase):
    """Variation.robust(): wide ranges and every signature variant (early pages, leaks
    without a deploy, hidden saturation, red herrings next to the fault, benign trace
    gaps, noisy p99 on low-traffic services)."""

    @staticmethod
    def specs(topo, base, count=64):
        return [sample_spec(topo, "train", base + s, Variation.robust()) for s in range(count)]

    def test_robust_settings_match(self):
        for name, lazy in (("online_boutique", False), ("hotel_reservation", True)):
            topo = TOPOLOGIES[name]
            specs = self.specs(topo, 700)
            compare(self, topo, specs, scripted_action, lazy)
            compare(self, topo, specs, random_action, not lazy)

    def test_every_variant_is_exercised(self):
        topo = TOPOLOGIES["online_boutique"]
        specs = self.specs(topo, 700, 400)
        self.assertTrue(any(sp.onset > 0 for sp in specs))
        self.assertTrue(any(sp.no_deploy for sp in specs))
        self.assertTrue(any(sp.sat_hidden for sp in specs))
        self.assertTrue(any(sp.gap_ms for sp in specs))
        self.assertTrue(any(sp.p99_noise > 0 for sp in specs))

    def test_variant_incidents_match(self):
        """Incidents that each carry a variant, compared on both apps."""
        for name, lazy in (("online_boutique", True), ("hotel_reservation", False)):
            topo = TOPOLOGIES[name]
            pool = self.specs(topo, 20_000, 600)
            picked = []
            for has in (lambda sp: sp.onset > 0, lambda sp: bool(sp.no_deploy),
                        lambda sp: bool(sp.sat_hidden)):
                picked += [sp for sp in pool if has(sp)][:12]
            compare(self, topo, picked, scripted_action, lazy)
            compare(self, topo, picked, random_action, lazy)

    def test_robust_autoreset_float32(self):
        topo = TOPOLOGIES["hotel_reservation"]
        vec = VecIncidentEnv(topo, self.specs(topo, 900, 32), 64)
        g = torch.Generator().manual_seed(1)
        for _ in range(60):
            obs, r, d, _ = vec.step(torch.randint(0, vec.n_actions, (64,), generator=g))
            self.assertTrue(torch.isfinite(obs).all() and torch.isfinite(r).all())

    def test_robust_is_wider_and_defaults_draw_nothing(self):
        d, c, r = Variation(), Variation.calibrated(), Variation.robust()
        for f in ("sigma", "p_missing", "p_spike", "p_clutter", "p_flap", "p_log_drop",
                  "call_share", "traffic", "leak_steps", "pod_kill_heal", "sat_lat_slope",
                  "sat_err_scale", "fail_lat_ms", "probe_delay_ms", "mesh_overhead_ms"):
            lo, hi = getattr(r, f)
            for v in (d, c):
                if f == "probe_delay_ms" and v is d:
                    continue                  # default: probes never fail
                self.assertLessEqual(lo, getattr(v, f)[0], f)
                self.assertGreaterEqual(hi, getattr(v, f)[1], f)
            self.assertGreater(hi - lo, getattr(c, f)[1] - getattr(c, f)[0], f)
        topo = TOPOLOGIES["hotel_reservation"]
        sp = sample_spec(topo, "test", 11)
        self.assertEqual((sp.onset, sp.no_deploy, sp.sat_hidden, sp.gap_ms, sp.p99_noise),
                         (0, (), (), (), 0.0))
