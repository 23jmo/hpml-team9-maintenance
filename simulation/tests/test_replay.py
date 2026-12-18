"""Replay mode: recorded tool results in the reference and batched simulators."""
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from realcluster.record import record_sim
from simulation import model as M
from simulation import tools as T
from simulation.env import STAT_KEYS, IncidentEnv, make_env
from simulation.faults import CODE, FAULTS
from simulation.jsonenc import JsonEncoder
from simulation.policies import ScriptedSRE
from simulation.replay import (CALLER, HEALTHY, K_ENTRY, K_SERVICE, K_STORE, LEVELS, OTHER,
                               P_HEALTH, P_LOG_EDGE, P_LOGS, P_STATUS, P_TRACE_EDGE, PLACEHOLDER,
                               REC, TARGET, UPSTREAM, ObservationBank, Sample, load_rows)
from simulation.topologies import TOPOLOGIES
from simulation.vector_replay import ReplayVecEnv
from simulation.world import sample_spec

OB, HR = TOPOLOGIES["online_boutique"], TOPOLOGIES["hotel_reservation"]


def _find_real() -> Path:
    """recordings/real_all.jsonl in the repository (or a checkout above it), or $REPLAY_REAL."""
    if os.environ.get("REPLAY_REAL"):
        return Path(os.environ["REPLAY_REAL"])
    for d in Path(__file__).resolve().parents[2:]:
        if (d / "recordings" / "real_all.jsonl").exists():
            return d / "recordings" / "real_all.jsonl"
    return Path("recordings/real_all.jsonl")


REAL = _find_real()
_TMP = tempfile.TemporaryDirectory()
_CACHE = {}


def recording(name, plan, steps=4, healthy=2, recovery=2):
    """Simulator recording in the recorder's format (cached per test run)."""
    if name not in _CACHE:
        path = Path(_TMP.name) / f"{name}.jsonl"
        record_sim("online_boutique", plan, steps, healthy, path, recovery_steps=recovery)
        _CACHE[name] = load_rows(path)
    return _CACHE[name]


def small_rows():
    return recording("small", [("pod_failure", "cartservice"), ("network_delay", "redis-cart")])


def full_rows():
    """Every fault on a service and on a store, with recovery: every relation recorded."""
    return recording("full", [(f, t) for f in FAULTS for t in ("cartservice", "redis-cart")],
                     steps=5, healthy=3, recovery=3)


def foreign(result, topo) -> set:
    """Recorded (Online Boutique) service names in a JSON result that the simulated app does
    not have: there should be none after remapping."""
    text = json.dumps(result)
    return {x for x in OB.nodes if x in text and x not in topo.nodes}


class BankTests(unittest.TestCase):
    def test_pieces_are_filed_by_condition(self):
        bank = ObservationBank(small_rows())
        pf, nd = CODE["pod_failure"], CODE["network_delay"]
        cells = bank.cells
        # The broken service itself, once per fault step (2 buckets: steps 0-2 and 3).
        self.assertEqual(len(cells[(P_HEALTH, TARGET, pf, K_SERVICE, 0)]), 3)
        self.assertEqual(len(cells[(P_HEALTH, TARGET, pf, K_SERVICE, 1)]), 1)
        # Its callers: the entry (frontend) and checkoutservice.
        self.assertEqual(len(cells[(P_HEALTH, CALLER, pf, K_ENTRY, 0)]), 3)
        self.assertEqual(len(cells[(P_HEALTH, CALLER, pf, K_SERVICE, 0)]), 3)
        # A store fault: cartservice calls it, frontend and checkout reach it.
        self.assertEqual(len(cells[(P_HEALTH, TARGET, nd, K_STORE, 0)]), 3)
        self.assertEqual(len(cells[(P_HEALTH, UPSTREAM, nd, K_ENTRY, 0)]), 3)
        # Edge pieces into the broken service: one per caller and snapshot.
        self.assertEqual(sum(len(cells[(P_TRACE_EDGE, TARGET, pf, K_SERVICE, b)])
                             for b in range(2)), 2 * 4)
        # Recovery and the healthy phase.
        self.assertEqual(len(cells[(P_HEALTH, TARGET + REC, pf, K_SERVICE, 0)]), 2)
        self.assertEqual(len(cells[(P_HEALTH, HEALTHY, 0, K_SERVICE, 0)]), 2 * 9)
        self.assertEqual(sorted(bank.faults()), ["network_delay", "pod_failure"])

    def test_log_lines_are_split_by_callee(self):
        bank = ObservationBank(small_rows())
        edge_lines = 0
        for s in bank.samples[P_LOG_EDGE]:
            for line in s.payload["lines"]:
                self.assertIn(s.callee, line)
                edge_lines += 1
        self.assertGreater(edge_lines, 0)
        for s in bank.samples[P_LOGS]:
            i = OB.index(s.service)
            for line in s.payload.get("lines", []):
                for j in OB.callees(i):
                    self.assertNotIn(OB.nodes[j], line)

    def test_monitoring_hiccups_and_excluded_faults_are_dropped(self):
        rows = [dict(r) for r in small_rows()]
        rows.append({**rows[0], "tool": "get_service_health",
                     "result": {"error": "RuntimeError: kubectl timed out"}})
        bank = ObservationBank(rows, exclude_faults={"network_delay"})
        self.assertEqual(bank.skipped["monitoring hiccup"], 1)
        self.assertEqual(bank.faults(), ["pod_failure"])


class RemapTests(unittest.TestCase):
    def test_names_are_rewritten_by_role(self):
        bank = ObservationBank(small_rows())
        text = "[-> currencyservice] failed to call currencyservice from frontend; redis-cart ok"
        out = bank.remap({"lines": [text]}, {"frontend": "search", "currencyservice": "geo"})
        self.assertEqual(out["lines"][0], f"[-> geo] failed to call geo from search; {PLACEHOLDER} ok")

    def test_edge_pieces_land_on_the_simulated_edge(self):
        tb = ObservationBank(small_rows()).tables(HR)
        fe, search = HR.index("frontend"), HR.index("search")
        p = HR.callees(fe).index(search)
        for sid, s in enumerate(tb.bank.samples[P_TRACE_EDGE]):
            e = tb.render_edge(P_TRACE_EDGE, sid, fe, p)
            if e is not None:
                self.assertEqual(e["to"], "search")
                self.assertEqual(foreign(e, HR), set())
        for sid, s in enumerate(tb.bank.samples[P_LOG_EDGE]):
            for line in tb.render_edge(P_LOG_EDGE, sid, fe, p):
                self.assertIn("search", line)
                self.assertNotIn(s.callee, line)

    def test_pod_status_keeps_its_phase_on_the_simulated_replicas(self):
        bank = ObservationBank(small_rows())
        tb = bank.tables(HR)
        bank.samples[P_STATUS].append(Sample({"code": M.ST_CRASHLOOP, "frac": 0.0, "restarts": 7,
                                              "term": 2, "pod": "cartservice-5c8-x"},
                                             "x", 0, "cartservice"))
        sid = len(bank.samples[P_STATUS]) - 1
        geo = HR.index("geo")
        res = tb.render_node(P_STATUS, sid, geo, replicas=3)
        self.assertEqual((res["service"], res["replicas"], res["ready"]), ("geo", 3, 0))
        self.assertTrue(all(p["status"] == "CrashLoopBackOff" for p in res["pods"]))
        self.assertTrue(res["pods"][0]["name"].startswith("geo-"))
        enc = JsonEncoder(HR)
        enc.update("get_pod_status", "geo", res, 0)
        o = 2 + len(M.STATUS)
        from simulation import encoding as E
        row = enc.K[geo, E.OFF["status"]:]
        self.assertEqual(int(np.argmax(row[2:o])), M.ST_CRASHLOOP)
        self.assertAlmostEqual(row[o + 2], 3 / M.MAX_REPLICAS)


class FallbackTests(unittest.TestCase):
    def test_fallback_order(self):
        bank = ObservationBank(recording("pf", [("pod_failure", "cartservice")], recovery=0),
                               onset_edges=(10,))
        tb = bank.tables(HR)
        pf, loss = CODE["pod_failure"], CODE["network_loss"]

        def level(rel, f, kind, b=0, piece=P_HEALTH):
            return LEVELS[tb.lookup(piece, (rel, f, kind, b))[1]]
        self.assertEqual(level(TARGET, pf, K_SERVICE), "exact")
        self.assertEqual(level(TARGET, pf, K_SERVICE, b=1), "any_step")
        self.assertEqual(level(TARGET, pf, K_STORE), "other_kind")
        self.assertEqual(level(UPSTREAM, pf, K_ENTRY), "caller_for_upstream")
        self.assertEqual(level(OTHER, loss, K_SERVICE), "any_fault")
        self.assertEqual(level(OTHER + REC, loss, K_SERVICE), "healthy")
        self.assertEqual(level(TARGET, loss, K_SERVICE), "formula")
        self.assertEqual(level(CALLER, loss, K_ENTRY), "formula")
        self.assertEqual(level(HEALTHY, 0, K_STORE), "exact")
        self.assertGreater(tb.formula_share(), 0.0)
        self.assertEqual(ObservationBank(full_rows()).tables(HR).formula_share(), 0.0)


class ReferenceReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = ObservationBank(full_rows())

    def run_episode(self, topo, seed, replay, actions=None):
        env = make_env(topo, "train", seed, replay=replay)
        pol = ScriptedSRE()
        pol.reset(env)
        out = []
        k = 0
        while not env.done:
            a = actions[k] if actions else pol.act(env)
            k += 1
            obs, r, d, info = env.step(a)
            pol.observe(env, a, info["result"])
            out.append((a, obs, r, d, info["result"]))
        return env, out

    def test_same_seed_same_readings(self):
        for topo in (OB, HR):
            for seed in range(4):
                _, a = self.run_episode(topo, seed, self.bank)
                _, b = self.run_episode(topo, seed, self.bank)
                self.assertEqual([x[0] for x in a], [x[0] for x in b])
                for x, y in zip(a, b):
                    np.testing.assert_array_equal(x[1], y[1])
                    self.assertEqual(x[4], y[4])

    def test_replay_changes_what_the_agent_sees_not_what_happens(self):
        for topo in (OB, HR):
            for seed in range(6):
                env0, plain = self.run_episode(topo, seed, None)
                env1, rep = self.run_episode(topo, seed, self.bank, [x[0] for x in plain])
                self.assertEqual([x[2] for x in plain], [x[2] for x in rep])
                self.assertEqual(env0.stats, env1.stats)
            self.assertTrue(any(not np.array_equal(x[1], y[1]) for x, y in zip(plain, rep)))

    def test_replay_off_is_the_default(self):
        for seed in range(3):
            a = make_env(OB, "train", seed)
            b = IncidentEnv(OB, sample_spec(OB, "train", seed), replay=None)
            self.assertIsNone(a.replay)
            np.testing.assert_array_equal(a.encode(), b.encode())
            self.assertEqual(a.page, b.page)

    def test_encoding_is_what_json_says(self):
        """LLM path (call) and RL path agree: the encoding is the JSON results, encoded."""
        for topo in (OB, HR):
            for seed in range(3):
                env = make_env(topo, "train", seed, replay=self.bank)
                enc = JsonEncoder(topo, env.cfg.max_steps)
                enc.update("list_alerts", None, env.page, 0)
                rng = random.Random(seed)
                while not env.done:
                    tool, i = T.decode_action(env.n, rng.randrange(env.n_actions - 2))
                    svc = None if i is None else env.names[i]
                    t = env.t
                    res, _, _, _ = env.call(tool, service=svc)
                    enc.update(tool, svc, res, t)
                    np.testing.assert_array_equal(enc.encode(env.t), env.encode())
                    self.assertEqual(foreign(res, topo), set())

    def test_rollouts_and_recovery_conditions(self):
        topo = OB
        cart = topo.index("cartservice")
        env = IncidentEnv(topo, sample_spec(topo, "train", 3, faults={"cartservice": "pod_failure"}),
                          replay=self.bank)
        keys = env.replay.keys()
        self.assertEqual(keys[cart][:2], (TARGET, CODE["pod_failure"]))
        self.assertEqual(keys[topo.index("frontend")][:2], (CALLER, CODE["pod_failure"]))
        ad = topo.index("adservice")
        env.call("restart", service="adservice")           # harmless restart: looks like pod_kill
        self.assertEqual(env.replay.keys()[ad][:2], (TARGET, CODE["pod_kill"]))
        env.call("restart", service="cartservice")
        seen = []
        while not env.done and len(seen) < 12:
            seen.append(env.replay.keys()[cart][0])
            env.call("wait")
        if env.world.fault[cart] == 0:                     # the fix took (p_fix < 1 may fail)
            self.assertIn(TARGET + REC, seen)
            self.assertEqual(seen[-1], HEALTHY)

    def test_peek_does_not_change_knowledge(self):
        env = make_env(HR, "train", 1, replay=self.bank)
        before = env.encode()
        env.peek("get_logs", "frontend")
        np.testing.assert_array_equal(before, env.encode())


def compare(test, topo, specs, bank, atol, steps=45):
    ref = [IncidentEnv(topo, sp, replay=bank) for sp in specs]
    pols = [ScriptedSRE() for _ in ref]
    for p, e in zip(pols, ref):
        p.reset(e)
    vec = ReplayVecEnv(topo, specs, len(specs), bank, dtype=torch.float64, autoreset=False,
                       initial=list(range(len(specs))), lazy=len(specs) % 2 == 0)
    np.testing.assert_allclose(vec.encode().numpy(), np.stack([e.encode() for e in ref]), atol=atol)
    alive = [True] * len(ref)
    rng = random.Random(0)
    worst = 0.0
    for _ in range(steps):
        acts = []
        for b, (p, e) in enumerate(zip(pols, ref)):
            if not alive[b]:
                acts.append(T.action_id(topo.n, "wait"))
            elif b % 2:
                acts.append(p.act(e))
            else:
                r = rng.random()
                acts.append(e.action_id("escalate") if r < 0.03 else
                            e.action_id("resolve_incident") if r < 0.05 else
                            rng.randrange(e.n_actions - 2))
        ov, rv, dv, info = vec.step(torch.tensor(acts))
        for b, e in enumerate(ref):
            if not alive[b]:
                continue
            o, r, d, inf = e.step(acts[b])
            pols[b].observe(e, acts[b], inf["result"])
            worst = max(worst, float(np.abs(ov[b].numpy() - o).max()))
            np.testing.assert_allclose(ov[b].numpy(), o, atol=atol,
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
    return worst


class VectorReplayTests(unittest.TestCase):
    def test_matches_reference_exactly_with_full_coverage(self):
        bank = ObservationBank(full_rows())
        for topo, base in ((OB, 0), (HR, 100)):
            specs = [sample_spec(topo, "train", base + s) for s in range(32)]
            compare(self, topo, specs, bank, atol=1e-6)

    def test_matches_reference_with_formula_fallbacks(self):
        # Fallback pieces go through rounded JSON in the reference only (as in test_jsonenc).
        bank = ObservationBank(small_rows())
        for topo, base in ((OB, 200), (HR, 300)):
            specs = [sample_spec(topo, "train", base + s) for s in range(31)]
            compare(self, topo, specs, bank, atol=3e-3)

    def test_autoreset_float32_and_hash_resets(self):
        bank = ObservationBank(small_rows())
        specs = [sample_spec(HR, "train", s) for s in range(16)]
        runs = []
        for _ in range(2):
            vec = ReplayVecEnv(HR, specs, 48, bank, seed=5)
            vec.graph_safe = True
            g = torch.Generator().manual_seed(0)
            seen = []
            for _ in range(60):
                obs, r, d, info = vec.step(torch.randint(0, vec.n_actions, (48,), generator=g))
                self.assertEqual(obs.dtype, torch.float32)
                self.assertTrue(torch.isfinite(obs).all())
                seen.append(obs)
            runs.append(torch.stack(seen))
        self.assertTrue(torch.equal(runs[0], runs[1]))


@unittest.skipUnless(REAL.exists(), "real recordings not present")
class RealRecordingTests(unittest.TestCase):
    def test_real_bank_covers_the_recorded_faults(self):
        bank = ObservationBank.load(REAL)
        self.assertEqual(len(bank.faults()), 10)
        for topo in (OB, HR):
            tb = bank.tables(topo)
            self.assertLess(tb.formula_share(), 0.5)
            for seed in range(3):
                env = make_env(topo, "train", seed, replay=bank)
                pol = ScriptedSRE()
                pol.reset(env)
                while not env.done:
                    a = pol.act(env)
                    obs, _, _, info = env.step(a)
                    pol.observe(env, a, info["result"])
                    self.assertTrue(np.isfinite(obs).all())
                    self.assertEqual(foreign(info["result"], topo), set())


if __name__ == "__main__":
    unittest.main()


class RobustReplayTests(unittest.TestCase):
    """Replay mode combined with the robust preset (merged from two branches)."""

    def test_full_coverage_under_robust(self):
        from simulation.world import Variation
        bank = ObservationBank(full_rows())
        for topo, base in ((OB, 500), (HR, 600)):
            specs = [sample_spec(topo, "train", base + s, Variation.robust()) for s in range(32)]
            compare(self, topo, specs, bank, atol=1e-6)

    def test_formula_fallbacks_under_robust(self):
        from simulation.world import Variation
        bank = ObservationBank(small_rows())
        for topo, base in ((OB, 700), (HR, 800)):
            specs = [sample_spec(topo, "train", base + s, Variation.robust()) for s in range(31)]
            compare(self, topo, specs, bank, atol=3e-3)
