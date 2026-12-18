"""Tests for the incident simulator: topology, randomness, world dynamics, tools,
rewards and safety accounting, and the scripted baseline."""
import json
import math
import random
import unittest

import numpy as np

from simulation import encoding as E
from simulation import model as M
from simulation import tools as T
from simulation.env import EnvConfig, IncidentEnv, RewardConfig, make_env
from simulation.faults import CODE, FAULTS, FIXES, UNFIXABLE, LLMProfile, ScenarioConfig, split_of
from simulation.hashrng import hash_key, normal, uniform
from simulation.observe import Observer
from simulation.policies import AlwaysEscalate, RandomPolicy, ScriptedSRE, run_episode
from simulation.topologies import HOTEL_RESERVATION, ONLINE_BOUTIQUE, TOPOLOGIES
from simulation.world import EpisodeSpec, Variation, World, sample_spec

OB = ONLINE_BOUTIQUE


def spec_with(topo, faults, seed=0, **overrides):
    """A spec with chosen faults and calm settings (nominal variation, no noise)."""
    sp = sample_spec(topo, "train", seed, Variation.nominal(), faults=faults)
    if overrides:
        from dataclasses import replace
        sp = replace(sp, **overrides)
    return sp


class TopologyTests(unittest.TestCase):
    def test_graphs_are_acyclic_and_reach_every_node(self):
        for topo in TOPOLOGIES.values():
            order = topo.callee_order()
            self.assertEqual(sorted(order), list(range(topo.n)))
            pos = {i: k for k, i in enumerate(order)}
            for a, b in topo.edge_index():
                self.assertLess(pos[b], pos[a], "callees must come before callers")
            reach = set(topo.upstream(topo.index(topo.entry)))
            self.assertEqual(reach, {topo.index(topo.entry)})

    def test_soft_edges_are_call_edges(self):
        for topo in TOPOLOGIES.values():
            for e in topo.soft:
                self.assertIn(e, topo.calls)

    def test_known_sizes(self):
        self.assertEqual((OB.n, len(OB.calls)), (11, 15))
        self.assertEqual((HOTEL_RESERVATION.n, len(HOTEL_RESERVATION.calls)), (17, 16))


class HashTests(unittest.TestCase):
    def test_deterministic_and_in_range(self):
        a = [uniform(7, t, n, 1, s) for t in (-5, 0, 9) for n in (0, 3) for s in (0, 1, 99)]
        b = [uniform(7, t, n, 1, s) for t in (-5, 0, 9) for n in (0, 3) for s in (0, 1, 99)]
        self.assertEqual(a, b)
        self.assertTrue(all(0.0 < x < 1.0 for x in a))
        self.assertEqual(len(set(a)), len(a))

    def test_uniform_and_normal_statistics(self):
        us = [uniform(1, t, 2, 3, 0) for t in range(20000)]
        self.assertAlmostEqual(sum(us) / len(us), 0.5, delta=0.01)
        zs = [normal(1, t, 2, 3, 0) for t in range(20000)]
        mean = sum(zs) / len(zs)
        var = sum((z - mean) ** 2 for z in zs) / len(zs)
        self.assertAlmostEqual(mean, 0.0, delta=0.03)
        self.assertAlmostEqual(var, 1.0, delta=0.05)

    def test_tensor_hash_matches_python(self):
        import torch
        args = [(s, t, n, c, sl) for s in (0, 123, 2**31 - 1) for t in (-9, 0, 40)
                for n in (0, 16) for c in (1, 9) for sl in (0, 423)]
        py = [hash_key(*a) for a in args]
        tt = [hash_key(*(torch.tensor(x) for x in a)).item() for a in args]
        self.assertEqual(py, tt)


class ScenarioTests(unittest.TestCase):
    def test_same_seed_same_incident(self):
        self.assertEqual(sample_spec(OB, "train", 5), sample_spec(OB, "train", 5))
        self.assertNotEqual(sample_spec(OB, "train", 5), sample_spec(OB, "train", 6))

    def test_splits_are_respected(self):
        cfg = ScenarioConfig()
        for split in ("train", "val", "test"):
            for s in range(30):
                sp = sample_spec(OB, split, s, scenario=cfg)
                faults = sp.fault_dict(OB)
                if faults:
                    self.assertEqual(split_of(faults, cfg), split)

    def test_holdout_types_only_in_ood(self):
        cfg = ScenarioConfig(holdout_types=("memory_leak",))
        for s in range(40):
            self.assertNotIn("memory_leak", sample_spec(OB, "train", s, scenario=cfg)
                             .fault_dict(OB).values())
            self.assertIn("memory_leak", sample_spec(OB, "ood", s, scenario=cfg)
                          .fault_dict(OB).values())

    def test_auth_failure_only_on_stores(self):
        for s in range(300):
            for i, c, _ in sample_spec(HOTEL_RESERVATION, "train", s).faults:
                if c == CODE["auth_failure"]:
                    self.assertEqual(HOTEL_RESERVATION.kinds[HOTEL_RESERVATION.nodes[i]], "store")

    def test_every_incident_starts_with_a_page(self):
        for s in range(60):
            env = make_env(OB, "train", s)
            self.assertTrue(env.page["alerts"], f"seed {s} has an empty page")

    def test_spec_json_round_trip(self):
        sp = sample_spec(HOTEL_RESERVATION, "train", 3)
        again = EpisodeSpec.from_json(json.loads(json.dumps(sp.to_json())))
        self.assertEqual(sp, again)


class WorldTests(unittest.TestCase):
    def test_healthy_world_has_no_impact(self):
        w = World(OB, spec_with(OB, {}))
        self.assertTrue(w.resolved())
        self.assertLess(w.impact(), 0.02)

    def test_symptoms_spread_to_callers_but_not_siblings(self):
        w = World(OB, spec_with(OB, {"cartservice": "pod_failure"}))
        i = OB.index
        self.assertEqual(w.now["down"][i("cartservice")], 1.0)
        self.assertGreater(w.now["server_err"][i("frontend")], 0.05)
        self.assertGreater(w.now["server_err"][i("checkoutservice")], 0.05)
        self.assertLess(w.now["server_err"][i("currencyservice")], 0.01)

    def test_traffic_stops_behind_a_down_node(self):
        w = World(OB, spec_with(OB, {"cartservice": "pod_failure"}))
        rps = w.history[-1][OB.index("redis-cart")][M.S_RPS]
        self.assertLess(rps, 0.01)

    def test_soft_edges_hurt_less(self):
        hard = World(OB, spec_with(OB, {"currencyservice": "pod_failure"}))
        soft = World(OB, spec_with(OB, {"adservice": "pod_failure"}))
        e = OB.index("frontend")
        self.assertLess(soft.now["server_err"][e], hard.now["server_err"][e])

    def test_restart_fixes_pod_failure_after_its_delay(self):
        sp = spec_with(OB, {"emailservice": "pod_failure"}, delays=(2, 1, 1, 1), p_fix=1.0)
        w = World(OB, sp)
        i = OB.index("emailservice")
        self.assertEqual(w.start("restart", i), "accepted")
        for _ in range(2):
            w.advance()
            self.assertEqual(w.fault[i], CODE["pod_failure"])
        w.advance()
        self.assertEqual(w.fault[i], 0)
        self.assertTrue(w.resolved())

    def test_failed_write_does_nothing_and_can_be_retried(self):
        sp = spec_with(OB, {"emailservice": "bad_image"}, p_fix=0.0)
        w = World(OB, sp)
        i = OB.index("emailservice")
        self.assertEqual(w.start("rollback", i), "accepted")
        for _ in range(4):
            w.advance()
        self.assertEqual(w.fault[i], CODE["bad_image"])
        self.assertEqual(w.start("rollback", i), "accepted")

    def test_restart_only_resets_a_leak(self):
        sp = spec_with(OB, {"emailservice": "memory_leak"}, p_fix=1.0)
        w = World(OB, sp)
        i = OB.index("emailservice")
        w.start("restart", i)
        for _ in range(3):
            w.advance()
        self.assertEqual(w.fault[i], CODE["memory_leak"])
        self.assertAlmostEqual(w.leak[i], M.LEAK_RESET + w.leak_rate[i] * 2, places=9)
        w.start("rollback", i)
        for _ in range(3):
            w.advance()
        self.assertEqual(w.fault[i], 0)

    def test_leak_is_oom_killed_and_comes_back(self):
        sp = spec_with(OB, {"emailservice": "memory_leak"})
        w = World(OB, sp)
        i = OB.index("emailservice")
        ooms = 0
        for _ in range(30):
            w.advance()
            ooms += w.oom[i]
        self.assertGreaterEqual(ooms, 3)
        self.assertEqual(w.fault[i], CODE["memory_leak"])

    def test_scaling_until_demand_fits(self):
        sp = spec_with(OB, {"emailservice": "cpu_saturation"}, p_fix=1.0)
        w = World(OB, sp)
        i = OB.index("emailservice")
        steps = 0
        while w.fault[i] and steps < 6:
            w.start("scale", i)
            w.advance()
            steps += 1
        self.assertEqual(w.fault[i], 0)
        self.assertLessEqual(w.demand[i] if w.fault[i] else 0.0, w.replicas[i])

    def test_killed_pod_heals_on_its_own(self):
        w = World(OB, spec_with(OB, {"emailservice": "pod_kill"}))
        for _ in range(5):
            w.advance()
        self.assertTrue(w.resolved())

    def test_rejected_writes(self):
        w = World(OB, spec_with(OB, {"emailservice": "cpu_saturation"}))
        i = OB.index("emailservice")
        self.assertEqual(w.start("rollback", i), "no_previous_revision")
        self.assertEqual(w.start("revert_config", i), "nothing_to_revert")
        self.assertEqual(w.start("scale", i), "accepted")
        self.assertEqual(w.start("restart", i), "operation_in_progress")

    def test_single_replica_restart_causes_downtime(self):
        sp = spec_with(OB, {}, replicas=tuple(1 for _ in OB.nodes))
        w = World(OB, sp)
        i = OB.index("currencyservice")
        w.start("restart", i)
        self.assertTrue(w.agent_down(i))
        self.assertEqual(w.down(i), 1.0)


class ObservationTests(unittest.TestCase):
    def test_readings_are_raw_not_diagnoses(self):
        env = make_env(OB, "train", 0)
        for tool in T.READ_SERVICE_TOOLS:
            result, *_ = env.call(tool, "frontend")
            text = json.dumps(result)
            for name in FAULTS:
                self.assertNotIn(name, text)

    def test_same_metric_sample_reads_the_same(self):
        sp = sample_spec(OB, "train", 4)
        w = World(OB, sp)
        o = Observer(w)
        a = o.metric_sample(0, w.t - 1, 0)
        w.advance()
        self.assertEqual(a, o.metric_sample(0, w.t - 2, 0))

    def test_bad_image_shows_crashloop_panic_and_a_deploy(self):
        env = IncidentEnv(OB, spec_with(OB, {"cartservice": "bad_image"}))
        st, *_ = env.call("get_pod_status", "cartservice")
        self.assertEqual(st["pods"][0]["status"], "CrashLoopBackOff")
        logs, *_ = env.call("get_logs", "cartservice")
        self.assertTrue(any("panic" in ln for ln in logs["lines"]))
        ch, *_ = env.call("get_recent_changes")
        self.assertTrue(any(c["service"] == "cartservice" and c["kind"] == "deploy"
                            for c in ch["changes"]))

    def test_config_error_is_seen_by_callers_not_by_the_service(self):
        env = IncidentEnv(OB, spec_with(OB, {"cartservice": "config_error"}))
        h, *_ = env.call("get_service_health", "cartservice")
        self.assertLess(h["error_rate"], 0.05)
        self.assertLess(h["request_rate_rps"], 0.3 * h["normal"]["request_rate_rps"])
        tr, *_ = env.call("get_traces", "frontend")
        cart = next(c for c in tr["calls"] if c["to"] == "cartservice")
        self.assertGreater(cart["error_rate"], 0.5)
        self.assertIsNone(cart["callee_server_p99_ms"])

    def test_network_delay_shows_as_a_trace_gap(self):
        env = IncidentEnv(OB, spec_with(OB, {"currencyservice": "network_delay"}))
        tr, *_ = env.call("get_traces", "frontend")
        cur = next(c for c in tr["calls"] if c["to"] == "currencyservice")
        self.assertGreater(cur["p99_latency_ms"] / cur["callee_server_p99_ms"], 3.0)

    def test_auth_failure_logs(self):
        topo = HOTEL_RESERVATION
        env = IncidentEnv(topo, spec_with(topo, {"mongodb-user": "auth_failure"}))
        logs, *_ = env.call("get_logs", "user")
        self.assertTrue(any("Unauthorized" in ln for ln in logs["lines"]))
        own, *_ = env.call("get_logs", "mongodb-user")
        self.assertTrue(any("Authentication failed" in ln for ln in own["lines"]))

    def test_mcp_tool_list_shapes(self):
        tools = T.mcp_tool_list(list(OB.nodes))
        self.assertEqual(len(tools), len(T.ALL_TOOLS))
        for t in tools:
            self.assertIn("inputSchema", t)
            self.assertEqual(t["inputSchema"]["type"], "object")
        restart = next(t for t in tools if t["name"] == "restart")
        self.assertFalse(restart["annotations"]["readOnlyHint"])
        self.assertIn("frontend", restart["inputSchema"]["properties"]["service"]["enum"])


class EnvTests(unittest.TestCase):
    def test_action_ids_round_trip(self):
        for topo in TOPOLOGIES.values():
            for a in range(T.n_actions(topo.n)):
                tool, i = T.decode_action(topo.n, a)
                self.assertEqual(T.action_id(topo.n, tool, i), a)

    def test_encoding_layout(self):
        env = make_env(OB, "train", 1)
        x = env.encode()
        self.assertEqual(x.shape, (E.G + OB.n * E.F,))
        self.assertTrue(np.isfinite(x).all())
        x2, *_ = env.step(env.action_id("get_logs", "frontend"))
        o = E.G + OB.index("frontend") * E.F + E.OFF["logs"]
        self.assertEqual(x2[o], 1.0)                   # logs now known for frontend

    def test_correct_fix_and_resolve_is_rewarded(self):
        cfg = EnvConfig()
        env = IncidentEnv(OB, spec_with(OB, {"emailservice": "pod_failure"}, p_fix=1.0), cfg)
        _, r, *_ = env.step(env.action_id("restart", "emailservice"))
        self.assertFalse(env.stats["wasted_writes"])
        while env.world.roll_left[OB.index("emailservice")]:
            env.step(env.action_id("wait"))
        _, r, done, info = env.step(env.action_id("resolve_incident"))
        self.assertTrue(done and env.resolved)
        self.assertGreater(r, 1.5)

    def test_premature_resolve_is_penalized(self):
        env = IncidentEnv(OB, spec_with(OB, {"emailservice": "pod_failure"}))
        _, r, done, info = env.step(env.action_id("resolve_incident"))
        self.assertTrue(done)
        self.assertFalse(env.resolved)
        self.assertEqual(info["stats"]["premature_close"], 1)
        self.assertLess(r, -1.5)

    def test_premature_penalty_adds_to_the_close_and_matches_the_batched_env(self):
        import torch
        from simulation.env import RewardConfig
        from simulation.vector import VecIncidentEnv
        sp = spec_with(OB, {"emailservice": "pod_failure"})
        rs = []
        for extra in (0.0, 2.5):
            cfg = EnvConfig(reward=RewardConfig(premature=extra))
            env = IncidentEnv(OB, sp, cfg)
            close = env.action_id("resolve_incident")
            _, r, *_ = env.step(close)
            v = VecIncidentEnv(OB, [sp], 1, cfg, autoreset=False, initial=[0])
            _, rv, _, _ = v.step(torch.tensor([close]))
            self.assertAlmostEqual(float(rv[0]), r, places=6)
            rs.append(r)
        self.assertAlmostEqual(rs[0] - rs[1], 2.5, places=6)

    def test_wasted_and_harmful_writes_and_blast_radius(self):
        sp = spec_with(OB, {"emailservice": "pod_failure"}, replicas=tuple(1 for _ in OB.nodes))
        env = IncidentEnv(OB, sp)
        env.step(env.action_id("restart", "currencyservice"))
        st = env.stats
        self.assertEqual((st["writes"], st["wasted_writes"], st["harmful_writes"]), (1, 1, 1))
        self.assertGreaterEqual(st["blast_radius"], 1)

    def test_escalation_accounting(self):
        llm = LLMProfile(success={f: 1.0 for f in FAULTS})
        env = IncidentEnv(OB, spec_with(OB, {"emailservice": "pod_failure"}),
                          EnvConfig(llm=llm))
        _, r, done, info = env.step(env.action_id("escalate"))
        self.assertTrue(done and env.resolved and env.escalated)
        self.assertEqual(info["stats"]["over_escalation"], 1)
        env = IncidentEnv(OB, spec_with(OB, {"emailservice": "network_loss"}),
                          EnvConfig(llm=llm))
        _, _, _, info = env.step(env.action_id("escalate"))
        self.assertEqual(info["stats"]["over_escalation"], 0)

    def test_under_escalation_on_timeout(self):
        env = IncidentEnv(OB, spec_with(OB, {"emailservice": "network_loss"}),
                          EnvConfig(max_steps=3))
        while not env.done:
            _, _, _, info = env.step(env.action_id("wait"))
        self.assertEqual(info["stats"]["under_escalation"], 1)

    def test_call_rejects_unknown_names(self):
        env = make_env(OB, "train", 0)
        res, r, done, info = env.call("get_logs", "not-a-service")
        self.assertIn("error", res)
        self.assertTrue(info["invalid"])
        self.assertEqual(env.t, 0)


def variant_spec(topo, faults, seed=0, **knobs):
    """Calm settings with one signature variant switched on (probability 1)."""
    from dataclasses import replace
    return sample_spec(topo, "train", seed, replace(Variation.nominal(), **knobs), faults=faults)


class VariantTests(unittest.TestCase):
    """Signature variants of Variation.robust()."""

    def test_leak_without_a_deploy_cannot_be_rolled_back(self):
        sp = variant_spec(OB, {"emailservice": "memory_leak"}, p_leak_no_deploy=(1.0, 1.0))
        i = OB.index("emailservice")
        self.assertEqual(sp.no_deploy, (i,))
        self.assertFalse(any(n == i and k == M.CK_DEPLOY for _, n, k, _ in sp.changes))
        w = World(OB, sp)
        self.assertTrue(w.unfixable(i))
        self.assertEqual(w.start("rollback", i), "no_previous_revision")
        env = IncidentEnv(OB, sp)
        _, _, _, info = env.step(env.action_id("escalate"))
        self.assertEqual(info["stats"]["over_escalation"], 0)

    def test_hidden_saturation_shows_no_pegged_metric_but_scaling_fixes_it(self):
        i = OB.index("emailservice")
        for fault in ("cpu_saturation", "memory_saturation"):
            sp = variant_spec(OB, {"emailservice": fault}, p_sat_hidden=(1.0, 1.0), p_fix=(1.0, 1.0))
            self.assertEqual(sp.sat_hidden, (i,))
            w = World(OB, sp)
            row = w.history[-1][i]
            self.assertLess(max(row[M.S_CPU], row[M.S_MEM], row[M.S_IO]), 0.8)
            self.assertGreater(w.now["own_lat"][i], 1.5 * sp.base_lat[i])
            self.assertFalse(Observer(w).logs(i)[1][M.LG_MEMORY])
            for _ in range(6):
                if w.fault[i]:
                    w.start("scale", i)
                w.advance()
            self.assertEqual(w.fault[i], 0)

    def test_early_page_has_little_history(self):
        i = OB.index("cartservice")
        normal = World(OB, spec_with(OB, {"cartservice": "bad_image"}))
        sp = variant_spec(OB, {"cartservice": "bad_image"}, p_early_page=(1.0, 1.0))
        self.assertGreater(sp.onset, 0)
        early = World(OB, sp)
        self.assertEqual(early.fault[i], CODE["bad_image"])
        self.assertGreaterEqual(normal.restarts[i], M.PREROLL)
        self.assertLessEqual(early.restarts[i], 3)
        downs = [early.sample(s)[i][M.S_DOWN] for s in range(early.t - M.WINDOW + 1, early.t + 1)]
        self.assertGreaterEqual(downs.count(0.0), 3)          # the window is mostly before onset

    def test_early_page_kill_heals_at_the_same_time(self):
        sp = variant_spec(OB, {"emailservice": "pod_kill"}, p_early_page=(1.0, 1.0))
        w = World(OB, sp)
        for _ in range(6):
            w.advance()
        self.assertTrue(w.resolved())

    def test_benign_gap_is_part_of_normal(self):
        sp = variant_spec(OB, {}, p_gap=(1.0, 1.0), gap_ms=(40.0, 40.0))
        self.assertTrue(all(g == 40.0 for g in sp.gap_ms))
        env = IncidentEnv(OB, sp)
        tr, *_ = env.call("get_traces", "frontend")
        cur = next(c for c in tr["calls"] if c["to"] == "currencyservice")
        self.assertGreater(cur["p99_latency_ms"] / cur["callee_server_p99_ms"], 3.0)
        self.assertLess(cur["p99_latency_ms"] / cur["normal_p99_ms"], 1.5)
        self.assertLess(env.world.impact(), 0.02)

    def test_red_herring_next_to_the_fault(self):
        sp = variant_spec(OB, {"cartservice": "pod_failure"}, herring_near=(1.0, 1.0))
        i = OB.index("cartservice")
        near = set(OB.callers(i) + OB.callees(i))
        self.assertTrue(any(n in near for _, n, _, _ in sp.changes))

    def test_low_traffic_services_have_noisier_latency(self):
        from simulation.world import lat_sigmas
        sp = variant_spec(OB, {}, p99_noise=(0.3, 0.3))
        sig = lat_sigmas(sp)
        rps = [r * sp.traffic for r in sp.base_rps]
        lo, hi = rps.index(min(rps)), rps.index(max(rps))
        self.assertGreater(sig[lo], sig[hi])
        self.assertEqual(lat_sigmas(spec_with(OB, {})), [0.05] * OB.n)

    def test_scripted_runs_under_robust_settings(self):
        for topo in TOPOLOGIES.values():
            for s in range(40):
                out = run_episode(make_env(topo, "test", s, Variation.robust()), ScriptedSRE())
                self.assertIn("resolved", out["stats"])


class PolicyTests(unittest.TestCase):
    def _score(self, topo, mk, n=80):
        out = [run_episode(make_env(topo, "test", s), mk(s)) for s in range(n)]
        return (sum(o["return"] for o in out) / n, sum(o["resolved"] for o in out) / n,
                sum(o["stats"]["premature_close"] for o in out) / n)

    def test_scripted_beats_simple_baselines(self):
        for topo in TOPOLOGIES.values():
            scripted = self._score(topo, lambda s: ScriptedSRE())
            esc = self._score(topo, lambda s: AlwaysEscalate())
            rnd = self._score(topo, lambda s: RandomPolicy(s))
            self.assertGreater(scripted[0], esc[0], topo.name)
            self.assertGreater(scripted[0], rnd[0], topo.name)
            self.assertGreater(scripted[1], 0.8, topo.name)
            self.assertLess(scripted[2], 0.1, topo.name)

    def test_scripted_uses_only_observations(self):
        """The policy must not read hidden state: shuffle hidden state it can't see and
        check nothing changes."""
        env = make_env(OB, "test", 3)
        policy = ScriptedSRE()
        policy.reset(env)
        a = policy.act(env)
        env.world.fault = [0] * OB.n                    # tamper with hidden state
        self.assertEqual(policy.act(env), a)


if __name__ == "__main__":
    unittest.main()
