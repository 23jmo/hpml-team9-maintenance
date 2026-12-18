import random
import unittest

from simulation.faults import FAULTS, NETWORK, ScenarioConfig, sample_scenario, split_of
from simulation.policies import ScriptedTriage, run_episode
from simulation.reference import ERROR, OK, SLOW, IncidentEnv, SimConfig, make_env
from simulation.topologies import HOTEL_RESERVATION, ONLINE_BOUTIQUE, TOPOLOGIES

BOUTIQUE = ONLINE_BOUTIQUE


class TopologyTests(unittest.TestCase):
    def test_boutique_matches_manifest(self):
        t = BOUTIQUE
        self.assertEqual(t.n, 11)
        callees = lambda s: {t.nodes[j] for j in t.callees(t.index(s))}
        self.assertEqual(callees("frontend"), {
            "productcatalogservice", "currencyservice", "cartservice",
            "recommendationservice", "shippingservice", "checkoutservice", "adservice"})
        self.assertEqual(callees("checkoutservice"), {
            "productcatalogservice", "shippingservice", "paymentservice",
            "emailservice", "currencyservice", "cartservice"})
        self.assertEqual(callees("recommendationservice"), {"productcatalogservice"})
        self.assertEqual(callees("cartservice"), {"redis-cart"})

    def test_every_node_reachable_from_entry(self):
        for t in TOPOLOGIES.values():
            reached = set(t.upstream(t.index(t.entry)))  # entry itself
            stack = [t.index(t.entry)]
            while stack:
                for j in t.callees(stack.pop()):
                    if j not in reached:
                        reached.add(j)
                        stack.append(j)
            self.assertEqual(len(reached), t.n, t.name)

    def test_callee_order(self):
        for t in TOPOLOGIES.values():
            pos = {i: k for k, i in enumerate(t.callee_order())}
            for a, b in t.calls:
                self.assertLess(pos[t.index(b)], pos[t.index(a)])


class SymptomTests(unittest.TestCase):
    def test_symptoms_spread_upstream_only(self):
        env = IncidentEnv(BOUTIQUE, {"redis-cart": "network_loss"})
        serve = env.serving()
        sick = {BOUTIQUE.nodes[i] for i, s in enumerate(serve) if s != OK}
        self.assertEqual(sick, {"redis-cart", "cartservice", "checkoutservice", "frontend"})

    def test_error_beats_slow(self):
        env = IncidentEnv(BOUTIQUE, {"redis-cart": "cpu_saturation",
                                     "paymentservice": "pod_failure"})
        serve = env.serving()
        self.assertEqual(serve[BOUTIQUE.index("cartservice")], SLOW)
        self.assertEqual(serve[BOUTIQUE.index("checkoutservice")], ERROR)

    def test_inspection_reveals_each_fault(self):
        expected = {
            "pod_failure": ("inspect_status", "not_ready"),
            "config_error": ("inspect_config", "drift"),
            "cpu_saturation": ("inspect_metrics", "cpu=high"),
            "memory_saturation": ("inspect_metrics", "memory=high"),
            "io_saturation": ("inspect_metrics", "io=high"),
            "network_delay": ("inspect_network", "delay"),
            "network_loss": ("inspect_network", "loss"),
        }
        for fault, (tool, text) in expected.items():
            env = IncidentEnv(BOUTIQUE, {"currencyservice": fault})
            _, _, _, info = env.step(env.action_id(tool, "currencyservice"))
            self.assertIn(text, info["result"], fault)


class DynamicsTests(unittest.TestCase):
    def test_correct_fix_resolves(self):
        fixes = {"pod_failure": "restart", "config_error": "restore_config",
                 "cpu_saturation": "scale_up", "memory_saturation": "scale_up",
                 "io_saturation": "scale_up"}
        for fault, tool in fixes.items():
            env = IncidentEnv(BOUTIQUE, {"emailservice": fault})
            _, _, done, info = env.step(env.action_id(tool, "emailservice"))
            self.assertFalse(info["wasted"])
            self.assertFalse(done)               # takes effect after the delay
            _, _, done, info = env.step(env.WAIT)
            self.assertTrue(done and info["success"], fault)

    def test_wrong_fix_is_wasted(self):
        env = IncidentEnv(BOUTIQUE, {"emailservice": "config_error"})
        _, r, _, info = env.step(env.action_id("scale_up", "emailservice"))
        self.assertTrue(info["wasted"])
        self.assertLess(r, -SimConfig().reward.step)

    def test_restarting_healthy_pod_causes_downtime(self):
        env = IncidentEnv(BOUTIQUE, {"emailservice": "config_error"})
        healthy = env.healthy_count()
        _, r, _, info = env.step(env.action_id("restart", "currencyservice"))
        self.assertTrue(info["wasted"])
        self.assertLess(env.healthy_count(), healthy)
        env.step(env.WAIT)
        self.assertEqual(env.healthy_count(), healthy)

    def test_write_forgets_upstream_readings(self):
        env = IncidentEnv(BOUTIQUE, {"redis-cart": "pod_failure"})
        for node in ("frontend", "cartservice", "adservice"):
            env.step(env.action_id("inspect_metrics", node))
        env.step(env.action_id("restart", "redis-cart"))
        self.assertEqual(env.known_metrics[BOUTIQUE.index("frontend")][0], 0)
        self.assertEqual(env.known_metrics[BOUTIQUE.index("cartservice")][0], 0)
        self.assertNotEqual(env.known_metrics[BOUTIQUE.index("adservice")][0], 0)

    def test_escalation_ends_episode(self):
        cfg = SimConfig()
        env = IncidentEnv(BOUTIQUE, {"emailservice": "network_loss"}, cfg, seed=3)
        _, r, done, info = env.step(env.ESCALATE)
        self.assertTrue(done and info["escalated"])
        self.assertEqual(info["llm_seconds"], cfg.llm.seconds)

    def test_time_limit(self):
        env = IncidentEnv(BOUTIQUE, {"emailservice": "network_loss"}, SimConfig(max_steps=3))
        for _ in range(3):
            _, r, done, info = env.step(env.WAIT)
        self.assertTrue(done)
        self.assertFalse(info["success"])

    def test_observation_size(self):
        for t in TOPOLOGIES.values():
            env = IncidentEnv(t, {t.nodes[-1]: "pod_failure"})
            self.assertEqual(env.encode().shape, (1 + t.n * 26,))
            self.assertEqual(env.n_actions, 7 * t.n + 2)


class ScenarioTests(unittest.TestCase):
    def test_splits_are_deterministic_and_disjoint(self):
        cfg = ScenarioConfig()
        rng = random.Random(0)
        seen = {}
        for split in ("train", "val", "test"):
            for _ in range(200):
                f = sample_scenario(BOUTIQUE.nodes, split, rng, cfg)
                self.assertEqual(split_of(f, cfg), split)
                seen.setdefault(repr(sorted(f.items())), set()).add(split)
        self.assertTrue(all(len(s) == 1 for s in seen.values()))

    def test_same_seed_same_episode(self):
        a = run_episode(make_env(HOTEL_RESERVATION, "train", 7), ScriptedTriage())
        b = run_episode(make_env(HOTEL_RESERVATION, "train", 7), ScriptedTriage())
        self.assertEqual(a, b)


class ScriptedBaselineTests(unittest.TestCase):
    def test_fixes_every_single_fault_it_has_a_tool_for(self):
        for t in TOPOLOGIES.values():
            for node in t.nodes:
                for fault in FAULTS:
                    env = IncidentEnv(t, {node: fault})
                    out = run_episode(env, ScriptedTriage())
                    label = f"{t.name}/{node}/{fault}"
                    if fault in NETWORK:
                        self.assertTrue(out["escalated"], label)
                        self.assertEqual(env.history[-1][0], "escalate", label)
                    else:
                        self.assertTrue(out["success"] and not out["escalated"], label)

    def test_multi_fault_incidents(self):
        for t in TOPOLOGIES.values():
            for seed in range(200):
                env = make_env(t, "train", seed)
                fixable = not any(f in NETWORK for f in env.faults.values())
                out = run_episode(env, ScriptedTriage())
                if fixable:
                    self.assertTrue(out["success"] and not out["escalated"],
                                    f"{t.name} seed {seed}: {env.initial_faults}")


if __name__ == "__main__":
    unittest.main()
