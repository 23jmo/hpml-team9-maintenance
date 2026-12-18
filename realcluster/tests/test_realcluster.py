"""Real-cluster code, tested without a cluster: fake kubectl / Prometheus, and the
simulator behind the same JSON interface."""
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from realcluster.backend import KubernetesBackend
from realcluster.calibrate import compare, fit, load, signatures
from realcluster.faults import SUPPORTED, Injector
from realcluster.record import record_sim
from realcluster.runner import BackendEnv, run_policy
from simulation.env import make_env
from simulation.policies import ScriptedSRE, run_episode
from simulation.topologies import TOPOLOGIES
from sre_mcp.server import SimBackend
from training.policy import GraphPolicy


def ts(minutes_ago):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeKubectl:
    ns = "boutique"

    def __init__(self):
        self.calls, self.applied, self.deleted = [], [], []

    def pods(self, app):
        if app == "cartservice":
            return [{"metadata": {"name": "cart-1"}, "status": {"phase": "Running", "containerStatuses": [
                {"ready": False, "restartCount": 7, "state": {"waiting": {"reason": "CrashLoopBackOff"}},
                 "lastState": {"terminated": {"reason": "Error"}}}]}}]
        if app == "emailservice":
            return [{"metadata": {"name": "email-1"}, "status": {"phase": "Running", "containerStatuses": [
                {"ready": True, "restartCount": 3, "state": {"running": {}},
                 "lastState": {"terminated": {"reason": "OOMKilled", "finishedAt": ts(30)}}}]}}]
        return [{"metadata": {"name": f"{app}-1"}, "status": {"phase": "Running", "containerStatuses": [
            {"ready": True, "restartCount": 0, "state": {"running": {}}}]}}]

    def deployment(self, app):
        return {"spec": {"replicas": 1, "template": {"spec": {"containers": [
            {"name": "server", "resources": {"limits": {"cpu": "200m", "memory": "128Mi"}}}]}}},
                "status": {"updatedReplicas": 1, "conditions": []}}

    def replicasets(self, app):
        if app != "cartservice":
            return [{"metadata": {"annotations": {"deployment.kubernetes.io/revision": "1"},
                                  "creationTimestamp": ts(500)},
                     "spec": {"template": {"spec": {"containers": [{"image": f"{app}:v1"}]}}}}]
        return [{"metadata": {"annotations": {"deployment.kubernetes.io/revision": str(r)},
                              "creationTimestamp": ts(age)},
                 "spec": {"template": {"spec": {"containers": [{"image": f"cart:v{r}"}]}}}}
                for r, age in ((1, 500), (2, 12))]

    def logs(self, app, since="5m", tail=400):
        if app == "frontend":
            return ("2026-12-17T10:00:00Z ERROR failed to call cartservice: rpc error: code = Unavailable "
                    "desc = connection refused\n" * 5 + "INFO request served in 3ms\n")
        return "INFO ok\n"

    def top(self, app):
        return [(f"{app}-1", 50, 64)]

    def json(self, *args, namespaced=True):
        if args[:2] == ("get", "service") and len(args) > 2:
            fields = [{"operation": "Update", "time": ts(5)}] if args[2] == "productcatalogservice" else []
            return {"metadata": {"managedFields": fields},
                    "spec": {"ports": [{"port": 3550, "targetPort": 3550}],
                             "selector": {"app": args[2]}}}
        if args[:2] == ("get", "configmap"):
            raise RuntimeError("not found")
        raise RuntimeError(args)

    def run(self, *args, stdin=None, namespaced=True):
        self.calls.append(args)
        return ""

    def apply(self, manifest):
        self.applied.append(json.loads(manifest))

    def delete(self, manifest):
        self.deleted.append(json.loads(manifest))


class FakeProm:
    def scalar(self, q):
        if "parent_name=" in q:
            return None                                  # route-level metrics absent
        if "cartservice" in q and 'direction="inbound"' in q:
            return None                                  # cart is down: no samples
        if 'dst_deployment="cartservice"' in q:
            return 0.9 if "classification" in q else 4.0
        if "classification" in q:
            return 0.001
        if "histogram_quantile" in q:
            return 20.0
        return 100.0


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.k = FakeKubectl()
        self.b = KubernetesBackend("online_boutique", "boutique", kubectl=self.k, prom=FakeProm(),
                                   sample_metrics=False)

    def test_pod_status_maps_kubernetes_states(self):
        st = self.b.call("get_pod_status", "cartservice")
        self.assertEqual(st["pods"][0]["status"], "CrashLoopBackOff")
        self.assertEqual(st["ready"], 0)
        st = self.b.call("get_pod_status", "emailservice")
        self.assertEqual(st["pods"][0]["last_termination"], "OOMKilled")

    def test_health_and_traces(self):
        self.assertEqual(self.b.call("get_service_health", "cartservice")["reason"], "scrape target down")
        h = self.b.call("get_service_health", "currencyservice")
        self.assertAlmostEqual(h["error_rate"], 0.001)
        tr = self.b.call("get_traces", "frontend")
        cart = next(c for c in tr["calls"] if c["to"] == "cartservice")
        self.assertAlmostEqual(cart["error_rate"], 0.9)

    def test_logs_are_deduplicated_and_errors_first(self):
        logs = self.b.call("get_logs", "frontend")
        self.assertIn("(x5)", logs["lines"][0])
        self.assertIn("connection refused", logs["lines"][0])

    def test_injected_deploy_found_by_revision_even_with_a_reused_replicaset(self):
        """A second bad_image reuses the broken ReplicaSet (old creation time, no new one):
        the revision still rises, so the deploy is listed and its rollback accepted."""
        import time as _t
        revs = {svc: 7 for svc in self.b.topo.nodes}
        k = self.k
        k.deployment = lambda app: {"metadata": {"annotations": {
            "deployment.kubernetes.io/revision": str(revs[app])}},
            "spec": {"replicas": 1}, "status": {"conditions": [
                {"type": "Progressing", "reason": "FoundNewReplicaSet", "lastUpdateTime": ts(2)}]}}
        k.replicasets = lambda app: [
            {"metadata": {"annotations": {}, "creationTimestamp": ts(500)},
             "spec": {"template": {"spec": {"containers": [{"image": f"{app}:v1"}]}}}}] * 2
        self.b.allow_writes = True
        before = self.b.revisions()
        self.b.changes_since = _t.time() - 5
        revs["paymentservice"] = 8                    # the injection's rollout
        self.b.mark_injected_deploys(before, _t.time())
        deploys = [r for r in self.b.changes()["changes"] if r["kind"] == "deploy"]
        self.assertEqual([r["service"] for r in deploys], ["paymentservice"])
        self.assertEqual(self.b.write("rollback", "paymentservice")["status"], "accepted")
        self.assertEqual(self.b.write("rollback", "cartservice")["status"], "rejected")
        self.b.injected_deploys = None

    def test_changes_from_replicasets_and_managed_fields(self):
        ch = self.b.call("get_recent_changes")["changes"]
        kinds = {(c["service"], c["kind"]) for c in ch}
        self.assertIn(("cartservice", "deploy"), kinds)
        self.assertIn(("productcatalogservice", "config"), kinds)

    def test_alerts_follow_the_simulator_rules(self):
        names = {(a["service"], a["alert"]) for a in self.b.call("list_alerts")["alerts"]}
        self.assertIn(("cartservice", "TargetDown"), names)
        self.assertIn(("cartservice", "PodCrashLooping"), names)
        self.assertNotIn(("emailservice", "PodCrashLooping"), names)    # OOM 30 minutes ago

    def test_writes_are_blocked_unless_allowed(self):
        res = self.b.call("restart", "cartservice")
        self.assertEqual(res["status"], "rejected")
        self.assertEqual(self.k.calls, [])
        self.b.allow_writes = True
        self.assertEqual(self.b.call("rollback", "cartservice")["status"], "accepted")
        self.assertIn(("rollout", "undo", "deployment/cartservice"), self.k.calls)

    def test_metrics_use_limits(self):
        m = self.b.call("get_metrics", "currencyservice")
        self.assertAlmostEqual(m["cpu_utilization_pct"][-1], 25.0)
        self.assertAlmostEqual(m["memory_utilization_pct"][-1], 50.0)
        self.assertIsNone(m["io_utilization_pct"][-1])


class InjectorTests(unittest.TestCase):
    def test_chaos_manifests_and_clear(self):
        k = FakeKubectl()
        inj = Injector(k, follow_interval=None)
        for fault in ("pod_failure", "cpu_saturation", "network_delay", "network_loss"):
            inj.inject(fault, "currencyservice")
        kinds = [m["kind"] for m in k.applied]
        self.assertEqual(kinds, ["PodChaos", "Deployment", "NetworkChaos", "NetworkChaos"])
        # Pods named explicitly: Chaos Mesh never re-selects on its own.
        self.assertEqual(k.applied[0]["spec"]["selector"], {"pods": {"boutique": ["currencyservice-1"]}})
        inj.clear()
        self.assertEqual(len(k.deleted), 4)

    def test_deploy_faults_are_undone_by_rollout_undo(self):
        k = FakeKubectl()
        inj = Injector(k)
        inj.inject("bad_image", "currencyservice")
        inj.clear()
        self.assertEqual(k.calls[-1][:2], ("replace", "-f"))      # the saved spec, not an undo

    def test_every_supported_fault_has_an_injector(self):
        k = FakeKubectl()
        for topo, faults in SUPPORTED.items():
            for f in faults:
                inj = Injector(k, {"mongodb-user": {"inject": ["x"], "clear": ["y"]}},
                               follow_interval=None)
                target = "mongodb-user" if f in ("auth_failure", "io_saturation") else "currencyservice"
                inj.inject(f, target)
                inj.clear()


class BackendEnvTests(unittest.TestCase):
    def test_scripted_policy_through_json_matches_direct_play(self):
        topo = TOPOLOGIES["online_boutique"]
        for seed in range(8):
            ref = make_env(topo, "test", seed)
            direct = run_episode(ref, ScriptedSRE())
            backend = SimBackend("online_boutique", "test", seed)
            env = BackendEnv(backend, "online_boutique", verify=lambda: backend.env.world.resolved())
            res = run_policy(env, ScriptedSRE())
            # Same decisions, step for step, from JSON alone.
            self.assertEqual(res["actions"], [name for name, _ in ref.history], seed)
            self.assertEqual(res["steps"], direct["steps"], seed)
            self.assertEqual(res["escalated"], direct["escalated"], seed)
            if not direct["escalated"]:       # escalation hands off; the tier above decides
                self.assertEqual(res["resolved"], direct["resolved"], seed)

    def test_rl_policy_runs_on_json_observations(self):
        backend = SimBackend("online_boutique", "test", 1)
        env = BackendEnv(backend, "online_boutique", max_steps=10,
                         verify=lambda: backend.env.world.resolved())
        np.testing.assert_allclose(env.encode(), backend.env.encode(), atol=3e-3)
        res = run_policy(env, GraphPolicy(hidden=16, rounds=1))
        self.assertLessEqual(res["steps"], 10)


class CalibrationTests(unittest.TestCase):
    def test_record_fit_and_compare_on_the_simulator(self):
        plan = [("pod_failure", "cartservice"), ("network_delay", "currencyservice"),
                ("config_error", "productcatalogservice"), ("bad_image", "paymentservice")]
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            record_sim("online_boutique", plan, 6, 5, a, seed=0)
            record_sim("online_boutique", plan, 6, 5, b, seed=50)
            cal = fit(load(a), "online_boutique")
            self.assertIn("sigma", cal["variation"])
            sig = signatures(load(a), "online_boutique")
            self.assertEqual(sig["bad_image:paymentservice"]["status"], "CrashLoopBackOff")
            self.assertTrue(sig["bad_image:paymentservice"]["change_points_at_target"])
            self.assertGreater(sig["network_delay:currencyservice"]["trace_gap"], 3.0)
            same = compare(load(a), load(a), "online_boutique")
            self.assertEqual(same["overall"], 1.0)
            other = compare(load(a), load(b), "online_boutique")
            self.assertEqual(other["pairs"], 4)
            self.assertGreater(other["overall"], 0.7)


if __name__ == "__main__":
    unittest.main()


class ShieldTests(unittest.TestCase):
    def test_repeated_writes_become_an_escalation(self):
        from realcluster.runner import Shield
        backend = SimBackend("online_boutique", "test", 2)
        env = BackendEnv(backend, "online_boutique", verify=lambda: backend.env.world.resolved())
        shield = Shield(max_repeats=2)
        a = env.action_id("rollback", "cartservice")
        self.assertEqual(shield.filter(env, a), a)
        self.assertEqual(shield.filter(env, a), a)
        self.assertEqual(shield.filter(env, a), env.action_id("escalate"))
        self.assertEqual(shield.blocked, 1)
        read = env.action_id("get_logs", "cartservice")
        for _ in range(5):
            self.assertEqual(shield.filter(env, read), read)      # reads are never blocked

    def test_verify_close_masks_resolve_while_users_are_hurt(self):
        import torch
        from realcluster.runner import Shield

        class Fake:
            def __init__(self, alerts, err):
                self.alerts, self.err = alerts, err

            def call(self, tool, service=None, summary=None):
                if tool == "list_alerts":
                    return {"alerts": [{"alert": a} for a in self.alerts]}
                return {"error_rate": self.err, "p99_latency_ms": 100.0,
                        "normal": {"p99_latency_ms": 90.0}}

        backend = SimBackend("online_boutique", "test", 2)
        env = BackendEnv(backend, "online_boutique", verify=lambda: True)
        close, read = env.action_id("resolve_incident"), env.action_id("list_alerts")
        logits = torch.full((env.n_actions,), -5.0)
        logits[close], logits[read] = 3.0, 1.0
        env.backend = Fake(["TargetDown"], 0.0)
        shield = Shield(verify_close=True)
        self.assertEqual(shield.filter(env, close, logits), read)   # next-best action
        self.assertEqual(shield.blocked_close, 1)
        env.backend = Fake([], 0.20)                                # users see errors
        self.assertEqual(shield.filter(env, close, logits), read)
        env.backend = Fake(["HighLatency"], 0.0)                    # only a soft alert
        self.assertEqual(shield.filter(env, close, logits), close)
        self.assertEqual(Shield().filter(env, close, logits), close)  # off by default
