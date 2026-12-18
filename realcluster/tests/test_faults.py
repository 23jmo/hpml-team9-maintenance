"""Fault injectors on a fake cluster: the manifests and commands they produce, that the
fault follows (or does not follow) new pods the way the simulator's remedy needs, and
that every clear() is idempotent. Also the backend's write availability and change log."""
import json
import time
import unittest
from datetime import datetime, timedelta, timezone

from realcluster.backend import KubernetesBackend
from realcluster.faults import (FORCE_CLEAN, SUPPORTED, UNMATCHED, Injector, can_inject)
from simulation import model as M
from simulation.faults import FAULTS
from simulation.topologies import TOPOLOGIES


def ts(minutes_ago):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def pod(name, h, phase="Running", deleting=False):
    meta = {"name": name, "labels": {"pod-template-hash": h}}
    if deleting:
        meta["deletionTimestamp"] = ts(0)
    return {"metadata": meta, "status": {"phase": phase, "containerStatuses": [
        {"ready": True, "restartCount": 0, "state": {"running": {}}}]}}


class FakeCluster:
    """A tiny stateful stand-in for kubectl: pods per service (with ReplicaSet hashes),
    Deployments, Services, and a log of everything applied, deleted and run."""
    ns = "boutique"

    def __init__(self, replicas=2):
        self.applied, self.deleted, self.calls = [], [], []
        self.fail_delete = set()               # chaos names whose delete hangs
        self.hashes, self.pod_list, self.deps, self.svcs, self.gen = {}, {}, {}, {}, {}
        for svc in TOPOLOGIES["online_boutique"].nodes:
            self.hashes[svc] = "aaa"
            self.gen[svc] = 0
            self.pod_list[svc] = [pod(f"{svc}-aaa-{k}", "aaa") for k in range(replicas)]
            self.deps[svc] = {"metadata": {"annotations": {}}, "spec": {
                "replicas": replicas, "selector": {"matchLabels": {"app": svc}},
                "strategy": {"type": "RollingUpdate"},
                "template": {"metadata": {"labels": {"app": svc}},
                             "spec": {"containers": [{"name": "server", "image": f"{svc}:v1"}]}}},
                "status": {"conditions": []}}
            self.svcs[svc] = {"metadata": {"managedFields": []},
                              "spec": {"ports": [{"port": 7000, "targetPort": 7000}],
                                       "selector": {"app": svc}}}

    # ----- cluster events the tests trigger -----------------------------------------
    def scale_out(self, svc):
        h = self.hashes[svc]
        self.pod_list[svc].append(pod(f"{svc}-{h}-{len(self.pod_list[svc])}", h))
        self.deps[svc]["spec"]["replicas"] += 1

    def restart(self, svc):
        self.gen[svc] += 1
        h = self.hashes[svc] = f"r{self.gen[svc]}"
        old = [pod(p["metadata"]["name"], p["metadata"]["labels"]["pod-template-hash"], deleting=True)
               for p in self.pod_list[svc]]
        self.pod_list[svc] = old + [pod(f"{svc}-{h}-{k}", h) for k in range(len(old))] + \
            [pod(f"{svc}-{h}-starting", h, phase="Pending")]

    # ----- kubectl interface --------------------------------------------------------
    def pods(self, app):
        return [json.loads(json.dumps(p)) for p in self.pod_list[app]]

    def deployment(self, app):
        return json.loads(json.dumps(self.deps[app]))

    def replicasets(self, app):
        return [{"metadata": {"annotations": {"deployment.kubernetes.io/revision": "1"},
                              "labels": {"pod-template-hash": self.hashes[app]},
                              "creationTimestamp": ts(500)},
                 "spec": {"replicas": 1, "template": self.deps[app]["spec"]["template"]}}]

    def json(self, *args, namespaced=True):
        if args[:2] == ("get", "service") and len(args) > 2:
            return json.loads(json.dumps(self.svcs[args[2]]))
        raise RuntimeError(f"not found: {args}")

    def run(self, *args, stdin=None, namespaced=True):
        self.calls.append(args)
        if args[:2] == ("patch", "service"):
            patch = json.loads(args[-1])
            self.svcs[args[2]]["spec"]["selector"].update(patch["spec"]["selector"])
        elif args[:2] == ("patch", "deployment"):
            self.deps[args[2]]["spec"]["template"]["spec"]["patched"] = args[-1]
        elif args[:2] == ("replace", "-f"):
            m = json.loads(stdin)
            self.deps[m["metadata"]["name"]]["spec"] = json.loads(json.dumps(m["spec"]))
        return ""

    def apply(self, manifest):
        self.applied.append(json.loads(manifest))

    def delete(self, manifest):
        m = json.loads(manifest)
        if m["metadata"]["name"] in self.fail_delete:
            raise RuntimeError("timed out waiting for the condition")
        self.deleted.append(m)


def chaos_pods(m):
    return m["spec"]["selector"]["pods"]["boutique"]


class PodFailureTests(unittest.TestCase):
    def test_follows_the_current_replicaset_only(self):
        k = FakeCluster()
        inj = Injector(k, follow_interval=None)
        inj.inject("pod_failure", "currencyservice")
        self.assertEqual(len(k.applied), 1)
        m = k.applied[0]
        self.assertEqual((m["kind"], m["spec"]["action"]), ("PodChaos", "pod-failure"))
        self.assertNotIn("labelSelectors", m["spec"]["selector"])    # no re-selection by Chaos Mesh
        self.assertEqual(chaos_pods(m), ["currencyservice-aaa-0", "currencyservice-aaa-1"])
        # Scale-out: a new pod of the same ReplicaSet is broken too (scale does not fix it).
        k.scale_out("currencyservice")
        inj.sync()
        self.assertEqual(chaos_pods(k.applied[1]), ["currencyservice-aaa-2"])
        self.assertNotEqual(k.applied[0]["metadata"]["name"], k.applied[1]["metadata"]["name"])
        # Restart: a new ReplicaSet, whose pods are left alone (restart fixes it).
        k.restart("currencyservice")
        inj.sync()
        self.assertEqual(len(k.applied), 2)
        inj.clear()
        self.assertEqual(sorted(m["metadata"]["name"] for m in k.deleted),
                         sorted(m["metadata"]["name"] for m in k.applied))
        inj.clear()                                         # idempotent
        inj.sync()                                          # and nothing follows any more
        self.assertEqual((len(k.applied), len(k.deleted)), (2, 2))

    def test_clear_forces_out_a_hanging_finalizer(self):
        k = FakeCluster()
        inj = Injector(k, follow_interval=None)
        inj.inject("pod_failure", "cartservice")
        name = k.applied[0]["metadata"]["name"]
        k.fail_delete.add(name)
        inj.clear()
        self.assertIn(("annotate", "podchaos", name, f"{FORCE_CLEAN}=forced", "--overwrite"), k.calls)
        self.assertIn(("delete", "podchaos", name, "--ignore-not-found", "--wait=false"), k.calls)

    def test_background_follower(self):
        k = FakeCluster()
        inj = Injector(k, follow_interval=0.01)
        inj.inject("pod_failure", "currencyservice")
        k.scale_out("currencyservice")
        for _ in range(200):
            if len(k.applied) == 2:
                break
            time.sleep(0.01)
        self.assertEqual(chaos_pods(k.applied[1]), ["currencyservice-aaa-2"])
        inj.clear()
        k.scale_out("currencyservice")
        time.sleep(0.05)
        self.assertEqual(len(k.applied), 2)                 # the thread stopped


class NetworkTests(unittest.TestCase):
    def test_follows_every_new_pod_of_the_service(self):
        for fault, action in (("network_delay", "delay"), ("network_loss", "loss")):
            k = FakeCluster()
            inj = Injector(k, follow_interval=None)
            inj.inject(fault, "cartservice", severity=0.7)
            m = k.applied[0]
            self.assertEqual((m["kind"], m["spec"]["action"]), ("NetworkChaos", action))
            if action == "delay":
                self.assertEqual(m["spec"]["delay"]["latency"], "1095ms")
            else:
                self.assertEqual(m["spec"]["loss"]["loss"], "72")
            # Restart: the new pods get it too (a restart does not fix a network fault),
            # but not the ones still starting or being deleted.
            k.restart("cartservice")
            inj.sync()
            self.assertEqual(chaos_pods(k.applied[1]), ["cartservice-r1-0", "cartservice-r1-1"])
            k.scale_out("cartservice")
            inj.sync()
            self.assertEqual(chaos_pods(k.applied[2]), ["cartservice-r1-5"])
            inj.clear()
            self.assertEqual(len(k.deleted), 3)
            inj.clear()
            self.assertEqual(len(k.deleted), 3)


class SaturationTests(unittest.TestCase):
    def test_load_is_sized_like_the_simulators_demand(self):
        k = FakeCluster(replicas=2)
        inj = Injector(k, follow_interval=None, load_qps_per_replica={"currencyservice": 400})
        inj.inject("cpu_saturation", "currencyservice", severity=0.7)
        (m,) = k.applied
        self.assertEqual((m["kind"], m["metadata"]["name"]), ("Deployment", "sim-load-currencyservice"))
        tmpl = m["spec"]["template"]
        self.assertNotIn("app", tmpl["metadata"]["labels"])    # not one of the service's pods
        args = tmpl["spec"]["containers"][0]["args"]
        qps = int(args[args.index("-qps") + 1])
        self.assertEqual(qps, round(M.sat_demand(0.7) * 2 * 400))
        self.assertGreater(qps, 2 * 400)                     # more than the replicas can serve
        self.assertEqual(args[-1], "currencyservice:7000")
        self.assertIn("-grpc", args)
        inj.clear()
        inj.clear()
        self.assertEqual([d["metadata"]["name"] for d in k.deleted], ["sim-load-currencyservice"])

    def test_default_capacity_and_stores(self):
        k = FakeCluster(replicas=1)
        inj = Injector(k, follow_interval=None)
        inj.inject("cpu_saturation", "productcatalogservice", severity=1.0)
        args = k.applied[0]["spec"]["template"]["spec"]["containers"][0]["args"]
        self.assertEqual(int(args[args.index("-qps") + 1]), round(2.0 * 500))
        inj.clear()
        with self.assertRaises(NotImplementedError):
            inj.inject("cpu_saturation", "redis-cart")
        self.assertFalse(can_inject("online_boutique", "cpu_saturation", "redis-cart"))


class ConfigTests(unittest.TestCase):
    def test_selector_change_and_restore(self):
        k = FakeCluster()
        inj = Injector(k, follow_interval=None)
        inj.inject("config_error", "productcatalogservice")
        self.assertEqual(k.svcs["productcatalogservice"]["spec"]["selector"],
                         {"app": "productcatalogservice-v2"})       # no endpoints
        self.assertEqual(k.calls[0][:4], ("patch", "service", "productcatalogservice", "--type=merge"))
        inj.clear()
        self.assertEqual(k.svcs["productcatalogservice"]["spec"]["selector"],
                         {"app": "productcatalogservice"})
        n = len(k.calls)
        inj.clear()
        self.assertEqual(len(k.calls), n)


class DeployTests(unittest.TestCase):
    def test_clear_restores_the_saved_spec_even_after_a_rollback(self):
        for fault in ("bad_image", "memory_leak"):
            k = FakeCluster()
            saved = json.loads(json.dumps(k.deps["paymentservice"]["spec"]))
            inj = Injector(k, follow_interval=None)
            inj.inject(fault, "paymentservice")
            patch = json.loads(k.calls[0][-1])
            if fault == "bad_image":
                self.assertEqual(patch["spec"]["template"]["spec"]["containers"][0]["command"],
                                 ["/nonexistent"])
            else:
                self.assertEqual(patch["spec"]["template"]["spec"]["containers"][0]["name"], "leaky")
            k.deps["paymentservice"]["spec"] = json.loads(json.dumps(saved))   # the agent rolled back
            inj.clear()
            self.assertEqual(k.calls[-1][:2], ("replace", "-f"))
            self.assertEqual(k.deps["paymentservice"]["spec"], saved)
            n = len(k.calls)
            inj.clear()
            self.assertEqual(len(k.calls), n)


class CatalogTests(unittest.TestCase):
    def test_supported_and_unmatched(self):
        for topo in SUPPORTED:
            self.assertFalse(set(SUPPORTED[topo]) & set(UNMATCHED))
            self.assertTrue(set(SUPPORTED[topo]) <= set(FAULTS))
        self.assertEqual(set(SUPPORTED["hotel_reservation"]) | set(UNMATCHED), set(FAULTS))
        self.assertFalse(can_inject("online_boutique", "memory_saturation", "cartservice"))
        self.assertTrue(can_inject("online_boutique", "memory_saturation", "cartservice",
                                   matched_only=False))

    def test_every_fault_injects_and_clears_twice(self):
        for topo in ("online_boutique", "hotel_reservation"):
            nodes = TOPOLOGIES[topo].nodes
            for fault in FAULTS:
                targets = [s for s in nodes if can_inject(topo, fault, s, matched_only=False)]
                if not targets:
                    continue
                svc = next((s for s in targets if s in ("currencyservice", "mongodb-user")),
                           targets[0])
                k = FakeCluster()
                if svc not in k.pod_list:                    # Hotel Reservation names
                    k.pod_list[svc] = [pod(f"{svc}-aaa-0", "aaa")]
                    k.hashes[svc] = "aaa"
                    k.deps[svc] = k.deps["currencyservice"]
                    k.svcs[svc] = k.svcs["currencyservice"]
                inj = Injector(k, {svc: {"inject": ["x"], "clear": ["y"]}}, follow_interval=None)
                inj.inject(fault, svc)
                inj.clear()
                done = (len(k.calls), len(k.deleted))
                inj.clear()
                self.assertEqual((len(k.calls), len(k.deleted)), done, (topo, fault))

    def test_clear_runs_every_undo_even_if_one_fails(self):
        k = FakeCluster()
        inj = Injector(k, follow_interval=None)
        inj.inject("pod_kill", "cartservice")
        inj.active.append(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        with self.assertRaises(RuntimeError):
            inj.clear()
        self.assertEqual(len(k.deleted), 1)
        self.assertEqual(inj.active, [])


class Prom:
    def scalar(self, q):
        return 0.001 if "classification" in q else 100.0


class BackendWriteTests(unittest.TestCase):
    """Rollback and revert_config are available when the simulator would allow them."""

    def backend(self, k):
        b = KubernetesBackend("online_boutique", "boutique", kubectl=k, prom=Prom(),
                              allow_writes=True, sample_metrics=False)
        b.snapshot()
        return b

    def test_rollback_needs_a_recent_deploy_and_works_once(self):
        k = FakeCluster()
        b = self.backend(k)
        self.assertEqual(b.call("rollback", "currencyservice")["status"], "rejected")
        # A deploy 3 minutes ago: a second ReplicaSet.
        old = k.replicasets("currencyservice")[0]
        new = {"metadata": {"annotations": {"deployment.kubernetes.io/revision": "2"},
                            "labels": {"pod-template-hash": "bbb"}, "creationTimestamp": ts(3)},
               "spec": {"replicas": 1, "template": {"spec": {"containers": [{"image": "c:v2"}]}}}}
        k.replicasets = lambda app: [old, new] if app == "currencyservice" else [old]
        self.assertEqual(b.call("rollback", "currencyservice")["status"], "accepted")
        self.assertIn(("rollout", "undo", "deployment/currencyservice"), k.calls)
        self.assertEqual(b.call("rollback", "currencyservice")["status"], "rejected")
        # Older than the incident: not this incident's deploy.
        b.agent_changes = []
        b.changes_since = time.time() - 60
        self.assertEqual(b.call("rollback", "currencyservice")["status"], "rejected")

    def test_agent_restart_is_not_a_deploy(self):
        k = FakeCluster()
        b = self.backend(k)
        self.assertEqual(b.call("restart", "currencyservice")["status"], "accepted")
        old = k.replicasets("currencyservice")[0]
        new = {"metadata": {"annotations": {"deployment.kubernetes.io/revision": "2"},
                            "creationTimestamp": ts(0.1)},
               "spec": {"template": {"spec": {"containers": [{"image": "c:v1"}]}}}}
        k.replicasets = lambda app: [old, new] if app == "currencyservice" else [old]
        rows = b.call("get_recent_changes")["changes"]
        self.assertEqual([(r["service"], r["kind"], r["by"]) for r in rows],
                         [("currencyservice", "restart", "you")])
        self.assertEqual(b.call("rollback", "currencyservice")["status"], "rejected")

    def test_revert_config_needs_a_recent_config_change(self):
        k = FakeCluster()
        b = self.backend(k)
        self.assertEqual(b.call("revert_config", "productcatalogservice")["status"], "rejected")
        self.assertEqual(b.call("revert_config", "redis-cart")["status"], "accepted")   # a store
        k.svcs["productcatalogservice"]["metadata"]["managedFields"] = [
            {"operation": "Update", "time": ts(2)}]
        self.assertEqual(b.call("revert_config", "productcatalogservice")["status"], "accepted")
        # The revert itself updates the Service: it is listed as the agent's, and the
        # original change stays in the log (as in the simulator).
        k.svcs["productcatalogservice"]["metadata"]["managedFields"].append(
            {"operation": "Update", "time": ts(0)})
        rows = [(r["kind"], r["by"]) for r in b.call("get_recent_changes")["changes"]
                if r["service"] == "productcatalogservice"]
        self.assertEqual(sorted(rows), [("config", "platform-team"), ("revert_config", "you")])
        self.assertEqual(b.call("revert_config", "productcatalogservice")["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
