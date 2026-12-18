"""The fault-validation runbook, without a cluster: its procedure on the simulator (which
defines the expected outcome), its symptom watcher, and its cluster harness on fakes."""
import json
import tempfile
import unittest
from pathlib import Path

from realcluster import validate_faults as V
from realcluster.faults import SUPPORTED
from simulation.faults import FAULTS


class ExpectationTests(unittest.TestCase):
    def test_expected_outcomes_follow_the_simulator(self):
        self.assertTrue(V.expected_recovery("pod_failure", "restart"))
        self.assertFalse(V.expected_recovery("pod_failure", "scale"))
        self.assertTrue(V.expected_recovery("cpu_saturation", "scale"))
        self.assertFalse(V.expected_recovery("cpu_saturation", "restart"))
        self.assertFalse(any(V.expected_recovery("network_delay", r) for r in V.REMEDIES))
        self.assertTrue(all(V.expected_recovery("pod_kill", r) for r in V.REMEDIES))
        self.assertEqual(V.expected_write("pod_failure", "rollback", "service"), "rejected")
        self.assertEqual(V.expected_write("bad_image", "rollback", "service"), "accepted")
        self.assertEqual(V.expected_write("network_loss", "revert_config", "service"), "rejected")
        self.assertEqual(V.expected_write("auth_failure", "revert_config", "store"), "accepted")
        self.assertEqual(V.expected_change("memory_leak"), "deploy")
        self.assertEqual(V.expected_change("config_error"), "config")
        self.assertIsNone(V.expected_change("network_delay"))

    def test_default_plan_avoids_the_entry(self):
        plan = dict(V.default_plan("online_boutique"))
        self.assertEqual(set(plan), set(SUPPORTED["online_boutique"]))
        self.assertNotIn("frontend", plan.values())
        plan = dict(V.default_plan("hotel_reservation", FAULTS))
        self.assertNotIn("frontend", plan.values())
        self.assertTrue(plan["auth_failure"].startswith("mongodb-"))


class SimulatorDryRunTests(unittest.TestCase):
    def test_every_fault_and_remedy_matches_on_the_simulator(self):
        """The procedure applied to the simulator itself reproduces its rules: every
        (fault, remedy) outcome, every write rejection and every change-log entry."""
        for topo, faults in (("online_boutique", [f for f in FAULTS
                                                  if f not in ("auth_failure", "io_saturation")]),
                             ("hotel_reservation", list(FAULTS))):
            for seed in (0, 1000):
                rep = V.run_plan(V.SimHarness(topo, seed=seed), topo, V.default_plan(topo, faults),
                                 V.REMEDIES, log=lambda *a: None)
                s = rep["summary"]
                bad = [(r["fault"], r["remedy"], r["outcome"]) for r in rep["trials"]
                       if r["match"] is not True]
                self.assertEqual(bad, [], (topo, seed))
                self.assertEqual(s["change_log_mismatches"], [])
                self.assertTrue(all(f["all_match"] for f in s["faults"].values()))
                outcomes = {(r["fault"], r["remedy"]): r["outcome"] for r in rep["trials"]}
                self.assertEqual(outcomes[("pod_failure", "restart")], "recovered")
                self.assertEqual(outcomes[("pod_failure", "scale")], "not recovered")
                self.assertEqual(outcomes[("pod_failure", "rollback")], "write rejected")
                self.assertEqual(outcomes[("network_delay", "restart")], "not recovered")

    def test_main_writes_a_report(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "v.json"
            V.main(["--sim", "--plan", "config_error:productcatalogservice",
                    "--remedies", "wait", "revert_config", "--out", str(out)])
            rep = json.loads(out.read_text())
            self.assertEqual(len(rep["trials"]), 2)
            self.assertEqual(rep["summary"]["matched"], 2)
            self.assertEqual(rep["trials"][1]["change_log"], ["config"])


class ScriptedReads:
    """Tool results from a script: {tool: [result at check 0, at check 1, ...]}."""

    def __init__(self, script):
        self.script, self.k = script, 0

    def __call__(self, tool, service=None):
        seq = self.script.get((tool, service), self.script.get(tool, [{}]))
        return seq[min(self.k, len(seq) - 1)]


HEALTHY = {"service": "frontend", "error_rate": 0.0, "p99_latency_ms": 20.0,
           "normal": {"p99_latency_ms": 20.0}}
PODS = {"replicas": 1, "ready": 1, "pods": [{"restarts": 0}]}


class WatcherTests(unittest.TestCase):
    def test_debounce_and_restarts(self):
        alert = {"alerts": [{"alert": "HighLatency", "service": "frontend", "value": 1}]}
        read = ScriptedReads({"list_alerts": [alert, {"alerts": []}, alert, alert],
                              "get_service_health": [HEALTHY],
                              "get_traces": [{"calls": []}],
                              "get_metrics": [{}],
                              ("get_pod_status", "cartservice"): [PODS, PODS,
                                                                  {**PODS, "pods": [{"restarts": 1}]}, PODS]})
        w = V.Watcher(read, "online_boutique", "cartservice")
        self.assertEqual(w.check(debounce=False), ["alert HighLatency on frontend"])
        read.k = 1
        self.assertEqual(w.check(), [])
        read.k = 2
        self.assertEqual(w.check(), ["cartservice: containers restarted (1)"])   # at once
        read.k = 3
        self.assertEqual(w.check(), ["alert HighLatency on frontend"])          # seen twice

    def test_only_the_targets_resources_and_its_callers_edges(self):
        alerts = {"alerts": [{"alert": "HighCPU", "service": "emailservice", "value": 1},
                             {"alert": "HighCPU", "service": "cartservice", "value": 1}]}
        traces = {"calls": [{"to": "cartservice", "error_rate": 0.5, "p99_latency_ms": 10,
                             "normal_p99_ms": 10},
                            {"to": "currencyservice", "error_rate": 0.9, "p99_latency_ms": 10,
                             "normal_p99_ms": 10}]}
        read = ScriptedReads({"list_alerts": [alerts], "get_service_health": [HEALTHY],
                              "get_traces": [traces],
                              "get_metrics": [{"memory_utilization_pct": [50, 95, 96, None]}],
                              "get_pod_status": [PODS]})
        w = V.Watcher(read, "online_boutique", "cartservice")
        got = w.check(debounce=False)
        self.assertIn("alert HighCPU on cartservice", got)
        self.assertNotIn("alert HighCPU on emailservice", got)
        self.assertIn("frontend -> cartservice error rate 0.500", got)
        self.assertFalse(any("currencyservice" in g for g in got))
        self.assertTrue(any("memory_utilization_pct 96" in g for g in got))


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def sleep(self, s):
        self.t += s

    def now(self):
        return self.t


class FakeBackend:
    """A cluster where the injected fault breaks the target until `fix` is written."""

    def __init__(self, fix, rejects=()):
        self.fix, self.rejects = fix, rejects
        self.broken = False
        self.changes_since, self.agent_changes = None, []
        self.writes = []

    def call(self, tool, service=None):
        if tool == "list_alerts":
            return {"alerts": [{"alert": "HighErrorRate", "service": "frontend", "value": 0.5}]
                    if self.broken else []}
        if tool == "get_service_health":
            return HEALTHY
        if tool == "get_traces":
            return {"calls": []}
        if tool == "get_metrics":
            return {}
        if tool == "get_pod_status":
            return PODS
        if tool == "get_recent_changes":
            return {"changes": []}
        raise ValueError(tool)

    def write(self, tool, service):
        self.writes.append(tool)
        if tool in self.rejects:
            return {"status": "rejected", "reason": "no previous revision"}
        self.agent_changes.append((0, service, tool))
        if tool == self.fix:
            self.broken = False
        return {"status": "accepted"}


class FakeInjector:
    def __init__(self, backend, log):
        self.backend, self.log = backend, log

    def inject(self, fault, svc):
        self.log.append(("inject", fault, svc, self.backend.changes_since))
        self.backend.broken = True

    def clear(self):
        self.log.append(("clear",))
        self.backend.broken = False

    def load_manifest(self, svc, qps):
        return json.dumps({"kind": "Deployment", "qps": qps})


class FakeKubectl:
    def __init__(self, log):
        self.log = log

    def deployment(self, svc):
        return {"spec": {"replicas": 1, "template": {"x": 1}, "strategy": {}}}

    def run(self, *args, stdin=None):
        self.log.append(args[:2])
        if args[:2] == ("top", "pods"):
            return f"cur-1   server   {self.cpu}m   20Mi\ncur-1   linkerd-proxy   90m   10Mi\n"
        return ""

    def apply(self, m):
        self.log.append(("apply", json.loads(m)["kind"]))
        self.cpu = 160

    def delete(self, m):
        self.log.append(("delete", json.loads(m)["kind"]))


class K8sHarnessTests(unittest.TestCase):
    CFG = {"observe_s": 600.0, "stable_s": 120.0, "symptom_timeout_s": 120.0}

    def harness(self, fix, rejects=()):
        log, clock = [], FakeClock()
        b = FakeBackend(fix, rejects)
        golden = {"currencyservice": json.dumps({"spec": {"replicas": 1, "template": {"x": 1},
                                                          "strategy": {}}})}
        h = V.K8sHarness(b, FakeInjector(b, log), FakeKubectl(log), golden,
                         sleep=clock.sleep, clock=clock.now, log=lambda *a: None)
        return h, b, log

    def test_right_and_wrong_remedies(self):
        h, b, log = self.harness(fix="restart")
        r = V.run_trial(h, "online_boutique", "pod_failure", "currencyservice", "restart", self.CFG)
        self.assertEqual((r["outcome"], r["match"]), ("recovered", True))
        self.assertEqual(r["seconds_to_recover"], 30.0)
        self.assertIsNotNone(log[0][3])                         # change log scoped to the trial
        self.assertEqual(log[-1], ("clear",))
        self.assertIsNone(b.changes_since)
        r = V.run_trial(h, "online_boutique", "pod_failure", "currencyservice", "scale", self.CFG)
        self.assertEqual((r["outcome"], r["match"]), ("not recovered", True))
        self.assertEqual(r["writes"], ["accepted"] * 4)          # scaled until max_scale
        r = V.run_trial(h, "online_boutique", "pod_failure", "currencyservice", "wait", self.CFG)
        self.assertEqual((r["outcome"], r["match"]), ("not recovered", True))

    def test_a_mismatch_is_reported(self):
        h, b, log = self.harness(fix="restart")                 # restart "fixes" a network fault
        r = V.run_trial(h, "online_boutique", "network_delay", "cartservice", "restart", self.CFG)
        self.assertEqual((r["outcome"], r["expected_recovered"], r["match"]),
                         ("recovered", False, False))
        h, b, log = self.harness(fix="rollback", rejects=("rollback",))
        r = V.run_trial(h, "online_boutique", "bad_image", "paymentservice", "rollback", self.CFG)
        self.assertEqual((r["outcome"], r["match"]), ("write rejected", False))
        self.assertFalse(r["change_log_ok"])                     # no deploy in the log

    def test_clear_runs_even_when_the_trial_fails(self):
        h, b, log = self.harness(fix="restart")
        h.write = lambda tool, svc: (_ for _ in ()).throw(RuntimeError("api down"))
        with tempfile.TemporaryDirectory() as d:
            rep = V.run_plan(h, "online_boutique", [("pod_failure", "currencyservice")],
                             ["restart"], self.CFG, Path(d) / "r.json", log=lambda *a: None)
            saved = json.loads((Path(d) / "r.json").read_text())
        self.assertTrue(rep["trials"][0]["outcome"].startswith("error: RuntimeError"))
        self.assertEqual(saved["summary"]["inconclusive"], 1)
        self.assertEqual(log[-1], ("clear",))

    def test_measure_capacity(self):
        h, b, log = self.harness(fix="restart")
        # 40m before, 160m under load (the fake's apply), limit 200m: 200m / (120m per
        # 200 rps) = 333 rps per replica; the proxy's CPU is not counted.
        h.k.deployment = lambda svc: {"spec": {"template": {"spec": {"containers": [
            {"name": "server", "resources": {"limits": {"cpu": "200m"}}}]}}}}
        h.k.cpu = 40
        cap = h.measure_capacity("currencyservice", probe_qps=200, settle_s=60)
        self.assertAlmostEqual(cap, 333.3, places=1)
        self.assertIn(("delete", "Deployment"), log)


if __name__ == "__main__":
    unittest.main()
