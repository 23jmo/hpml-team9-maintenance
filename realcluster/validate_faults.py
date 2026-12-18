"""Check that each injected fault has the simulator's correct remedy on the cluster.

For every (fault, target) in the plan and every remedy (`wait`, i.e. do
nothing, and the four write tools):

1. put every Deployment back to its saved spec and wait until the app is
   healthy and the fault's watch list (below) is clean;
2. inject the fault and wait for symptoms; note what the change log shows
   for the target (a deploy for bad_image and memory_leak, a config change
   for config_error, nothing otherwise, as in the simulator);
3. apply the remedy through the backend's write tools (`scale` is repeated,
   up to --max_scale times in all, every --settle_s seconds while symptoms
   remain: "scale until it fits");
4. watch for --observe_s seconds: the remedy worked if the watch list stays
   clean for --stable_s seconds in a row;
5. clear the fault, undo the agent's changes, wait for recovery.

The watch list: no hard alert (TargetDown, HighErrorRate, PodCrashLooping)
anywhere; no latency or traffic alert on the target, its callers or the
entry; no CPU, memory or disk alert on the target, nor a median above 90% over
its last three metric samples; the entry's error rate
and p99 near normal; every caller's calls to the target near normal (error
rate, p99); all of the target's pods ready; no container restarts on the
target since the last check (a leak that is only reset shows up here).
A symptom counts only when two checks in a row see it (monitoring is
noisy), except a container restart.

Each trial is compared with the simulator: the remedy should work exactly
when simulation.faults.fixed_by(fault) contains it (self-healing faults
recover whatever is done), and a write should be rejected exactly when the
simulator rejects it (rollback without a recent deploy, revert_config
without a recent config change). The JSON report lists every trial and a
per-fault summary.

    # free dry run of the same procedure on the simulator
    python -m realcluster.validate_faults --sim --out results_real/validate_sim.json
    # on the cluster (Prometheus port-forward running; about 12 minutes per trial)
    python -m realcluster.validate_faults --namespace boutique --calibrate_load \\
        --out results_real/validate.json
    python -m realcluster.validate_faults --namespace boutique \\
        --plan pod_failure:currencyservice --remedies restart scale \\
        --out results_real/validate_pod_failure.json

--calibrate_load first measures, for each cpu_saturation target, how many
requests per second one replica serves at its CPU limit (the load is then
sized from it); the numbers go into the report and into --capacity_out for
evaluate_real.py / record.py (--load_capacity).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from simulation import model as M
from simulation.faults import (CONFIG_CAUSED, DEPLOY_CAUSED, SELF_HEALING, WRITES,
                               fixed_by)
from simulation.topologies import TOPOLOGIES

from .runner import HARD_ALERTS

REMEDIES = ("wait",) + WRITES
WATCH_ALERTS = ("HighLatency", "TrafficDrop")           # on the target, its callers, the entry
RESOURCE_ALERTS = ("HighCPU", "HighMemory", "HighDiskIO")  # on the target only
# Targets used for the sim-to-real evaluation so far (results_real/eval.jsonl).
DEFAULT_TARGETS = {
    "online_boutique": {"pod_failure": "currencyservice", "pod_kill": "cartservice",
                        "container_kill": "productcatalogservice",
                        "cpu_saturation": "currencyservice",
                        "memory_saturation": "productcatalogservice",
                        "network_delay": "cartservice", "network_loss": "paymentservice",
                        "config_error": "productcatalogservice", "bad_image": "paymentservice",
                        "memory_leak": "currencyservice"},
}


# ----- what the simulator says ------------------------------------------------------------
def expected_recovery(fault: str, remedy: str) -> bool:
    """Does the simulator say the app recovers after this remedy?"""
    return fault in SELF_HEALING or remedy in fixed_by(fault)


def expected_write(fault: str, remedy: str, target_kind: str) -> str | None:
    """'accepted' or 'rejected' as in the simulator (World.can_rollback / can_revert),
    for an incident with no unrelated recent changes; None for `wait`."""
    if remedy == "wait":
        return None
    if remedy == "rollback":
        return "accepted" if fault in DEPLOY_CAUSED else "rejected"
    if remedy == "revert_config":
        return "accepted" if fault in CONFIG_CAUSED or target_kind == "store" else "rejected"
    return "accepted"


def expected_change(fault: str) -> str | None:
    """The change-log entry the simulator shows on the target for this fault."""
    if fault in DEPLOY_CAUSED:
        return "deploy"
    if fault in CONFIG_CAUSED:
        return "config"
    return None


# ----- symptoms ---------------------------------------------------------------------------
class Watcher:
    """Reads the watch list for one target through the tool JSON (the same on the
    simulator and the cluster) and returns the symptoms it finds.

    Monitoring is noisy (missing samples, flapping alerts, latency spikes), so a
    symptom counts only when the previous check saw it too; a container restart
    counts at once (a leak that a restart only reset shows up as one restart every
    few minutes)."""

    def __init__(self, read, topology: str, target: str):
        self.read, self.topo, self.target = read, TOPOLOGIES[topology], target
        i = self.topo.index(target)
        self.callers = [self.topo.nodes[j] for j in self.topo.callers(i)]
        self.watch = {target, self.topo.entry, *self.callers}
        self.restarts = None
        self.prev: set[str] = set()

    def raw(self) -> list[tuple[str, str]]:
        """(key, description) of everything wrong right now, without debouncing."""
        out = []
        alerts = self.read("list_alerts")
        if "alerts" not in alerts:
            return [("monitoring", "monitoring: list_alerts failed")]
        for a in alerts["alerts"]:
            name, svc = a["alert"], a["service"]
            if name in HARD_ALERTS or (name in WATCH_ALERTS and svc in self.watch) or \
                    (name in RESOURCE_ALERTS and svc == self.target):
                out.append((f"{name}:{svc}", f"alert {name} on {svc}"))
        h = self.read("get_service_health", self.topo.entry)
        if "error_rate" not in h:
            out.append(("entry-health", f"entry health: {h.get('reason') or h.get('error')}"))
        else:
            normal = (h.get("normal") or {}).get("p99_latency_ms")
            if h["error_rate"] > M.ERR_ALERT:
                out.append(("entry-err", f"entry error rate {h['error_rate']:.3f}"))
            if normal and h.get("p99_latency_ms") and h["p99_latency_ms"] > M.LAT_ALERT * normal:
                out.append(("entry-p99", f"entry p99 {h['p99_latency_ms']:.0f}ms (normal {normal:.0f}ms)"))
        for caller in self.callers:
            tr = self.read("get_traces", caller)
            for c in tr.get("calls", []):
                if c["to"] != self.target or c.get("error_rate") is None:
                    continue
                if c["error_rate"] > M.ERR_ALERT:
                    out.append((f"edge-err:{caller}",
                                f"{caller} -> {self.target} error rate {c['error_rate']:.3f}"))
                normal = c.get("normal_p99_ms")
                if normal and c.get("p99_latency_ms") and c["p99_latency_ms"] > M.LAT_ALERT * normal:
                    out.append((f"edge-p99:{caller}", f"{caller} -> {self.target} p99 "
                                f"{c['p99_latency_ms']:.0f}ms (normal {normal:.0f}ms)"))
        m = self.read("get_metrics", self.target)
        for key in ("cpu_utilization_pct", "memory_utilization_pct", "io_utilization_pct"):
            vals = sorted(v for v in (m.get(key) or [])[-3:] if v is not None)
            if vals and vals[len(vals) // 2] > 100 * M.UTIL_ALERT:      # median of the last 3
                out.append((f"util:{key}", f"{self.target}: {key} {vals[len(vals) // 2]:.0f}"))
        st = self.read("get_pod_status", self.target)
        if "pods" in st:
            if st["ready"] < st["replicas"]:
                out.append(("unready", f"{self.target}: {st['ready']}/{st['replicas']} pods ready"))
            restarts = sum(p.get("restarts", 0) for p in st["pods"])
            if self.restarts is not None and restarts > self.restarts:
                out.append(("restart!", f"{self.target}: containers restarted ({restarts})"))
            self.restarts = restarts
        return out

    def check(self, debounce: bool = True) -> list[str]:
        raw = self.raw()
        keys = {k for k, _ in raw}
        out = [text for k, text in raw if not debounce or k in self.prev or k.endswith("!")]
        self.prev = keys
        return out


# ----- one trial ----------------------------------------------------------------------------
DEFAULTS = {"check_s": 30.0, "symptom_timeout_s": 300.0, "settle_s": 90.0, "observe_s": 900.0,
            "stable_s": 330.0, "max_scale": 4, "healthy_timeout_s": 600.0}


def _status(res: dict) -> str:
    return res.get("status", "error") if "error" not in res else "error"


def run_trial(h, topology: str, fault: str, target: str, remedy: str, cfg: dict | None = None,
              log=print) -> dict:
    """One fault, one remedy. `h` is a harness (K8sHarness or SimHarness)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    kind = TOPOLOGIES[topology].kinds[target]
    row = {"fault": fault, "target": target, "remedy": remedy,
           "expected_recovered": expected_recovery(fault, remedy),
           "expected_write": expected_write(fault, remedy, kind),
           "expected_change": expected_change(fault)}
    row["pre_symptoms"] = h.reset(Watcher(h.read, topology, target), cfg)
    t0 = h.now()
    h.inject(fault, target)
    try:
        w = Watcher(h.read, topology, target)
        seen = w.check(debounce=False)          # any sign of the fault (pods killed heal fast)
        while not seen and h.now() - t0 < cfg["symptom_timeout_s"]:
            h.sleep(cfg["check_s"])
            seen = w.check(debounce=False)
        row["symptoms"] = seen
        row["seconds_to_symptoms"] = round(h.now() - t0, 1) if seen else None
        changes = h.read("get_recent_changes").get("changes", [])
        row["change_log"] = sorted({c["kind"] for c in changes
                                    if c["service"] == target and c["by"] != "you"})
        want = expected_change(fault)
        row["change_log_ok"] = (row["change_log"] == [want]) if want else not row["change_log"]
        if not seen:
            row.update(outcome="no_symptoms", recovered=None, match=None)
            return row

        statuses = [] if remedy == "wait" else [_status(h.write(remedy, target))]
        row["writes"] = statuses
        if statuses:
            row["write_match"] = statuses[0] == row["expected_write"]
        if statuses and statuses[0] != "accepted":
            # A rejected write changes nothing (its outcome is the `wait` trial's): what is
            # checked is that the cluster rejects it when the simulator does.
            row.update(outcome=f"write {statuses[0]}", recovered=None, match=row["write_match"])
            return row

        t1, clean_since, last = h.now(), None, seen
        last_write, recovered = t1, False
        while h.now() - t1 <= cfg["observe_s"]:
            h.sleep(cfg["check_s"])
            now = w.check()
            if now:
                clean_since, last = None, now
                # "Scale until it fits": another replica while symptoms remain.
                if remedy == "scale" and len(statuses) < cfg["max_scale"] and \
                        h.now() - last_write >= cfg["settle_s"]:
                    statuses.append(_status(h.write(remedy, target)))
                    last_write = h.now()
            else:
                clean_since = h.now() if clean_since is None else clean_since
                if h.now() - clean_since >= cfg["stable_s"]:
                    recovered = True
                    break
        row["recovered"] = recovered
        row["seconds_to_recover"] = round(clean_since - t1, 1) if recovered else None
        row["last_symptoms"] = last
        row["outcome"] = "recovered" if recovered else "not recovered"
        row["match"] = recovered == row["expected_recovered"] and row.get("write_match", True)
        return row
    finally:
        h.clear()


def summarize(rows) -> dict:
    per_fault = {}
    for r in rows:
        f = per_fault.setdefault(r["fault"], {"target": r["target"], "change_log_ok": True,
                                              "remedies": {}})
        f["change_log_ok"] = f["change_log_ok"] and r.get("change_log_ok", True)
        f["remedies"][r["remedy"]] = {"expected": r["expected_recovered"], "outcome": r["outcome"],
                                      "match": r["match"]}
    for f in per_fault.values():
        ms = [v["match"] for v in f["remedies"].values()]
        f["all_match"] = None if any(m is None for m in ms) and all(m is not False for m in ms) \
            else all(m is True for m in ms)
    return {"faults": per_fault,
            "trials": len(rows),
            "matched": sum(r["match"] is True for r in rows),
            "mismatched": sum(r["match"] is False for r in rows),
            "inconclusive": sum(r["match"] is None for r in rows),
            "change_log_mismatches": [(r["fault"], r["remedy"]) for r in rows
                                      if r.get("change_log_ok") is False]}


def run_plan(h, topology, plan, remedies, cfg=None, out: Path | None = None, extra=None,
             log=print) -> dict:
    report = {"topology": topology, "settings": {**DEFAULTS, **(cfg or {})},
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **(extra or {}),
              "trials": []}
    for fault, target in plan:
        for remedy in remedies:
            log(f"{fault} on {target}, remedy {remedy}")
            try:
                row = run_trial(h, topology, fault, target, remedy, cfg, log)
            except Exception as e:                      # record it and go on with the plan
                row = {"fault": fault, "target": target, "remedy": remedy,
                       "expected_recovered": expected_recovery(fault, remedy),
                       "outcome": f"error: {type(e).__name__}: {e}", "match": None}
            log(json.dumps(row))
            report["trials"].append(row)
            report["summary"] = summarize(report["trials"])
            if out is not None:                         # keep partial results
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(report, indent=1))
    report["summary"] = summarize(report["trials"])
    if out is not None:
        out.write_text(json.dumps(report, indent=1))
    return report


# ----- harnesses ----------------------------------------------------------------------------
class SimHarness:
    """The same procedure on the reference simulator: a dry run, and the definition of
    what the cluster should do. Reads do not advance time; sleep() does (30 s a step)."""

    def __init__(self, topology: str, seed: int = 0, var=None):
        from simulation.world import Variation
        self.topology, self.seed = topology, seed
        self.var = var or Variation.nominal()
        self.env = None
        self.t = 0.0
        self.k = 0

    def reset(self, watcher, cfg):
        self.env = None
        return []

    def inject(self, fault, target):
        from simulation.env import IncidentEnv
        from simulation.world import sample_spec
        topo = TOPOLOGIES[self.topology]
        self.k += 1
        self.env = IncidentEnv(topo, sample_spec(topo, "train", self.seed + self.k, self.var,
                                                 faults={target: fault}))

    def read(self, tool, service=None):
        return self.env.peek(tool, service)

    def write(self, tool, service):
        w = self.env.world
        res = w.start(tool, self.env.names.index(service))
        return {"status": "accepted"} if res == "accepted" else \
            {"status": "rejected", "reason": res.replace("_", " ")}

    def sleep(self, seconds):
        for _ in range(max(1, int(seconds // M.STEP_SECONDS))):
            self.env.world.advance()
            self.t += M.STEP_SECONDS

    def now(self):
        return self.t

    def clear(self):
        self.env = None


class K8sHarness:
    """The live cluster: KubernetesBackend (writes allowed), Injector, kubectl."""

    def __init__(self, backend, injector, k, golden: dict, sleep=time.sleep, clock=time.time,
                 log=print):
        self.backend, self.injector, self.k, self.golden = backend, injector, k, golden
        self.sleep, self.now, self.log = sleep, clock, log

    def read(self, tool, service=None):
        return self.backend.call(tool, service=service)

    def write(self, tool, service):
        return self.backend.write(tool, service)

    def _settle(self, watcher, cfg) -> list[str]:
        """Wait until the watch list is clean; returns what was still wrong at the timeout."""
        t0, last = self.now(), []
        while True:
            last = watcher.check()
            if not last or self.now() - t0 >= cfg["healthy_timeout_s"]:
                return last
            self.sleep(cfg["check_s"])

    def reset(self, watcher, cfg):
        from .evaluate_real import restore
        self.backend.changes_since = None
        if self.golden:
            restore(self.k, self.golden)
        left = self._settle(watcher, cfg)
        if left:
            self.log(f"warning: not clean before injecting: {left}")
        return left

    def inject(self, fault, target):
        self.backend.changes_since = self.now() - 5     # earlier trials' changes are not this one's
        self.backend.agent_changes = []
        self.injector.inject(fault, target)

    def clear(self):
        from .evaluate_real import restore
        try:
            self.injector.clear()
        finally:
            self.backend.changes_since = None
            self.backend.agent_changes = []
            if self.golden:                             # undo scaling, restarts, rollbacks
                restore(self.k, self.golden)

    # ----- load calibration for cpu_saturation ---------------------------------------------
    def app_cpu_millis(self, svc) -> tuple[float, float, int]:
        """(app container CPU used, summed over pods; its CPU limit per pod; pods)."""
        from .backend import _cpu_millis
        dep = self.k.deployment(svc)
        c = dep["spec"]["template"]["spec"]["containers"][0]
        limit = _cpu_millis(((c.get("resources") or {}).get("limits") or {})["cpu"])
        out = self.k.run("top", "pods", "-l", f"app={svc}", "--containers", "--no-headers")
        used, pods = 0.0, set()
        for line in out.strip().splitlines():
            pod, container, cpu = line.split()[:3]
            if container == c["name"]:
                used += _cpu_millis(cpu)
                pods.add(pod)
        return used, limit, len(pods)

    def measure_capacity(self, svc, probe_qps=200.0, settle_s=150.0) -> float:
        """Requests/s one replica serves at its CPU limit: run a known load, measure the
        app container's extra CPU, extrapolate (metrics-server averages over ~1 minute)."""
        before, limit, pods = self.app_cpu_millis(svc)
        manifest = self.injector.load_manifest(svc, probe_qps)
        self.k.apply(manifest)
        try:
            self.sleep(settle_s)
            after, _, _ = self.app_cpu_millis(svc)
        finally:
            self.k.delete(manifest)
        per_rps = max(after - before, 1e-6) / probe_qps     # millicores per request/s
        self.log(f"{svc}: {before:.0f}m -> {after:.0f}m at {probe_qps:.0f} rps over {pods} pod(s), "
                 f"limit {limit:.0f}m per pod")
        return round(limit / per_rps, 1)


def default_plan(topology: str, faults=None) -> list[tuple[str, str]]:
    from .faults import SUPPORTED, can_inject
    topo = TOPOLOGIES[topology]
    plan = []
    for fault in faults or SUPPORTED[topology]:
        target = DEFAULT_TARGETS.get(topology, {}).get(fault)
        if target is None:          # not the entry: nothing would see a network fault there
            target = next(s for s in topo.nodes if s != topo.entry
                          and can_inject(topology, fault, s, matched_only=False))
        plan.append((fault, target))
    return plan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", action="store_true", help="run on the simulator instead (free)")
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--namespace", default="boutique")
    p.add_argument("--prometheus", default="http://localhost:9090")
    p.add_argument("--plan", nargs="*", help="fault:service pairs (default: one target per "
                                             "matched fault)")
    p.add_argument("--remedies", nargs="*", default=list(REMEDIES), choices=REMEDIES)
    p.add_argument("--calibrate_load", action="store_true",
                   help="measure requests/s per replica for cpu_saturation targets first")
    p.add_argument("--load_capacity", type=Path, help="JSON from an earlier --capacity_out")
    p.add_argument("--capacity_out", type=Path, default=Path("results_real/load_capacity.json"))
    for key, val in DEFAULTS.items():
        p.add_argument(f"--{key}", type=type(val), default=val)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    plan = [tuple(x.split(":")) for x in a.plan] if a.plan else default_plan(a.topology)
    cfg = {key: getattr(a, key) for key in DEFAULTS}
    est = len(plan) * len(a.remedies) * (cfg["symptom_timeout_s"] / 2 + cfg["observe_s"] + 240) / 3600
    print(f"{len(plan)} faults x {len(a.remedies)} remedies; up to about {est:.1f} h on a cluster",
          flush=True)
    if a.sim:
        report = run_plan(SimHarness(a.topology), a.topology, plan, a.remedies, cfg, a.out)
    else:
        from .backend import KubernetesBackend
        from .clients import Kubectl
        from .evaluate_real import golden_deployments, wait_healthy
        from .faults import HOTEL_AUTH, Injector
        from .record import load_capacity
        k = Kubectl(a.namespace)
        backend = KubernetesBackend(a.topology, a.namespace, a.prometheus, kubectl=k,
                                    allow_writes=True)
        injector = Injector(k, HOTEL_AUTH if a.topology == "hotel_reservation" else None,
                            load_qps_per_replica=load_capacity(a.load_capacity))
        wait_healthy(backend)
        backend.snapshot()                       # last known good Services (revert_config)
        backend.capture_baseline()
        h = K8sHarness(backend, injector, k, golden_deployments(k, backend.services()))
        extra = {}
        if a.calibrate_load:
            caps = {svc: h.measure_capacity(svc) for f, svc in plan if f == "cpu_saturation"}
            injector.load_qps.update(caps)
            a.capacity_out.parent.mkdir(parents=True, exist_ok=True)
            a.capacity_out.write_text(json.dumps({"load_qps_per_replica": caps}, indent=1))
            extra["load_qps_per_replica"] = caps
        try:
            report = run_plan(h, a.topology, plan, a.remedies, cfg, a.out, extra)
        finally:
            backend.close()
    s = report["summary"]
    print(f"matched {s['matched']}, mismatched {s['mismatched']}, inconclusive "
          f"{s['inconclusive']} of {s['trials']}; change log mismatches: "
          f"{s['change_log_mismatches']}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
