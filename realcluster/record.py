"""Record labeled monitoring data from fault injections, for calibration.

For each (fault, service) in the plan: wait until the system is healthy,
inject the fault, then every 30 s read every read-only tool for every service
(plus alerts and recent changes) for `steps` steps, clear the fault, and keep
recording while it recovers. Each line of the output is one tool result with
its ground truth: the injected fault, the target service, the step, and the
phase (healthy, fault, recovery).

The same recorder runs on the simulator (--backend sim), producing the same
format: calibrate.py compares the two to measure how faithful the simulator is.

    python3 -m realcluster.record --backend sim --topology online_boutique --out rec/sim.jsonl
    python3 -m realcluster.record --backend k8s --namespace boutique --topology online_boutique \\
        --plan pod_failure:cartservice cpu_saturation:currencyservice --out rec/real.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from simulation import tools as T
from simulation.env import IncidentEnv
from simulation.topologies import TOPOLOGIES
from simulation.world import Variation, sample_spec

READS = T.READ_SERVICE_TOOLS


class SimTap:
    """Reads every tool of a simulated incident at the current time, without advancing it."""

    def __init__(self, topology: str, fault: str | None, target: str | None, seed: int,
                 var: Variation, replay=None):
        topo = TOPOLOGIES[topology]
        faults = {target: fault} if fault else {}
        self.target = topo.index(target) if fault else None
        self.env = IncidentEnv(topo, sample_spec(topo, "train", seed, var, faults=faults),
                               replay=replay)

    def read(self, tool, service=None):
        return self.env.peek(tool, service)

    def advance(self):
        self.env.world.advance()

    def clear(self):
        """Remove the injected fault (as the injector does at the end of a run)."""
        if self.target is not None:
            self.env.world._clear(self.target)


def snapshot(read, services, workers: int = 1) -> list[tuple[str, str | None, dict]]:
    """Every read tool for every service, at (nearly) the same moment. On a real cluster
    the calls run in parallel threads so a snapshot fits inside one 30 s step."""
    calls = [("list_alerts", None), ("get_recent_changes", None)] + \
        [(tool, svc) for svc in services for tool in READS]
    if workers <= 1:
        return [(tool, svc, read(tool, svc) if svc else read(tool)) for tool, svc in calls]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda c: read(c[0], c[1]) if c[1] else read(c[0]), calls))
    return [(tool, svc, res) for (tool, svc), res in zip(calls, results)]


def record_sim(topology, plan, steps, healthy_steps, out, seed=0, var=None, replay=None,
               recovery_steps=0):
    """Record the simulator. With `replay` (an ObservationBank, see simulation/replay.py)
    read-only tools return recorded results. With recovery_steps, the fault is removed
    after its steps and the recovery is recorded too (one step after each removal)."""
    var = var or Variation()
    services = list(TOPOLOGIES[topology].nodes)
    with open(out, "w") as f:
        def emit(run, fault, target, t, phase, rows):
            for tool, svc, res in rows:
                f.write(json.dumps({"run": run, "fault": fault, "target": target, "t": t,
                                    "phase": phase, "tool": tool, "service": svc,
                                    "result": res}) + "\n")
        tap = SimTap(topology, None, None, seed, var, replay)
        for t in range(healthy_steps):
            emit("healthy", None, None, t, "healthy", snapshot(tap.read, services))
            tap.advance()
        for k, (fault, target) in enumerate(plan):
            tap = SimTap(topology, fault, target, seed + 1 + k, var, replay)
            for t in range(steps):
                emit(f"{fault}:{target}", fault, target, t, "fault", snapshot(tap.read, services))
                tap.advance()
            if recovery_steps:
                tap.clear()
            for t in range(recovery_steps):
                tap.advance()
                emit(f"{fault}:{target}", fault, target, steps + t, "recovery",
                     snapshot(tap.read, services))


def record_k8s(backend, injector, plan, steps, healthy_steps, recovery_steps, out, log=print):
    services = backend.services()
    read = lambda tool, svc=None: backend.call(tool, service=svc)
    backend.snapshot()
    backend.capture_baseline()
    # Only this recording's own changes (its injections) belong in the change log, not
    # earlier experiments' or the copy's own creation: the simulator has neither.
    backend.changes_since = time.time()

    def healthy_now():
        # Hard signals only: latency percentiles of low-traffic services are noisy.
        bad = ("TargetDown", "HighErrorRate", "PodCrashLooping")
        alerts = read("list_alerts")
        if "alerts" not in alerts:                     # a monitoring hiccup: try again later
            return False
        return not any(a["alert"] in bad for a in alerts["alerts"])

    with open(out, "w") as f:
        def emit(run, fault, target, t, phase):
            t0 = time.time()
            for tool, svc, res in snapshot(read, services, workers=16):
                f.write(json.dumps({"run": run, "fault": fault, "target": target, "t": t,
                                    "phase": phase, "tool": tool, "service": svc, "result": res,
                                    "wall": t0, "snapshot_s": round(time.time() - t0, 2)}) + "\n")
            f.flush()
            time.sleep(max(0.0, 30.0 - (time.time() - t0)))
        for t in range(healthy_steps):
            emit("healthy", None, None, t, "healthy")
        for fault, target in plan:
            for _ in range(20):
                if healthy_now():
                    break
                time.sleep(30)
            log(f"injecting {fault} on {target}")
            try:
                injector.inject(fault, target)
                for t in range(steps):
                    emit(f"{fault}:{target}", fault, target, t, "fault")
            finally:
                injector.clear()
            for t in range(recovery_steps):
                emit(f"{fault}:{target}", fault, target, steps + t, "recovery")


def default_plan(topology: str, matched_only: bool = False) -> list[tuple[str, str]]:
    """Every (fault, target) the injector can produce on the standard targets. With
    matched_only, only faults whose correct remedy on the cluster is the simulator's
    (faults.SUPPORTED), as the sim-to-real evaluation needs; recordings for calibration
    also take the others (faults.UNMATCHED), since only their look matters there."""
    from simulation.faults import FAULTS
    from .faults import can_inject
    targets = {"online_boutique": ["cartservice", "currencyservice", "productcatalogservice",
                                   "paymentservice", "redis-cart"],
               "hotel_reservation": ["geo", "rate", "profile", "user", "mongodb-user"]}[topology]
    return [(fault, svc) for fault in FAULTS for svc in targets
            if can_inject(topology, fault, svc, matched_only)]


def load_capacity(path) -> dict | None:
    """{service: requests/s per replica}, from a file written by validate_faults."""
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    return data.get("load_qps_per_replica", data)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=("sim", "k8s"), default="sim")
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--namespace", default="default")
    p.add_argument("--prometheus", default="http://localhost:9090")
    p.add_argument("--plan", nargs="*", help="fault:service pairs (default: a standard plan)")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--healthy_steps", type=int, default=10)
    p.add_argument("--recovery_steps", type=int, default=6)
    p.add_argument("--variation", default="default", choices=Variation.PRESETS,
                   help="simulator settings (sim backend)")
    p.add_argument("--load_capacity", type=Path,
                   help="JSON {service: requests/s per replica} for cpu_saturation "
                        "(from validate_faults --calibrate_load)")
    p.add_argument("--replay", nargs="*", type=Path,
                   help="sim backend: recordings to replay tool results from (simulation/replay.py)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    plan = [tuple(x.split(":")) for x in a.plan] if a.plan else default_plan(a.topology)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.backend == "sim":
        var = Variation.named(a.variation)
        replay = None
        if a.replay:
            from simulation.replay import ObservationBank
            replay = ObservationBank.load(*a.replay)
        record_sim(a.topology, plan, a.steps, a.healthy_steps, a.out, var=var, replay=replay,
                   recovery_steps=a.recovery_steps if replay else 0)
    else:
        from .backend import KubernetesBackend
        from .clients import Kubectl
        from .faults import HOTEL_AUTH, Injector
        k = Kubectl(a.namespace)
        backend = KubernetesBackend(a.topology, a.namespace, a.prometheus, kubectl=k)
        injector = Injector(k, HOTEL_AUTH if a.topology == "hotel_reservation" else None,
                            load_qps_per_replica=load_capacity(a.load_capacity))
        record_k8s(backend, injector, plan, a.steps, a.healthy_steps, a.recovery_steps, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
