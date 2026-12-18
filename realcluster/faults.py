"""Inject and clear the simulator's fault types on a real cluster.

The goal is that each fault has the same correct remedy here as in the
simulator (simulation/faults.py FIXES), so that an agent's success or failure
on the cluster says something about the agent and not about the injector.
cluster/README.md has the table (fault, how it is injected, remedy in the
simulator, remedy on the cluster, what still differs); validate_faults.py
checks it on a live cluster.

How each fault is reproduced, and why:

- pod_failure (a restart fixes it): Chaos Mesh pod-failure on the pods of the
  service's CURRENT ReplicaSet. Each experiment names its pods explicitly, so
  Chaos Mesh never re-selects on its own, and a follower (a background thread)
  adds the same fault to any new pod of that same ReplicaSet (a scale-out).
  A restart rolls out a new ReplicaSet, whose pods are not touched: the
  incident is "the running revision's pods are wedged; fresh pods are fine".
  (The old injector selected by app label, and Chaos Mesh kept applying it to
  the restarted pods.)
- cpu_saturation (scaling out fixes it, a restart does not): real demand.
  A load Deployment (fortio) sends a fixed rate of gRPC requests (health
  checks) to the service through the mesh, sized to sat_demand(severity) x
  replicas x the per-replica capacity, as in the simulator. Restarting does not
  reduce demand; each added replica takes a share of it. (The old injector,
  StressChaos inside the pods, was removed by a restart.)
- network_delay / network_loss (no tool fixes them: escalate): Chaos Mesh
  NetworkChaos on the service's pods, with a follower that puts the same
  fault on every new pod of the service (restart, scale or rollback), as if
  the problem were in the network path to the service. (The old injector
  selected pods once; a restart got rid of it.)
- config_error (revert_config fixes it): the Service's selector is changed
  (app=<svc> -> app=<svc>-v2, a label migration gone wrong), so it has no
  endpoints: callers fail fast through the mesh, the service gets no traffic,
  and the change shows up in the Service's managedFields as a config change.
  revert_config re-applies the saved Service. (The old injector changed the
  targetPort, which had no visible effect behind Linkerd.)
- bad_image (rollback fixes it): a new revision whose container cannot start,
  rolled out with maxUnavailable=1 so the old pod goes away (an outage, as in
  AIOpsLab's buggy-image fault); it shows up as a deploy.
- memory_leak (rollback fixes it; a restart only resets it): a new revision
  with a sidecar whose memory grows ~0.5 MiB/s until it is OOM-killed, again
  and again; it shows up as a deploy.
- pod_kill, container_kill (heal by themselves): one-shot PodChaos.

Faults with an injector whose correct remedy still differs from the
simulator's are listed in UNMATCHED with the reason; they can be recorded for
calibration (record.py) but are left out of the sim-to-real evaluation.

Every injector has a matching clear() that undoes it. clear() is idempotent:
it works after the agent already fixed the fault, after a partial injection,
and when called twice.
"""
from __future__ import annotations

import json
import threading
from collections import Counter

from simulation import model as M
from simulation.topologies import TOPOLOGIES

from .clients import Kubectl

CHAOS_API = "chaos-mesh.org/v1alpha1"
# Chaos Mesh removes its finalizer without recovering when this annotation is set
# (needed when the pods an experiment named are already gone and recovery hangs).
FORCE_CLEAN = "chaos-mesh.chaos-mesh.org/cleanFinalizer"
# Load generator for demand-driven saturation. ASSUMPTION (check on first contact):
# fortio's gRPC mode calls grpc.health.v1.Health/Check, which every Online Boutique
# service implements (their readiness probes use it).
LOAD_IMAGE = "fortio/fortio:latest_release"
# Requests per second one replica can serve before its CPU limit is reached. GUESSES
# until measured with `python -m realcluster.validate_faults --calibrate_load`.
LOAD_QPS_PER_REPLICA = {"*": 500.0}
FOLLOW_SECONDS = 5.0             # how often a follower looks for new pods


def _chaos(kind, name, ns, spec):
    return json.dumps({"apiVersion": CHAOS_API, "kind": kind,
                       "metadata": {"name": name, "namespace": ns}, "spec": spec})


def _selector(ns, svc):
    return {"namespaces": [ns], "labelSelectors": {"app": svc}}


def _name(fault, svc):
    return f"sim-{fault.replace('_', '-')}-{svc}"[:56]


def _running(pod) -> bool:
    """A pod that is running and not being deleted (chaos can be applied to it)."""
    return (pod.get("status", {}).get("phase") == "Running"
            and not pod.get("metadata", {}).get("deletionTimestamp"))


def _hash(pod):
    return (pod.get("metadata", {}).get("labels") or {}).get("pod-template-hash")


class _Follower:
    """A Chaos Mesh fault that stays on the matching pods of a service.

    Each experiment names its pods explicitly (so Chaos Mesh's own selection
    never adds or drops pods), and sync() adds one more experiment for every
    matching pod that appeared since. With an interval, a daemon thread calls
    sync() until clear()."""

    def __init__(self, inj: "Injector", kind: str, name: str, spec: dict, svc: str, match):
        self.inj, self.kind, self.name, self.spec, self.svc, self.match = \
            inj, kind, name, spec, svc, match
        self.covered: set[str] = set()
        self.manifests: list[tuple[str, str]] = []           # (object name, manifest)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def sync(self) -> list[str]:
        """Put the fault on matching pods that do not have it yet; returns their names."""
        ns = self.inj.k.ns
        with self._lock:
            if self._stop.is_set():
                return []
            new = sorted(p["metadata"]["name"] for p in self.inj.k.pods(self.svc)
                         if _running(p) and self.match(p)
                         and p["metadata"]["name"] not in self.covered)
            if not new:
                return []
            name = f"{self.name}-{len(self.manifests)}"
            manifest = _chaos(self.kind, name, ns, {**self.spec, "selector": {"pods": {ns: new}}})
            self.inj.k.apply(manifest)
            self.manifests.append((name, manifest))
            self.covered.update(new)
            return new

    def start(self, interval: float):
        def loop():
            while not self._stop.wait(interval):
                try:
                    self.sync()
                except Exception:            # a kubectl hiccup: try again next round
                    pass
        self._thread = threading.Thread(target=loop, daemon=True, name=f"follow-{self.name}")
        self._thread.start()

    def clear(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=60)
        with self._lock:
            errors = []
            while self.manifests:
                name, manifest = self.manifests.pop()
                try:
                    self.inj._delete_chaos(self.kind, name, manifest)
                except Exception as e:      # keep going: delete the others too
                    errors.append(e)
            if errors:
                raise errors[0]


class Injector:
    """inject(fault, service, severity) / clear(): one fault at a time per Injector.

    follow_interval: seconds between follower passes (None: no thread; call
    sync() yourself, as the tests do). load_qps_per_replica: {service or "*":
    requests/s one replica serves at its CPU limit}, for cpu_saturation."""

    def __init__(self, k: Kubectl, auth_commands: dict | None = None,
                 follow_interval: float | None = FOLLOW_SECONDS,
                 load_qps_per_replica: dict | None = None):
        self.k = k
        self.active = []                    # callables that undo what was done
        self.auth = auth_commands or {}
        self.follow_interval = follow_interval
        self.load_qps = {**LOAD_QPS_PER_REPLICA, **(load_qps_per_replica or {})}
        self.followers: list[_Follower] = []

    # ----- helpers ----------------------------------------------------------------------
    def _apply_chaos(self, kind, name, spec):
        manifest = _chaos(kind, name, self.k.ns, spec)
        self.active.append(lambda: self._delete_chaos(kind, name, manifest))
        self.k.apply(manifest)

    def _delete_chaos(self, kind, name, manifest):
        try:
            self.k.delete(manifest)
        except RuntimeError:
            # Recovery hangs (e.g. the pods it named are gone): drop the finalizer.
            self.k.run("annotate", kind.lower(), name, f"{FORCE_CLEAN}=forced", "--overwrite")
            self.k.run("delete", kind.lower(), name, "--ignore-not-found", "--wait=false")

    def _follow(self, kind, name, spec, svc, match):
        f = _Follower(self, kind, name, spec, svc, match)
        self.followers.append(f)
        self.active.append(f.clear)
        f.sync()
        if self.follow_interval:
            f.start(self.follow_interval)
        return f

    def sync(self):
        """One follower pass (what the background threads do every few seconds)."""
        for f in self.followers:
            f.sync()

    def current_hash(self, svc) -> str | None:
        """pod-template-hash of the service's current ReplicaSet."""
        hashes = Counter(_hash(p) for p in self.k.pods(svc) if _running(p) and _hash(p))
        if hashes:
            return hashes.most_common(1)[0][0]
        rss = [rs for rs in self.k.replicasets(svc)
               if (rs.get("spec", {}).get("replicas") or 0) > 0 and
               (rs["metadata"].get("labels") or {}).get("pod-template-hash")]
        if not rss:
            return None
        rs = max(rss, key=lambda r: int(r["metadata"].get("annotations", {}).get(
            "deployment.kubernetes.io/revision", "0")))
        return rs["metadata"]["labels"]["pod-template-hash"]

    def qps_per_replica(self, svc) -> float:
        return float(self.load_qps.get(svc, self.load_qps["*"]))

    def load_manifest(self, svc: str, qps: float) -> str:
        """A Deployment that sends `qps` gRPC health checks per second to svc (meshed, so
        Linkerd balances them per request over the service's ready pods). Not labeled
        app=<svc>: it is not one of the service's pods."""
        port = self.k.json("get", "service", svc)["spec"]["ports"][0]["port"]
        qps = max(1, int(round(qps)))
        conns = max(8, min(64, qps // 25))
        name = f"sim-load-{svc}"[:63]
        return json.dumps({
            "apiVersion": "apps/v1", "kind": "Deployment",
            "metadata": {"name": name, "namespace": self.k.ns,
                         "labels": {"sim-load": svc}},
            "spec": {"replicas": 1, "selector": {"matchLabels": {"sim-load": svc}},
                     "template": {"metadata": {"labels": {"sim-load": svc}},
                                  "spec": {"containers": [{
                                      "name": "load", "image": LOAD_IMAGE,
                                      "args": ["load", "-grpc", "-qps", str(qps), "-c", str(conns),
                                               "-t", "0", "-timeout", "2s", "-allow-initial-errors",
                                               "-loglevel", "Warning", f"{svc}:{port}"],
                                      "resources": {"requests": {"cpu": "250m", "memory": "64Mi"},
                                                    "limits": {"memory": "256Mi"}}}]}}}})

    # ----- faults -------------------------------------------------------------------------
    def inject(self, fault: str, svc: str, severity: float = 0.7):
        name = _name(fault, svc)
        sel = _selector(self.k.ns, svc)
        kind = _kind(svc)
        if fault == "pod_failure":
            h = self.current_hash(svc)
            if h is not None:
                match = lambda p, h=h: _hash(p) == h
            else:                                   # no hash to go by: the pods there now
                now = {p["metadata"]["name"] for p in self.k.pods(svc)}
                match = lambda p: p["metadata"]["name"] in now
            self._follow("PodChaos", name, {"action": "pod-failure", "mode": "all",
                                            "duration": "30m"}, svc, match)
        elif fault == "pod_kill":
            self._apply_chaos("PodChaos", name, {"action": "pod-kill", "mode": "one", "selector": sel})
        elif fault == "container_kill":
            c = self.k.deployment(svc)["spec"]["template"]["spec"]["containers"][0]["name"]
            self._apply_chaos("PodChaos", name, {"action": "container-kill", "mode": "one",
                                                "selector": sel, "containerNames": [c]})
        elif fault == "cpu_saturation":
            if kind == "store":
                raise NotImplementedError("cpu_saturation by load needs a gRPC service, not a store")
            replicas = self.k.deployment(svc)["spec"].get("replicas", 1)
            qps = M.sat_demand(severity) * replicas * self.qps_per_replica(svc)
            manifest = self.load_manifest(svc, qps)
            self.active.append(lambda: self.k.delete(manifest))
            self.k.apply(manifest)
        elif fault == "memory_saturation":          # UNMATCHED: see below
            self._apply_chaos("StressChaos", name, {"mode": "all", "selector": sel, "duration": "30m",
                                                   "stressors": {"memory": {"workers": 1,
                                                                            "size": f"{int(80 + 15 * severity)}%"}}})
        elif fault == "io_saturation":              # UNMATCHED: see below
            self._apply_chaos("IOChaos", name, {"action": "latency", "mode": "all", "selector": sel,
                                               "volumePath": "/data", "path": "/data/**",
                                               "delay": f"{int(50 + 450 * severity)}ms",
                                               "percent": 100, "duration": "30m"})
        elif fault == "network_delay":
            self._follow("NetworkChaos", name, {"action": "delay", "mode": "all", "duration": "30m",
                                                "delay": {"latency": f"{int(150 + 1350 * severity)}ms",
                                                          "jitter": "20ms"}},
                         svc, lambda p: True)
        elif fault == "network_loss":
            self._follow("NetworkChaos", name, {"action": "loss", "mode": "all", "duration": "30m",
                                                "loss": {"loss": str(int(30 + 60 * severity))}},
                         svc, lambda p: True)
        elif fault == "config_error":
            original = dict(self.k.json("get", "service", svc)["spec"]["selector"])
            key = "app" if "app" in original else sorted(original)[0]
            broken = {**original, key: f"{original[key]}-v2"}
            self.active.append(lambda: self.k.run("patch", "service", svc, "--type=merge", "-p",
                                                  json.dumps({"spec": {"selector": original}})))
            self.k.run("patch", "service", svc, "--type=merge", "-p",
                       json.dumps({"spec": {"selector": broken}}))
        elif fault == "bad_image":
            dep = self.k.deployment(svc)
            self._remember_deployment(svc, dep)
            c = dep["spec"]["template"]["spec"]["containers"][0]["name"]
            self.k.run("patch", "deployment", svc, "--type=strategic", "-p", json.dumps({"spec": {
                "strategy": {"type": "RollingUpdate",
                             "rollingUpdate": {"maxUnavailable": 1, "maxSurge": 0}},
                "template": {"spec": {"containers": [{"name": c, "command": ["/nonexistent"]}]}}}}))
        elif fault == "memory_leak":
            leak = {"name": "leaky", "image": "busybox:1.36",
                    "command": ["sh", "-c", 'x=""; while true; do x="$x$(head -c 524288 /dev/zero '
                                            '| tr "\\0" a)"; sleep 1; done'],
                    "resources": {"limits": {"memory": "96Mi", "cpu": "50m"},
                                  "requests": {"memory": "16Mi", "cpu": "10m"}}}
            self._remember_deployment(svc, self.k.deployment(svc))
            self.k.run("patch", "deployment", svc, "--type=strategic", "-p",
                       json.dumps({"spec": {"template": {"spec": {"containers": [leak]}}}}))
        elif fault == "auth_failure":               # UNMATCHED: see below
            cmds = self.auth.get(svc)
            if not cmds:
                raise NotImplementedError(f"no auth_failure commands configured for {svc}")
            self.active.append(lambda: self.k.run("exec", f"deployment/{svc}", "--", *cmds["clear"]))
            self.k.run("exec", f"deployment/{svc}", "--", *cmds["inject"])
        else:
            raise ValueError(fault)

    def _remember_deployment(self, svc, dep):
        """Restore this exact Deployment spec on clear(). Idempotent: if an agent already
        rolled back, re-applying the same template changes nothing (unlike `rollout undo`,
        which would flip back to the bad revision)."""
        spec = {k: dep["spec"][k] for k in ("replicas", "selector", "strategy", "template")
                if k in dep["spec"]}
        manifest = json.dumps({"apiVersion": "apps/v1", "kind": "Deployment",
                               "metadata": {"name": svc, "namespace": self.k.ns},
                               "spec": spec})
        self.active.append(lambda: self.k.run("replace", "-f", "-", stdin=manifest))

    def clear(self):
        """Undo everything, newest first. Every undo runs even if one fails; the first
        error is raised at the end. Calling it again does nothing."""
        errors = []
        while self.active:
            undo = self.active.pop()
            try:
                undo()
            except Exception as e:
                errors.append(e)
        self.followers = []
        if errors:
            raise errors[0]


def _kind(svc):
    for topo in TOPOLOGIES.values():
        if svc in topo.kinds:
            return topo.kinds[svc]
    return "service"


# Hotel Reservation (DeathStarBench) MongoDB: AIOpsLab's revoke-auth fault removes the
# service user's roles. ASSUMPTION: user and database names; check the app's manifests.
HOTEL_AUTH = {
    f"mongodb-{name}": {
        "inject": ["mongo", "admin", "--quiet", "--eval",
                   f'db.revokeRolesFromUser("admin", [{{role: "readWrite", db: "{name}-db"}}])'],
        "clear": ["mongo", "admin", "--quiet", "--eval",
                  f'db.grantRolesToUser("admin", [{{role: "readWrite", db: "{name}-db"}}])'],
    }
    for name in ("geo", "rate", "profile", "recommendation", "user", "reservation")
}

# Faults whose correct remedy on the cluster is the simulator's (validate_faults.py checks
# this on a live cluster). The sim-to-real evaluation uses only these.
SUPPORTED = {
    "online_boutique": ("pod_failure", "pod_kill", "container_kill",
                        "network_delay", "network_loss", "config_error", "bad_image",
                        "memory_leak"),
    # Not run yet: the same injectors, untested on this app.
    "hotel_reservation": ("pod_failure", "pod_kill", "container_kill",
                          "network_delay", "network_loss", "config_error", "bad_image",
                          "memory_leak"),
}

# Faults that can be injected, but whose correct remedy still differs from the simulator's.
UNMATCHED = {
    "cpu_saturation": "Measured on GKE (boutique3, Dec 2026): the load saturates the target "
                      "(724 rps, CPU at its 200m limit, frontend p99 2.9 -> 238 ms) and scaling "
                      "to 4 pods spreads it (~250 rps and ~90m CPU per pod), yet p99 stays at "
                      "~79 ms. CPU-limit throttling (20 ms of CPU per 100 ms period) stalls "
                      "bursts whatever the average load; the simulator assumes latency recovers "
                      "once demand is under capacity.",
    "memory_saturation": "StressChaos inside the pods: a restart removes it and so does adding "
                         "fresh pods; the simulator says only scale fixes it. No load pattern "
                         "found that drives an Online Boutique service's memory with demand.",
    "io_saturation": "IOChaos on a store's volume: a restart removes it; the simulator says "
                     "scale, but scaling a single-instance store is not a fix in reality.",
    "auth_failure": "revoked database roles: the backend's revert_config re-applies the saved "
                    "Service/ConfigMap and does not restore the roles; only clear() does.",
}


def can_inject(topology: str, fault: str, svc: str, matched_only: bool = True) -> bool:
    """Whether `fault` can be injected on `svc` (and, if matched_only, has the simulator's
    remedy on the cluster)."""
    kind = TOPOLOGIES[topology].kinds[svc]
    if fault not in SUPPORTED[topology] and (matched_only or fault not in UNMATCHED):
        return False
    if fault in ("auth_failure", "io_saturation"):     # need a store with a volume / users
        return kind == "store" and topology == "hotel_reservation"
    if fault == "cpu_saturation":
        return kind != "store"
    return True
