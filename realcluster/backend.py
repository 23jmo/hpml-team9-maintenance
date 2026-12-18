"""The SRE tool catalog answered from a real Kubernetes cluster.

Sources (see cluster/README.md for how they are installed):
- pod status, deploy history, recent changes: the Kubernetes API (kubectl);
- logs: `kubectl logs`;
- CPU and memory: metrics-server (`kubectl top`), sampled every 30 s by a
  background thread so get_metrics can return a 3-minute window; utilization
  is usage over the container limit. Disk I/O has no source here and is
  reported as no data;
- request rate, error rate and p99 latency per service (server side) and per
  call edge (client side): Linkerd's proxy metrics in Prometheus. The PromQL
  lives in QUERIES so another mesh or exporter can be swapped in.

Results have the same JSON shape as the simulator's (simulation/tools.py), so
the same agent and the same MCP server work on both. Write tools only change
the cluster when the backend was created with allow_writes=True.
"""
from __future__ import annotations

import re
import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone

from simulation import model as M
from simulation import tools as T
from simulation.topologies import TOPOLOGIES

from .clients import Kubectl, Prometheus

# Linkerd proxy metrics. {ns}, {svc}, {dst} and {w} (window) are filled in.
QUERIES = {
    "rps": 'sum(rate(request_total{{namespace="{ns}",deployment="{svc}",direction="inbound",route_name!="probe",srv_port!="4191"}}[{w}]))',
    "err": ('sum(rate(response_total{{namespace="{ns}",deployment="{svc}",direction="inbound",'
            'route_name!="probe",srv_port!="4191",classification="failure"}}[{w}])) / sum(rate(response_total{{namespace="{ns}",'
            'deployment="{svc}",direction="inbound",route_name!="probe",srv_port!="4191"}}[{w}]))'),
    "p99": ('histogram_quantile(0.99, sum(rate(response_latency_ms_bucket{{namespace="{ns}",'
            'deployment="{svc}",direction="inbound",route_name!="probe",srv_port!="4191"}}[{w}])) by (le))'),
    "edge_err": ('sum(rate(response_total{{namespace="{ns}",deployment="{svc}",direction="outbound",'
                 'dst_deployment="{dst}",classification="failure"}}[{w}])) / sum(rate(response_total'
                 '{{namespace="{ns}",deployment="{svc}",direction="outbound",dst_deployment="{dst}"}}[{w}]))'),
    # Plain TCP (Redis, MongoDB): connections instead of requests, failed closes as errors.
    # Connections are long-lived, so traffic is measured as kB/s read (reported in the
    # request_rate field; alerts only compare it to its own normal value).
    "tcp_rps": ('sum(rate(tcp_read_bytes_total{{namespace="{ns}",deployment="{svc}",'
                'direction="inbound",srv_port!="4191"}}[{w}])) / 1000'),
    "tcp_err": ('sum(rate(tcp_close_total{{namespace="{ns}",deployment="{svc}",direction="inbound",'
                'errno!=""}}[{w}])) / sum(rate(tcp_close_total{{namespace="{ns}",deployment="{svc}",'
                'direction="inbound"}}[{w}]))'),
    "edge_tcp_err": ('sum(rate(tcp_close_total{{namespace="{ns}",deployment="{svc}",direction="outbound",'
                     'dst_deployment="{dst}",errno!=""}}[{w}])) / sum(rate(tcp_close_total{{namespace="{ns}",'
                     'deployment="{svc}",direction="outbound",dst_deployment="{dst}"}}[{w}]))'),
    "edge_tcp_open": ('sum(tcp_open_connections{{namespace="{ns}",deployment="{svc}",direction="outbound",'
                      'dst_deployment="{dst}"}})'),
    "edge_p99": ('histogram_quantile(0.99, sum(rate(response_latency_ms_bucket{{namespace="{ns}",'
                 'deployment="{svc}",direction="outbound",dst_deployment="{dst}"}}[{w}])) by (le))'),
    # Route-level client metrics: keep the destination Service even when it has no
    # endpoints, and count proxy failures (FAIL_FAST, LOAD_SHED, timeouts).
    "route_err": ('((sum(rate(outbound_http_route_request_statuses_total{{namespace="{ns}",deployment="{svc}",'
                  'parent_name="{dst}",error!=""}}[{w}])) or vector(0)) + (sum(rate('
                  'outbound_http_route_request_statuses_total{{namespace="{ns}",deployment="{svc}",'
                  'parent_name="{dst}",http_status=~"5.."}}[{w}])) or vector(0))) / sum(rate('
                  'outbound_http_route_request_statuses_total{{namespace="{ns}",deployment="{svc}",'
                  'parent_name="{dst}"}}[{w}]))'),
    "route_p99": ('1000 * histogram_quantile(0.99, sum(rate(outbound_http_route_request_duration_seconds_bucket'
                  '{{namespace="{ns}",deployment="{svc}",parent_name="{dst}"}}[{w}])) by (le))'),
}
NOW, NORMAL = "1m", "30m offset 15m"


def _q(name, ns, svc, dst="", w=NOW):
    expr = QUERIES[name].format(ns=ns, svc=svc, dst=dst, w=w.split(" ")[0])
    if " offset " in w:
        off = w.split(" offset ")[1]
        expr = expr.replace(f"[{w.split(' ')[0]}]", f"[{w.split(' ')[0]}] offset {off}")
    return expr


def _cpu_millis(q: str) -> float:
    q = str(q)
    return float(q[:-1]) if q.endswith("m") else float(q) * 1000.0


def _mem_mib(q: str) -> float:
    q = str(q)
    units = {"Ki": 1 / 1024, "Mi": 1.0, "Gi": 1024.0, "K": 1 / 1024 / 1.024, "M": 1 / 1.048576,
             "G": 1024 / 1.073741824}
    for u, f in units.items():
        if q.endswith(u):
            return float(q[:-len(u)]) * f
    return float(q) / 2**20


def _age(ts: str) -> float:
    """Minutes since an RFC 3339 timestamp."""
    t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - t).total_seconds() / 60.0


WAITING = {"CrashLoopBackOff": "CrashLoopBackOff", "ContainerCreating": "ContainerCreating",
           "ImagePullBackOff": "CrashLoopBackOff", "ErrImagePull": "CrashLoopBackOff",
           "PodInitializing": "ContainerCreating", "CreateContainerConfigError": "CrashLoopBackOff",
           "CreateContainerError": "CrashLoopBackOff", "RunContainerError": "CrashLoopBackOff"}


class KubernetesBackend:
    def __init__(self, topology: str, namespace: str = "default",
                 prometheus: str = "http://localhost:9090", jaeger: str | None = None,
                 allow_writes: bool = False, kubectl: Kubectl | None = None,
                 prom: Prometheus | None = None, pace_seconds: float = 0.0,
                 sample_metrics: bool = True):
        self.topo = TOPOLOGIES[topology]
        self.ns = namespace
        self.k = kubectl or Kubectl(namespace)
        self.p = prom or Prometheus(prometheus)
        self.allow_writes, self.pace = allow_writes, pace_seconds
        self.samples = {s: deque(maxlen=M.WINDOW) for s in self.topo.nodes}
        self.agent_changes: list[tuple[float, str, str]] = []     # (time, service, kind)
        self.golden = {}
        self.changes_since: float | None = None   # ignore changes older than this (epoch s)
        # Deploys made by the injection, {service: (time, revision)}, set by the evaluator from
        # revision numbers before injecting and at the page (revisions(), mark_injected_deploys).
        # When set, it replaces the heuristics below for deploys: Kubernetes reuses an old
        # ReplicaSet when the same broken template is applied again, so neither a new ReplicaSet
        # nor the Progressing reason reliably shows the second and later injections.
        self.injected_deploys: dict | None = None
        self.baselines: dict = {}          # svc -> (p99, rps); (svc, dst) -> p99
        self.page_alerts = None
        self._stop = threading.Event()
        if sample_metrics:
            self._thread = threading.Thread(target=self._sampler, daemon=True)
            self._thread.start()

    # ----- backend interface ----------------------------------------------------------
    def services(self) -> list[str]:
        return list(self.topo.nodes)

    def briefing(self) -> str:
        import json
        lines = [f"Application: {self.topo.name}. User traffic enters at {self.topo.entry}.",
                 "Service graph (caller -> callees):"]
        for i, node in enumerate(self.topo.nodes):
            callees = [self.topo.nodes[j] for j in self.topo.callees(i)]
            lines.append(f"  {node} ({self.topo.kinds[node]})"
                         + (f" -> {', '.join(callees)}" if callees else ""))
        lines += ["Page (alerts firing when you were paged):", json.dumps(self.page())]
        return "\n".join(lines)

    def page(self) -> dict:
        if self.page_alerts is None:
            self.page_alerts = self.list_alerts()
        return self.page_alerts

    def call(self, tool: str, service: str | None = None, summary: str | None = None) -> dict:
        t0 = time.monotonic()
        try:
            if tool in T.SERVICE_TOOLS and service not in self.topo.nodes:
                return {"error": f"unknown service {service!r}"}
            out = self._dispatch(tool, service, summary)
        except Exception as e:                                  # report, do not crash the agent
            out = {"error": f"{type(e).__name__}: {e}"}
        if self.pace:
            time.sleep(max(0.0, self.pace - (time.monotonic() - t0)))
        return out

    def _dispatch(self, tool, svc, summary):
        if tool == "get_service_health":
            return self.health(svc)
        if tool == "get_metrics":
            return self.metrics(svc)
        if tool == "get_pod_status":
            return self.pod_status(svc)
        if tool == "get_logs":
            return self.logs(svc)
        if tool == "get_traces":
            return self.traces(svc)
        if tool == "list_alerts":
            return self.list_alerts()
        if tool == "get_recent_changes":
            return self.changes()
        if tool in T.WRITE_TOOLS:
            return self.write(tool, svc)
        if tool == "wait":
            time.sleep(M.STEP_SECONDS if not self.pace else 0)
            return {"status": "ok", "waited_seconds": M.STEP_SECONDS}
        if tool == "escalate":
            return {"status": "escalated", "summary": summary or ""}
        if tool == "resolve_incident":
            return {"status": "closed"}
        return {"error": f"unknown tool {tool}"}

    # ----- reads ---------------------------------------------------------------------------
    def _health_values(self, svc, window=NOW):
        rps = self.p.scalar(_q("rps", self.ns, svc, w=window))
        if rps is None:                      # plain TCP service (a store)
            return (self.p.scalar(_q("tcp_err", self.ns, svc, w=window)), None,
                    self.p.scalar(_q("tcp_rps", self.ns, svc, w=window)))
        return (self.p.scalar(_q("err", self.ns, svc, w=window)),
                self.p.scalar(_q("p99", self.ns, svc, w=window)), rps)

    BASELINE_WINDOWS = ("1m", "1m offset 1m", "1m offset 2m")

    def capture_baseline(self):
        """Remember current values as normal (call while healthy). Used when the
        Prometheus history is too short for the NORMAL window.

        Request rate: the lowest of the last three 1-minute windows, so load that ended a
        minute ago (the previous experiment's) does not inflate it: an inflated normal
        rate would fire TrafficDrop for the whole next experiment. Latency: the median of
        the three, since p99 is noisy and the lowest window can be far below typical
        (a frontend p99 dip to 18 ms, against 150-190 ms at rest, made every later
        reading look like HighLatency for a whole trial)."""
        lo = lambda xs: min((x for x in xs if x is not None), default=None)

        def mid(xs):
            xs = sorted(x for x in xs if x is not None)
            return xs[len(xs) // 2] if xs else None
        for svc in self.topo.nodes:
            vals = [self._health_values(svc, w) for w in self.BASELINE_WINDOWS]
            self.baselines[svc] = (mid(v[1] for v in vals), lo(v[2] for v in vals))
            for j in self.topo.callees(self.topo.index(svc)):
                dst = self.topo.nodes[j]
                self.baselines[(svc, dst)] = mid(self._edge(svc, dst, w)[1]
                                                 for w in self.BASELINE_WINDOWS)

    def _normal(self, svc):
        """Normal values: the baseline captured at the start of an experiment when there is
        one (load may have changed since the Prometheus history), else the history."""
        if svc in self.baselines:
            b99, brps = self.baselines[svc]
            if b99 is not None or brps is not None:
                return b99, brps
        _, n99, nrps = self._health_values(svc, NORMAL)
        return n99, nrps

    def health(self, svc) -> dict:
        err, p99, rps = self._health_values(svc)
        n99, nrps = self._normal(svc)
        out = {"service": svc, "window": "1m",
               "normal": {"p99_latency_ms": n99 and round(n99, 3),
                          "request_rate_rps": nrps and round(nrps, 2)}}
        ready = sum(self._ready(p) for p in self.k.pods(svc))
        if ready == 0:
            return {**out, "status": "no data", "reason": "scrape target down"}
        if rps is None:
            return {**out, "status": "no data", "reason": "query returned no samples"}
        return {**out, "error_rate": round(err or 0.0, 4), "p99_latency_ms": p99 and round(p99, 3),
                "request_rate_rps": round(rps, 2)}

    def _limits(self, svc):
        dep = self.k.deployment(svc)
        cpu = mem = 0.0
        for c in dep["spec"]["template"]["spec"]["containers"]:
            lim = (c.get("resources") or {}).get("limits") or {}
            cpu += _cpu_millis(lim["cpu"]) if "cpu" in lim else 0.0
            mem += _mem_mib(lim["memory"]) if "memory" in lim else 0.0
        return cpu or None, mem or None

    def _sample(self, svc):
        try:
            rows = self.k.top(svc)
        except RuntimeError:
            rows = []
        if not rows:
            return (None, None, None)
        cpu_lim, mem_lim = self._limits(svc)
        replicas = len(rows)
        cpu = sum(r[1] for r in rows) / (cpu_lim * replicas) if cpu_lim else None
        mem = sum(r[2] for r in rows) / (mem_lim * replicas) if mem_lim else None
        return (cpu and min(cpu, 1.0), mem and min(mem, 1.0), None)

    def _sampler(self):
        while not self._stop.is_set():
            for svc in self.topo.nodes:
                try:
                    self.samples[svc].append(self._sample(svc))
                except Exception:
                    self.samples[svc].append((None, None, None))
            self._stop.wait(M.STEP_SECONDS)

    def metrics(self, svc) -> dict:
        rows = list(self.samples[svc]) or [self._sample(svc)]
        rows = [(None, None, None)] * (M.WINDOW - len(rows)) + rows
        return T.render_metrics(svc, [[r[m] for r in rows] for m in range(3)])

    @staticmethod
    def _ready(pod) -> bool:
        return all(c.get("ready") for c in pod.get("status", {}).get("containerStatuses", [])
                   ) and bool(pod.get("status", {}).get("containerStatuses"))

    def pod_status(self, svc) -> dict:
        pods, out = self.k.pods(svc), []
        dep = self.k.deployment(svc)
        for pod in pods:
            st = pod.get("status", {})
            cs = (st.get("containerStatuses") or [{}])
            main = cs[0]
            waiting = (main.get("state") or {}).get("waiting", {}).get("reason")
            reasons = [((c.get("lastState") or {}).get("terminated") or {}).get("reason") for c in cs]
            terminated = "OOMKilled" if "OOMKilled" in reasons else next((r for r in reasons if r), None)
            status = WAITING.get(waiting, "Running" if self._ready(pod) else "NotReady")
            if st.get("phase") == "Pending" and not waiting:
                status = "ContainerCreating"
            out.append({"name": pod["metadata"]["name"], "status": status,
                        "ready": self._ready(pod), "restarts": sum(c.get("restartCount", 0) for c in cs),
                        "last_termination": terminated if terminated in ("OOMKilled", "Error") else "none"})
        res = {"service": svc, "replicas": dep["spec"].get("replicas", len(pods)),
               "ready": sum(p["ready"] for p in out), "pods": out}
        cond = {c["type"]: c for c in dep.get("status", {}).get("conditions", [])}
        if dep.get("status", {}).get("updatedReplicas", 0) < dep["spec"].get("replicas", 0) or \
                cond.get("Progressing", {}).get("reason") == "ReplicaSetUpdated":
            res["rollout"] = "in progress"
        return res

    def _ip_names(self) -> dict:
        if not hasattr(self, "_ipmap"):
            try:
                items = self.k.json("get", "services")["items"]
                self._ipmap = {it["spec"].get("clusterIP"): it["metadata"]["name"] for it in items
                               if it["metadata"]["name"] in self.topo.nodes}
            except Exception:
                self._ipmap = {}
        return self._ipmap

    def _restarted_recently(self, svc, minutes: float) -> bool:
        for pod in self.k.pods(svc):
            for c in pod.get("status", {}).get("containerStatuses", []):
                done = ((c.get("lastState") or {}).get("terminated") or {}).get("finishedAt")
                if done and _age(done) <= minutes:
                    return True
        return False

    LOG_PRIORITY = re.compile(r"(error|fatal|panic|exception|refused|deadline|timeout|unauthori|"
                              r"denied|oom|warn)", re.IGNORECASE)

    def logs(self, svc) -> dict:
        if not any(self._ready(p) for p in self.k.pods(svc)):
            try:
                text = self.k.logs(svc, since="5m")
            except RuntimeError:
                return {"service": svc, "error": "container not running: no logs available"}
        else:
            text = self.k.logs(svc, since="5m")
        names = self._ip_names()
        counts = Counter()
        order = []
        for line in text.splitlines():
            hits = {names[ip] for ip in re.findall(r"\b(\d+\.\d+\.\d+\.\d+)\b", line) if ip in names}
            if hits:                                  # name the services behind ClusterIPs
                line = f"[-> {', '.join(sorted(hits))}] {line}"
            key = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|"
                         r"\d{4}-\d\d-\d\dT[\d:.]+Z?|\b\d+(\.\d+)?(ms|s)?\b", "#", line).strip()[:300]
            if not key:
                continue
            if key not in counts:
                order.append((key, line.strip()[:300]))
            counts[key] += 1
        ranked = sorted(order, key=lambda kv: (not self.LOG_PRIORITY.search(kv[0]), -counts[kv[0]]))
        lines = [f"{line} (x{counts[key]})" if counts[key] > 1 else line for key, line in ranked[:30]]
        return {"service": svc, "since": "5m", "lines": lines}

    def _edge(self, svc, dst, w=NOW):
        """(error rate, p99 ms) seen by svc calling dst: the worse of the two metric
        families for errors, the classic one for latency when it exists."""
        errs = [v for v in (self.p.scalar(_q("edge_err", self.ns, svc, dst, w)),
                            self.p.scalar(_q("route_err", self.ns, svc, dst, w))) if v is not None]
        p99 = self.p.scalar(_q("edge_p99", self.ns, svc, dst, w))
        if p99 is None:
            p99 = self.p.scalar(_q("route_p99", self.ns, svc, dst, w))
        return (max(errs) if errs else None), p99

    def traces(self, svc) -> dict:
        i = self.topo.index(svc)
        calls = []
        for j in self.topo.callees(i):
            dst = self.topo.nodes[j]
            err, p99 = self._edge(svc, dst)
            if err is None and p99 is None:
                if self.topo.kinds[dst] != "store":
                    calls.append({"to": dst, "error_rate": None, "p99_latency_ms": None,
                                  "callee_server_p99_ms": None, "normal_p99_ms": None,
                                  "note": "no calls in the last minute"})
                    continue
                # Plain TCP store: no per-request latency, errors from failed connections.
                if not self.p.scalar(_q("edge_tcp_open", self.ns, svc, dst)):
                    continue
                err = self.p.scalar(_q("edge_tcp_err", self.ns, svc, dst))
                calls.append({"to": dst, "error_rate": round(err or 0.0, 4), "p99_latency_ms": None,
                              "callee_server_p99_ms": None, "normal_p99_ms": None, "protocol": "tcp"})
                continue
            normal = self.baselines.get((svc, dst))
            if normal is None:
                _, normal = self._edge(svc, dst, NORMAL)
            calls.append({"to": dst, "error_rate": round(err or 0.0, 4),
                          "p99_latency_ms": p99 and round(p99, 3),
                          "callee_server_p99_ms": (lambda v: v and round(v, 3))(
                              self.p.scalar(_q("p99", self.ns, dst))),
                          "normal_p99_ms": normal and round(normal, 3)})
        if not calls:
            return {"service": svc, "error": "no spans in the last 5m (service receives no traffic)"}
        return {"service": svc, "calls": calls}

    def list_alerts(self) -> dict:
        """The simulator's alert rules evaluated on live data."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as pool:
            healths = dict(zip(self.topo.nodes, pool.map(self.health, self.topo.nodes)))
            statuses = dict(zip(self.topo.nodes, pool.map(self.pod_status, self.topo.nodes)))
        alerts = []
        for svc in self.topo.nodes:
            h = healths[svc]
            if h.get("reason") == "scrape target down":
                alerts.append((svc, "TargetDown", 1.0, f"{svc}: all scrape targets down"))
            elif "error_rate" in h:
                n = h["normal"]
                if h["error_rate"] > M.ERR_ALERT:
                    alerts.append((svc, "HighErrorRate", h["error_rate"],
                                   f"{svc}: error rate {100 * h['error_rate']:.1f}% > 5%"))
                if h["p99_latency_ms"] and n["p99_latency_ms"] and \
                        h["p99_latency_ms"] > M.LAT_ALERT * n["p99_latency_ms"]:
                    alerts.append((svc, "HighLatency", h["p99_latency_ms"],
                                   f"{svc}: p99 latency {h['p99_latency_ms']:.0f}ms > 3x normal"))
                if n["request_rate_rps"] and h["request_rate_rps"] < M.TRAFFIC_ALERT * n["request_rate_rps"]:
                    alerts.append((svc, "TrafficDrop", h["request_rate_rps"],
                                   f"{svc}: request rate {h['request_rate_rps']:.1f}/s < 30% of normal"))
            st = statuses[svc]
            # As in the simulator: crash-looping now, or a container restarted in the
            # last two steps (an old OOM kill alone does not keep the alert firing).
            if any(p["status"] == "CrashLoopBackOff" for p in st["pods"]) or \
                    self._restarted_recently(svc, minutes=2 * M.STEP_SECONDS / 60):
                alerts.append((svc, "PodCrashLooping", float(max(p["restarts"] for p in st["pods"])),
                               f"{svc}: containers restarting"))
            cpu, mem, _ = (list(self.samples[svc])[-1] if self.samples[svc] else (None, None, None))
            if mem is not None and mem > M.UTIL_ALERT:
                alerts.append((svc, "HighMemory", mem, f"{svc}: memory {100 * mem:.0f}% of limit"))
            if cpu is not None and cpu > M.UTIL_ALERT:
                alerts.append((svc, "HighCPU", cpu, f"{svc}: CPU {100 * cpu:.0f}% of limit"))
        return {"alerts": [{"alert": a, "service": s, "value": round(v, 4), "summary": text}
                           for s, a, v, text in alerts]}

    def _mine(self, svc, ago: float, kinds) -> bool:
        """Was a change `ago` minutes old made by the agent's own write (one of `kinds`)?"""
        return any(s == svc and kind in kinds and abs((time.time() - t) / 60.0 - ago) < 1.5
                   for t, s, kind in self.agent_changes)

    def _service_changes(self, svc) -> list[dict]:
        """Deploys and config changes to one service in the last hour that the agent did not
        make itself (its restarts, scales, rollbacks and reverts are listed as "you")."""
        rows = []
        deploy_writes = ("restart", "rollback", "scale")
        if self.injected_deploys is not None:
            if svc in self.injected_deploys:
                t, rev = self.injected_deploys[svc]
                rows.append({"service": svc, "kind": "deploy",
                             "minutes_ago": round((time.time() - t) / 60.0, 1),
                             "by": "ci-bot", "detail": f"rollout to revision {rev}"})
            return self._since(rows + self._config_changes(svc))
        # A rollout, dated by the Deployment's Progressing condition (updated on every
        # rollout, also when Kubernetes reuses an older ReplicaSet for the same template).
        dep = self.k.deployment(svc)
        cond = {c["type"]: c for c in dep.get("status", {}).get("conditions", [])}
        prog = cond.get("Progressing", {})
        if prog.get("lastUpdateTime") and prog.get("reason") in ("NewReplicaSetAvailable",
                                                                  "ReplicaSetUpdated"):
            ago = _age(prog["lastUpdateTime"])
            if ago <= 60 and not self._mine(svc, ago, deploy_writes):
                rev = dep["metadata"].get("annotations", {}).get(
                    "deployment.kubernetes.io/revision", "?")
                rows.append({"service": svc, "kind": "deploy", "minutes_ago": round(ago, 1),
                             "by": "ci-bot", "detail": f"rollout to revision {rev}"})
        # A new ReplicaSet (in creation order, so a rollback, which reuses an old one, does
        # not hide the deploy it undid).
        rss = sorted(self.k.replicasets(svc), key=lambda r: r["metadata"]["creationTimestamp"])
        for prev, rs in reversed(list(zip(rss, rss[1:]))):
            if any(r["kind"] == "deploy" for r in rows):
                break
            ago = _age(rs["metadata"]["creationTimestamp"])
            if ago <= 60 and not self._mine(svc, ago, deploy_writes):
                old = prev["spec"]["template"]["spec"]["containers"][0]["image"]
                new = rs["spec"]["template"]["spec"]["containers"][0]["image"]
                rows.append({"service": svc, "kind": "deploy", "minutes_ago": round(ago, 1),
                             "by": "ci-bot", "detail": f"image {old} -> {new}"})
        return self._since(rows + self._config_changes(svc))

    def _config_changes(self, svc) -> list[dict]:
        rows = []
        for kind in ("service", "configmap"):
            try:
                # managedFields (who changed what, when) are hidden unless asked for.
                obj = self.k.json("get", kind, svc, "--show-managed-fields")
            except RuntimeError:
                continue
            ages = [_age(f["time"]) for f in obj["metadata"].get("managedFields", [])
                    if f.get("operation") == "Update" and f.get("time")]
            ages = [a for a in ages if not self._mine(svc, a, ("revert_config",))]
            if ages and min(ages) <= 60:
                rows.append({"service": svc, "kind": "config", "minutes_ago": round(min(ages), 1),
                             "by": "platform-team", "detail": f"{kind} {svc} updated"})
        return rows

    def revisions(self) -> dict:
        """{service: Deployment revision}; every rollout raises it, reused ReplicaSet or not."""
        out = {}
        for svc in self.topo.nodes:
            try:
                ann = self.k.deployment(svc)["metadata"].get("annotations", {})
                out[svc] = int(ann.get("deployment.kubernetes.io/revision", "0"))
            except (RuntimeError, ValueError):
                pass
        return out

    def mark_injected_deploys(self, before: dict, t_inject: float):
        """Call at the page, before the agent acts: services whose revision rose since
        `before` (taken just before injecting) were deployed by the injection."""
        after = self.revisions()
        self.injected_deploys = {s: (t_inject, r) for s, r in after.items()
                                 if r > before.get(s, r)}

    def _since(self, rows):
        if self.changes_since is not None:      # an experiment: only its own changes count
            horizon = (time.time() - self.changes_since) / 60.0
            rows = [r for r in rows if r["minutes_ago"] <= horizon]
        return rows

    def changes(self) -> dict:
        rows = []
        for svc in self.topo.nodes:
            rows += self._service_changes(svc)
        for t, svc, kind in self.agent_changes:
            ago = (time.time() - t) / 60.0
            if ago <= 60:
                rows.append({"service": svc, "kind": kind, "minutes_ago": round(ago, 1), "by": "you",
                             "detail": T.CHANGE_DETAIL[M.CHANGE_KINDS.index(kind)].format(svc=svc)})
        rows = self._since(rows)
        rows.sort(key=lambda r: r["minutes_ago"])
        return {"window": "60m", "changes": rows}

    # ----- writes ----------------------------------------------------------------------------
    def snapshot(self):
        """Remember every Service and ConfigMap as last known good (call before injecting faults)."""
        for svc in self.topo.nodes:
            for kind in ("service", "configmap"):
                try:
                    obj = self.k.json("get", kind, svc)
                except RuntimeError:
                    continue
                for k in ("resourceVersion", "uid", "creationTimestamp", "managedFields"):
                    obj["metadata"].pop(k, None)
                obj.pop("status", None)
                self.golden[(kind, svc)] = obj

    def write(self, tool, svc) -> dict:
        if not self.allow_writes:
            return {"status": "rejected", "operation": tool, "service": svc,
                    "reason": "this backend is read-only (start it with allow_writes)"}
        import json
        if tool == "restart":
            self.k.run("rollout", "restart", f"deployment/{svc}")
        elif tool == "scale":
            r = self.k.deployment(svc)["spec"].get("replicas", 1)
            if r >= M.MAX_REPLICAS:
                return {"status": "rejected", "operation": tool, "service": svc, "reason": "at max replicas"}
            self.k.run("scale", f"deployment/{svc}", f"--replicas={r + 1}")
        elif tool == "rollback":
            # As in the simulator: only a recent deploy can be rolled back, once (a second
            # `rollout undo` would flip back to the bad revision).
            if self._did(svc, "rollback") or len(self.k.replicasets(svc)) < 2 or \
                    not any(r["kind"] == "deploy" for r in self._service_changes(svc)):
                return {"status": "rejected", "operation": tool, "service": svc,
                        "reason": "no previous revision"}
            self.k.run("rollout", "undo", f"deployment/{svc}")
        elif tool == "revert_config":
            # As in the simulator: a recent config change (once), or a store's credentials.
            objs = [o for (kind, s), o in self.golden.items() if s == svc]
            store = self.topo.kinds[svc] == "store"
            if not objs or (not store and (self._did(svc, "revert_config") or not any(
                    r["kind"] == "config" for r in self._service_changes(svc)))):
                return {"status": "rejected", "operation": tool, "service": svc,
                        "reason": "nothing to revert"}
            for o in objs:
                self.k.apply(json.dumps(o))
        kind = {"restart": "restart", "scale": "scale", "rollback": "rollback",
                "revert_config": "revert_config"}[tool]
        self.agent_changes.append((time.time(), svc, kind))
        return {"status": "accepted", "operation": tool, "service": svc}

    def _did(self, svc, kind) -> bool:
        return any(s == svc and k == kind for _, s, k in self.agent_changes)

    def close(self):
        self._stop.set()
