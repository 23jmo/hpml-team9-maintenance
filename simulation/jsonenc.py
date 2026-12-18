"""Rebuild the RL observation from tool results (JSON) alone.

The simulator computes its encoding from exact internal readings. A policy
deployed on a real cluster only gets JSON back from the tools, so this module
turns JSON results into the same features: same layout, same scaling, same
"known" flags and ages. Tests check that, run on the simulator's own JSON, it
matches the internal encoding (up to the rounding in the JSON).

Log lines are classified with regular expressions that cover the simulator's
templates and the usual wording of real services (gRPC status strings, Go and
Java runtime errors, MongoDB and Redis auth errors). This is the part most
likely to need tuning on a new app: check `classify_line` on its real logs.
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import encoding as E
from . import model as M
from .topologies import Topology

OWN_PATTERNS = (
    (M.LG_PANIC, re.compile(r"panic:|fatal error|segmentation fault|unhandled exception|"
                            r"traceback \(most recent", re.I)),
    (M.LG_MEMORY, re.compile(r"heap usage|gc overhead|out ?of ?memory|oomkill|memory limit", re.I)),
    (M.LG_AUTH_REJECTED, re.compile(r"authentication failed|auth(entication)? error.*client|"
                                    r"usernotfound|insufficient privileges", re.I)),
    (M.LG_SLOW, re.compile(r"slow request|handled in \d+ ?ms", re.I)),
)
CALL_PATTERNS = (
    (M.LC_REFUSED, re.compile(r"connection refused|no healthy upstream|code = unavailable", re.I)),
    (M.LC_AUTH, re.compile(r"unauthori[sz]ed|requires authentication|not authorized|"
                           r"noauth|auth(entication)? failed", re.I)),
    (M.LC_TIMEOUT, re.compile(r"deadline ?exceeded|i/o timeout|timed out|context canceled", re.I)),
    (M.LC_UPSTREAM, re.compile(r"returned an error|code = internal|code = unknown|upstream", re.I)),
    (M.LC_SLOW, re.compile(r"call to .* took \d+ ?ms", re.I)),
)
CALL_WORDS = re.compile(r"\b(call|calling|query|failed to call|request to|dial)\b", re.I)


def classify_line(line: str, callees: list[str]):
    """('call', callee, template) for a line about a call, ('own', template) for a line
    about the service itself, or None."""
    low = line.lower()
    for cal in sorted(callees, key=len, reverse=True):
        if cal.lower() in low:
            for tmpl, pat in CALL_PATTERNS:
                if pat.search(line):
                    return ("call", cal, tmpl)
    for tmpl, pat in OWN_PATTERNS:
        if pat.search(line):
            return ("own", tmpl)
    return None


def _ratio(x, base, lo, hi):
    if x is None or base is None or base <= 0 or x <= 0:
        return 0.0
    return min(max(math.log10(x / base), lo), hi)


class JsonEncoder:
    """Accumulates tool results and produces the policy's observation vector."""

    def __init__(self, topo: Topology, max_steps: int = 40):
        self.topo, self.max_steps = topo, max_steps
        self.names = list(topo.nodes)
        n = topo.n
        self.K = np.zeros((n, E.F), dtype=np.float64)
        self.read_t = {b: [-1] * n for b, _ in E.BLOCKS}
        self.alerts_t, self.changes_t, self.n_alerts = -1, -1, 0
        self.last_write = [(-1, -1)] * n
        entry = topo.index(topo.entry)
        for i in range(n):
            o = E.OFF["static"]
            self.K[i, o:o + 5] = (topo.kinds[topo.nodes[i]] == "store", i == entry,
                                  topo.depth(i) / 3.0, len(topo.callers(i)) / 5.0,
                                  len(topo.callees(i)) / 7.0)

    def _mark(self, block, i, t):
        self.K[i, E.OFF[block]] = 1.0
        self.read_t[block][i] = t

    def update(self, tool: str, service: str | None, result: dict, t: int):
        """Record the result of a tool called at time t (before time advanced)."""
        K = self.K
        if "error" in result and tool not in ("get_logs", "get_traces"):
            return
        if tool == "list_alerts":
            o = E.OFF["alert"]
            K[:, o + 2:o + 2 + len(M.ALERTS)] = 0.0
            for i in range(self.topo.n):
                self._mark("alert", i, t)
            for a in result["alerts"]:
                if a["service"] in self.names and a["alert"] in M.ALERTS:
                    K[self.names.index(a["service"]), o + 2 + M.ALERTS.index(a["alert"])] = 1.0
            self.alerts_t, self.n_alerts = t, len(result["alerts"])
            return
        if tool == "get_recent_changes":
            o = E.OFF["change"]
            K[:, o + 2:o + 8] = 0.0
            for i in range(self.topo.n):
                self._mark("change", i, t)
            seen = set()
            for c in result["changes"]:                  # newest first
                if c["service"] not in self.names:
                    continue
                j, kind = self.names.index(c["service"]), c["kind"]
                ago = c["minutes_ago"] * 60.0 / M.STEP_SECONDS
                if c["by"] == "you":
                    K[j, o + 7] = 1.0
                elif kind == "deploy" and (j, kind) not in seen:
                    K[j, o + 2], K[j, o + 3] = 1.0, ago / M.CHANGE_HORIZON
                elif kind == "config" and (j, kind) not in seen:
                    K[j, o + 4], K[j, o + 5] = 1.0, ago / M.CHANGE_HORIZON
                elif kind == "scale":
                    K[j, o + 6] = 1.0
                seen.add((j, kind))
            self.changes_t = t
            return
        if tool in ("restart", "scale", "rollback", "revert_config"):
            if result.get("status") == "accepted":
                self.last_write[self.names.index(service)] = (
                    t, ("restart", "scale", "rollback", "revert_config").index(tool))
            return
        if service not in self.names:
            return
        i = self.names.index(service)
        if tool == "get_service_health":
            o = E.OFF["health"]
            self._mark("health", i, t)
            n = result.get("normal", {})
            if result.get("status") == "no data":
                down = result.get("reason") == "scrape target down"
                K[i, o + 2:o + 7] = (float(down), 1.0, 0.0, 0.0, 0.0)
            else:
                K[i, o + 2:o + 7] = (0.0, 0.0, result["error_rate"] or 0.0,
                                     _ratio(result["p99_latency_ms"], n.get("p99_latency_ms"), -1, 2),
                                     _ratio(result["request_rate_rps"], n.get("request_rate_rps"), -2, 1))
        elif tool == "get_metrics":
            o = E.OFF["metric"]
            self._mark("metric", i, t)
            series = [result["cpu_utilization_pct"], result["memory_utilization_pct"],
                      result["io_utilization_pct"]]
            last, slope, none = [], [], 0
            for s in series:
                vals = [v / 100.0 for v in s if v is not None]
                none += len(s) - len(vals)
                last.append(vals[-1] if vals else 0.0)
                slope.append(vals[-1] - vals[0] if len(vals) >= 2 else 0.0)
            total = sum(len(s) for s in series) or 1
            K[i, o + 2:o + 10] = (*last, *slope, none / total, float(series[0][-1] is None))
        elif tool == "get_pod_status":
            o = E.OFF["status"]
            self._mark("status", i, t)
            pods = result["pods"]
            statuses = [p["status"] for p in pods]
            code = M.ST_RUNNING
            if result.get("rollout") == "in progress":
                code = M.ST_ROLLING
            else:
                for name in ("CrashLoopBackOff", "ContainerCreating", "NotReady", "OOMKilled"):
                    if name in statuses:
                        code = M.STATUS.index(name)
                        break
            K[i, o + 2:o + 2 + len(M.STATUS)] = 0.0
            K[i, o + 2 + code] = 1.0
            b = o + 2 + len(M.STATUS)
            reps = max(result["replicas"], 1)
            restarts = max((p["restarts"] for p in pods), default=0)
            K[i, b:b + 3] = (result["ready"] / reps, math.log1p(restarts) / 3.0,
                             result["replicas"] / M.MAX_REPLICAS)
            terms = {p["last_termination"] for p in pods}
            term = 1 if "OOMKilled" in terms else (2 if "Error" in terms else 0)
            K[i, b + 3:b + 6] = 0.0
            K[i, b + 3 + term] = 1.0
        elif tool == "get_logs":
            o = E.OFF["logs"]
            self._mark("logs", i, t)
            callees = [self.names[j] for j in self.topo.callees(i)]
            if "error" in result:
                K[i, o + 2:o + 8] = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                return
            own = [0.0] * len(M.LOG_OWN)
            calls = {c: -1 for c in callees}
            clutter = 0.0
            for line in result["lines"]:
                cls = classify_line(line, callees)
                if cls is None:
                    clutter = 1.0
                elif cls[0] == "own":
                    own[cls[1]] = 1.0
                elif calls[cls[1]] < 0:
                    calls[cls[1]] = cls[2]
            K[i, o + 2:o + 8] = (0.0, *own, clutter)
            oi = E.OFF["inbound"]
            for cal, tmpl in calls.items():
                j = self.names.index(cal)
                self._mark("inbound", j, t)
                K[j, oi + 2:oi + 2 + len(M.LOG_CALL)] = 0.0
                if tmpl >= 0:
                    K[j, oi + 2 + tmpl] = 1.0
        elif tool == "get_traces":
            if "error" in result:
                return
            o = E.OFF["trace"]
            for c in result["calls"]:
                if c["to"] not in self.names:
                    continue
                if c.get("note") or c.get("error_rate") is None:
                    continue                  # no calls on this edge just now: no evidence
                if c.get("protocol") == "tcp":
                    # Plain TCP store: errors only; no latency, which is not "no server span".
                    j = self.names.index(c["to"])
                    self._mark("trace", j, t)
                    K[j, o + 2:o + 6] = (c["error_rate"], 0.0, 0.0, 0.0)
                    continue
                j = self.names.index(c["to"])
                self._mark("trace", j, t)
                sl = c["callee_server_p99_ms"]
                K[j, o + 2:o + 6] = (c["error_rate"] or 0.0,
                                     _ratio(c["p99_latency_ms"], c["normal_p99_ms"], -1, 2),
                                     _ratio(c["p99_latency_ms"], sl, 0, 2) if sl is not None else 0.0,
                                     float(sl is None))

    def encode(self, t: int) -> np.ndarray:
        K = self.K.copy()
        for block, _ in E.BLOCKS:
            if block in ("static", "mine"):
                continue
            o = E.OFF[block]
            for i in range(self.topo.n):
                rt = self.read_t[block][i]
                K[i, o + 1] = min(t - rt, E.AGE_CAP) / E.AGE_CAP if rt >= 0 else 0.0
        o = E.OFF["mine"]
        for i in range(self.topo.n):
            wt, kind = self.last_write[i]
            K[i, o:o + 6] = 0.0
            if wt >= 0:
                K[i, o] = 1.0
                K[i, o + 1] = min(t - wt, E.AGE_CAP) / E.AGE_CAP
                K[i, o + 2 + kind] = 1.0
        g = np.array([t / self.max_steps, float(self.alerts_t >= 0),
                      min(t - self.alerts_t, E.AGE_CAP) / E.AGE_CAP if self.alerts_t >= 0 else 0.0,
                      float(self.changes_t >= 0), min(self.n_alerts, 10) / 10.0])
        return np.concatenate([g, K.reshape(-1)]).astype(np.float32)
