"""Hand-written baselines that use only what the agent observes (tool results).

ScriptedSRE follows a standard on-call playbook:
1. Read the page and the recent changes.
2. Localize: starting at the entry, read traces and follow the callee whose
   calls look worst (errors or latency well above normal) until reaching a
   service whose own callees look fine.
3. Diagnose that service from its pod status, logs, metrics, the change log
   and what its callers saw (traces and logs), then apply the matching fix,
   or escalate when no tool fits (network faults) or the evidence is unclear.
4. Wait for the change to land, then verify from the entry again, and resolve
   only when the entry and its calls look normal.

It is a reasonable but imperfect baseline: noise, red herrings, intermittent
leaks and multi-fault incidents trip it up, which leaves room for learned
policies to beat it.
"""
from __future__ import annotations

import math
import random

from . import tools as T

ERR_BAD = 0.05
LAT_BAD = 3.0


def _ratio(x, base):
    if x is None or not base:
        return 1.0
    return x / base


class Policy:
    """Interface: reset(env); act(env) -> action id; observe(env, action, result)."""

    def reset(self, env):
        pass

    def act(self, env) -> int:
        raise NotImplementedError

    def observe(self, env, action: int, result: dict):
        pass


class RandomPolicy(Policy):
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act(self, env) -> int:
        return self.rng.randrange(env.n_actions)


class AlwaysEscalate(Policy):
    def act(self, env) -> int:
        return env.action_id("escalate")


class ScriptedSRE(Policy):
    MAX_STEPS = 32           # escalate rather than run out of time
    DIAG_AGE = 5             # readings used for one diagnosis may be this many steps old

    def reset(self, env):
        self.env = env
        self.page = env.page["alerts"]
        self.changes = None                  # latest get_recent_changes rows
        self.read = {}                       # (tool, service) -> (time, result)
        self.cursor = env.topo.entry         # where localization currently is
        self.visited = set()
        self.suspect = None
        self.pending = None                  # (service, write, time issued)
        self.done_at = None                  # when our last write was confirmed landed
        self.waits = 0
        self.tried = set()                   # (service, write) already applied
        self.attempts = {}                   # (service, write) -> times applied
        self.scaled = {}                     # service -> times scaled
        self.rechecked = set()               # suspects already re-verified from the entry
        self.examined = set()                # alerted services looked at since our last write
        self.benign = set()                  # alerted services that turned out fine
        self.page_alerts = list(self.page)
        self.alert = None
        self.alert_mode = False              # diagnosing a service because of an alert

    # ----- bookkeeping -----------------------------------------------------------
    def observe(self, env, action, result):
        tool, i = T.decode_action(env.n, action)
        svc = None if i is None else env.names[i]
        self.read[(tool, svc)] = (env.t - 1, result)
        # A tool can fail on a real cluster ({"error": ...}); treat that as no information.
        if tool == "get_recent_changes":
            self.changes = result.get("changes", [])
        if tool == "list_alerts":
            self.page = result.get("alerts", [])
        if tool in T.WRITE_TOOLS and result.get("status") == "accepted":
            self.pending = (svc, tool, env.t - 1)
            self.tried.add((svc, tool))
            self.attempts[(svc, tool)] = self.attempts.get((svc, tool), 0) + 1
            if tool == "scale":
                self.scaled[svc] = self.scaled.get(svc, 0) + 1

    def fresh(self, tool, svc, max_age=2):
        """A reading taken recently and after our last write landed."""
        got = self.read.get((tool, svc))
        if got is None:
            return None
        t, result = got
        if self.env.t - t > max_age:
            return None
        if self.done_at is not None and t < self.done_at:
            return None
        return result

    def do(self, tool, svc=None):
        return self.env.action_id(tool, svc)

    # ----- the playbook --------------------------------------------------------------
    def act(self, env) -> int:
        if getattr(self, "env", None) is not env:
            self.reset(env)
        if env.t >= self.MAX_STEPS:
            return self.do("escalate")
        if self.changes is None:
            return self.do("get_recent_changes")
        if self.pending is not None:
            return self._follow_up()
        if self.suspect is None:
            self.alert_mode = False
            step = self._localize()
            if step is not None:
                return step
        if self.suspect == "__healthy__":
            return self._confirm_healthy()
        return self._diagnose(self.suspect)

    def _follow_up(self):
        """After a write: wait until its pods settle, then start over from the entry."""
        svc, tool, t0 = self.pending
        if self.env.t - t0 < 2:
            return self.do("wait")
        st = self.fresh("get_pod_status", svc, max_age=1)
        if st is None or self.read[("get_pod_status", svc)][0] <= t0:
            return self.do("get_pod_status", svc)
        rolling = st.get("rollout") == "in progress" or any(
            p["status"] == "ContainerCreating" for p in st.get("pods", []))
        if rolling and self.env.t - t0 < 6:
            return self.do("wait")
        self.pending = None
        self.done_at = self.env.t
        self.waits = 0
        self.examined = set()
        self.cursor, self.visited, self.suspect = self.env.topo.entry, set(), None
        return self.act(self.env)

    def _callee_anomalies(self, traces):
        bad = []
        for c in traces.get("calls", []):
            if c.get("error_rate") is None:
                continue                      # no calls on this edge right now
            err = c["error_rate"] or 0.0
            lat = _ratio(c["p99_latency_ms"], c["normal_p99_ms"])
            if err > ERR_BAD or lat > LAT_BAD:
                bad.append((err + math.log10(max(lat, 1.0)), c["to"], c))
        bad.sort(reverse=True)
        return bad

    def _localize(self):
        """Walk from the entry toward the worst callee. Returns an action, or None
        once a suspect (or '__healthy__') is set."""
        env = self.env
        while True:
            svc = self.cursor
            tr = self.fresh("get_traces", svc)
            if tr is None:
                return self.do("get_traces", svc)
            self.visited.add(svc)
            if "error" in tr:
                self.suspect = svc            # no spans: the service itself is down or unreachable
                return None
            bad = [b for b in self._callee_anomalies(tr) if b[1] not in self.visited]
            if bad:
                nxt = bad[0][1]
                if not env.topo.callees(env.names.index(nxt)):
                    self.suspect = nxt
                    return None
                self.cursor = nxt
                continue
            if svc == env.topo.entry:
                h = self.fresh("get_service_health", svc)
                if h is None:
                    return self.do("get_service_health", svc)
                self.suspect = svc if self._health_bad(h) else "__healthy__"
                return None
            self.suspect = svc
            return None

    def _health_bad(self, h):
        if "error" in h:
            return False
        if h.get("status") == "no data":
            return h.get("reason") == "scrape target down"
        return (h["error_rate"] or 0) > ERR_BAD or \
            _ratio(h["p99_latency_ms"], h["normal"]["p99_latency_ms"]) > LAT_BAD

    RECHECK = ("TargetDown", "PodCrashLooping", "HighMemory", "HighCPU", "HighDiskIO")
    RESOURCE = {"HighMemory": "memory_utilization_pct", "HighCPU": "cpu_utilization_pct",
                "HighDiskIO": "io_utilization_pct"}

    def _confirm_healthy(self):
        """The entry looks fine. Before resolving, look at services still raising crash or
        resource alerts (now or in the page), in case the problem is intermittent (a leak
        between OOM kills) or only partly fixed (still saturated after scaling). Error and
        latency alerts on callers are covered by the entry check."""
        al = self.fresh("list_alerts", None, max_age=1)
        if al is None:
            return self.do("list_alerts")
        candidates = [(a["service"], a["alert"]) for a in al.get("alerts", []) + self.page_alerts
                      if a["alert"] in self.RECHECK]
        for svc, alert in candidates:
            if svc in self.benign or svc in self.examined:
                continue
            self.examined.add(svc)
            self.suspect, self.alert_mode, self.alert = svc, True, alert
            return self._diagnose(svc)
        return self.do("resolve_incident")

    def _benign(self, svc):
        """Alert-mode diagnosis found nothing to fix: note it and go back to resolving."""
        self.benign.add(svc)
        self.suspect, self.alert_mode = "__healthy__", False
        return self._confirm_healthy()

    def _resource_check(self, svc):
        """Alert mode, resource alert: look at the metric first; a brief spike is benign."""
        m = self.fresh("get_metrics", svc, max_age=self.DIAG_AGE)
        if m is None:
            return self.do("get_metrics", svc)
        series = [v for v in m[self.RESOURCE[self.alert]] if v is not None]
        sustained = len(series) >= 3 and sum(series[-3:]) / 3 > 85
        climbing = self.alert == "HighMemory" and len(series) >= 3 and series[-1] - series[0] > 10
        if not sustained and not climbing:
            return self._benign(svc)
        return None

    def _deploy_on(self, svc):
        return any(c["service"] == svc and c["kind"] == "deploy" and c["by"] != "you"
                   for c in (self.changes or []))

    def _config_change_on(self, svc):
        return any(c["service"] == svc and c["kind"] == "config" and c["by"] != "you"
                   for c in (self.changes or []))

    def _caller_view(self, svc):
        """What callers saw when calling svc, from the freshest traces read."""
        best = None
        for (tool, caller), (t, res) in self.read.items():
            if self.done_at is not None and t < self.done_at:
                continue
            if tool == "get_traces" and "calls" in res:
                for c in res["calls"]:
                    if c["to"] == svc and (best is None or t > best[0]):
                        best = (t, c)
        return None if best is None else best[1]

    def _caller_log_lines(self, svc):
        out = []
        for (tool, caller), (t, res) in self.read.items():
            if tool == "get_logs" and "lines" in res and caller != svc:
                out += [ln for ln in res["lines"] if f" {svc}" in ln]
        return out

    def _diagnose(self, svc):
        if self.alert_mode and self.alert in self.RESOURCE:
            step = self._resource_check(svc)
            if step is not None:
                return step
        st = self.fresh("get_pod_status", svc, max_age=self.DIAG_AGE)
        if st is None:
            return self.do("get_pod_status", svc)
        statuses = {p["status"] for p in st.get("pods", [])}
        term = {p["last_termination"] for p in st.get("pods", [])}
        if "ContainerCreating" in statuses and self.waits < 3:
            self.waits += 1
            return self.do("wait")                      # a killed pod coming back
        if "CrashLoopBackOff" in statuses:
            return self._write(svc, "rollback" if self._deploy_on(svc) else "restart")
        if "NotReady" in statuses:
            if self.waits < 1:
                self.waits += 1
                return self.do("wait")                  # maybe a container restarting
            return self._write(svc, "restart")
        if "OOMKilled" in term or "OOMKilled" in statuses:
            return self._write(svc, "rollback" if self._deploy_on(svc) else "restart")
        logs = self.fresh("get_logs", svc, max_age=self.DIAG_AGE)
        if logs is None:
            return self.do("get_logs", svc)
        lines = logs.get("lines", [])
        if any("Authentication failed" in ln for ln in lines):
            return self._write(svc, "revert_config")
        caller = self._caller_view(svc)
        caller_lines = self._caller_log_lines(svc)
        if any("Unauthorized" in ln for ln in caller_lines):
            return self._write(svc, "revert_config")
        refused = any("connection refused" in ln for ln in caller_lines) or \
            (caller is not None and caller["callee_server_p99_ms"] is None
             and (caller["error_rate"] or 0) > 0.5)
        if refused and self._config_change_on(svc):
            return self._write(svc, "revert_config")
        m = self.fresh("get_metrics", svc, max_age=self.DIAG_AGE)
        if m is None:
            return self.do("get_metrics", svc)
        cpu = [v for v in m.get("cpu_utilization_pct", []) if v is not None]
        mem = [v for v in m.get("memory_utilization_pct", []) if v is not None]
        io = [v for v in m.get("io_utilization_pct", []) if v is not None]
        if len(mem) >= 3 and mem[-1] - mem[0] > 15 and self._deploy_on(svc):
            return self._write(svc, "rollback")         # memory climbing after a deploy
        h = self.fresh("get_service_health", svc, max_age=self.DIAG_AGE)
        if h is None:
            return self.do("get_service_health", svc)
        nodata = h.get("status") == "no data" or "error" in h
        slow = not nodata and _ratio(h["p99_latency_ms"], h["normal"]["p99_latency_ms"]) > 2.0
        erring = not nodata and (h["error_rate"] or 0) > ERR_BAD
        hot = [x for x in (cpu, mem, io) if x and sum(x[-3:]) / len(x[-3:]) > 85]
        if hot and (slow or erring or svc in self.scaled) and self.scaled.get(svc, 0) < 4:
            return self._write(svc, "scale", repeat=True)
        if self.alert_mode:
            if self._deploy_on(svc) and (svc, "rollback") not in self.tried and \
                    (len(mem) >= 3 and mem[-1] - mem[0] > 10 or "OOMKilled" in term):
                return self._write(svc, "rollback")
            return self._benign(svc)
        if not nodata and not slow and not erring and statuses <= {"Running"} \
                and svc not in self.rechecked:
            # It looks fine now: maybe it healed (a killed pod came back). Look again
            # from the entry with fresh readings before blaming the network.
            self.rechecked.add(svc)
            self.done_at = self.env.t
            self.cursor, self.visited, self.suspect = self.env.topo.entry, set(), None
            return self.act(self.env)
        if caller is not None:
            gap = _ratio(caller["p99_latency_ms"], caller["callee_server_p99_ms"]) \
                if caller["callee_server_p99_ms"] else 1.0
            server_ok = not nodata and (h["error_rate"] or 0) < 0.02
            if gap > 3.0 or (server_ok and (caller["error_rate"] or 0) > ERR_BAD):
                return self.do("escalate")              # the network between them: no tool for that
        if self._deploy_on(svc) and (svc, "rollback") not in self.tried:
            return self._write(svc, "rollback")
        if self._config_change_on(svc) and (svc, "revert_config") not in self.tried:
            return self._write(svc, "revert_config")
        return self.do("escalate")

    def _write(self, svc, tool, repeat=False):
        if self.attempts.get((svc, tool), 0) >= 2 and not repeat:
            return self.do("escalate")                   # tried twice; it does not work
        return self.do(tool, svc)


def run_episode(env, policy: Policy, record: list | None = None) -> dict:
    """Play one episode. If `record` is a list, (observation, action) pairs are appended."""
    policy.reset(env)
    obs = env.encode()
    total = 0.0
    info = {}
    while not env.done:
        a = policy.act(env)
        if record is not None:
            record.append((obs, a))
        obs, r, _, info = env.step(a)
        total += r
        policy.observe(env, a, info["result"])
    return {"return": total, "resolved": env.resolved, "escalated": env.escalated,
            "steps": env.t, "stats": info.get("stats", {})}
