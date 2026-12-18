"""What the read-only tools return: noisy, raw monitoring data, never a diagnosis.

Each reading has a numeric form (used for the RL encoding and for the
vectorized simulator's equivalence tests) and a JSON form (what an LLM or an
MCP client sees). Both come from the same numbers.

Noise, all keyed by hashrng so it is reproducible and shared with vector.py:
- metrics and health jitter multiplicatively (log-normal, sigma per episode;
  latency readings of services with little traffic can be noisier, see
  world.lat_sigmas), latency occasionally spikes, and a query sometimes
  returns no data;
- the metrics pipeline can lag one step behind;
- log lines are sometimes missing, and benign clutter lines appear;
- alerts flap on healthy services now and then.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import model as M
from .hashrng import CH_CLUTTER, CH_FLAP, CH_HEALTH, CH_LOG, CH_METRIC, CH_TRACE, normal, uniform
from .world import (F_AUTH, F_BAD_IMAGE, F_CONT_KILL, F_LEAK, F_MEM, F_POD_FAILURE, F_POD_KILL,
                    World, lat_sigmas)

# Slots within CH_HEALTH.
HS_ERR, HS_LAT, HS_RPS, HS_SPIKE, HS_SPIKE_SIZE, HS_MISSING = 0, 2, 4, 6, 7, 8
# Within CH_METRIC, slot = metric * 8 + field.
MS_JITTER, MS_MISSING = 0, 3
# Within CH_TRACE, slot = callee position * 8 + field.
TS_ERR, TS_CLIENT_LAT, TS_SERVER_LAT = 0, 2, 4
# Within CH_LOG: own template k uses slot k * 32 + 31; call template c, callee
# position p uses slot (c + 8) * 32 + p.

CLUTTER = (
    "WARN deprecated config key 'cache.ttl' used; use 'cache.ttl_seconds'",
    "INFO cache miss rate 12% over last 5m",
    "WARN retrying export to otel-collector:4317 (attempt 2)",
    "INFO GC pause 48ms",
    "WARN slow DNS lookup for metadata.google.internal (310ms)",
    "INFO connection pool resized to 32",
    "WARN client sent invalid header 'x-forwarded-proto'",
    "INFO health check ok",
)


def _jitter(seed, s, i, ch, slot, sigma):
    return math.exp(sigma * normal(seed, s, i, ch, slot))


@dataclass
class Health:
    down: bool                 # target down: no data at all
    missing: bool              # query returned no data this time
    err: float = 0.0
    lat: float = 0.0
    rps: float = 0.0
    base_lat: float = 0.0
    base_rps: float = 0.0


@dataclass
class Status:
    code: int
    ready: int
    replicas: int
    restarts: int
    termination: int


class Observer:
    """Readings of one World. Methods read the world at its current time."""

    def __init__(self, world: World):
        self.w = world
        self.sp = world.spec
        self.k = world.key_t
        self.lat_sigma = lat_sigmas(world.spec)

    # ----- service health (Prometheus-style RED metrics) ---------------------------
    def health(self, i: int, t: int | None = None) -> Health:
        w, sp = self.w, self.sp
        s = (w.t if t is None else t) - sp.lag
        row = w.sample(s)[i]
        base_lat, base_rps = w.baseline["server_lat"][i], w.baseline["rps"][i]
        if row[M.S_DOWN] >= 1.0:
            return Health(down=True, missing=True, base_lat=base_lat, base_rps=base_rps)
        if uniform(sp.seed, self.k(s), i, CH_HEALTH, HS_MISSING) < sp.p_missing:
            return Health(down=False, missing=True, base_lat=base_lat, base_rps=base_rps)
        err = min(1.0, row[M.S_ERR] * _jitter(sp.seed, self.k(s), i, CH_HEALTH, HS_ERR, sp.sigma))
        lat = row[M.S_LAT] * _jitter(sp.seed, self.k(s), i, CH_HEALTH, HS_LAT, self.lat_sigma[i])
        if uniform(sp.seed, self.k(s), i, CH_HEALTH, HS_SPIKE) < sp.p_spike:
            lat *= 1.5 + 1.5 * uniform(sp.seed, self.k(s), i, CH_HEALTH, HS_SPIKE_SIZE)
        rps = row[M.S_RPS] * _jitter(sp.seed, self.k(s), i, CH_HEALTH, HS_RPS, sp.sigma)
        return Health(False, False, err, lat, rps, base_lat, base_rps)

    # ----- resource metrics (cAdvisor-style), a window of samples ---------------------
    def metric_sample(self, i: int, s: int, m: int):
        """Utilization of metric m (0 cpu, 1 memory, 2 io) at sample time s, or None."""
        sp = self.sp
        row = self.w.sample(s)[i]
        if row[M.S_DOWN] >= 1.0:
            return None
        if uniform(sp.seed, self.k(s), i, CH_METRIC, m * 8 + MS_MISSING) < sp.p_missing:
            return None
        v = row[M.S_CPU + m] * _jitter(sp.seed, self.k(s), i, CH_METRIC, m * 8 + MS_JITTER, sp.sigma)
        return min(v, 1.0)

    def metrics(self, i: int) -> list[list[float | None]]:
        """[cpu, memory, io] series, oldest first, WINDOW samples ending lag steps ago."""
        end = self.w.t - self.sp.lag
        return [[self.metric_sample(i, s, m) for s in range(end - M.WINDOW + 1, end + 1)]
                for m in range(3)]

    # ----- pod status (kubectl get pods) ------------------------------------------------
    def status(self, i: int) -> Status:
        w = self.w
        c, r = w.fault[i], w.replicas[i]
        if w.roll_left[i] > 0:
            code = M.ST_ROLLING if r > 1 else M.ST_CREATING
        elif c == F_BAD_IMAGE:
            code = M.ST_CRASHLOOP
        elif c == F_POD_FAILURE:
            code = M.ST_NOTREADY
        elif c == F_POD_KILL and w.heal[i] > 0:
            code = M.ST_CREATING
        elif c == F_CONT_KILL and w.heal[i] > 0:
            code = M.ST_NOTREADY
        elif w.oom[i]:
            code = M.ST_OOM
        elif w.probe_failed(i):
            code = M.ST_NOTREADY
        else:
            code = M.ST_RUNNING
        ready = int(round(r * (1.0 - w.now["down"][i])))
        term = 1 if w.ever_oom[i] and w.restarts[i] > 0 else (2 if c == F_BAD_IMAGE else 0)
        return Status(code, ready, r, w.restarts[i], term)

    # ----- logs ------------------------------------------------------------------------------
    def logs(self, i: int):
        """(unavailable, own template flags, per-callee call template or -1, clutter index or -1)."""
        w, sp, t = self.w, self.sp, self.w.t
        st = self.status(i)
        deg = len(w.callee_edges[i])
        if st.code == M.ST_CREATING or w.fault[i] == F_POD_FAILURE:
            return True, [False] * len(M.LOG_OWN), [-1] * deg, -1
        now, c = w.now, w.fault[i]
        own = [c == F_BAD_IMAGE,
               (c == F_LEAK and w.leak[i] > 0.85) or (c == F_MEM and i not in w.sat_hidden),
               c == F_AUTH,
               now["own_lat"][i] > M.SLOW_LOG * sp.base_lat[i]]
        own = [f and uniform(sp.seed, self.k(t), i, CH_LOG, k * 32 + 31) >= sp.p_log_drop
               for k, f in enumerate(own)]
        calls = [self.call_template(i, p) for p in range(deg)]
        clutter = -1
        if uniform(sp.seed, self.k(t), i, CH_CLUTTER, 0) < sp.p_clutter:
            clutter = min(int(uniform(sp.seed, self.k(t), i, CH_CLUTTER, 1) * M.N_CLUTTER), M.N_CLUTTER - 1)
        return False, own, calls, clutter

    def call_template(self, i: int, p: int) -> int:
        """The call template node i logs about its callee at position p, or -1."""
        w, sp, t = self.w, self.sp, self.w.t
        now = w.now
        k = w.callee_edges[i][p]
        j = w.edges[k][1]
        tmpl = -1
        if now["down"][i] < 1.0:                      # only a serving node logs its calls
            e, cl = now["client_err"][j], now["client_lat"][j]
            if e > M.ERR_LOG:
                if now["down"][j] >= 1.0 or now["cfg"][j] > 0:
                    tmpl = M.LC_REFUSED
                elif now["auth"][j] > 0:
                    tmpl = M.LC_AUTH
                elif now["loss"][j] > 0 or cl > M.TIMEOUT_MS:
                    tmpl = M.LC_TIMEOUT
                else:
                    tmpl = M.LC_UPSTREAM
            elif cl > M.SLOW_LOG * w.baseline["client_lat"][j]:
                tmpl = M.LC_SLOW
        if tmpl >= 0 and uniform(sp.seed, self.k(t), i, CH_LOG, (tmpl + 8) * 32 + p) < sp.p_log_drop:
            tmpl = -1
        return tmpl

    # ----- traces (client and server spans per call edge) ---------------------------------
    def traces(self, i: int):
        """(unavailable, per callee position: (callee, client err, client p99, server p99 or None,
        baseline client p99))."""
        w, sp, t = self.w, self.sp, self.w.t
        now = w.now
        if w.history[-1][i][M.S_RPS] < 0.01 * w.baseline["rps"][i] or now["down"][i] >= 1.0:
            return True, []
        return False, [self.trace_call(i, p) for p in range(len(w.callee_edges[i]))]

    def trace_call(self, i: int, p: int):
        """(callee, client err, client p99, server p99 or None, baseline client p99) for node
        i's call to its callee at position p."""
        w, sp, t = self.w, self.sp, self.w.t
        now = w.now
        j = w.edges[w.callee_edges[i][p]][1]
        err = min(1.0, now["client_err"][j] * _jitter(sp.seed, self.k(t), i, CH_TRACE, p * 8 + TS_ERR,
                                                      sp.sigma))
        cl = now["client_lat"][j] * _jitter(sp.seed, self.k(t), i, CH_TRACE, p * 8 + TS_CLIENT_LAT,
                                            self.lat_sigma[j])
        sl = None
        if now["down"][j] < 1.0 and now["cfg"][j] == 0:
            sl = now["server_lat"][j] * _jitter(sp.seed, self.k(t), i, CH_TRACE,
                                                p * 8 + TS_SERVER_LAT, self.lat_sigma[j])
        return (j, err, cl, sl, w.baseline["client_lat"][j])

    # ----- alerts (Prometheus alert rules) -------------------------------------------------
    def alerts(self) -> list[tuple[int, int, float]]:
        """Firing alerts as (node, alert code, value)."""
        out = []
        for i in range(self.w.n):
            out += self.node_alerts(i)
        return out

    def node_alerts(self, i: int) -> list[tuple[int, int, float]]:
        """Firing alerts on node i."""
        w, sp, t = self.w, self.sp, self.w.t
        out = []
        h = self.health(i)
        if h.down:
            out.append((i, M.AL_DOWN, 1.0))
        elif not h.missing:
            if h.err > M.ERR_ALERT:
                out.append((i, M.AL_ERR, h.err))
            if h.lat > M.LAT_ALERT * h.base_lat:
                out.append((i, M.AL_LAT, h.lat))
            if h.rps < M.TRAFFIC_ALERT * h.base_rps:
                out.append((i, M.AL_TRAFFIC, h.rps))
        st = self.status(i)
        r_now = w.sample(t)[i][M.S_RESTARTS]
        r_before = w.sample(t - 2)[i][M.S_RESTARTS]
        if st.code in (M.ST_CRASHLOOP, M.ST_OOM) or r_now > r_before:
            out.append((i, M.AL_CRASH, float(st.restarts)))
        s = t - sp.lag
        mem, cpu = self.metric_sample(i, s, 1), self.metric_sample(i, s, 0)
        io = self.metric_sample(i, s, 2)
        if mem is not None and mem > M.UTIL_ALERT:
            out.append((i, M.AL_MEM, mem))
        if cpu is not None and cpu > M.UTIL_ALERT:
            out.append((i, M.AL_CPU, cpu))
        if io is not None and io > M.UTIL_ALERT:
            out.append((i, M.AL_IO, io))
        for a in M.FLAPPY:
            if uniform(sp.seed, self.k(t), i, CH_FLAP, a) < sp.p_flap and \
                    not any(o[0] == i and o[1] == a for o in out):
                # A flapping alert reports a value just over its threshold.
                over = 1.0 + 0.2 * uniform(sp.seed, self.k(t), i, CH_FLAP, 16 + a)
                out.append((i, a, over * (M.LAT_ALERT * h.base_lat if a == M.AL_LAT
                                          else M.UTIL_ALERT)))
        return out

    # ----- change log (deploys, config changes, the agent's own actions) ------------------
    def changes(self) -> list[tuple[int, int, int, int]]:
        """(node, kind, steps ago, by_agent), most recent first."""
        t = self.w.t
        rows = [(i, kind, t - stamp, by) for stamp, i, kind, by in self.w.changes
                if t - stamp <= M.CHANGE_HORIZON]
        return sorted(rows, key=lambda r: (r[2], r[0], r[1]))
