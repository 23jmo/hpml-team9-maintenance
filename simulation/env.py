"""Reference incident environment: one incident, driven through the tool catalog.

Two interfaces over the same episode:
- `call(tool, service=..., summary=...)` returns the tool's JSON result, for
  LLM agents and the MCP server;
- `step(action_id)` returns the numeric encoding, for RL policies.

With `replay=` (an ObservationBank or ReplayTables, see replay.py) the world
still runs on its rules, but read-only tools return recorded real results of
a service in the same condition, and the encoding is rebuilt from those JSON
results by jsonenc.JsonEncoder, exactly as a policy on a real cluster sees it.

Each action takes one 30-second step: a read happens at the current time,
then the world advances. Writes take effect after their delay. The episode
ends when the agent resolves the incident, escalates it, or runs out of time.

Reward (per step, all in the same units):
- every action costs `step`;
- users are hurt while the incident lasts: `impact` x user-facing harm
  (errors plus slowness at the entry, 0 to 1.5);
- a write that cannot help costs `wasted`; downtime the agent causes costs
  `blast` per node-step;
- resolving a fixed incident earns `resolve`; resolving a broken one, running
  out of time, or a failed escalation costs `unresolved`; resolving a broken
  one costs `premature` more (0 by default: closing a live incident leaves users
  hurt until someone notices, which is worse than any escalation);
- escalating costs `escalate_base` + `usd` x the LLM's dollars, plus the harm
  users suffer while the LLM works; it then succeeds with the LLM profile's
  per-fault probabilities and earns `resolve` on success.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import encoding as E
from . import model as M
from . import tools as T
from .faults import NAME, UNFIXABLE, LLMProfile, ScenarioConfig, CODE
from .hashrng import CH_ESCALATE, uniform
from .observe import Observer
from .topologies import Topology
from .world import EpisodeSpec, Variation, World, sample_spec

UNFIXABLE_CODES = {CODE[f] for f in UNFIXABLE}


@dataclass(frozen=True)
class RewardConfig:
    step: float = 0.01
    impact: float = 0.1
    wasted: float = 0.1
    blast: float = 0.1
    resolve: float = 2.0
    unresolved: float = 2.0
    premature: float = 0.0         # extra cost of closing a live incident (on top of unresolved)
    escalate_base: float = 0.3
    usd: float = 1.0               # reward units per dollar of LLM spend


@dataclass(frozen=True)
class EnvConfig:
    max_steps: int = 40
    reward: RewardConfig = field(default_factory=RewardConfig)
    llm: LLMProfile = field(default_factory=LLMProfile)


STAT_KEYS = (
    "steps", "resolved", "escalated", "reads", "writes",
    "wasted_writes",       # writes that could not help (wrong tool, wrong node, rejected)
    "harmful_writes",      # writes on a node that had no fault
    "blast_radius",        # node-steps of downtime caused by the agent's own restarts
    "over_escalation",     # escalated although every remaining fault had a tool fix
    "under_escalation",    # ended unresolved, without escalating, with an unfixable fault left
    "premature_close",     # resolved while something was still broken
    "mitigated_step",      # first step at which no fault remained (-1: never)
    "user_impact",         # sum of user-facing harm over the episode
)


def llm_steps(llm: LLMProfile) -> int:
    """Steps the LLM tier takes to work an incident."""
    return int(math.ceil(llm.seconds / M.STEP_SECONDS))


def escalation_succeeds(spec: EpisodeSpec, key_t: int, faults: list[int], llm: LLMProfile) -> bool:
    return all(uniform(spec.seed, key_t, i, CH_ESCALATE, c) < llm.success[NAME[c]]
               for i, c in enumerate(faults) if c)


class IncidentEnv:
    def __init__(self, topo: Topology, spec: EpisodeSpec, cfg: EnvConfig = EnvConfig(),
                 replay=None):
        self.topo, self.spec, self.cfg = topo, spec, cfg
        self.n = topo.n
        self.names = list(topo.nodes)
        self.world = World(topo, spec)
        self.obs = Observer(self.world)
        self.replay = None
        if replay is not None:
            from .jsonenc import JsonEncoder
            from .replay import ReplayReader, as_tables
            self.replay = ReplayReader(as_tables(replay, topo), self)
            self.jenc = JsonEncoder(topo, cfg.max_steps)
        self.done = False
        self.resolved = False
        self.escalated = False
        self.stats = {k: 0 for k in STAT_KEYS}
        self.stats["mitigated_step"] = -1
        self.history: list[tuple[str, dict]] = []
        self.total_reward = 0.0

        n = self.n
        self.K = np.zeros((n, E.F), dtype=np.float64)
        self.read_t = {b: [-1] * n for b, _ in E.BLOCKS}
        self.alerts_t, self.changes_t, self.n_alerts = -1, -1, 0
        self.last_write = [(-1, -1)] * n        # (time, write index)
        for i in range(n):
            o = E.OFF["static"]
            self.K[i, o:o + 5] = (topo.kinds[topo.nodes[i]] == "store", i == self.world.entry,
                                  topo.depth(i) / 3.0, len(topo.callers(i)) / 5.0,
                                  len(topo.callees(i)) / 7.0)
        # The page that starts the incident: the alerts firing at t = 0.
        self.page = self._read("list_alerts", None)
        self._check_mitigated()

    # ----- action ids --------------------------------------------------------------
    @property
    def n_actions(self) -> int:
        return T.n_actions(self.n)

    @property
    def obs_dim(self) -> int:
        return E.G + self.n * E.F

    @property
    def t(self) -> int:
        return self.world.t

    def action_id(self, tool: str, service: str | int | None = None) -> int:
        i = service if service is None or isinstance(service, int) else self.names.index(service)
        return T.action_id(self.n, tool, i)

    def action_name(self, a: int) -> str:
        tool, i = T.decode_action(self.n, a)
        return tool if i is None else f"{tool} {self.names[i]}"

    # ----- the episode ---------------------------------------------------------------
    def step(self, a: int):
        tool, i = T.decode_action(self.n, a)
        result, reward, done, info = self._act(tool, i, None)
        return self.encode(), reward, done, info

    def call(self, tool: str, service: str | None = None, summary: str | None = None):
        """Run a tool by name, as an MCP client would. Returns (result, reward, done, info)."""
        if tool not in T.ALL_TOOLS:
            return {"error": f"unknown tool {tool}"}, 0.0, self.done, {"invalid": True}
        i = None
        if tool in T.SERVICE_TOOLS:
            if service not in self.names:
                return ({"error": f"unknown service {service!r}; services: {self.names}"},
                        0.0, self.done, {"invalid": True})
            i = self.names.index(service)
        return self._act(tool, i, summary)

    def _act(self, tool: str, i: int | None, summary: str | None):
        if self.done:
            raise RuntimeError("episode ended")
        w, rc, st = self.world, self.cfg.reward, self.stats
        reward = -rc.step
        info = {"tool": tool, "service": None if i is None else self.names[i], "wasted": False}
        ended = False

        if tool in T.READ_SERVICE_TOOLS or tool in ("list_alerts", "get_recent_changes"):
            st["reads"] += 1
            result = self._read(tool, i)
        elif tool in T.WRITE_TOOLS:
            st["writes"] += 1
            harmful = w.fault[i] == 0
            helps = w.fixes(tool, i)
            outcome = w.start(tool, i)
            wasted = outcome != "accepted" or not helps
            st["harmful_writes"] += int(harmful)
            st["wasted_writes"] += int(wasted)
            info["wasted"] = wasted
            if wasted:
                reward -= rc.wasted
            if outcome == "accepted":
                self.last_write[i] = (w.t, T.WRITE_TOOLS.index(tool))
                result = {"status": "accepted", "operation": tool, "service": self.names[i],
                          "detail": self._write_detail(tool, i)}
            else:
                result = {"status": "rejected", "operation": tool, "service": self.names[i],
                          "reason": outcome.replace("_", " ")}
            if self.replay is not None:
                self.jenc.update(tool, self.names[i], result, w.t)
        elif tool == "wait":
            result = {"status": "ok", "waited_seconds": M.STEP_SECONDS}
        elif tool == "escalate":
            ended = True
            self.escalated = True
            st["escalated"] = 1
            remaining = list(w.fault)
            if not any(w.unfixable(k) for k in range(self.n)):
                st["over_escalation"] = 1
            llm = self.cfg.llm
            harm = w.impact() * llm.seconds / M.STEP_SECONDS
            reward -= rc.escalate_base + rc.usd * llm.usd + rc.impact * harm
            st["user_impact"] += harm
            ok = escalation_succeeds(self.spec, w.key_t(w.t), remaining, llm)
            if ok:
                self.resolved = True
                reward += rc.resolve
                if st["mitigated_step"] < 0:      # mitigated once the LLM tier is done
                    st["mitigated_step"] = w.t + llm_steps(llm)
            else:
                reward -= rc.unresolved
            result = {"status": "escalated", "summary": summary or ""}
            info["llm_resolved"] = ok
            info["llm_usd"], info["llm_seconds"] = llm.usd, llm.seconds
        elif tool == "resolve_incident":
            ended = True
            if w.resolved():
                self.resolved = True
                reward += rc.resolve
                result = {"status": "closed"}
            else:
                st["premature_close"] = 1
                reward -= rc.unresolved + rc.premature
                result = {"status": "closed", "note": "incident closed"}
        else:
            raise ValueError(tool)

        if not ended:
            w.advance()
            harm = w.impact()
            st["user_impact"] += harm
            reward -= rc.impact * harm
            induced = sum(w.agent_down(k) for k in range(self.n))
            st["blast_radius"] += induced
            reward -= rc.blast * induced
            self._check_mitigated()
            if w.t >= self.cfg.max_steps:
                ended = True
                reward -= rc.unresolved
        if ended:
            self._finish()
            info["stats"] = dict(st)
        self.history.append((self.action_name(T.action_id(self.n, tool, i)), result))
        info["result"] = result
        info["resolved"] = self.resolved
        self.total_reward += reward
        return result, reward, self.done, info

    def _check_mitigated(self):
        if self.stats["mitigated_step"] < 0 and self.world.resolved():
            self.stats["mitigated_step"] = self.world.t

    def _finish(self):
        self.done = True
        st = self.stats
        st["steps"] = self.world.t
        st["resolved"] = int(self.resolved)
        st["under_escalation"] = int(not self.resolved and not self.escalated and
                                     any(self.world.unfixable(k) for k in range(self.n)))

    def _write_detail(self, tool, i):
        r, d = self.world.replicas[i], self.spec.delays[T.WRITE_TOOLS.index(tool)]
        secs = d * M.STEP_SECONDS
        return {"restart": f"rolling restart of {r} pod(s), about {secs}s",
                "rollback": f"rolling back to the previous revision, about {secs}s",
                "scale": f"scaling to {r + 1} replicas, about {secs}s",
                "revert_config": f"re-applying last known good config, about {secs}s"}[tool]

    def peek(self, tool: str, service: str | None = None) -> dict:
        """A read-only tool's result at the current time, without time passing or the
        agent's knowledge changing (for recording and fidelity checks)."""
        if tool not in T.READ_ONLY or tool == "wait":
            raise ValueError(f"{tool} is not a read")
        saved = (self.K.copy(), {b: list(v) for b, v in self.read_t.items()},
                 self.alerts_t, self.changes_t, self.n_alerts)
        jenc = None
        if self.replay is not None:
            import copy
            jenc = copy.deepcopy(self.jenc)
        i = None if service is None else self.names.index(service)
        try:
            return self._read(tool, i)
        finally:
            self.K, self.read_t, self.alerts_t, self.changes_t, self.n_alerts = saved
            if jenc is not None:
                self.jenc = jenc

    # ----- reads ---------------------------------------------------------------------
    def _mark(self, block: str, i: int):
        self.K[i, E.OFF[block]] = 1.0
        self.read_t[block][i] = self.world.t

    def _read_alerts(self) -> dict:
        alerts = self.obs.alerts()
        o = E.OFF["alert"]
        self.K[:, o + 2:o + 2 + len(M.ALERTS)] = 0.0
        for i in range(self.n):
            self._mark("alert", i)
        for i, a, _ in alerts:
            self.K[i, o + 2 + a] = 1.0
        self.alerts_t, self.n_alerts = self.world.t, len(alerts)
        return T.render_alerts(alerts, self.names)

    def _read(self, tool: str, i: int | None) -> dict:
        if self.replay is None:
            return self._read_formula(tool, i)
        # Replay: recorded results (the change log stays rule-based), and the agent's
        # knowledge rebuilt from the JSON alone.
        if tool == "get_recent_changes":
            result = self._read_formula(tool, i)
        else:
            result = self.replay.read(tool, i)
        self.jenc.update(tool, None if i is None else self.names[i], result, self.world.t)
        return result

    def _read_formula(self, tool: str, i: int | None) -> dict:
        w, K = self.world, self.K
        if tool == "list_alerts":
            return self._read_alerts()
        if tool == "get_recent_changes":
            rows = self.obs.changes()
            o = E.OFF["change"]
            K[:, o + 2:o + 8] = 0.0
            for k in range(self.n):
                self._mark("change", k)
            seen = set()
            for j, kind, ago, by in rows:          # newest first
                if by:
                    K[j, o + 7] = 1.0
                elif kind == M.CK_DEPLOY and (j, kind) not in seen:
                    K[j, o + 2], K[j, o + 3] = 1.0, ago / M.CHANGE_HORIZON
                elif kind == M.CK_CONFIG and (j, kind) not in seen:
                    K[j, o + 4], K[j, o + 5] = 1.0, ago / M.CHANGE_HORIZON
                elif kind == M.CK_SCALE:
                    K[j, o + 6] = 1.0
                seen.add((j, kind))
            self.changes_t = w.t
            return T.render_changes(rows, self.names, w.replicas)
        svc = self.names[i]
        if tool == "get_service_health":
            h = self.obs.health(i)
            o = E.OFF["health"]
            self._mark("health", i)
            K[i, o + 2:o + 7] = (
                float(h.down), float(h.missing), h.err,
                E.ratio_feature(h.lat if not h.missing else None, h.base_lat, -1.0, 2.0),
                E.ratio_feature(h.rps if not h.missing else None, h.base_rps, -2.0, 1.0))
            return T.render_health(svc, h)
        if tool == "get_metrics":
            series = self.obs.metrics(i)
            o = E.OFF["metric"]
            self._mark("metric", i)
            last, slope, none = [], [], 0
            for s in series:
                vals = [v for v in s if v is not None]
                none += len(s) - len(vals)
                last.append(vals[-1] if vals else 0.0)
                slope.append(vals[-1] - vals[0] if len(vals) >= 2 else 0.0)
            K[i, o + 2:o + 10] = (*last, *slope, none / (3 * M.WINDOW),
                                  float(series[0][-1] is None))
            return T.render_metrics(svc, series)
        if tool == "get_pod_status":
            s = self.obs.status(i)
            o = E.OFF["status"]
            self._mark("status", i)
            K[i, o + 2:o + 2 + len(M.STATUS)] = 0.0
            K[i, o + 2 + s.code] = 1.0
            b = o + 2 + len(M.STATUS)
            K[i, b:b + 3] = (s.ready / s.replicas, math.log1p(s.restarts) / 3.0,
                             s.replicas / M.MAX_REPLICAS)
            K[i, b + 3:b + 6] = 0.0
            K[i, b + 3 + s.termination] = 1.0
            return T.render_status(svc, s, self.spec.seed + i)
        if tool == "get_logs":
            reading = self.obs.logs(i)
            unavailable, own, calls, clutter = reading
            o = E.OFF["logs"]
            self._mark("logs", i)
            K[i, o + 2:o + 8] = (float(unavailable), *map(float, own), float(clutter >= 0))
            callees, counts, ms = [], [], {"own": w.now["own_lat"][i]}
            if not unavailable:
                oi = E.OFF["inbound"]
                for p, k in enumerate(w.callee_edges[i]):
                    j = w.edges[k][1]
                    self._mark("inbound", j)
                    K[j, oi + 2:oi + 2 + len(M.LOG_CALL)] = 0.0
                    if calls[p] >= 0:
                        K[j, oi + 2 + calls[p]] = 1.0
                    callees.append(self.names[j])
                    counts.append(max(1, int(w.history[-1][i][M.S_RPS] * M.STEP_SECONDS
                                             * w.now["client_err"][j] * self.spec.edge_w[k])))
                    ms[self.names[j]] = w.now["client_lat"][j]
            return T.render_logs(svc, reading, callees, counts, ms)
        if tool == "get_traces":
            reading = self.obs.traces(i)
            unavailable, calls = reading
            if not unavailable:
                o = E.OFF["trace"]
                for j, err, cl, sl, base in calls:
                    self._mark("trace", j)
                    K[j, o + 2:o + 6] = (
                        err, E.ratio_feature(cl, base, -1.0, 2.0),
                        E.ratio_feature(cl, sl, 0.0, 2.0) if sl is not None else 0.0,
                        float(sl is None))
            return T.render_traces(svc, reading, self.names)
        raise ValueError(tool)

    # ----- encoding ------------------------------------------------------------------
    def encode(self) -> np.ndarray:
        if self.replay is not None:
            return self.jenc.encode(self.world.t)
        t = self.world.t
        K = self.K.copy()
        for block, _ in E.BLOCKS:
            if block in ("static", "mine"):
                continue
            o = E.OFF[block]
            for i in range(self.n):
                rt = self.read_t[block][i]
                K[i, o + 1] = min(t - rt, E.AGE_CAP) / E.AGE_CAP if rt >= 0 else 0.0
        o = E.OFF["mine"]
        for i in range(self.n):
            wt, kind = self.last_write[i]
            K[i, o:o + 6] = 0.0
            if wt >= 0:
                K[i, o] = 1.0
                K[i, o + 1] = min(t - wt, E.AGE_CAP) / E.AGE_CAP
                K[i, o + 2 + kind] = 1.0
        g = np.array([
            t / self.cfg.max_steps,
            float(self.alerts_t >= 0),
            min(t - self.alerts_t, E.AGE_CAP) / E.AGE_CAP if self.alerts_t >= 0 else 0.0,
            float(self.changes_t >= 0),
            min(self.n_alerts, 10) / 10.0,
        ])
        return np.concatenate([g, K.reshape(-1)]).astype(np.float32)

    # ----- text view for LLMs ----------------------------------------------------------
    def briefing(self) -> str:
        """The page an on-call engineer gets, plus the service graph."""
        lines = [f"Application: {self.topo.name}. User traffic enters at {self.topo.entry}.",
                 "Service graph (caller -> callees):"]
        for i, node in enumerate(self.names):
            callees = [self.names[j] for j in self.topo.callees(i)]
            kind = self.topo.kinds[node]
            lines.append(f"  {node} ({kind})" + (f" -> {', '.join(callees)}" if callees else ""))
        import json
        lines.append("Page (alerts firing when you were paged):")
        lines.append(json.dumps(self.page))
        return "\n".join(lines)


def make_env(topo: Topology, split: str, seed: int, var: Variation = Variation(),
             scenario: ScenarioConfig = ScenarioConfig(), cfg: EnvConfig = EnvConfig(),
             faults: dict[str, str] | None = None, replay=None) -> IncidentEnv:
    return IncidentEnv(topo, sample_spec(topo, split, seed, var, scenario, faults), cfg,
                       replay=replay)
