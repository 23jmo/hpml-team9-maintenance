"""Replay recorded tool results in the simulator.

The simulator's hidden state (world.py) still decides what is broken and how
the incident evolves. In replay mode, what the read-only tools return is not
computed from formulas (observe.py) but sampled from real recordings
(realcluster/record.py) of a service in the same situation.

The situation of a node is its *condition*:

| Part | Values |
|---|---|
| relation | `target` (the node is faulty), `caller` (it calls a faulty node), `upstream` (it reaches one through other calls), `other` (an incident is on, elsewhere), the same four while a fault is *recovering* (removed less than `recovery_steps` ago), or `healthy` |
| fault | the fault type the relation refers to (nearest one first) |
| kind | `entry`, `service` or `store` |
| step | for the four fault relations: steps since the fault began, bucketed at `onset_edges` |

A rollout the agent started (restart, rollback) counts as a `pod_kill` on that
node: in the recordings a killed pod is replaced within seconds, which is what
a rolling restart looks like from outside.

Readings are split into pieces so they can be moved onto another service
graph. A node's own pieces are its health, metrics, pod status, own log lines,
whether its traces have spans, and its alerts. Its edge pieces are, for each
callee, the log lines about that callee and the trace entry for the call; an
edge piece is keyed by the callee's condition. Service names inside a piece
are rewritten by role: the recorded service becomes the simulated one, the
recorded callee the simulated callee, and any other name becomes
`other-svc`. Pod status keeps the recorded phase, ready share, restarts and
termination, drawn on the simulated replica count.

Sparse coverage: each piece's condition is looked up in this order, and the
first non-empty cell is used (the level is reported in `ReplayTables.level`):

1. `exact`: same relation, fault, kind and step bucket;
2. `any_step`: any step bucket;
3. `other_kind`: the closest other kind (entry -> service -> store);
4. for `upstream` only, `caller_for_upstream`: the callers of the same fault
   (the recordings have few nodes that are upstream without being callers);
5. for `other` only, `any_fault`, then `healthy`;
6. `formula`: the simulator's own reading.

A target, caller or upstream node of a fault type that was never recorded
falls through to the formula: a recording of another fault would show the
wrong failure. Which recorded sample a read returns is a hash of (episode
seed, time, node, piece, callee position), so the same seed gives the same
readings, in this module and in the batched simulator (vector_replay.py).
Global change logs (`get_recent_changes`) stay rule-based: they are facts of
the world (who deployed what), not measurements.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import encoding as E
from . import model as M
from . import tools as T
from .faults import CODE, FAULTS
from .hashrng import CH_REPLAY, hash_key
from .jsonenc import JsonEncoder
from .observe import CLUTTER
from .topologies import TOPOLOGIES, Topology

# ----- condition vocabularies ------------------------------------------------------------
REL_NAMES = ("healthy", "target", "caller", "upstream", "other",
             "recovering_target", "recovering_caller", "recovering_upstream", "recovering_other")
HEALTHY, TARGET, CALLER, UPSTREAM, OTHER = range(5)
REC = 4                                  # TARGET + REC: a recovering target, and so on
FAULT_RELS = (TARGET, CALLER, UPSTREAM, OTHER)
NR, NF = len(REL_NAMES), len(FAULTS) + 1
KINDS = ("entry", "service", "store")
K_ENTRY, K_SERVICE, K_STORE = range(3)
KIND_ORDER = {K_ENTRY: (K_ENTRY, K_SERVICE, K_STORE), K_SERVICE: (K_SERVICE, K_ENTRY, K_STORE),
              K_STORE: (K_STORE, K_SERVICE, K_ENTRY)}
PIECES = ("health", "metrics", "status", "logs", "traces", "alerts", "log_edge", "trace_edge")
P_HEALTH, P_METRICS, P_STATUS, P_LOGS, P_TRACES, P_ALERTS, P_LOG_EDGE, P_TRACE_EDGE = range(8)
LEVELS = ("exact", "any_step", "other_kind", "caller_for_upstream", "any_fault", "healthy",
          "formula")
L_FORMULA = len(LEVELS) - 1
PLACEHOLDER = "other-svc"
ONSET_EDGES = (3,)                       # step buckets since onset: [0, 3) and [3, ...)
RECOVERY_STEPS = 4
F_POD_KILL = CODE["pod_kill"]
NO_SPANS = "no spans in the last 5m (service receives no traffic)"


class Graph:
    """Static facts of a topology that conditions are computed from."""

    def __init__(self, topo: Topology):
        n = topo.n
        self.topo, self.n = topo, n
        self.names = list(topo.nodes)
        self.callees = [topo.callees(i) for i in range(n)]
        entry = topo.index(topo.entry)
        self.kind = [K_ENTRY if i == entry else
                     (K_STORE if topo.kinds[topo.nodes[i]] == "store" else K_SERVICE)
                     for i in range(n)]
        self.reach = [[False] * n for _ in range(n)]       # i calls j, directly or not
        for i in range(n):
            stack = list(self.callees[i])
            while stack:
                j = stack.pop()
                if not self.reach[i][j]:
                    self.reach[i][j] = True
                    stack += self.callees[j]
        self.max_degree = max(1, topo.max_degree())


def relations(g: Graph, eff: list[int], rec: list[int]) -> list[tuple[int, int]]:
    """(relation, fault code) per node, given the active fault code of each node (eff, 0 for
    none) and the fault each node is recovering from (rec, 0 for none). The nearest fault
    wins: own, then a direct callee's (in call order), then any reachable node's (in node
    order); active faults before recovering ones."""
    n = g.n
    any_on = next((j for j in range(n) if eff[j]), None)
    any_rec = next((j for j in range(n) if rec[j]), None)
    out = []
    for i in range(n):
        rel = None
        for code, base in ((eff, 0), (rec, REC)):
            if code[i]:
                rel = (TARGET + base, code[i])
            else:
                c = next((j for j in g.callees[i] if code[j]), None)
                if c is not None:
                    rel = (CALLER + base, code[c])
                else:
                    u = next((j for j in range(n) if g.reach[i][j] and code[j]), None)
                    if u is not None:
                        rel = (UPSTREAM + base, code[u])
            if rel:
                break
        if rel is None:
            if any_on is not None:
                rel = (OTHER, eff[any_on])
            elif any_rec is not None:
                rel = (OTHER + REC, rec[any_rec])
            else:
                rel = (HEALTHY, 0)
        out.append(rel)
    return out


def bucket(rel: int, onset: int, edges=ONSET_EDGES) -> int:
    return sum(onset >= e for e in edges) if rel in FAULT_RELS else 0


@dataclass
class Sample:
    payload: dict
    run: str
    t: int
    service: str                # the recorded service the piece belongs to
    callee: str | None = None   # for edge pieces: the recorded callee


def load_rows(*paths) -> list[dict]:
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def _hiccup(res) -> bool:
    """A failed query of the monitoring stack, not an observation of the app."""
    return isinstance(res, dict) and str(res.get("error", "")).startswith("RuntimeError")


class ObservationBank:
    """Recorded tool results, split into pieces and filed by condition.

    rows: recorder lines (realcluster/record.py format), recorded on `topology`.
    exclude_faults: fault types to leave out (for leave-one-fault-out checks).
    """

    def __init__(self, rows: list[dict], topology: str = "online_boutique",
                 onset_edges=ONSET_EDGES, recovery_steps: int = RECOVERY_STEPS,
                 exclude_faults=()):
        self.topo = TOPOLOGIES[topology]
        self.g = Graph(self.topo)
        self.onset_edges = tuple(onset_edges)
        self.recovery_steps = recovery_steps
        self.samples: list[list[Sample]] = [[] for _ in PIECES]
        self.cells: dict[tuple, list[int]] = defaultdict(list)
        self.skipped = Counter()
        self.runs = Counter()
        names = sorted(self.topo.nodes, key=len, reverse=True)
        self.name_re = re.compile("|".join(re.escape(x) for x in names))
        self._enc = JsonEncoder(self.topo)
        snaps: dict[tuple, list[dict]] = {}
        for r in rows:
            if r.get("fault") in exclude_faults and r.get("fault"):
                continue
            snaps.setdefault((r["run"], r["phase"], r["t"]), []).append(r)
        for (run, phase, t), rs in snaps.items():
            self._add_snapshot(run, phase, t, rs)
        self._tables: dict[str, ReplayTables] = {}

    @classmethod
    def load(cls, *paths, **kw) -> "ObservationBank":
        return cls(load_rows(*paths), **kw)

    # ----- filing ------------------------------------------------------------------------
    def _add(self, piece, key, sample):
        self.cells[(piece, *key)].append(len(self.samples[piece]))
        self.samples[piece].append(sample)

    def _add_snapshot(self, run, phase, t, rs):
        g, n = self.g, self.g.n
        fault, target = rs[0].get("fault"), rs[0].get("target")
        eff, rec = [0] * n, [0] * n
        if fault:
            if fault not in CODE or target not in g.names:
                self.skipped["unknown fault or target"] += len(rs)
                return
            (eff if phase == "fault" else rec)[g.names.index(target)] = CODE[fault]
        self.runs[(run, phase)] += 1
        rel = relations(g, eff, rec)
        keys = [(r_, f_, g.kind[i], bucket(r_, t, self.onset_edges)) for i, (r_, f_) in enumerate(rel)]
        for r in rs:
            tool, svc, res = r["tool"], r.get("service"), r["result"]
            if _hiccup(res):
                self.skipped["monitoring hiccup"] += 1
                continue
            if tool == "list_alerts":
                if "alerts" not in res:
                    continue
                for i, s in enumerate(g.names):
                    mine = [a for a in res["alerts"] if a.get("service") == s]
                    self._add(P_ALERTS, keys[i], Sample({"alerts": mine}, run, t, s))
                continue
            if tool == "get_recent_changes" or svc not in g.names:
                continue
            i = g.names.index(svc)
            callees = [g.names[j] for j in g.callees[i]]
            if tool in ("get_service_health", "get_metrics"):
                if "error" in res:
                    self.skipped[tool + " error"] += 1
                    continue
                piece = P_HEALTH if tool == "get_service_health" else P_METRICS
                self._add(piece, keys[i], Sample({"result": res}, run, t, svc))
            elif tool == "get_pod_status":
                if "error" in res or "pods" not in res:
                    self.skipped[tool + " error"] += 1
                    continue
                self._add(P_STATUS, keys[i], Sample(self._status_payload(svc, res), run, t, svc))
            elif tool == "get_logs":
                if "error" in res:
                    self._add(P_LOGS, keys[i], Sample({"error": res["error"]}, run, t, svc))
                    continue
                own, per = [], {c: [] for c in callees}
                by_len = sorted(callees, key=len, reverse=True)
                for line in res["lines"]:
                    low = line.lower()
                    hit = next((c for c in by_len if c.lower() in low), None)
                    (per[hit] if hit else own).append(line)
                self._add(P_LOGS, keys[i], Sample({"lines": own}, run, t, svc))
                for c in callees:
                    self._add(P_LOG_EDGE, keys[g.names.index(c)],
                              Sample({"lines": per[c]}, run, t, svc, c))
            elif tool == "get_traces":
                if not callees:
                    continue                 # a leaf never has spans of its own calls
                avail = "error" not in res
                self._add(P_TRACES, keys[i], Sample({"available": avail}, run, t, svc))
                if avail:
                    by_to = {c.get("to"): c for c in res.get("calls", [])}
                    for c in callees:
                        self._add(P_TRACE_EDGE, keys[g.names.index(c)],
                                  Sample({"entry": by_to.get(c)}, run, t, svc, c))

    def _status_payload(self, svc, res) -> dict:
        enc = self._enc
        enc.K[:] = 0.0
        enc.update("get_pod_status", svc, res, 0)
        i = self.g.names.index(svc)
        o = E.OFF["status"] + 2
        b = o + len(M.STATUS)
        pods = res["pods"]
        return {"code": int(np.argmax(enc.K[i, o:o + len(M.STATUS)])),
                "frac": res["ready"] / max(res["replicas"], 1),
                "restarts": max((p["restarts"] for p in pods), default=0),
                "term": int(np.argmax(enc.K[i, b + 3:b + 6])),
                "pod": pods[0]["name"] if pods else f"{svc}-0"}

    # ----- inspection ----------------------------------------------------------------------
    def coverage(self) -> dict:
        """Number of samples per piece, relation and fault (all kinds and steps)."""
        out = Counter()
        for (piece, rel, f, kind, b), ids in self.cells.items():
            out[f"{PIECES[piece]}|{REL_NAMES[rel]}|{FAULTS[f - 1] if f else '-'}"] += len(ids)
        return dict(sorted(out.items()))

    def faults(self) -> list[str]:
        return sorted({FAULTS[f - 1] for (_, rel, f, _, _) in self.cells if f})

    def tables(self, topo: Topology) -> "ReplayTables":
        if topo.name not in self._tables:
            self._tables[topo.name] = ReplayTables(self, topo)
        return self._tables[topo.name]

    def remap(self, obj, mapping: dict):
        """Rewrite recorded service names inside a JSON value: names in `mapping` become their
        value, every other recorded name becomes PLACEHOLDER."""
        if isinstance(obj, str):
            return self.name_re.sub(lambda m: mapping.get(m.group(0), PLACEHOLDER), obj)
        if isinstance(obj, list):
            return [self.remap(x, mapping) for x in obj]
        if isinstance(obj, dict):
            return {k: self.remap(v, mapping) for k, v in obj.items()}
        return obj


def as_tables(replay, topo: Topology) -> "ReplayTables":
    if isinstance(replay, ReplayTables):
        if replay.topo.name != topo.name:
            raise ValueError("replay tables are for another topology")
        return replay
    if isinstance(replay, ObservationBank):
        return replay.tables(topo)
    if isinstance(replay, (str, Path)):
        return ObservationBank.load(replay).tables(topo)
    raise TypeError(f"replay must be an ObservationBank or ReplayTables, not {type(replay)}")


class ReplayTables:
    """A bank resolved for one simulated topology: for every (piece, condition) the cell of
    samples to draw from (or the formula), how each sample is rendered onto a simulated
    node, and (for the batched simulator) each sample's encoded features."""

    def __init__(self, bank: ObservationBank, topo: Topology):
        self.bank, self.topo = bank, topo
        self.g = Graph(topo)
        self.names = self.g.names
        self.NB = len(bank.onset_edges) + 1
        self.onset_edges = bank.onset_edges
        self.recovery_steps = bank.recovery_steps
        shape = (len(PIECES), NR, NF, len(KINDS), self.NB)
        self.table = np.full(shape, -1, dtype=np.int64)
        self.level = np.full(shape, L_FORMULA, dtype=np.int64)
        self.start, self.size, self.order = [], [], []
        for p in range(len(PIECES)):
            ids, starts, sizes, flat = {}, [], [], []
            for rel in range(NR):
                for f in range(NF):
                    for k in range(len(KINDS)):
                        for b in range(self.NB):
                            members, lvl = self._resolve(p, rel, f, k, b)
                            if not members:
                                continue
                            key = tuple(members)
                            if key not in ids:
                                ids[key] = len(starts)
                                starts.append(len(flat))
                                sizes.append(len(members))
                                flat += members
                            self.table[p, rel, f, k, b] = ids[key]
                            self.level[p, rel, f, k, b] = lvl
            self.start.append(np.array(starts, dtype=np.int64))
            self.size.append(np.array(sizes, dtype=np.int64))
            self.order.append(np.array(flat, dtype=np.int64))
        self.usage = Counter()          # (piece, level) -> reads, filled by ReplayReader
        self._features = None

    # ----- resolution --------------------------------------------------------------------
    def _resolve(self, p, rel, f, k, b):
        cells = self.bank.cells

        def get(r, ff, kk, bb):
            if bb is None:
                return sorted({x for b2 in range(self.NB) for x in cells.get((p, r, ff, kk, b2), ())})
            return list(cells.get((p, r, ff, kk, bb), ()))

        def chain(r, ff, bb):
            for n_k, kk in enumerate(KIND_ORDER[k]):
                for b2 in (bb, None):
                    m = get(r, ff, kk, b2)
                    if m:
                        return m, 0 if (n_k == 0 and b2 == bb) else (1 if n_k == 0 else 2)
            return None, None

        m, lvl = chain(rel, f, b)
        if m:
            return m, lvl
        base = rel - REC if rel > OTHER else rel
        if base == UPSTREAM:
            m, _ = chain(rel - UPSTREAM + CALLER, f, b)
            if m:
                return m, 3
        if base == OTHER:
            for kk in KIND_ORDER[k]:
                m = sorted({x for f2 in range(1, NF) for x in get(rel, f2, kk, None)})
                if m:
                    return m, 4
            m, _ = chain(HEALTHY, 0, 0)
            if m:
                return m, 5
        return [], L_FORMULA

    def lookup(self, piece: int, key) -> tuple[int, int]:
        """(cell id or -1, level) for a node condition key (rel, fault, kind, bucket)."""
        return int(self.table[(piece, *key)]), int(self.level[(piece, *key)])

    def valid_keys(self) -> np.ndarray:
        """Mask of the condition keys that can occur (healthy has no fault or step; a
        recovering relation has no step)."""
        v = np.zeros(self.table.shape, dtype=bool)
        v[:, HEALTHY, 0, :, 0] = True
        v[:, TARGET:OTHER + 1, 1:, :, :] = True
        v[:, TARGET + REC:, 1:, :, 0] = True
        return v

    def level_counts(self, pieces=None) -> dict:
        """How many possible condition keys resolve at each fallback level."""
        pieces = list(range(len(PIECES))) if pieces is None else list(pieces)
        lv = self.level[pieces][self.valid_keys()[pieces]]
        return {LEVELS[k]: int((lv == k).sum()) for k in range(len(LEVELS))}

    def formula_share(self, pieces=None) -> float:
        """Share of the possible condition keys (of the given pieces) that fall back to the
        formula."""
        c = self.level_counts(pieces)
        return c["formula"] / max(sum(c.values()), 1)

    def sample(self, piece: int, sid: int) -> Sample:
        return self.bank.samples[piece][sid]

    # ----- rendering onto the simulated graph --------------------------------------------
    def _map(self, s: Sample, i: int, j: int | None = None) -> dict:
        m = {s.service: self.names[i]}
        if j is not None and s.callee is not None:
            m[s.callee] = self.names[j]
        return m

    def render_node(self, piece: int, sid: int, i: int, replicas: int | None = None):
        """A node piece rendered for simulated node i (JSON, as the tool would return it)."""
        s = self.sample(piece, sid)
        svc = self.names[i]
        rm = self.bank.remap
        if piece in (P_HEALTH, P_METRICS):
            out = rm(s.payload["result"], self._map(s, i))
            out["service"] = svc
            return out
        if piece == P_STATUS:
            return self._render_status(s, svc, replicas)
        if piece == P_LOGS:
            if "error" in s.payload:
                return {"service": svc, "error": rm(s.payload["error"], self._map(s, i))}
            return {"service": svc, "since": "5m", "lines": rm(s.payload["lines"], self._map(s, i))}
        if piece == P_TRACES:
            return bool(s.payload["available"])
        if piece == P_ALERTS:
            out = rm(s.payload["alerts"], self._map(s, i))
            for a in out:
                a["service"] = svc
            return out
        raise ValueError(piece)

    def _render_status(self, s: Sample, svc: str, replicas: int) -> dict:
        pl = s.payload
        r = max(int(replicas), 1)
        code = pl["code"]
        ready = int(round(r * pl["frac"]))
        special = code not in (M.ST_RUNNING, M.ST_ROLLING)
        pod = self.bank.remap(pl["pod"], {s.service: svc})
        pods = []
        for k in range(r):
            ok = k < ready
            status = M.STATUS[code] if special and (not ok or k == r - 1) else "Running"
            pods.append({"name": pod if k == 0 else f"{pod}-{k}", "status": status, "ready": ok,
                         "restarts": pl["restarts"], "last_termination": M.TERMINATION[pl["term"]]})
        out = {"service": svc, "replicas": r, "ready": ready, "pods": pods}
        if code == M.ST_ROLLING:
            out["rollout"] = "in progress"
        return out

    def render_edge(self, piece: int, sid: int, i: int, p: int):
        """An edge piece rendered for simulated node i's call to its callee at position p:
        log lines (a list) or a trace entry (a dict, or None if the call had no entry)."""
        s = self.sample(piece, sid)
        j = self.g.callees[i][p]
        if piece == P_LOG_EDGE:
            return self.bank.remap(s.payload["lines"], self._map(s, i, j))
        if piece == P_TRACE_EDGE:
            e = s.payload["entry"]
            if e is None:
                return None
            out = self.bank.remap(e, self._map(s, i, j))
            out["to"] = self.names[j]
            return out
        raise ValueError(piece)

    # ----- encoded features, for the batched simulator -------------------------------------
    @property
    def features(self) -> dict:
        """Per sample, what JsonEncoder writes for it (see vector_replay.py for the layout)."""
        if self._features is None:
            self._features = self._encode_all()
        return self._features

    def _encode_all(self) -> dict:
        g, n, D = self.g, self.g.n, self.g.max_degree
        enc = JsonEncoder(self.topo)
        K0 = enc.K.copy()
        edges = self.topo.edge_index()

        def fresh():
            enc.K = K0.copy()
            enc.n_alerts = 0
            return enc

        def first_calls(i):
            out = np.full(D, -1.0)
            oi = E.OFF["inbound"] + 2
            for p, j in enumerate(g.callees[i]):
                oh = enc.K[j, oi:oi + len(M.LOG_CALL)]
                if oh.any():
                    out[p] = float(np.argmax(oh))
            return out

        S = [len(x) for x in self.bank.samples]
        F = {}
        h = np.zeros((S[P_HEALTH], 5))
        for sid in range(S[P_HEALTH]):
            fresh().update("get_service_health", self.names[0], self.render_node(P_HEALTH, sid, 0), 0)
            o = E.OFF["health"] + 2
            h[sid] = enc.K[0, o:o + 5]
        F[P_HEALTH] = h
        m = np.zeros((S[P_METRICS], 8))
        for sid in range(S[P_METRICS]):
            fresh().update("get_metrics", self.names[0], self.render_node(P_METRICS, sid, 0), 0)
            o = E.OFF["metric"] + 2
            m[sid] = enc.K[0, o:o + 8]
        F[P_METRICS] = m
        st = np.zeros((S[P_STATUS], 4))
        for sid in range(S[P_STATUS]):
            pl = self.sample(P_STATUS, sid).payload
            st[sid] = (pl["code"], pl["frac"], pl["restarts"], pl["term"])
        F[P_STATUS] = st
        lo = np.zeros((S[P_LOGS], n, 6 + D))
        o = E.OFF["logs"] + 2
        # A node without callees classifies its lines by own patterns only, which no
        # service name can match: one leaf stands for all of them.
        leaves = [i for i in range(n) if not g.callees[i]]
        for sid in range(S[P_LOGS]):
            for i in [i for i in range(n) if g.callees[i]] + leaves[:1]:
                fresh().update("get_logs", self.names[i], self.render_node(P_LOGS, sid, i), 0)
                lo[sid, i, :6] = enc.K[i, o:o + 6]
                lo[sid, i, 6:] = -1.0 if enc.K[i, o] > 0.5 else first_calls(i)
            lo[sid, leaves[1:]] = lo[sid, leaves[0]] if leaves else 0.0
        F[P_LOGS] = lo
        F[P_TRACES] = np.array([[float(self.render_node(P_TRACES, sid, 0))]
                                for sid in range(S[P_TRACES])]).reshape(-1, 1)
        al = np.zeros((S[P_ALERTS], len(M.ALERTS) + 1))
        oa = E.OFF["alert"] + 2
        for sid in range(S[P_ALERTS]):
            fresh().update("list_alerts", None, {"alerts": self.render_node(P_ALERTS, sid, 0)}, 0)
            al[sid, :-1] = enc.K[0, oa:oa + len(M.ALERTS)]
            al[sid, -1] = enc.n_alerts
        F[P_ALERTS] = al
        le = np.zeros((S[P_LOG_EDGE], len(edges), 5 + D))
        for sid in range(S[P_LOG_EDGE]):
            for k, (i, j) in enumerate(edges):
                p = g.callees[i].index(j)
                lines = self.render_edge(P_LOG_EDGE, sid, i, p)
                fresh().update("get_logs", self.names[i],
                               {"service": self.names[i], "since": "5m", "lines": lines}, 0)
                le[sid, k, :5] = enc.K[i, o + 1:o + 6]
                le[sid, k, 5:] = first_calls(i)
        F[P_LOG_EDGE] = le
        te = np.zeros((S[P_TRACE_EDGE], 5))
        a, b = edges[0]
        ot = E.OFF["trace"]
        for sid in range(S[P_TRACE_EDGE]):
            e = self.render_edge(P_TRACE_EDGE, sid, a, g.callees[a].index(b))
            if e is None:
                continue
            fresh().update("get_traces", self.names[a], {"service": self.names[a], "calls": [e]}, 0)
            te[sid, 0] = enc.K[b, ot]
            te[sid, 1:] = enc.K[b, ot + 2:ot + 6]
        F[P_TRACE_EDGE] = te
        return F


class ReplayReader:
    """Tool results of one IncidentEnv in replay mode."""

    def __init__(self, tables: ReplayTables, env):
        self.tb, self.env = tables, env
        self.g = tables.g

    # ----- conditions --------------------------------------------------------------------
    def keys(self) -> list[tuple[int, int, int, int]]:
        """(relation, fault, kind, step bucket) of every node right now."""
        w, R = self.env.world, self.tb.recovery_steps
        eff = [w.fault[i] or (F_POD_KILL if w.roll_left[i] > 0 else 0) for i in range(w.n)]
        rec = [c[1] if (not eff[i] and c is not None and 0 <= w.t - c[0] < R) else 0
               for i, c in enumerate(w.cleared)]
        onset = w.key_t(w.t)
        return [(r, f, self.g.kind[i], bucket(r, onset, self.tb.onset_edges))
                for i, (r, f) in enumerate(relations(self.g, eff, rec))]

    def pick(self, piece: int, key, node: int, pos: int = 0) -> int | None:
        """The sample id a read returns, or None for the formula reading."""
        cell, lvl = self.tb.lookup(piece, key)
        self.tb.usage[(PIECES[piece], LEVELS[lvl])] += 1
        if cell < 0:
            return None
        w = self.env.world
        k = hash_key(self.env.spec.seed, w.key_t(w.t), node, CH_REPLAY, piece * 16 + pos)
        return int(self.tb.order[piece][self.tb.start[piece][cell] + k % self.tb.size[piece][cell]])

    # ----- tools ---------------------------------------------------------------------------
    def read(self, tool: str, i: int | None) -> dict:
        env, w, obs, tb = self.env, self.env.world, self.env.obs, self.tb
        names = self.g.names
        keys = self.keys()
        if tool == "list_alerts":
            out = []
            for k in range(w.n):
                sid = self.pick(P_ALERTS, keys[k], k)
                out += (T.render_alerts(obs.node_alerts(k), names)["alerts"] if sid is None
                        else tb.render_node(P_ALERTS, sid, k))
            return {"alerts": out}
        svc = names[i]
        if tool == "get_service_health":
            sid = self.pick(P_HEALTH, keys[i], i)
            return T.render_health(svc, obs.health(i)) if sid is None else \
                tb.render_node(P_HEALTH, sid, i)
        if tool == "get_metrics":
            sid = self.pick(P_METRICS, keys[i], i)
            return T.render_metrics(svc, obs.metrics(i)) if sid is None else \
                tb.render_node(P_METRICS, sid, i)
        if tool == "get_pod_status":
            sid = self.pick(P_STATUS, keys[i], i)
            if sid is None or w.roll_left[i] > 0:      # the agent's own rollout: rule-based
                return T.render_status(svc, obs.status(i), env.spec.seed + i)
            return tb.render_node(P_STATUS, sid, i, w.replicas[i])
        if tool == "get_logs":
            return self._logs(i, keys)
        if tool == "get_traces":
            return self._traces(i, keys)
        raise ValueError(tool)

    def _logs(self, i, keys) -> dict:
        env, w, obs, tb = self.env, self.env.world, self.env.obs, self.tb
        names, svc = self.g.names, self.g.names[i]
        sid = self.pick(P_LOGS, keys[i], i)
        if sid is None:
            unavailable, own, _, clutter = obs.logs(i)
            if unavailable:
                return {"service": svc, "error": "container not running: no logs available"}
            lines = [T.OWN_LINES[k].format(ms=w.now["own_lat"][i]) for k, on in enumerate(own) if on]
            if clutter >= 0:
                lines.append(CLUTTER[clutter])
        else:
            piece = tb.render_node(P_LOGS, sid, i)
            if "error" in piece:
                return piece
            lines = list(piece["lines"])
        for p, k in enumerate(w.callee_edges[i]):
            j = w.edges[k][1]
            esid = self.pick(P_LOG_EDGE, keys[j], i, p)
            if esid is not None:
                lines += tb.render_edge(P_LOG_EDGE, esid, i, p)
                continue
            tmpl = obs.call_template(i, p)
            if tmpl >= 0:
                count = max(1, int(w.history[-1][i][M.S_RPS] * M.STEP_SECONDS
                                   * w.now["client_err"][j] * env.spec.edge_w[k]))
                line = T.CALL_LINES[tmpl].format(callee=names[j], ms=w.now["client_lat"][j])
                lines.append(f"{line} (x{count})" if count > 1 else line)
        return {"service": svc, "since": "5m", "lines": lines}

    def _traces(self, i, keys) -> dict:
        w, obs, tb = self.env.world, self.env.obs, self.tb
        names, svc = self.g.names, self.g.names[i]
        sid = self.pick(P_TRACES, keys[i], i)
        available = (not obs.traces(i)[0]) if sid is None else tb.render_node(P_TRACES, sid, i)
        if not available:
            return {"service": svc, "error": NO_SPANS}
        calls = []
        for p, k in enumerate(w.callee_edges[i]):
            j = w.edges[k][1]
            esid = self.pick(P_TRACE_EDGE, keys[j], i, p)
            if esid is not None:
                e = tb.render_edge(P_TRACE_EDGE, esid, i, p)
                if e is not None:
                    calls.append(e)
                continue
            _, err, cl, sl, base = obs.trace_call(i, p)
            calls.append({"to": names[j], "error_rate": T._r(err, 4), "p99_latency_ms": T._r(cl, 3),
                          "callee_server_p99_ms": T._r(sl, 3), "normal_p99_ms": T._r(base, 3)})
        return {"service": svc, "calls": calls}
