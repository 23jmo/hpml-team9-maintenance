"""Replay mode of the batched simulator (the twin of replay.py + IncidentEnv(replay=...)).

The world runs exactly as in vector.py. Read-only tools return recorded
readings, so instead of computing a reading and encoding it, each read:

1. computes every node's condition (relation, fault, kind, step bucket) from
   the world tensors, with the same rules as replay.relations;
2. looks the piece's cell up in a dense table (fallbacks already resolved);
3. picks a sample in the cell with the counter-based hash, keyed exactly as
   the reference (episode seed, time, node, piece, callee position);
4. gathers that sample's precomputed encoded features (what JsonEncoder writes
   for it; ReplayTables.features), and merges them the way JsonEncoder merges
   the pieces of one JSON result: logs flags are ORed, the first call line
   about a callee wins, trace entries are independent.

Pieces whose condition has no recording use the formula reading, computed by
the base class. There, and only there, the reference goes through JSON (values
rounded to 3 or 4 decimals) while this class uses the unrounded internal
value, so the two agree to about 1e-3 (as tests/test_jsonenc.py allows for the
formula path); replayed pieces agree exactly. Pod status during the agent's
own rollouts is always rule-based, and exact.

Feature layout per sample (ReplayTables.features), D = the max out-degree:

| Piece | Row |
|---|---|
| health | 5 health values |
| metrics | 8 metric values |
| status | code, ready share, restarts, termination (drawn on the env's replicas) |
| logs | per simulated node: unavailable, 4 own flags, clutter, first call template per callee position (D) |
| log_edge | per simulated edge: 4 own flags, clutter, first call template per callee position of the caller (D) |
| traces | spans available |
| trace_edge | entry present, error, log10 client/normal, log10 client/server, server missing |
| alerts | one flag per alert type, number of alerts |
"""
from __future__ import annotations

import torch

from .hashrng import CH_REPLAY, hash_key
from .replay import (CALLER, HEALTHY, KINDS, NF, NR, OTHER, P_ALERTS, P_HEALTH, P_LOG_EDGE,
                     P_LOGS, P_METRICS, P_STATUS, P_TRACE_EDGE, P_TRACES, PIECES, REC, TARGET,
                     UPSTREAM, F_POD_KILL, as_tables)
from .vector import VecIncidentEnv

NEVER = -10**6


class ReplayVecEnv(VecIncidentEnv):
    """VecIncidentEnv whose read-only tools replay recordings. `replay` is an
    ObservationBank or ReplayTables; other arguments as VecIncidentEnv."""

    def __init__(self, topo, specs, num_envs, replay, **kw):
        self.rt = as_tables(replay, topo)
        self._rtt = None
        self._kc = None
        super().__init__(topo, specs, num_envs, **kw)

    def step(self, actions):
        # Every read of a step happens before its writes and its advance, so the nodes'
        # conditions are computed once per step.
        self._kc = {}
        try:
            return super().step(actions)
        finally:
            self._kc = None

    # ----- tables on the device ------------------------------------------------------------
    def _t(self):
        if self._rtt is not None:
            return self._rtt
        rt, d = self.rt, self.device
        F = rt.features
        f64 = torch.float64
        L = lambda x: torch.as_tensor(x, dtype=torch.long, device=d)
        T = {"table": L(rt.table.reshape(-1)),
             "start": [L(x) for x in rt.start], "size": [L(x) for x in rt.size],
             "order": [L(x) if len(x) else L([0]) for x in rt.order],
             "feat": {}, "kind": L(rt.g.kind),
             "reach": torch.tensor(rt.g.reach, dtype=torch.bool, device=d),
             "edges": L(list(rt.onset_edges)), "nb": rt.NB}
        for p in range(len(PIECES)):
            x = torch.as_tensor(F[p], device=d)
            if x.shape[0] == 0:                      # no samples: never gathered, keep a row
                x = torch.zeros((1, *x.shape[1:]), dtype=x.dtype, device=d)
            # Status keeps float64 so the ready count rounds as in the reference.
            T["feat"][p] = x.to(f64) if p == P_STATUS else x.to(self.dtype)
        if rt.g.max_degree != self.D:
            raise ValueError("replay tables and environment disagree on the max out-degree")
        self._rtt = T
        return T

    # ----- fault clearing (for the recovering conditions) -------------------------------------
    def _ensure_clr(self, S):
        if "clr_t" not in S:
            S["clr_t"] = torch.full_like(S["fault"], NEVER)
            S["clr_f"] = torch.zeros_like(S["fault"])

    def _advance(self, S, mask):
        self._ensure_clr(S)
        old = S["fault"]
        super()._advance(S, mask)
        gone = mask.unsqueeze(1) & (old != 0) & (S["fault"] == 0)
        S["clr_t"] = torch.where(gone, S["t"].unsqueeze(1), S["clr_t"])
        S["clr_f"] = torch.where(gone, old, S["clr_f"])

    # ----- conditions ----------------------------------------------------------------------
    def _near(self, code):
        """Nearest-fault relations for fault codes [B, n] (0: none): masks and codes of
        target, caller, upstream and other, each [B, n]."""
        T = self._t()
        on = code != 0
        ca = on[:, self.callee] & self.cmask                     # [B, n, D]
        cc = code[:, self.callee]
        has_c = ca.any(-1)
        f_c = cc.gather(-1, ca.long().argmax(-1, keepdim=True)).squeeze(-1)
        ra = on.unsqueeze(1) & T["reach"].unsqueeze(0)            # [B, n, n]
        has_u = ra.any(-1)
        f_u = code.gather(1, ra.long().argmax(-1))
        any_on = on.any(1, keepdim=True).expand_as(on)
        f_o = code.gather(1, on.long().argmax(1, keepdim=True)).expand_as(on)
        return (on, code), (has_c, f_c), (has_u, f_u), (any_on, f_o)

    def _keys(self, S):
        """(relation, fault, bucket) of every node, [B, n] each (replay.ReplayReader.keys)."""
        self._ensure_clr(S)
        T = self._t()
        f = S["fault"]
        eff = torch.where(f != 0, f, torch.where(S["roll_left"] > 0, F_POD_KILL, 0))
        age = S["t"].unsqueeze(1) - S["clr_t"]
        rec = torch.where((eff == 0) & (S["clr_f"] != 0) & (age >= 0) &
                          (age < self.rt.recovery_steps), S["clr_f"], 0)
        a = self._near(eff)
        r = self._near(rec)
        rel = torch.full_like(f, HEALTHY)
        fault = torch.zeros_like(f)
        # Lowest priority first; later assignments win.
        for (m, c), code in ((r[3], OTHER + REC), (a[3], OTHER), (r[2], UPSTREAM + REC),
                             (r[1], CALLER + REC), (r[0], TARGET + REC), (a[2], UPSTREAM),
                             (a[1], CALLER), (a[0], TARGET)):
            rel = torch.where(m, code, rel)
            fault = torch.where(m, c, fault)
        kt = self.key_t(S).unsqueeze(1)
        b = (kt.unsqueeze(-1) >= T["edges"]).sum(-1) if T["edges"].numel() else torch.zeros_like(kt)
        is_fault = (rel >= TARGET) & (rel <= OTHER)
        bkt = torch.where(is_fault, b, 0)
        return rel, fault, bkt

    def _cells(self, S, piece):
        """Cell id of `piece` for every node, [B, n] (-1: formula)."""
        cache = self._kc if (self._kc is not None and S is self.S) else {}
        if piece not in cache:
            T = self._t()
            if "keys" not in cache:
                cache["keys"] = self._keys(S)
            rel, fault, bkt = cache["keys"]
            idx = (((piece * NR + rel) * NF + fault) * len(KINDS) + T["kind"]) * T["nb"] + bkt
            cache[piece] = T["table"][idx]
        return cache[piece]

    def _pick(self, S, piece, cell, node, pos=0):
        """Sample ids for cells [B, ...] read by `node` [B, ...]: (sample id, use formula)."""
        T = self._t()
        use_f = cell < 0
        c = cell.clamp(min=0)
        size = T["size"][piece][c] if T["size"][piece].numel() else torch.ones_like(c)
        kt = self.key_t(S).view(-1, *([1] * (cell.dim() - 1)))
        hs = S["h_seed"].view(-1, *([1] * (cell.dim() - 1)))
        h = hash_key(None, kt, node, CH_REPLAY, piece * 16 + pos, hs=hs)
        start = T["start"][piece][c] if T["start"][piece].numel() else torch.zeros_like(c)
        sid = T["order"][piece][(start + h % size.clamp(min=1)).clamp(
            max=T["order"][piece].numel() - 1)]
        return sid, use_f

    def _node_pick(self, S, piece, i):
        rows = torch.arange(i.shape[0], device=self.device)
        cell = self._cells(S, piece)[rows, i]
        return self._pick(S, piece, cell, i)

    def _edge_pick(self, S, piece, i, p, cells=None):
        rows = torch.arange(i.shape[0], device=self.device)
        cells = self._cells(S, piece) if cells is None else cells
        j = self.callee[i, p]
        return self._pick(S, piece, cells[rows, j], i, p)

    # ----- reads -------------------------------------------------------------------------------
    def _read_alerts(self, S, mask):
        T = self._t()
        dt = S["K"].dtype
        A_f = self._alert_flags(S).to(dt)
        cell = self._cells(S, P_ALERTS)
        sid, use_f = self._pick(S, P_ALERTS, cell, self.nodes_ar.unsqueeze(0))
        r = T["feat"][P_ALERTS][sid].to(dt)                       # [B, n, 9]
        flags = torch.where(use_f.unsqueeze(-1), A_f, r[..., :-1])
        count = torch.where(use_f, A_f.sum(-1), r[..., -1]).sum(1)
        self._write_alerts(S, mask, flags, torch.round(count).long())

    def _read_health(self, S, sel_b, i):
        sid, use_f = self._node_pick(S, P_HEALTH, i)
        vals = torch.where(use_f.unsqueeze(1), self._health_vals(S, i),
                           self._t()["feat"][P_HEALTH][sid].to(S["K"].dtype))
        self._set1(S, sel_b, i, "health", 2, vals)
        self._mark1(S, sel_b, i, "health")

    def _read_metrics(self, S, sel_b, i):
        sid, use_f = self._node_pick(S, P_METRICS, i)
        vals = torch.where(use_f.unsqueeze(1), self._metric_vals(S, i),
                           self._t()["feat"][P_METRICS][sid].to(S["K"].dtype))
        self._set1(S, sel_b, i, "metric", 2, vals)
        self._mark1(S, sel_b, i, "metric")

    def _read_status(self, S, sel_b, i):
        rows = torch.arange(i.shape[0], device=self.device)
        sid, use_f = self._node_pick(S, P_STATUS, i)
        use_f = use_f | (S["roll_left"][rows, i] > 0)
        f = self._t()["feat"][P_STATUS][sid]                       # [B, 4] float64
        r = S["replicas"][rows, i]
        ready = torch.round(r.to(torch.float64) * f[:, 1]).long()
        rep = self._status_row(S, f[:, 0].long(), ready, r, f[:, 2].long(), f[:, 3].long())
        vals = torch.where(use_f.unsqueeze(1), self._status_vals(S, i), rep)
        self._set1(S, sel_b, i, "status", 2, vals)
        self._mark1(S, sel_b, i, "status")

    def _read_logs(self, S, sel_b, i):
        T = self._t()
        f_unav, f_own, f_clut, f_tmpl = self._logs_parts(S, i)
        sid, use_f = self._node_pick(S, P_LOGS, i)
        r = T["feat"][P_LOGS][sid, i]                               # [B, 6 + D]
        uf = use_f.unsqueeze(1)
        unav = torch.where(use_f, f_unav, r[:, 0] > 0.5)
        own = torch.where(uf, f_own, r[:, 1:5] > 0.5)
        clut = torch.where(use_f, f_clut, r[:, 5] > 0.5)
        tmpl = torch.where(uf, -1, r[:, 6:].long())
        cells = self._cells(S, P_LOG_EDGE)
        for p in range(self.D):
            valid = self.cmask[i, p]
            esid, e_f = self._edge_pick(S, P_LOG_EDGE, i, p, cells)
            er = T["feat"][P_LOG_EDGE][esid, self.cedge[i, p]]        # [B, 5 + D]
            rep = valid & ~e_f
            own = own | (rep.unsqueeze(1) & (er[:, :4] > 0.5))
            clut = clut | (rep & (er[:, 4] > 0.5))
            cand = torch.where(rep.unsqueeze(1), er[:, 5:].long(), -1)
            form = valid & e_f
            cand[:, p] = torch.where(form, f_tmpl[:, p], cand[:, p])
            tmpl = torch.where(tmpl >= 0, tmpl, cand)
        own = own & ~unav.unsqueeze(1)
        clut = clut & ~unav
        self._write_logs(S, sel_b, i, unav, own, clut, tmpl)

    def _read_traces(self, S, sel_b, i):
        T = self._t()
        f_unav, f_vals = self._traces_parts(S, i)
        sid, use_f = self._node_pick(S, P_TRACES, i)
        avail = torch.where(use_f, ~f_unav, T["feat"][P_TRACES][sid][:, 0] > 0.5)
        cells = self._cells(S, P_TRACE_EDGE)
        dt = S["K"].dtype
        for p in range(self.D):
            j = self.callee[i, p]
            esid, e_f = self._edge_pick(S, P_TRACE_EDGE, i, p, cells)
            er = T["feat"][P_TRACE_EDGE][esid].to(dt)
            present = e_f | (er[:, 0] > 0.5)
            vals = torch.where(e_f.unsqueeze(1), f_vals[:, p], er[:, 1:])
            valid = self.cmask[i, p] & sel_b & avail & present
            self._set1(S, valid, j, "trace", 2, vals)
            self._mark1(S, valid, j, "trace")
