"""Vectorized incident simulator in PyTorch: B incidents stepped together.

It is the batched twin of env.py + world.py + observe.py and must produce the
same encodings, rewards, terminations and safety stats for the same incidents
and actions. tests/test_vector.py checks that step by step, in float64.

Design notes (the HPML part):
- All per-node state is a [B, n] tensor, per-edge state [B, E]; the metric
  history is a ring buffer [B, H, n, S] indexed by each env's own clock.
- Symptom propagation runs level by level over the call graph (callees
  before callers), with padded callee tables, instead of node by node.
- Random draws come from the counter-based hash in hashrng, so noise is
  computed only for what is read and needs no generator state.
- Incidents are drawn by the reference sampler into a bank, and each bank
  entry's state at the moment of the page (after its pre-roll) is computed
  once, batched. Resetting an environment is then a gather from the bank.
- `lazy=True` skips the computation of tools nobody chose this step. That
  needs a device sync per tool, which is free on CPU but stalls a GPU, so the
  default is lazy on CPU and eager on GPU.
"""
from __future__ import annotations

import math

import torch

from . import encoding as E
from . import model as M
from . import tools as T
from .env import EnvConfig, llm_steps
from .faults import CODE, FAULTS, NAME, UNFIXABLE, WRITES
from .hashrng import (CH_CLUTTER, CH_ESCALATE, CH_FIX, CH_FLAP, CH_HEALTH, CH_LOG, CH_METRIC,
                      CH_RESET, CH_TRACE, hash_key, seed_hash, t_normal, t_uniform)


def _tu(hs, t, node, channel, slot, dtype=None):
    """Uniform draw keyed by a precomputed seed hash (saves one hash round)."""
    return t_uniform(None, t, node, channel, slot, dtype, hs=hs)


def _tn(hs, t, node, channel, slot, dtype=None):
    return t_normal(None, t, node, channel, slot, dtype, hs=hs)
from .observe import HS_ERR, HS_LAT, HS_MISSING, HS_RPS, HS_SPIKE, HS_SPIKE_SIZE, MS_JITTER, \
    MS_MISSING, TS_CLIENT_LAT, TS_ERR, TS_SERVER_LAT
from .topologies import Topology
from .world import (F_AUTH, F_BAD_IMAGE, F_CONFIG, F_CONT_KILL, F_CPU, F_DELAY, F_IO, F_LEAK,
                    F_LOSS, F_MEM, F_POD_FAILURE, F_POD_KILL, HERRING_CPU, OP_ROLLBACK,
                    PEND_REVERT, PEND_SCALE, EpisodeSpec, lat_sigmas)

NC = len(FAULTS) + 1


def _table(codes, dtype=torch.bool):
    t = torch.zeros(NC, dtype=dtype)
    for c in codes:
        t[c] = True
    return t


SAT_T = _table((F_CPU, F_MEM, F_IO))
RESTART_FIX_T = _table((F_POD_FAILURE, F_POD_KILL, F_CONT_KILL))
ROLLBACK_FIX_T = _table((F_BAD_IMAGE, F_LEAK))
REVERT_FIX_T = _table((F_CONFIG, F_AUTH))
UNFIX_T = _table(tuple(CODE[f] for f in UNFIXABLE))
H = M.HISTORY
STEP_FIELDS = ("fault", "sev", "demand", "leak", "heal", "replicas", "roll_left", "roll_kind",
               "roll_fixes", "pend_left", "pend_kind", "restarts", "oom", "ever_oom",
               "has_deploy", "has_config")


class VecIncidentEnv:
    """B incidents on one topology.

    step(actions) -> (obs [B, D], reward [B], done [B], info). With autoreset,
    finished environments start a new incident from the bank at once; the
    returned observation is then the new incident's first, and
    info["final_stats"] holds the finished episode's stats where done is True.
    """

    def __init__(self, topo: Topology, specs: list[EpisodeSpec], num_envs: int,
                 cfg: EnvConfig = EnvConfig(), device="cpu", dtype=torch.float32,
                 seed: int = 0, autoreset: bool = True, lazy: bool | None = None,
                 initial: list[int] | None = None):
        self.topo, self.cfg = topo, cfg
        self.B, self.n = num_envs, topo.n
        self.device, self.dtype = torch.device(device), dtype
        self.autoreset = autoreset
        self.lazy = (self.device.type == "cpu") if lazy is None else lazy
        self.n_actions = T.n_actions(self.n)
        self.obs_dim = E.G + self.n * E.F
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self._static_topology()
        llm = cfg.llm
        succ = torch.ones(NC, dtype=torch.float64)  # cast below
        for name, p in llm.success.items():
            succ[CODE[name]] = p
        self.llm_success = succ.to(self.device, self.dtype)
        self.bank = self._build_bank(specs)
        self.M = len(specs)
        # graph_safe: pick reset incidents with the counter hash instead of a stateful
        # generator, so a step can be captured in a CUDA graph (vector_graph.py).
        self.graph_safe = False
        self.seed = seed
        self._resets = torch.zeros((), dtype=torch.long, device=self.device)
        self._slots = torch.arange(self.B, device=self.device)
        self.S = {}
        if initial is None:
            pick = torch.randint(0, self.M, (self.B,), generator=self.gen, device=self.device)
        else:
            pick = torch.tensor(initial, device=self.device)
        for k, v in self.bank.items():
            self.S[k] = v[pick].clone()

    # ----- static tensors -------------------------------------------------------------
    def _static_topology(self):
        topo, d, n = self.topo, self.device, self.n
        edges = topo.edge_index()
        self.E_ = len(edges)
        self.entry = topo.index(topo.entry)
        D = max(1, topo.max_degree())
        callee = torch.full((n, D), 0, dtype=torch.long)
        cedge = torch.full((n, D), 0, dtype=torch.long)
        cmask = torch.zeros((n, D), dtype=torch.bool)
        for i in range(n):
            ks = [k for k, (a, _) in enumerate(edges) if a == i]
            for p, k in enumerate(ks):
                callee[i, p], cedge[i, p], cmask[i, p] = edges[k][1], k, True
        self.D = D
        self.callee, self.cedge, self.cmask = callee.to(d), cedge.to(d), cmask.to(d)
        self.soft = torch.tensor([topo.is_soft(k) for k in range(self.E_)], device=d)
        # Levels: height above the leaves (callees first) and depth from the entry.
        order = topo.callee_order()
        height = [0] * n
        for i in order:
            cs = topo.callees(i)
            height[i] = 1 + max(height[j] for j in cs) if cs else 0
        self.up_levels = [torch.tensor([i for i in range(n) if height[i] == h], device=d)
                          for h in range(max(height) + 1)]
        callers_max = max(1, max(len(topo.callers(i)) for i in range(n)))
        caller = torch.zeros((n, callers_max), dtype=torch.long)
        rmask = torch.zeros((n, callers_max), dtype=torch.bool)
        for j in range(n):
            for p, i in enumerate(topo.callers(j)):
                caller[j, p], rmask[j, p] = i, True
        self.caller, self.rmask = caller.to(d), rmask.to(d)
        rev = list(reversed(order))
        depth = [0] * n
        for i in rev:
            for j in topo.callees(i):
                depth[j] = max(depth[j], depth[i] + 1)
        self.down_levels = [torch.tensor([j for j in range(n) if depth[j] == h], device=d)
                            for h in range(1, max(depth) + 1)]
        stat = torch.zeros((n, 5), dtype=self.dtype)
        for i in range(n):
            stat[i] = torch.tensor((topo.kinds[topo.nodes[i]] == "store", i == self.entry,
                                    topo.depth(i) / 3.0, len(topo.callers(i)) / 5.0,
                                    len(topo.callees(i)) / 7.0), dtype=self.dtype)
        self.static = stat.to(d)
        self.is_store = torch.tensor([topo.kinds[x] == "store" for x in topo.nodes], device=d)
        self.nodes_ar = torch.arange(n, device=d)
        for name in ("SAT_T", "RESTART_FIX_T", "ROLLBACK_FIX_T", "REVERT_FIX_T", "UNFIX_T"):
            setattr(self, name.lower(), globals()[name].to(d))

    # ----- bank ----------------------------------------------------------------------------
    def _build_bank(self, specs: list[EpisodeSpec]) -> dict:
        d, f64, n, Mb = self.device, self.dtype, self.n, len(specs)
        t = lambda rows, dt=f64: torch.tensor(rows, dtype=dt, device=d)
        z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=d)
        S = {}
        S["seed"] = t([sp.seed for sp in specs], torch.long)
        S["h_seed"] = seed_hash(S["seed"])
        S["page_delay"] = t([sp.page_delay for sp in specs], torch.long)
        for name in ("base_lat", "base_rps", "base_cpu", "base_mem", "base_io", "base_err",
                     "edge_w"):
            S[name] = t([getattr(sp, name) for sp in specs])
        S["traffic"] = t([sp.traffic for sp in specs])
        for name in ("p_fix", "sigma", "p_missing", "p_spike", "p_clutter", "p_flap",
                     "p_log_drop", "sat_lat_slope", "sat_err_scale", "fail_lat_ms",
                     "probe_delay_ms", "probe_loss", "mesh_overhead_ms"):
            S[name] = t([getattr(sp, name) for sp in specs])
        S["lag"] = t([sp.lag for sp in specs], torch.long)
        S["delays"] = t([list(sp.delays) for sp in specs], torch.long)
        S["herring"] = t([[i in sp.herring_cpu for i in range(n)] for sp in specs], torch.bool)
        # Signature variants (world.py, _draw_variants).
        S["no_deploy"] = t([[i in sp.no_deploy for i in range(n)] for sp in specs], torch.bool)
        S["sat_hidden"] = t([[i in sp.sat_hidden for i in range(n)] for sp in specs], torch.bool)
        S["gap_ms"] = t([list(sp.gap_ms) if sp.gap_ms else [0.0] * n for sp in specs])
        S["lat_sigma"] = t([lat_sigmas(sp) for sp in specs])
        S["onset"] = t([sp.onset for sp in specs], torch.long)
        fault, sev = z(Mb, n), z(Mb, n, dt=f64)
        for m, sp in enumerate(specs):
            for i, c, s in sp.faults:
                fault[m, i], sev[m, i] = c, s
        S["replicas"] = t([list(sp.replicas) for sp in specs], torch.long)
        sat = self.sat_t[fault]
        demand = torch.where(sat, M.sat_demand(sev) * S["replicas"], torch.zeros_like(sev))
        # With an early page the faults start at step `onset` (World._activate); until
        # then they wait here.
        S["on_fault"], S["on_sev"], S["on_demand"] = fault, sev, demand
        active = (S["onset"] == 0).unsqueeze(1)
        S["fault"] = torch.where(active, fault, 0)
        S["sev"] = torch.where(active, sev, torch.zeros_like(sev))
        S["demand"] = torch.where(active, demand, torch.zeros_like(demand))
        fault = S["fault"]
        S["leak"] = t([[sp.leak[i][0] for i in range(n)] for sp in specs])
        # Computed in Python, as in World: torch evaluates scalar / tensor as
        # reciprocal * scalar, which can differ in the last bit and move an OOM by a step.
        S["leak_rate"] = t([[(1.0 - M.LEAK_RESET) / sp.leak[i][1] for i in range(n)]
                            for sp in specs])
        S["heal"] = t([list(sp.heal) for sp in specs], torch.long)
        for name in ("roll_left", "roll_kind", "pend_left", "pend_kind"):
            S[name] = z(Mb, n)
        S["roll_fixes"] = z(Mb, n, dt=torch.bool)
        S["restarts"] = torch.where(fault == F_CONT_KILL, 1, 0)
        S["oom"], S["ever_oom"] = z(Mb, n, dt=torch.bool), z(Mb, n, dt=torch.bool)
        # Changes by others: at most one per node in a spec (a fault's or a herring's).
        never = -10**6
        dep, cfgs, scl = (torch.full((Mb, n), never, dtype=torch.long, device=d) for _ in range(3))
        hd, hc = z(Mb, n, dt=torch.bool), z(Mb, n, dt=torch.bool)
        for m, sp in enumerate(specs):
            for stamp, i, kind, by in sp.changes:
                if kind == M.CK_DEPLOY:
                    dep[m, i] = max(dep[m, i].item(), stamp)
                    hd[m, i] = True
                elif kind == M.CK_CONFIG:
                    cfgs[m, i] = max(cfgs[m, i].item(), stamp)
                    hc[m, i] = True
                elif kind == M.CK_SCALE:
                    scl[m, i] = max(scl[m, i].item(), stamp)
        S["dep_stamp"], S["cfg_stamp"], S["scale_stamp"] = dep, cfgs, scl
        S["has_deploy"], S["has_config"] = hd, hc
        S["agent_stamp"] = torch.full((Mb, n), never, dtype=torch.long, device=d)
        S["t"] = -(M.PREROLL + S["page_delay"])
        S["hist"] = z(Mb, H, n, len(M.SIGNALS), dt=f64)
        # Baseline (healthy) latencies and rates.
        zero = torch.zeros_like(S["base_lat"])
        _, _, b_c_err, b_c_lat, b_s_lat = self._propagate(S, S["base_err"], S["base_lat"],
                                                          zero, zero, zero, zero)
        S["bl_server_lat"], S["bl_client_lat"] = b_s_lat, b_c_lat
        S["bl_rps"] = S["base_rps"] * S["traffic"].unsqueeze(1)
        # Pre-roll each incident to its page.
        self._signals(S, torch.ones(Mb, dtype=torch.bool, device=d))
        steps = M.PREROLL + S["page_delay"]
        for k in range(int(steps.max().item()) if Mb else 0):
            self._advance(S, k < steps)
        # Agent-side state.
        S["K"] = z(Mb, n, E.F, dt=f64)
        S["K"][:, :, E.OFF["static"]:E.OFF["static"] + 5] = self.static
        S["read_t"] = torch.full((Mb, len(E.BLOCKS), n), -1, dtype=torch.long, device=d)
        S["alerts_t"] = torch.full((Mb,), -1, dtype=torch.long, device=d)
        S["changes_t"] = torch.full((Mb,), -1, dtype=torch.long, device=d)
        S["n_alerts"] = z(Mb)
        S["lw_t"] = torch.full((Mb, n), -1, dtype=torch.long, device=d)
        S["lw_kind"] = z(Mb, n)
        for k in STAT_KEYS:
            S["st_" + k] = z(Mb, dt=f64) if k == "user_impact" else z(Mb)
        S["st_mitigated_step"] = torch.full((Mb,), -1, dtype=torch.long, device=d)
        S["resolved"], S["escalated"] = z(Mb, dt=torch.bool), z(Mb, dt=torch.bool)
        self._read_alerts(S, torch.ones(Mb, dtype=torch.bool, device=d))
        self._check_mitigated(S, torch.ones(Mb, dtype=torch.bool, device=d))
        return S

    # ----- world dynamics --------------------------------------------------------------
    def key_t(self, S, t=None):
        return (S["t"] if t is None else t) + M.PREROLL + S["page_delay"]

    def _probe_failed(self, S, f=None, sev=None):
        f = S["fault"] if f is None else f
        sev = S["sev"] if sev is None else sev
        return ((f == F_DELAY) & (M.net_delay_ms(sev) >= S["probe_delay_ms"].unsqueeze(1))) | \
            ((f == F_LOSS) & (M.net_loss(sev) >= S["probe_loss"].unsqueeze(1)))

    def _fault_down(self, S):
        f, r = S["fault"], S["replicas"].to(S["sev"].dtype)
        one = torch.ones_like(S["sev"])
        kill = ((f == F_POD_KILL) | (f == F_CONT_KILL)) & (S["heal"] > 0)
        down = torch.zeros_like(S["sev"])
        down = torch.where(self._probe_failed(S), one, down)
        down = torch.where(S["oom"], torch.where(r == 1, one, 0.5 * one), down)
        down = torch.where(kill, torch.where(r == 1, one, 1.0 / r), down)
        down = torch.where((f == F_POD_FAILURE) | (f == F_BAD_IMAGE), one, down)
        return down

    def _down(self, S):
        d = self._fault_down(S)
        return torch.where((S["roll_left"] > 0) & (S["replicas"] == 1), torch.ones_like(d), d)

    def _util(self, S):
        return torch.where(self.sat_t[S["fault"]], S["demand"] / S["replicas"],
                           torch.zeros_like(S["demand"]))

    def _propagate(self, S, own_err, own_lat, cfg, loss, delay, down):
        """Level-synchronous version of World._propagate."""
        s_err, s_lat = torch.zeros_like(own_err), torch.zeros_like(own_lat)
        c_err, c_lat = torch.zeros_like(own_err), torch.zeros_like(own_lat)
        w = S["edge_w"]
        for nodes in self.up_levels:
            cal = self.callee[nodes]                          # [L, D]
            msk = self.cmask[nodes]
            ce = c_err[:, cal]                                # [B, L, D]
            cl = c_lat[:, cal]
            ew = w[:, self.cedge[nodes]]
            soft = self.soft[self.cedge[nodes]]
            factor = torch.where(msk, 1.0 - ew * ce, torch.ones_like(ce))
            ok = 1.0 - own_err[:, nodes]
            for p in range(self.D):                           # same order as the reference
                ok = ok * factor[:, :, p]
            lat = torch.where(soft, cl.clamp(max=M.SOFT_TIMEOUT_MS), cl)
            lat = torch.where(msk, lat, torch.zeros_like(lat))
            worst = lat.amax(-1) if self.D else torch.zeros_like(ok)
            se = 1.0 - ok
            sl = own_lat[:, nodes] + worst
            s_err[:, nodes], s_lat[:, nodes] = se, sl
            c_err[:, nodes] = 1.0 - (1.0 - se) * (1.0 - loss[:, nodes]) * (1.0 - cfg[:, nodes])
            refused = 1.0 - (1.0 - down[:, nodes]) * (1.0 - cfg[:, nodes])
            c_lat[:, nodes] = sl + delay[:, nodes] + 400.0 * loss[:, nodes] + \
                S["fail_lat_ms"].unsqueeze(1) * refused + S["mesh_overhead_ms"].unsqueeze(1) + \
                S["gap_ms"][:, nodes]
        return s_err, s_lat, c_err, c_lat, s_lat

    def _signals(self, S, mask):
        f, sev = S["fault"], S["sev"]
        zero, one = torch.zeros_like(sev), torch.ones_like(sev)
        down = self._down(S)
        cfg = torch.where(f == F_CONFIG, one, zero)
        auth = torch.where(f == F_AUTH, one, zero)
        loss = torch.where(f == F_LOSS, M.net_loss(sev), zero)
        delay = torch.where(f == F_DELAY, M.net_delay_ms(sev), zero)
        util = self._util(S)
        leak_on = f == F_LEAK
        leak_err = torch.where(leak_on & (S["leak"] > 0.9), 0.02 * one, zero)
        own_err = 1.0 - ((1.0 - down) * (1.0 - S["base_err"])
                         * (1.0 - M.sat_error(torch, util, S["sat_err_scale"].unsqueeze(1)))
                         * (1.0 - leak_err) * (1.0 - auth))
        own_lat = S["base_lat"] * M.sat_latency_mult(torch, util, S["sat_lat_slope"].unsqueeze(1)) * \
            torch.where(leak_on, M.leak_latency_mult(torch, S["leak"]), one)
        s_err, s_lat, c_err, c_lat, _ = self._propagate(S, own_err, own_lat, cfg, loss, delay, down)
        reach = torch.zeros_like(sev)
        reach[:, self.entry] = 1.0
        through = reach * (1.0 - down) * (1.0 - cfg) * (1.0 - loss)
        for nodes in self.down_levels:
            cal = self.caller[nodes]                          # [L, C]
            msk = self.rmask[nodes]
            th = torch.where(msk, through[:, cal], torch.zeros_like(through[:, cal]))
            reach[:, nodes] = th.amax(-1)
            through[:, nodes] = reach[:, nodes] * (1.0 - down[:, nodes]) * \
                (1.0 - cfg[:, nodes]) * (1.0 - loss[:, nodes])
        arrive = reach * (1.0 - cfg) * (1.0 - loss)
        rps = S["bl_rps"] * arrive
        cpu = S["base_cpu"] * (0.3 + 0.7 * arrive) + torch.where(S["herring"], HERRING_CPU, 0.0)
        mem, io = S["base_mem"].clone(), S["base_io"].clone()
        shown = ~S["sat_hidden"]
        cpu = torch.where((f == F_CPU) & shown, torch.maximum(cpu, M.sat_level(torch, util, 0.9)), cpu)
        mem = torch.where((f == F_MEM) & shown, torch.maximum(mem, M.sat_level(torch, util, 0.92)),
                          mem)
        io = torch.where((f == F_IO) & shown, torch.maximum(io, M.sat_level(torch, util, 0.9)), io)
        mem = torch.where(leak_on, torch.maximum(mem, S["leak"]), mem)
        row = torch.stack([s_err, s_lat, rps, cpu.clamp(max=1.0), mem.clamp(max=1.0),
                           io.clamp(max=1.0), down, S["restarts"].to(sev.dtype)], -1)
        slot = self.key_t(S) % H
        rows = torch.arange(S["hist"].shape[0], device=self.device)
        cur = S["hist"][rows, slot]
        S["hist"][rows, slot] = torch.where(mask.view(-1, 1, 1), row, cur)
        new = {"down": down, "cfg": cfg, "auth": auth, "loss": loss, "own_lat": own_lat,
               "s_err": s_err, "s_lat": s_lat, "c_err": c_err, "c_lat": c_lat}
        for k, v in new.items():
            key = "now_" + k
            S[key] = torch.where(mask.unsqueeze(1), v, S[key]) if key in S else v

    def _succeeds(self, S, slot: int):
        u = _tu(S["h_seed"].unsqueeze(1), self.key_t(S).unsqueeze(1), self.nodes_ar,
                      CH_FIX, slot)
        return u < S["p_fix"].unsqueeze(1)

    def _advance(self, S, mask):
        """World.advance for the environments in mask."""
        old = {k: S[k] for k in STEP_FIELDS}
        S["t"] = torch.where(mask, S["t"] + 1, S["t"])
        m = mask.unsqueeze(1)
        f, oom = S["fault"].clone(), torch.zeros_like(S["oom"])
        heal, leak, restarts = S["heal"].clone(), S["leak"].clone(), S["restarts"].clone()
        demand, sev = S["demand"].clone(), S["sev"].clone()
        replicas = S["replicas"].clone()
        has_dep, has_cfg = S["has_deploy"].clone(), S["has_config"].clone()

        def clear(where):
            nonlocal f, sev, demand, heal
            f = torch.where(where, 0, f)
            sev = torch.where(where, 0.0, sev)
            demand = torch.where(where, 0.0, demand)
            heal = torch.where(where, 0, heal)

        # Rollouts.
        rl = S["roll_left"]
        rolling = rl > 0
        rl = torch.where(rolling, rl - 1, rl)
        done_roll = rolling & (rl == 0)
        kind = S["roll_kind"]
        worked = torch.where(kind == OP_ROLLBACK, self._succeeds(S, 2), self._succeeds(S, 1))
        clear(done_roll & S["roll_fixes"] & worked)
        has_dep = torch.where(done_roll & (kind == OP_ROLLBACK) & (worked | ~S["roll_fixes"]),
                              False, has_dep)
        restarts = torch.where(done_roll, 0, restarts)
        leak = torch.where(done_roll, M.LEAK_RESET, leak)
        roll_kind = torch.where(done_roll, 0, kind)
        roll_fixes = torch.where(done_roll, False, S["roll_fixes"])
        # Pending scale / revert.
        pl = S["pend_left"]
        pending = pl > 0
        pl = torch.where(pending, pl - 1, pl)
        land = pending & (pl == 0)
        pk = S["pend_kind"]
        sc = land & (pk == PEND_SCALE) & self._succeeds(S, 10 + PEND_SCALE)
        replicas = torch.where(sc, replicas + 1, replicas)
        clear(sc & self.sat_t[f] & (demand / replicas <= M.SAT_CLEAR))
        rv = land & (pk == PEND_REVERT)
        rv_worked = self._succeeds(S, 10 + PEND_REVERT)
        rv_fix = self.revert_fix_t[f]
        clear(rv & rv_fix & rv_worked)
        has_cfg = torch.where(rv & (rv_worked | ~rv_fix), False, has_cfg)
        pend_kind = torch.where(land, 0, pk)
        # Fault dynamics.
        kill = (f == F_POD_KILL) | (f == F_CONT_KILL)
        heal = torch.where(kill, heal - 1, heal)
        clear(kill & (heal <= 0))
        lk = f == F_LEAK
        leak = torch.where(lk, leak + S["leak_rate"], leak)
        boom = lk & (leak >= 1.0)
        oom = boom
        restarts = torch.where(boom, restarts + 1, restarts)
        leak = torch.where(boom, M.LEAK_RESET, leak)
        restarts = torch.where(f == F_BAD_IMAGE, restarts + 1, restarts)
        restarts = torch.where((f == F_LOSS) & self._probe_failed(S, f, sev), restarts + 1, restarts)
        # Early page: the faults begin (World._activate).
        act = (self.key_t(S) == S["onset"]).unsqueeze(1) & (S["on_fault"] > 0)
        f = torch.where(act, S["on_fault"], f)
        sev = torch.where(act, S["on_sev"], sev)
        demand = torch.where(act, S["on_demand"], demand)
        restarts = torch.where(act & (S["on_fault"] == F_CONT_KILL), 1, restarts)
        new = {"fault": f, "sev": sev, "demand": demand, "leak": leak, "heal": heal,
               "replicas": replicas, "roll_left": rl, "roll_kind": roll_kind,
               "roll_fixes": roll_fixes, "pend_left": pl, "pend_kind": pend_kind,
               "restarts": restarts, "oom": oom, "ever_oom": S["ever_oom"] | boom,
               "has_deploy": has_dep, "has_config": has_cfg}
        for k in STEP_FIELDS:
            S[k] = torch.where(m, new[k], old[k])
        self._signals(S, mask)

    def _resolved(self, S):
        return ((S["fault"] == 0) & (S["roll_left"] == 0) & (S["pend_left"] == 0)).all(1)

    def _impact(self, S):
        e = self.entry
        ratio = S["now_c_lat"][:, e] / S["bl_client_lat"][:, e]
        slow = torch.log10(ratio.clamp(min=1e-9)).clamp(0.0, 1.0)
        return S["now_c_err"][:, e] + 0.5 * slow

    def _unfixable(self, S):
        """World.unfixable: network faults, and leaks with no deploy to roll back."""
        return self.unfix_t[S["fault"]] | ((S["fault"] == F_LEAK) & S["no_deploy"])

    def _agent_down(self, S):
        return (S["roll_left"] > 0) & (S["replicas"] == 1) & ~S["roll_fixes"] & \
            (self._fault_down(S) == 0.0)

    def _check_mitigated(self, S, mask):
        hit = mask & (S["st_mitigated_step"] < 0) & self._resolved(S)
        S["st_mitigated_step"] = torch.where(hit, S["t"], S["st_mitigated_step"])

    # ----- readings -----------------------------------------------------------------------
    def _hist(self, S, s):
        """True signals at time s [B]: [B, n, S]."""
        rows = torch.arange(S["hist"].shape[0], device=self.device)
        return S["hist"][rows, self.key_t(S, s) % H]

    def _jitter(self, S, kt, node, ch, slot, sigma=None):
        """Log-normal noise factor; `sigma` (shaped like the result) overrides the
        episode's sigma, for latency readings (world.lat_sigmas)."""
        if sigma is None:
            sigma = S["sigma"].view(-1, *([1] * (kt.dim() - 1)))
        return torch.exp(sigma * _tn(S["h_seed"].view(-1, *([1] * (kt.dim() - 1))), kt, node, ch,
                                     slot, self.dtype))

    def _health(self, S, nodes=None):
        """Health readings for all nodes [B, n] (or for `nodes` [B])."""
        s = S["t"] - S["lag"]
        row = self._hist(S, s)
        kt = self.key_t(S, s).unsqueeze(1)
        node = self.nodes_ar.unsqueeze(0)
        bl_lat, bl_rps = S["bl_server_lat"], S["bl_rps"]
        lat_sigma = S["lat_sigma"]
        if nodes is not None:
            row = row[torch.arange(row.shape[0], device=self.device), nodes].unsqueeze(1)
            node = nodes.unsqueeze(1)
            idx = nodes.unsqueeze(1)
            bl_lat, bl_rps = bl_lat.gather(1, idx), bl_rps.gather(1, idx)
            lat_sigma = lat_sigma.gather(1, idx)
        seed = S["h_seed"].unsqueeze(1)
        down = row[..., M.S_DOWN] >= 1.0
        missing = down | (_tu(seed, kt, node, CH_HEALTH, HS_MISSING) < S["p_missing"].unsqueeze(1))
        err = (row[..., M.S_ERR] * self._jitter(S, kt, node, CH_HEALTH, HS_ERR)).clamp(max=1.0)
        lat = row[..., M.S_LAT] * self._jitter(S, kt, node, CH_HEALTH, HS_LAT, lat_sigma)
        spike = _tu(seed, kt, node, CH_HEALTH, HS_SPIKE) < S["p_spike"].unsqueeze(1)
        lat = torch.where(spike, lat * (1.5 + 1.5 * _tu(seed, kt, node, CH_HEALTH,
                                                                 HS_SPIKE_SIZE, self.dtype)), lat)
        rps = row[..., M.S_RPS] * self._jitter(S, kt, node, CH_HEALTH, HS_RPS)
        zero = torch.zeros_like(err)
        return {"down": down, "missing": missing, "err": torch.where(missing, zero, err),
                "lat": torch.where(missing, zero, lat), "rps": torch.where(missing, zero, rps),
                "bl_lat": bl_lat, "bl_rps": bl_rps}

    def _metric(self, S, s, m: int, nodes=None):
        """metric_sample for sample time s [B]: value and validity, [B, n] or [B, 1]."""
        row = self._hist(S, s)
        node = self.nodes_ar.unsqueeze(0)
        if nodes is not None:
            row = row[torch.arange(row.shape[0], device=self.device), nodes].unsqueeze(1)
            node = nodes.unsqueeze(1)
        kt = self.key_t(S, s).unsqueeze(1)
        seed = S["h_seed"].unsqueeze(1)
        ok = row[..., M.S_DOWN] < 1.0
        ok = ok & ~(_tu(seed, kt, node, CH_METRIC, m * 8 + MS_MISSING) <
                    S["p_missing"].unsqueeze(1))
        v = (row[..., M.S_CPU + m] * self._jitter(S, kt, node, CH_METRIC, m * 8 + MS_JITTER)
             ).clamp(max=1.0)
        return torch.where(ok, v, torch.zeros_like(v)), ok

    def _status(self, S):
        """Status code, ready count and termination for all nodes [B, n]."""
        f, r = S["fault"], S["replicas"]
        code = torch.full_like(f, M.ST_RUNNING)
        code = torch.where(self._probe_failed(S), M.ST_NOTREADY, code)
        code = torch.where(S["oom"], M.ST_OOM, code)
        code = torch.where((f == F_CONT_KILL) & (S["heal"] > 0), M.ST_NOTREADY, code)
        code = torch.where((f == F_POD_KILL) & (S["heal"] > 0), M.ST_CREATING, code)
        code = torch.where(f == F_POD_FAILURE, M.ST_NOTREADY, code)
        code = torch.where(f == F_BAD_IMAGE, M.ST_CRASHLOOP, code)
        code = torch.where(S["roll_left"] > 0, torch.where(r > 1, M.ST_ROLLING, M.ST_CREATING),
                           code)
        ready = torch.round(r.to(S["sev"].dtype) * (1.0 - S["now_down"])).long()
        term = torch.where(S["ever_oom"] & (S["restarts"] > 0), 1,
                           torch.where(f == F_BAD_IMAGE, 2, 0))
        return code, ready, term

    # ----- agent knowledge updates ---------------------------------------------------------
    def _mark(self, S, block, sel):
        """Set known=1 and read time for [B, n] mask `sel`."""
        b = [k for k, _ in E.BLOCKS].index(block)
        o = E.OFF[block]
        S["K"][:, :, o] = torch.where(sel, 1.0, S["K"][:, :, o])
        S["read_t"][:, b] = torch.where(sel, S["t"].unsqueeze(1), S["read_t"][:, b])

    def _set(self, S, sel, block, start, values):
        """K[b, i, OFF[block] + start + k] = values[..., k] where sel[b, i]."""
        o = E.OFF[block] + start
        w = values.shape[-1]
        cur = S["K"][:, :, o:o + w]
        S["K"][:, :, o:o + w] = torch.where(sel.unsqueeze(-1), values.to(cur.dtype), cur)

    def _set1(self, S, sel_b, idx, block, start, values):
        """K[b, idx[b], OFF[block] + start + k] = values[b, k] where sel_b[b]. One node per
        env, so this touches [B, w] elements instead of [B, n, w], with no host sync."""
        o = E.OFF[block] + start
        w = values.shape[-1]
        rows = torch.arange(idx.shape[0], device=self.device)
        cur = S["K"][rows, idx, o:o + w]
        S["K"][rows, idx, o:o + w] = torch.where(sel_b.unsqueeze(1), values.to(cur.dtype), cur)

    def _mark1(self, S, sel_b, idx, block):
        b = [k for k, _ in E.BLOCKS].index(block)
        o = E.OFF[block]
        rows = torch.arange(idx.shape[0], device=self.device)
        S["K"][rows, idx, o] = torch.where(sel_b, 1.0, S["K"][rows, idx, o])
        S["read_t"][rows, b, idx] = torch.where(sel_b, S["t"], S["read_t"][rows, b, idx])

    def _alert_flags(self, S):
        """Which alerts fire on each node: [B, n, len(ALERTS)] bool."""
        B, n = S["fault"].shape
        h = self._health(S)
        A = torch.zeros((B, n, len(M.ALERTS)), dtype=torch.bool, device=self.device)
        A[..., M.AL_DOWN] = h["down"]
        live = ~h["missing"]
        A[..., M.AL_ERR] = live & (h["err"] > M.ERR_ALERT)
        A[..., M.AL_LAT] = live & (h["lat"] > M.LAT_ALERT * h["bl_lat"])
        A[..., M.AL_TRAFFIC] = live & (h["rps"] < M.TRAFFIC_ALERT * h["bl_rps"])
        code, _, _ = self._status(S)
        r_now = self._hist(S, S["t"])[..., M.S_RESTARTS]
        r_before = self._hist(S, S["t"] - 2)[..., M.S_RESTARTS]
        A[..., M.AL_CRASH] = (code == M.ST_CRASHLOOP) | (code == M.ST_OOM) | (r_now > r_before)
        s = S["t"] - S["lag"]
        for m, a in ((1, M.AL_MEM), (0, M.AL_CPU), (2, M.AL_IO)):
            v, ok = self._metric(S, s, m)
            A[..., a] = ok & (v > M.UTIL_ALERT)
        kt = self.key_t(S).unsqueeze(1)
        seed = S["h_seed"].unsqueeze(1)
        for a in M.FLAPPY:
            flap = _tu(seed, kt, self.nodes_ar.unsqueeze(0), CH_FLAP, a) < \
                S["p_flap"].unsqueeze(1)
            A[..., a] = A[..., a] | flap
        return A

    def _read_alerts(self, S, mask):
        A = self._alert_flags(S)
        self._write_alerts(S, mask, A.to(S["K"].dtype), A.sum((1, 2)))

    def _write_alerts(self, S, mask, flags, count):
        B, n = S["fault"].shape
        sel = mask.unsqueeze(1).expand(B, n)
        self._set(S, sel, "alert", 2, flags)
        self._mark(S, "alert", sel)
        S["alerts_t"] = torch.where(mask, S["t"], S["alerts_t"])
        S["n_alerts"] = torch.where(mask, count, S["n_alerts"])

    def _read_changes(self, S, mask):
        B, n = S["fault"].shape
        t = S["t"].unsqueeze(1)
        hz = M.CHANGE_HORIZON
        vals = torch.zeros((B, n, 6), dtype=S["K"].dtype, device=self.device)
        dep_ago, cfg_ago = t - S["dep_stamp"], t - S["cfg_stamp"]
        vals[..., 0] = (dep_ago <= hz).to(vals.dtype)
        vals[..., 1] = torch.where(dep_ago <= hz, dep_ago / hz, 0.0)
        vals[..., 2] = (cfg_ago <= hz).to(vals.dtype)
        vals[..., 3] = torch.where(cfg_ago <= hz, cfg_ago / hz, 0.0)
        vals[..., 4] = (t - S["scale_stamp"] <= hz).to(vals.dtype)
        vals[..., 5] = (t - S["agent_stamp"] <= hz).to(vals.dtype)
        # An agent change on a node hides nothing else in the reference: it sets "by
        # agent" and the others are still recorded from their own rows.
        sel = mask.unsqueeze(1).expand(B, n)
        self._set(S, sel, "change", 2, vals)
        self._mark(S, "change", sel)
        S["changes_t"] = torch.where(mask, S["t"], S["changes_t"])

    def _read_health(self, S, sel_b, i):
        self._set1(S, sel_b, i, "health", 2, self._health_vals(S, i))
        self._mark1(S, sel_b, i, "health")

    def _health_vals(self, S, i):
        """Encoded health reading of node i[b]: [B, 5]."""
        h = self._health(S, i)
        lat = torch.where(h["missing"], 0.0, torch.log10(
            (h["lat"] / h["bl_lat"]).clamp(min=1e-30)).clamp(-1.0, 2.0))
        lat = torch.where(h["missing"] | (h["lat"] <= 0), 0.0, lat)
        rps = torch.where(h["missing"] | (h["rps"] <= 0), 0.0, torch.log10(
            (h["rps"] / h["bl_rps"]).clamp(min=1e-30)).clamp(-2.0, 1.0))
        return torch.stack([h["down"].to(lat.dtype), h["missing"].to(lat.dtype), h["err"], lat,
                            rps], -1)[:, 0]                 # [B, 5]

    def _read_metrics(self, S, sel_b, i):
        self._set1(S, sel_b, i, "metric", 2, self._metric_vals(S, i))
        self._mark1(S, sel_b, i, "metric")

    def _metric_vals(self, S, i):
        """Encoded metrics reading of node i[b]: [B, 8]."""
        end = S["t"] - S["lag"]
        vals, oks = [], []
        for m in range(3):
            vs, os_ = [], []
            for w in range(M.WINDOW):
                v, ok = self._metric(S, end - (M.WINDOW - 1) + w, m, i)
                vs.append(v[:, 0])
                os_.append(ok[:, 0])
            vals.append(torch.stack(vs, 1))
            oks.append(torch.stack(os_, 1))
        V, OK = torch.stack(vals, 1), torch.stack(oks, 1)       # [B, 3, W]
        idx = torch.arange(M.WINDOW, device=self.device)
        last_i = torch.where(OK, idx, -1).amax(-1)
        first_i = torch.where(OK, idx, M.WINDOW).amin(-1)
        cnt = OK.sum(-1)
        last = torch.where(cnt > 0, V.gather(-1, last_i.clamp(min=0).unsqueeze(-1)).squeeze(-1), 0.0)
        first = torch.where(cnt > 0, V.gather(-1, first_i.clamp(max=M.WINDOW - 1).unsqueeze(-1)
                                              ).squeeze(-1), 0.0)
        slope = torch.where(cnt >= 2, last - first, 0.0)
        none = (3 * M.WINDOW - cnt.sum(-1)).to(V.dtype) / (3 * M.WINDOW)
        latest_none = (~OK[:, 0, -1]).to(V.dtype)
        return torch.cat([last, slope, none.unsqueeze(1), latest_none.unsqueeze(1)], 1)

    def _read_status(self, S, sel_b, i):
        self._set1(S, sel_b, i, "status", 2, self._status_vals(S, i))
        self._mark1(S, sel_b, i, "status")

    def _status_vals(self, S, i):
        """Encoded pod status of node i[b]: [B, len(STATUS) + 3 + len(TERMINATION)]."""
        code, ready, term = self._status(S)
        rows = torch.arange(code.shape[0], device=self.device)
        c, rd, tm = code[rows, i], ready[rows, i], term[rows, i]
        r, rs = S["replicas"][rows, i], S["restarts"][rows, i]
        dt = S["K"].dtype
        return self._status_row(S, c, rd, r, rs, tm)

    def _status_row(self, S, code, ready, replicas, restarts, term):
        dt = S["K"].dtype
        return torch.cat([torch.nn.functional.one_hot(code, len(M.STATUS)).to(dt),
                          (ready.to(dt) / replicas.to(dt)).unsqueeze(1),
                          (torch.log1p(restarts.to(dt)) / 3.0).unsqueeze(1),
                          (replicas.to(dt) / M.MAX_REPLICAS).unsqueeze(1),
                          torch.nn.functional.one_hot(term, len(M.TERMINATION)).to(dt)], 1)

    def _gather(self, S, key, idx):
        return S[key].gather(1, idx)

    def _read_logs(self, S, sel_b, i):
        unavailable, own, clutter, tmpl = self._logs_parts(S, i)
        self._write_logs(S, sel_b, i, unavailable, own, clutter, tmpl)

    def _write_logs(self, S, sel_b, i, unavailable, own, clutter, tmpl):
        """Write a logs reading: own block of node i[b], and each callee's inbound block
        (call template tmpl[:, p], -1 for none) unless the logs were unavailable."""
        dt = S["K"].dtype
        vals = torch.cat([unavailable.to(dt).unsqueeze(1), own.to(dt), clutter.to(dt).unsqueeze(1)], 1)
        self._set1(S, sel_b, i, "logs", 2, vals)
        self._mark1(S, sel_b, i, "logs")
        for p in range(self.D):
            j = self.callee[i, p]
            valid = self.cmask[i, p] & sel_b & ~unavailable
            t = tmpl[:, p]
            onehot = torch.nn.functional.one_hot(t.clamp(min=0), len(M.LOG_CALL)).to(dt)
            onehot = torch.where((t >= 0).unsqueeze(1), onehot, 0.0)
            self._set1(S, valid, j, "inbound", 2, onehot)
            self._mark1(S, valid, j, "inbound")

    def _logs_parts(self, S, i):
        """Logs reading of node i[b]: unavailable [B], own flags [B, 4], clutter [B], and the
        call template per callee position [B, D] (-1: none; computed even when unavailable)."""
        B = i.shape[0]
        rows = torch.arange(B, device=self.device)
        code, _, _ = self._status(S)
        f = S["fault"][rows, i]
        unavailable = (code[rows, i] == M.ST_CREATING) | (f == F_POD_FAILURE)
        kt = self.key_t(S)
        seed = S["h_seed"]
        own = torch.stack([
            f == F_BAD_IMAGE,
            ((f == F_LEAK) & (S["leak"][rows, i] > 0.85)) | ((f == F_MEM) & ~S["sat_hidden"][rows, i]),
            f == F_AUTH,
            S["now_own_lat"][rows, i] > M.SLOW_LOG * S["base_lat"][rows, i]], 1)
        drops = torch.stack([_tu(seed, kt, i, CH_LOG, k * 32 + 31) for k in range(4)], 1)
        own = own & (drops >= S["p_log_drop"].unsqueeze(1)) & ~unavailable.unsqueeze(1)
        cl_u = _tu(seed, kt, i, CH_CLUTTER, 0)
        clutter = (cl_u < S["p_clutter"]) & ~unavailable
        # Call templates, one per callee position.
        serving = S["now_down"][rows, i] < 1.0
        tmpls = []
        for p in range(self.D):
            j = self.callee[i, p]
            e, cl = S["now_c_err"][rows, j], S["now_c_lat"][rows, j]
            tmpl = torch.full_like(j, -1)
            slow = cl > M.SLOW_LOG * S["bl_client_lat"][rows, j]
            tmpl = torch.where(slow, M.LC_SLOW, tmpl)
            bad = e > M.ERR_LOG
            kind = torch.full_like(j, M.LC_UPSTREAM)
            kind = torch.where((S["now_loss"][rows, j] > 0) | (cl > M.TIMEOUT_MS), M.LC_TIMEOUT, kind)
            kind = torch.where(S["now_auth"][rows, j] > 0, M.LC_AUTH, kind)
            kind = torch.where((S["now_down"][rows, j] >= 1.0) | (S["now_cfg"][rows, j] > 0),
                               M.LC_REFUSED, kind)
            tmpl = torch.where(bad, kind, tmpl)
            tmpl = torch.where(serving, tmpl, -1)
            drop = _tu(seed, kt, i, CH_LOG, (tmpl.clamp(min=0) + 8) * 32 + p) < S["p_log_drop"]
            tmpl = torch.where((tmpl >= 0) & drop, -1, tmpl)
            tmpls.append(torch.where(self.cmask[i, p], tmpl, -1))
        tmpl = torch.stack(tmpls, 1) if tmpls else torch.zeros((B, 0), dtype=torch.long,
                                                               device=self.device)
        return unavailable, own, clutter, tmpl

    def _read_traces(self, S, sel_b, i):
        unavailable, vals = self._traces_parts(S, i)
        for p in range(self.D):
            j = self.callee[i, p]
            valid = self.cmask[i, p] & sel_b & ~unavailable
            self._set1(S, valid, j, "trace", 2, vals[:, p])
            self._mark1(S, valid, j, "trace")

    def _traces_parts(self, S, i):
        """Traces reading of node i[b]: unavailable [B] and the encoded call to each callee
        position [B, D, 4] (computed even when unavailable)."""
        B = i.shape[0]
        rows = torch.arange(B, device=self.device)
        rps_now = self._hist(S, S["t"])[rows, i, M.S_RPS]
        unavailable = (rps_now < 0.01 * S["bl_rps"][rows, i]) | (S["now_down"][rows, i] >= 1.0)
        kt = self.key_t(S)
        dt = S["K"].dtype
        out = []
        for p in range(self.D):
            j = self.callee[i, p]
            err = (S["now_c_err"][rows, j] * self._jitter(S, kt, i, CH_TRACE, p * 8 + TS_ERR)
                   ).clamp(max=1.0)
            ls = S["lat_sigma"][rows, j]
            cl = S["now_c_lat"][rows, j] * self._jitter(S, kt, i, CH_TRACE, p * 8 + TS_CLIENT_LAT, ls)
            has_sl = (S["now_down"][rows, j] < 1.0) & (S["now_cfg"][rows, j] == 0)
            sl = S["now_s_lat"][rows, j] * self._jitter(S, kt, i, CH_TRACE, p * 8 + TS_SERVER_LAT, ls)
            base = S["bl_client_lat"][rows, j]
            r1 = torch.log10((cl / base).clamp(min=1e-30)).clamp(-1.0, 2.0)
            r1 = torch.where((cl > 0) & (base > 0), r1, 0.0)
            r2 = torch.log10((cl / sl).clamp(min=1e-30)).clamp(0.0, 2.0)
            r2 = torch.where(has_sl & (cl > 0) & (sl > 0), r2, 0.0)
            out.append(torch.stack([err, r1, r2, (~has_sl).to(dt)], 1))
        vals = torch.stack(out, 1) if out else torch.zeros((B, 0, 4), dtype=dt, device=self.device)
        return unavailable, vals

    # ----- step ------------------------------------------------------------------------------
    def _any(self, mask):
        return (not self.lazy) or bool(mask.any())

    def step(self, actions: torch.Tensor):
        S, cfg, rc = self.S, self.cfg, self.cfg.reward
        d, n = self.device, self.n
        a = actions.to(d).long()
        B = a.shape[0]
        rows = torch.arange(B, device=d)
        dt = S["sev"].dtype
        nsvc = T.N_SERVICE_TOOLS * n
        is_svc = a < nsvc
        tool = torch.where(is_svc, a // n, -1)
        i = torch.where(is_svc, a % n, 0)
        g = torch.where(is_svc, -1, a - nsvc)
        reward = torch.full((B,), -rc.step, dtype=dt, device=d)
        info = {}

        is_read = (is_svc & (tool < 5)) | (g == T.G_ALERTS) | (g == T.G_CHANGES)
        S["st_reads"] = S["st_reads"] + is_read.long()
        for k, fn in ((T.T_HEALTH, self._read_health), (T.T_METRICS, self._read_metrics),
                      (T.T_STATUS, self._read_status), (T.T_LOGS, self._read_logs),
                      (T.T_TRACES, self._read_traces)):
            sel = tool == k
            if self._any(sel):
                fn(S, sel, i)
        sel = g == T.G_ALERTS
        if self._any(sel):
            self._read_alerts(S, sel)
        sel = g == T.G_CHANGES
        if self._any(sel):
            self._read_changes(S, sel)

        # Writes.
        is_write = is_svc & (tool >= 5)
        widx = (tool - 5).clamp(min=0)                        # restart, scale, rollback, revert
        fi = S["fault"][rows, i]
        helps = ((widx == 0) & self.restart_fix_t[fi]) | ((widx == 1) & self.sat_t[fi]) | \
            ((widx == 2) & self.rollback_fix_t[fi]) | ((widx == 3) & self.revert_fix_t[fi])
        busy = (S["roll_left"][rows, i] > 0) | (S["pend_left"][rows, i] > 0)
        reject = busy.clone()
        reject |= (widx == 2) & ~S["has_deploy"][rows, i]
        reject |= (widx == 1) & (S["replicas"][rows, i] >= M.MAX_REPLICAS)
        reject |= (widx == 3) & ~(S["has_config"][rows, i] | self.is_store[i])
        accepted = is_write & ~reject
        wasted = is_write & (reject | ~helps)
        S["st_writes"] = S["st_writes"] + is_write.long()
        S["st_harmful_writes"] = S["st_harmful_writes"] + (is_write & (fi == 0)).long()
        S["st_wasted_writes"] = S["st_wasted_writes"] + wasted.long()
        reward = reward - torch.where(wasted, rc.wasted, 0.0)
        delay = S["delays"][rows, widx]
        at = accepted.unsqueeze(1) & (self.nodes_ar.unsqueeze(0) == i.unsqueeze(1))
        roll = at & ((widx == 0) | (widx == 2)).unsqueeze(1)
        pend = at & ((widx == 1) | (widx == 3)).unsqueeze(1)
        S["roll_left"] = torch.where(roll, (delay + 1).unsqueeze(1), S["roll_left"])
        S["roll_kind"] = torch.where(roll, torch.where(widx == 0, 1, 2).unsqueeze(1), S["roll_kind"])
        S["roll_fixes"] = torch.where(roll, helps.unsqueeze(1), S["roll_fixes"])
        S["pend_left"] = torch.where(pend, delay.unsqueeze(1), S["pend_left"])
        S["pend_kind"] = torch.where(pend, torch.where(widx == 1, PEND_SCALE, PEND_REVERT).unsqueeze(1),
                                     S["pend_kind"])
        S["agent_stamp"] = torch.where(at, S["t"].unsqueeze(1), S["agent_stamp"])
        S["lw_t"] = torch.where(at, S["t"].unsqueeze(1), S["lw_t"])
        S["lw_kind"] = torch.where(at, widx.unsqueeze(1), S["lw_kind"])

        # Escalation.
        esc = g == T.G_ESCALATE
        llm = cfg.llm
        any_unfix = self._unfixable(S).any(1)
        S["st_escalated"] = torch.where(esc, 1, S["st_escalated"])
        S["st_over_escalation"] = torch.where(esc & ~any_unfix, 1, S["st_over_escalation"])
        harm = self._impact(S) * (llm.seconds / M.STEP_SECONDS)
        reward = reward - torch.where(esc, rc.escalate_base + rc.usd * llm.usd + rc.impact * harm, 0.0)
        S["st_user_impact"] = S["st_user_impact"] + torch.where(esc, harm, 0.0)
        u = _tu(S["h_seed"].unsqueeze(1), self.key_t(S).unsqueeze(1), self.nodes_ar,
                      CH_ESCALATE, S["fault"])
        ok = ((S["fault"] == 0) | (u < self.llm_success[S["fault"]])).all(1)
        esc_ok, esc_bad = esc & ok, esc & ~ok
        reward = reward + torch.where(esc_ok, rc.resolve, 0.0) - torch.where(esc_bad, rc.unresolved, 0.0)
        S["resolved"] = S["resolved"] | esc_ok
        S["escalated"] = S["escalated"] | esc
        S["st_mitigated_step"] = torch.where(esc_ok & (S["st_mitigated_step"] < 0),
                                             S["t"] + llm_steps(llm), S["st_mitigated_step"])

        # Resolve.
        res = g == T.G_RESOLVE
        truth = self._resolved(S)
        reward = reward + torch.where(res & truth, rc.resolve, 0.0) - \
            torch.where(res & ~truth, rc.unresolved + rc.premature, 0.0)
        S["resolved"] = S["resolved"] | (res & truth)
        S["st_premature_close"] = torch.where(res & ~truth, 1, S["st_premature_close"])

        # Time passes for everyone still working.
        ended = esc | res
        alive = ~ended
        self._advance(S, alive)
        harm = self._impact(S)
        S["st_user_impact"] = S["st_user_impact"] + torch.where(alive, harm, 0.0)
        reward = reward - torch.where(alive, rc.impact * harm, 0.0)
        induced = self._agent_down(S).sum(1)
        S["st_blast_radius"] = S["st_blast_radius"] + torch.where(alive, induced, 0)
        reward = reward - torch.where(alive, rc.blast * induced.to(dt), 0.0)
        self._check_mitigated(S, alive)
        timeout = alive & (S["t"] >= cfg.max_steps)
        reward = reward - torch.where(timeout, rc.unresolved, 0.0)
        done = ended | timeout
        S["st_steps"] = torch.where(done, S["t"], S["st_steps"])
        S["st_resolved"] = torch.where(done, S["resolved"].long(), S["st_resolved"])
        under = done & ~S["resolved"] & ~S["escalated"] & self._unfixable(S).any(1)
        S["st_under_escalation"] = torch.where(done, under.long(), S["st_under_escalation"])

        info["final_stats"] = {k: S["st_" + k].clone() for k in STAT_KEYS}
        info["escalated"] = esc
        info["wasted"] = wasted
        if self.autoreset:
            self.reset_envs(done)
        return self.encode(), reward, done, info

    def reset_envs(self, mask):
        """Start new incidents (gathered from the bank) where mask is True."""
        if self.graph_safe:
            pick = hash_key(self.seed & 0x7FFFFFFF, self._resets, 0, CH_RESET, self._slots) % self.M
            self._resets.add_(1)
        else:
            pick = torch.randint(0, self.M, (self.B,), generator=self.gen, device=self.device)
        if self.lazy:
            # CPU: copy only the environments that ended (needs their indices).
            idx = mask.nonzero().squeeze(1)
            if idx.numel() == 0:
                return
            src = pick[idx]
            for k, v in self.bank.items():
                self.S[k][idx] = v[src]
            return
        # GPU: a masked select over the whole batch, no host sync.
        for k, v in self.bank.items():
            m = mask.view(-1, *([1] * (v.dim() - 1)))
            self.S[k] = torch.where(m, v[pick], self.S[k])

    # ----- encoding --------------------------------------------------------------------------
    def encode(self, S=None) -> torch.Tensor:
        S = self.S if S is None else S
        K = S["K"].clone()
        t = S["t"]
        for b, (block, _) in enumerate(E.BLOCKS):
            if block in ("static", "mine"):
                continue
            o = E.OFF[block]
            rt = S["read_t"][:, b]
            age = ((t.unsqueeze(1) - rt).clamp(max=int(E.AGE_CAP)).to(K.dtype) / E.AGE_CAP)
            K[:, :, o + 1] = torch.where(rt >= 0, age, 0.0)
        o = E.OFF["mine"]
        wt = S["lw_t"]
        wrote = wt >= 0
        K[:, :, o] = wrote.to(K.dtype)
        K[:, :, o + 1] = torch.where(wrote, (t.unsqueeze(1) - wt).clamp(max=int(E.AGE_CAP)).to(K.dtype)
                                     / E.AGE_CAP, 0.0)
        kinds = torch.nn.functional.one_hot(S["lw_kind"], 4).to(K.dtype)
        K[:, :, o + 2:o + 6] = torch.where(wrote.unsqueeze(-1), kinds, 0.0)
        at = S["alerts_t"]
        g = torch.stack([
            t.to(K.dtype) / self.cfg.max_steps,
            (at >= 0).to(K.dtype),
            torch.where(at >= 0, (t - at).clamp(max=int(E.AGE_CAP)).to(K.dtype) / E.AGE_CAP, 0.0),
            (S["changes_t"] >= 0).to(K.dtype),
            S["n_alerts"].clamp(max=10).to(K.dtype) / 10.0], 1)
        return torch.cat([g, K.flatten(1)], 1).to(self.dtype)


STAT_KEYS = ("steps", "resolved", "escalated", "reads", "writes", "wasted_writes",
             "harmful_writes", "blast_radius", "over_escalation", "under_escalation",
             "premature_close", "mitigated_step", "user_impact")
