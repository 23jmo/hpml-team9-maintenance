"""The hidden world of one incident: what is broken, how it evolves, what it does.

An EpisodeSpec fixes everything about an incident before it starts: the
faults and their severity, the app's normal behavior (latencies, traffic,
resource use), replica counts, red herrings, how long operations take, and
how noisy the monitoring is. `sample_spec` draws one from the `Variation`
ranges. The `World` then runs it forward one 30-second step at a time.

The agent never sees this module's state. It only sees tool readings
(observe.py), which are computed from the true signals below plus noise.

Symptom model, per node and step:
- own condition: share of pods down, own error rate and own latency, from the
  node's fault and from operations in progress (a restart of a single replica
  takes it down);
- server view: what the node reports about itself, including errors and
  latency inherited from the nodes it calls;
- client view: what callers see when they call the node, which adds faults on
  the way in (network delay/loss, a broken Service port);
- traffic: requests stop reaching nodes behind a node that is down.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field, replace

from . import model as M
from .faults import (CODE, CONFIG_CAUSED, DEPLOY_CAUSED, FAULTS, NAME, SATURATION, UNFIXABLE,
                     WRITES, ScenarioConfig, sample_faults)
from .hashrng import CH_FIX, uniform
from .topologies import Topology

F_POD_FAILURE, F_CONFIG, F_CPU, F_MEM, F_IO, F_DELAY, F_LOSS, F_POD_KILL, F_CONT_KILL, \
    F_BAD_IMAGE, F_LEAK, F_AUTH = range(1, 13)
SAT_CODES = {CODE[f] for f in SATURATION}
RESTART_FIXES = {F_POD_FAILURE, F_POD_KILL, F_CONT_KILL}
ROLLBACK_FIXES = {CODE[f] for f in DEPLOY_CAUSED}
REVERT_FIXES = {F_CONFIG, F_AUTH}
UNFIXABLE_CODES = {CODE[f] for f in UNFIXABLE}
OP_NONE, OP_RESTART, OP_ROLLBACK = 0, 1, 2          # rollouts (pods replaced)
PEND_NONE, PEND_SCALE, PEND_REVERT = 0, 1, 2        # changes that land later
WRITE_INDEX = {w: k for k, w in enumerate(WRITES)}  # restart, scale, rollback, revert_config


@dataclass(frozen=True)
class Variation:
    """Ranges every episode's settings are drawn from (domain randomization).

    Defaults are deliberately broad guesses. `calibrate.py` narrows them to
    what recordings of a real cluster show.
    """
    replicas: tuple[int, ...] = (1, 1, 2, 3)          # drawn uniformly per service
    service_latency_ms: tuple[float, float] = (5.0, 40.0)
    store_latency_ms: tuple[float, float] = (1.0, 5.0)
    entry_rps: tuple[float, float] = (50.0, 200.0)
    rps_share: tuple[float, float] = (0.3, 1.0)       # non-entry nodes, share of entry traffic
    cpu: tuple[float, float] = (0.05, 0.35)
    mem: tuple[float, float] = (0.20, 0.55)
    io: tuple[float, float] = (0.02, 0.20)
    base_err: tuple[float, float] = (0.0, 0.003)
    traffic: tuple[float, float] = (0.6, 1.4)
    call_share: tuple[float, float] = (0.2, 1.0)      # share of a caller's requests that use an edge
    soft_weight: tuple[float, float] = (0.0, 0.3)     # how much a soft edge's errors still hurt
    severity: tuple[float, float] = (M.SEV_LO, M.SEV_HI)
    leak_start: tuple[float, float] = (0.45, 0.8)
    leak_steps: tuple[int, int] = (4, 10)             # steps from LEAK_RESET to OOM
    pod_kill_heal: tuple[int, int] = (1, 3)           # steps still to go when the agent starts
    deploy_minutes_ago: tuple[float, float] = (5.0, 40.0)
    config_minutes_ago: tuple[float, float] = (3.0, 30.0)
    herring_cpu: tuple[float, float] = (0.0, 0.15)    # per healthy node: batch job burning CPU
    herring_change: tuple[float, float] = (0.0, 0.4)  # per incident: a harmless recent change
    delays: dict = field(default_factory=lambda: {
        "restart": (1, 2), "scale": (1, 2), "rollback": (1, 3), "revert_config": (1, 2)})
    p_fix: tuple[float, float] = (0.8, 1.0)           # a correct write works
    sigma: tuple[float, float] = (0.02, 0.15)         # multiplicative metric jitter
    p_missing: tuple[float, float] = (0.0, 0.05)
    p_spike: tuple[float, float] = (0.0, 0.05)
    lag: tuple[int, int] = (0, M.MAX_LAG)
    p_clutter: tuple[float, float] = (0.05, 0.4)
    p_flap: tuple[float, float] = (0.0, 0.02)
    p_log_drop: tuple[float, float] = (0.0, 0.1)
    # Calibration knobs (defaults reproduce the original model; see calibrated()):
    sat_lat_slope: tuple[float, float] = (3.0, 3.0)     # latency growth per unit of overload
    sat_err_scale: tuple[float, float] = (1.0, 1.0)     # how much overload turns into timeouts
    fail_lat_ms: tuple[float, float] = (0.0, 0.0)       # retries/timeouts on calls that fail
    probe_delay_ms: tuple[float, float] = (1e9, 1e9)    # network delay that fails readiness probes
    probe_loss: tuple[float, float] = (2.0, 2.0)        # packet loss that fails liveness probes
    mesh_overhead_ms: tuple[float, float] = (0.0, 0.0)  # client-side proxy cost per call
    # Robustness knobs: signature variants and overlapping symptoms. The defaults
    # draw no random numbers and change nothing; robust() opens them.
    cont_kill_heal: tuple[int, int] = (1, 1)            # steps a killed container needs
    p_leak_no_deploy: tuple[float, float] = (0.0, 0.0)  # a leak with no deploy to roll back
    p_sat_hidden: tuple[float, float] = (0.0, 0.0)      # overload of a limit no metric shows
    p_early_page: tuple[float, float] = (0.0, 0.0)      # faults begin just before the page
    herring_near: tuple[float, float] = (0.0, 0.0)      # a harmless change next to a fault
    p_gap: tuple[float, float] = (0.0, 0.0)             # per healthy node: a benign trace gap...
    gap_ms: tuple[float, float] = (5.0, 80.0)           # ...of this many ms
    p99_noise: tuple[float, float] = (0.0, 0.0)         # extra p99 noise on low-traffic services

    PRESETS = ("default", "calibrated", "robust", "fitted")
    FITTED_FILE = "fitted/online_boutique.json"         # relative to this package

    @staticmethod
    def named(name: str) -> "Variation":
        """A preset by name: default, calibrated, robust or fitted."""
        if name not in Variation.PRESETS:
            raise ValueError(f"unknown variation {name!r}; choose from {Variation.PRESETS}")
        return Variation() if name == "default" else getattr(Variation, name)()

    @staticmethod
    def calibrated() -> "Variation":
        """Ranges fitted to recordings of Online Boutique on GKE (December 2026,
        realcluster/calibrate.py): overload mostly slows a service down instead of
        failing requests; failed calls are slow (client retries and timeouts); a
        network delay of about a second or heavy loss makes the service's own
        probes fail, so its pods go unready or restart; killed pods and containers
        come back within seconds; fixes take minutes to show (validate_faults on GKE,
        Dec 2026: a restart cleared a pod failure in 327 s, a config revert took 141 s,
        rollbacks took 3-8 steps in the evaluation episodes), not the default's 1-3 steps."""
        return Variation(sat_lat_slope=(6.0, 12.0), sat_err_scale=(0.0, 0.2),
                         fail_lat_ms=(800.0, 2500.0), probe_delay_ms=(900.0, 1100.0),
                         probe_loss=(0.5, 0.7), pod_kill_heal=(1, 1),
                         mesh_overhead_ms=(0.6, 1.2),
                         delays={"restart": (3, 8), "scale": (2, 4), "rollback": (3, 8),
                                 "revert_config": (2, 5)})

    @staticmethod
    def fitted(path=None) -> "Variation":
        """Ranges fitted to many real recordings (realcluster/refit.py writes the file):
        normal behavior from the healthy phases and fault physics from a search that
        maximizes signature agreement with the recordings."""
        import json
        from pathlib import Path
        path = Path(path) if path else Path(__file__).parent / Variation.FITTED_FILE
        return Variation.from_dict(json.loads(path.read_text())["variation"])

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else
                    {kk: list(vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
                for k, v in asdict(self).items()}

    @staticmethod
    def from_dict(d: dict) -> "Variation":
        """Inverse of to_dict; fields not in `d` keep their defaults."""
        known = {f for f in Variation.__dataclass_fields__}
        upd = {}
        for k, v in d.items():
            if k not in known:
                raise ValueError(f"unknown Variation field {k!r}")
            upd[k] = ({kk: tuple(vv) for kk, vv in v.items()} if isinstance(v, dict)
                      else tuple(v) if isinstance(v, list) else v)
        return Variation(**upd)

    @staticmethod
    def robust() -> "Variation":
        """Much wider ranges than calibrated(), plus signature variants, so that a
        policy cannot rely on crisp simulator-only patterns (see README.md,
        "Robust settings"). Its ranges contain the default and calibrated ones, except
        the probe thresholds (default: never) and harmless changes (more frequent).

        Noise: jitter up to 40%, up to 20% missing samples and latency spikes,
        cluttered and dropped log lines, flapping alerts, noisy p99 on services
        with little traffic. Dynamics: fixes that fail half the time, slow
        rollouts, slow or instant self-healing, fast and slow leaks. Physics:
        overload that only slows or also fails requests, slow failed calls,
        network faults that do or do not kill pods through failed probes, mesh
        overhead from 0 to 3 ms, low and uneven traffic. Variants: leaks with no
        deploy to roll back, saturation no metric shows, pages that come before
        the cause is visible, red-herring changes next to the fault, healthy
        services with a trace gap."""
        return Variation(
            replicas=(1, 1, 2, 3, 4), entry_rps=(10.0, 400.0), rps_share=(0.05, 1.0),
            traffic=(0.3, 2.0), call_share=(0.05, 1.0), soft_weight=(0.0, 0.5),
            leak_start=(0.45, 0.9), leak_steps=(2, 16), pod_kill_heal=(1, 4),
            deploy_minutes_ago=(1.0, 45.0), config_minutes_ago=(1.0, 45.0),
            herring_cpu=(0.0, 0.3), herring_change=(0.3, 0.9),
            delays={"restart": (1, 3), "scale": (1, 4), "rollback": (1, 4),
                    "revert_config": (1, 3)},
            p_fix=(0.5, 1.0), sigma=(0.02, 0.4), p_missing=(0.0, 0.2), p_spike=(0.0, 0.2),
            lag=(0, M.MAX_LAG), p_clutter=(0.0, 0.8), p_flap=(0.0, 0.06),
            p_log_drop=(0.0, 0.4),
            sat_lat_slope=(1.5, 15.0), sat_err_scale=(0.0, 1.5), fail_lat_ms=(0.0, 3000.0),
            probe_delay_ms=(400.0, 3000.0), probe_loss=(0.35, 1.2),
            mesh_overhead_ms=(0.0, 3.0),
            cont_kill_heal=(1, 3), p_leak_no_deploy=(0.0, 0.5), p_sat_hidden=(0.0, 0.4),
            p_early_page=(0.0, 0.4), herring_near=(0.0, 0.6), p_gap=(0.0, 0.25),
            gap_ms=(5.0, 80.0), p99_noise=(0.0, 0.4))

    @staticmethod
    def nominal() -> "Variation":
        """Little variation: every range collapsed to a typical value."""
        return Variation(
            replicas=(2,), service_latency_ms=(20.0, 20.0), store_latency_ms=(3.0, 3.0),
            entry_rps=(100.0, 100.0), rps_share=(0.6, 0.6), cpu=(0.2, 0.2), mem=(0.4, 0.4),
            io=(0.1, 0.1), base_err=(0.001, 0.001), traffic=(1.0, 1.0),
            call_share=(0.6, 0.6), soft_weight=(0.1, 0.1), severity=(0.7, 0.7), leak_start=(0.6, 0.6),
            leak_steps=(6, 6), pod_kill_heal=(2, 2), deploy_minutes_ago=(15.0, 15.0),
            config_minutes_ago=(10.0, 10.0), herring_cpu=(0.0, 0.0), herring_change=(0.0, 0.0),
            delays={w: (1, 1) for w in WRITES}, p_fix=(1.0, 1.0), sigma=(0.05, 0.05),
            p_missing=(0.0, 0.0), p_spike=(0.0, 0.0), lag=(0, 0), p_clutter=(0.1, 0.1),
            p_flap=(0.0, 0.0), p_log_drop=(0.0, 0.0))


@dataclass(frozen=True)
class EpisodeSpec:
    """Everything about one incident, fixed before it starts. JSON-serializable."""
    topology: str
    seed: int                                  # keys every random draw during the episode
    faults: tuple[tuple[int, int, float], ...]  # (node, fault code, severity)
    replicas: tuple[int, ...]
    base_lat: tuple[float, ...]                # own latency in ms when healthy
    base_rps: tuple[float, ...]                # requests/s at traffic level 1
    base_cpu: tuple[float, ...]
    base_mem: tuple[float, ...]
    base_io: tuple[float, ...]
    base_err: tuple[float, ...]
    edge_w: tuple[float, ...]                  # per call edge: how much its errors hurt the caller
    traffic: float
    leak: tuple[tuple[float, int], ...]        # per node: (memory at onset, steps to OOM)
    heal: tuple[int, ...]                      # per node: steps a killed pod/container needs
    herring_cpu: tuple[int, ...]               # nodes with a batch job burning CPU
    changes: tuple[tuple[int, int, int, int], ...]  # (stamp step, node, kind, by_agent=0)
    page_delay: int                            # steps after onset until the first alert fired
    delays: tuple[int, int, int, int]          # restart, scale, rollback, revert_config
    p_fix: float
    sigma: float
    p_missing: float
    p_spike: float
    lag: int
    p_clutter: float
    p_flap: float
    p_log_drop: float
    sat_lat_slope: float = 3.0
    sat_err_scale: float = 1.0
    fail_lat_ms: float = 0.0
    probe_delay_ms: float = 1e9
    probe_loss: float = 2.0
    mesh_overhead_ms: float = 0.0
    # Signature variants (defaults: none).
    onset: int = 0                     # steps after the world began until the faults start
    no_deploy: tuple[int, ...] = ()    # leaking nodes with no recent deploy: nothing to roll back
    sat_hidden: tuple[int, ...] = ()   # saturated nodes whose resource metrics look normal
    gap_ms: tuple[float, ...] = ()     # per node: benign extra client-side latency (empty: none)
    p99_noise: float = 0.0             # extra latency jitter on services with little traffic

    def fault_dict(self, topo: Topology) -> dict[str, str]:
        return {topo.nodes[i]: NAME[c] for i, c, _ in self.faults}

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "EpisodeSpec":
        tup = lambda x: tuple(tuple(v) if isinstance(v, list) else v for v in x)
        d = dict(d)
        for k in ("faults", "leak", "changes"):
            d[k] = tup(d[k])
        for k in ("replicas", "base_lat", "base_rps", "base_cpu", "base_mem", "base_io",
                  "base_err", "edge_w", "heal", "herring_cpu", "delays", "no_deploy",
                  "sat_hidden", "gap_ms"):
            if k in d:
                d[k] = tuple(d[k])
        return EpisodeSpec(**d)


def _minutes_to_stamp(minutes: float) -> int:
    return -int(round(minutes * 60 / M.STEP_SECONDS))


def sample_spec(topo: Topology, split: str, seed: int, var: Variation = Variation(),
                scenario: ScenarioConfig = ScenarioConfig(),
                faults: dict[str, str] | None = None) -> EpisodeSpec:
    """Draw an incident. Same arguments, same incident.

    The agent starts when the first alert fires (the page). Faults that never
    raise an alert within PAGE_WAIT steps would never become incidents, so the
    draw is repeated (with new severities and settings) until one does.
    """
    rng = random.Random(seed)
    for attempt in range(20):
        spec = _draw_spec(topo, split, rng, var, scenario, faults)
        delay = page_delay(topo, spec)
        if delay is not None:
            return replace(spec, page_delay=delay, changes=tuple(
                (stamp - delay, i, kind, by) for stamp, i, kind, by in spec.changes))
        faults = spec.fault_dict(topo)        # keep the faults, redraw the rest
    return spec


def page_delay(topo: Topology, spec: EpisodeSpec) -> int | None:
    """Steps after the pre-roll until some alert fires, or None within PAGE_WAIT."""
    from .observe import Observer
    w = World(topo, spec)
    obs = Observer(w)
    for d in range(M.PAGE_WAIT + 1):
        if obs.alerts():
            return d
        w.advance()
    return None


def _draw_spec(topo, split, rng, var, scenario, faults) -> EpisodeSpec:
    U = rng.uniform
    if faults is None:
        faults = sample_faults(topo.nodes, topo.kinds, split, rng, scenario)
    n = topo.n
    entry = topo.index(topo.entry)
    stores = [topo.kinds[x] == "store" for x in topo.nodes]
    replicas = tuple(1 if stores[i] else rng.choice(var.replicas) for i in range(n))
    base_lat = tuple(U(*(var.store_latency_ms if stores[i] else var.service_latency_ms))
                     for i in range(n))
    entry_rps = U(*var.entry_rps)
    base_rps = tuple(entry_rps if i == entry else entry_rps * U(*var.rps_share) for i in range(n))
    base_cpu = tuple(U(*var.cpu) for _ in range(n))
    base_mem = tuple(U(*var.mem) for _ in range(n))
    base_io = tuple(U(*var.io) for _ in range(n))
    base_err = tuple(U(*var.base_err) for _ in range(n))
    # An edge's weight: share of the caller's requests that make this call, times
    # how much a failed call hurts (1 for a hard dependency).
    edge_w = tuple(U(*var.call_share) * (U(*var.soft_weight) if topo.is_soft(k) else 1.0)
                   for k in range(len(topo.calls)))
    traffic = U(*var.traffic)

    fl = [(topo.index(node), CODE[f], U(*var.severity)) for node, f in sorted(faults.items())]
    by_node = {i: c for i, c, _ in fl}
    leak, heal = [], []
    for i in range(n):
        leak.append((U(*var.leak_start), rng.randint(*var.leak_steps)))
        c = by_node.get(i)
        if c == F_POD_KILL:
            heal.append(M.PREROLL + rng.randint(*var.pod_kill_heal))
        elif c == F_CONT_KILL:
            heal.append(M.PREROLL + _drawi(rng, var.cont_kill_heal))
        else:
            heal.append(0)

    changes = []
    for i, c, _ in fl:
        if c in ROLLBACK_FIXES:
            changes.append((_minutes_to_stamp(U(*var.deploy_minutes_ago)) - M.PREROLL,
                            i, M.CK_DEPLOY, 0))
        elif c == F_CONFIG:
            changes.append((_minutes_to_stamp(U(*var.config_minutes_ago)) - M.PREROLL,
                            i, M.CK_CONFIG, 0))
    healthy = [i for i in range(n) if i not in by_node]
    herring_cpu = [i for i in healthy if rng.random() < U(*var.herring_cpu)]
    if healthy and rng.random() < U(*var.herring_change):
        i = rng.choice(healthy)
        kind = rng.choice((M.CK_DEPLOY, M.CK_CONFIG, M.CK_SCALE))
        changes.append((_minutes_to_stamp(U(5.0, 55.0)) - M.PREROLL, i, kind, 0))
    if not fl:
        # A false alarm still pages someone: a batch job pegs one node's CPU.
        i = rng.choice(range(n))
        if i not in herring_cpu:
            herring_cpu.append(i)
        base_cpu = tuple(max(c, 0.35) if k == i else c for k, c in enumerate(base_cpu))
    changes.sort()

    spec = EpisodeSpec(
        topology=topo.name, seed=rng.randrange(2**31), faults=tuple(fl), replicas=replicas,
        base_lat=base_lat, base_rps=base_rps, base_cpu=base_cpu, base_mem=base_mem,
        base_io=base_io, base_err=base_err, edge_w=edge_w, traffic=traffic,
        leak=tuple(leak), heal=tuple(heal), herring_cpu=tuple(sorted(herring_cpu)),
        changes=tuple(changes), page_delay=0,
        delays=tuple(rng.randint(*var.delays[w]) for w in WRITES),
        p_fix=U(*var.p_fix), sigma=U(*var.sigma), p_missing=U(*var.p_missing),
        p_spike=U(*var.p_spike), lag=rng.randint(*var.lag), p_clutter=U(*var.p_clutter),
        p_flap=U(*var.p_flap), p_log_drop=U(*var.p_log_drop),
        # Drawn only when a range is open, so default settings consume no randomness and
        # every existing incident stays exactly the same.
        sat_lat_slope=_draw(rng, var.sat_lat_slope), sat_err_scale=_draw(rng, var.sat_err_scale),
        fail_lat_ms=_draw(rng, var.fail_lat_ms), probe_delay_ms=_draw(rng, var.probe_delay_ms),
        probe_loss=_draw(rng, var.probe_loss), mesh_overhead_ms=_draw(rng, var.mesh_overhead_ms))
    return _draw_variants(topo, rng, var, spec)


def _draw(rng, r):
    return r[0] if r[0] == r[1] else rng.uniform(*r)


def _drawi(rng, r):
    return r[0] if r[0] == r[1] else rng.randint(*r)


def _prob(rng, r) -> float:
    """A probability drawn from range r; (0, 0) draws nothing."""
    return 0.0 if r[0] == r[1] == 0.0 else _draw(rng, r)


def _draw_variants(topo, rng, var, sp: EpisodeSpec) -> EpisodeSpec:
    """Signature variants, drawn after everything else and only from open ranges, so
    the default and calibrated settings draw nothing here and their incidents stay
    exactly the same."""
    n = topo.n
    by_node = {i: c for i, c, _ in sp.faults}
    healthy = [i for i in range(n) if i not in by_node]
    changes, heal, upd = list(sp.changes), list(sp.heal), {}
    # A memory leak with no recent deploy (a slow leak in a long-running version, or one
    # triggered by a traffic pattern): no rollback is possible, a restart only resets it.
    p = _prob(rng, var.p_leak_no_deploy)
    if p > 0.0:
        nd = tuple(i for i, c, _ in sp.faults if c == F_LEAK and rng.random() < p)
        if nd:
            upd["no_deploy"] = nd
            changes = [ch for ch in changes if not (ch[1] in nd and ch[2] == M.CK_DEPLOY)]
    # Saturation of something no resource metric shows (a thread or connection pool, a
    # rate limit): latency and timeouts without a pegged CPU, memory or disk. Scaling
    # out still fixes it.
    p = _prob(rng, var.p_sat_hidden)
    if p > 0.0:
        sh = tuple(i for i, c, _ in sp.faults if c in SAT_CODES and rng.random() < p)
        if sh:
            upd["sat_hidden"] = sh
    # Early page: the faults began only 0 to 2 steps before the agent could first be
    # paged, instead of at least PREROLL steps before. Metric history, restart counts,
    # leak growth and OOM kills have not built up, and with metric lag the first
    # readings can predate the fault. Kill faults heal at the same absolute time.
    p = _prob(rng, var.p_early_page) if sp.faults else 0.0
    if p > 0.0 and rng.random() < p:
        onset = M.PREROLL - rng.randint(0, 2)
        upd["onset"] = onset
        heal = [max(1, h - onset) if h > 0 else 0 for h in heal]
    # A harmless recent change on a caller or callee of a faulty node.
    p = _prob(rng, var.herring_near) if by_node else 0.0
    if p > 0.0 and rng.random() < p:
        near = sorted({j for i in by_node for j in topo.callers(i) + topo.callees(i)}
                      - set(by_node))
        if near:
            j = rng.choice(near)
            kind = rng.choice((M.CK_DEPLOY, M.CK_CONFIG))
            changes.append((_minutes_to_stamp(rng.uniform(1.0, 30.0)) - M.PREROLL, j, kind, 0))
    # Healthy services whose callers see a client/server gap all the time (a slow
    # sidecar, a cross-zone hop): part of normal, so not slower than usual.
    p = _prob(rng, var.p_gap)
    if p > 0.0:
        gap = [0.0] * n
        for i in healthy:
            if rng.random() < p:
                gap[i] = rng.uniform(*var.gap_ms)
        if any(gap):
            upd["gap_ms"] = tuple(gap)
    upd["p99_noise"] = _draw(rng, var.p99_noise)
    changes.sort()
    return replace(sp, changes=tuple(changes), heal=tuple(heal), **upd)


LOW_RPS = 20.0          # below this many requests/s, a p99 is computed from few samples


def lat_sigmas(sp: EpisodeSpec) -> list[float]:
    """Per node: log-normal sigma of latency readings. The episode's sigma, plus up to
    p99_noise on services with little traffic."""
    if sp.p99_noise == 0.0:
        return [sp.sigma] * len(sp.base_rps)
    return [sp.sigma + sp.p99_noise * min(1.0, LOW_RPS / (r * sp.traffic)) for r in sp.base_rps]


HERRING_CPU = 0.6


class World:
    """Hidden state of one incident, advanced one step at a time.

    Time starts at -PREROLL with the faults already active, and runs forward
    PREROLL steps before the agent's first action at t = 0, so that metric
    history, restart counts and leaks look like an incident in progress.
    """

    def __init__(self, topo: Topology, spec: EpisodeSpec):
        if spec.topology != topo.name:
            raise ValueError("spec is for another topology")
        self.topo, self.spec = topo, spec
        n = self.n = topo.n
        self.entry = topo.index(topo.entry)
        self.order = topo.callee_order()
        self.edges = topo.edge_index()
        self.callee_edges = [[k for k, (a, _) in enumerate(self.edges) if a == i] for i in range(n)]
        self.caller_edges = [[k for k, (_, b) in enumerate(self.edges) if b == i] for i in range(n)]

        self.fault = [0] * n
        self.sev = [0.0] * n
        self.replicas = list(spec.replicas)
        self.demand = [0.0] * n
        self.restarts = [0] * n
        self.no_deploy = set(spec.no_deploy)
        self.sat_hidden = set(spec.sat_hidden)
        self.gap = list(spec.gap_ms) if spec.gap_ms else [0.0] * n
        if spec.onset == 0:
            self._activate()              # faults already active (an early page delays this)
        self.leak = [spec.leak[i][0] for i in range(n)]
        self.leak_rate = [(1.0 - M.LEAK_RESET) / spec.leak[i][1] for i in range(n)]
        self.heal = list(spec.heal)
        self.roll_left = [0] * n
        self.roll_kind = [OP_NONE] * n
        self.roll_fixes = [False] * n      # whether the rollout in progress removes the fault
        self.pend_left = [0] * n
        self.pend_kind = [PEND_NONE] * n
        self.oom = [False] * n
        self.ever_oom = [False] * n
        self.herring = [i in spec.herring_cpu for i in range(n)]
        self.has_deploy = [False] * n      # a recent deploy that a rollback would undo
        self.has_config = [False] * n      # a recent config change a revert would undo
        # (time, fault code) when each node's fault was last removed; only replay
        # (replay.py) reads it, to show a node recovering.
        self.cleared: list[tuple[int, int] | None] = [None] * n
        self.changes = [list(c) for c in spec.changes]
        for stamp, i, kind, _ in spec.changes:
            if kind == M.CK_DEPLOY:
                self.has_deploy[i] = True
            if kind == M.CK_CONFIG:
                self.has_config[i] = True

        self.t = -(M.PREROLL + spec.page_delay)
        self.history: list[list[list[float]]] = []   # per step: per node: SIGNALS
        self.baseline = self._baseline()
        self._signals()
        for _ in range(M.PREROLL + spec.page_delay):
            self.advance()

    def _activate(self):
        """The faults begin."""
        for i, c, s in self.spec.faults:
            self.fault[i], self.sev[i] = c, s
            if c in SAT_CODES:
                self.demand[i] = M.sat_demand(s) * self.replicas[i]
            if c == F_CONT_KILL:
                self.restarts[i] = 1

    # ----- operations requested by the agent ---------------------------------------
    def busy(self, i: int) -> bool:
        return self.roll_left[i] > 0 or self.pend_left[i] > 0

    def can_rollback(self, i: int) -> bool:
        return self.has_deploy[i]

    def can_revert(self, i: int) -> bool:
        return self.has_config[i] or self.topo.kinds[self.topo.nodes[i]] == "store"

    def start(self, write: str, i: int) -> str:
        """Begin a write on node i. Returns "accepted" or why it was rejected."""
        if self.busy(i):
            return "operation_in_progress"
        delay = self.spec.delays[WRITE_INDEX[write]]
        # A rollout replaces pods for `delay` steps after the step it was issued in
        # (a single replica is down for all of them); scale and config changes land
        # after `delay` steps.
        if write == "restart":
            self.roll_left[i], self.roll_kind[i] = delay + 1, OP_RESTART
            self.roll_fixes[i] = self.fault[i] in RESTART_FIXES
            kind = M.CK_RESTART
        elif write == "rollback":
            if not self.can_rollback(i):
                return "no_previous_revision"
            self.roll_left[i], self.roll_kind[i] = delay + 1, OP_ROLLBACK
            self.roll_fixes[i] = self.fault[i] in ROLLBACK_FIXES
            kind = M.CK_ROLLBACK
        elif write == "scale":
            if self.replicas[i] >= M.MAX_REPLICAS:
                return "at_max_replicas"
            self.pend_left[i], self.pend_kind[i] = delay, PEND_SCALE
            kind = M.CK_SCALE
        elif write == "revert_config":
            if not self.can_revert(i):
                return "nothing_to_revert"
            self.pend_left[i], self.pend_kind[i] = delay, PEND_REVERT
            kind = M.CK_REVERT
        else:
            raise ValueError(write)
        self.changes.append([self.t, i, kind, 1])
        return "accepted"

    def fixes(self, write: str, i: int) -> bool:
        """Would this write remove node i's fault (if it succeeds)?"""
        c = self.fault[i]
        return ((write == "restart" and c in RESTART_FIXES)
                or (write == "scale" and c in SAT_CODES)
                or (write == "rollback" and c in ROLLBACK_FIXES)
                or (write == "revert_config" and c in REVERT_FIXES))

    def unfixable(self, i: int) -> bool:
        """Node i has a fault no write removes (network faults, a leak with no deploy)."""
        c = self.fault[i]
        return c in UNFIXABLE_CODES or (c == F_LEAK and i in self.no_deploy)

    def agent_down(self, i: int) -> bool:
        """Node i is down only because of the agent's own rollout."""
        return self.roll_left[i] > 0 and self.replicas[i] == 1 and not self.roll_fixes[i] \
            and self._fault_down(i) == 0.0

    # ----- dynamics --------------------------------------------------------------------
    def key_t(self, t: int) -> int:
        """Time as used to key random draws: steps since the faults began. Keeps the
        noise the same however long the incident waited for its page."""
        return t + M.PREROLL + self.spec.page_delay

    def _succeeds(self, i: int, slot: int) -> bool:
        return uniform(self.spec.seed, self.key_t(self.t), i, CH_FIX, slot) < self.spec.p_fix

    def _clear(self, i: int):
        if self.fault[i]:
            self.cleared[i] = (self.t, self.fault[i])
        self.fault[i], self.sev[i], self.demand[i], self.heal[i] = 0, 0.0, 0.0, 0

    def advance(self):
        """Move time forward one step and recompute the signals."""
        self.t += 1
        for i in range(self.n):
            self.oom[i] = False
            if self.roll_left[i] > 0:
                self.roll_left[i] -= 1
                if self.roll_left[i] == 0:
                    kind = self.roll_kind[i]
                    # A failed write is one that did not take effect (stuck rollout,
                    # reverted by GitOps): the bad revision is still there to undo.
                    worked = self._succeeds(i, kind)
                    if self.roll_fixes[i] and worked:
                        self._clear(i)
                    if kind == OP_ROLLBACK and (worked or not self.roll_fixes[i]):
                        self.has_deploy[i] = False
                    self.restarts[i] = 0
                    self.leak[i] = M.LEAK_RESET
                    self.roll_kind[i], self.roll_fixes[i] = OP_NONE, False
            if self.pend_left[i] > 0:
                self.pend_left[i] -= 1
                if self.pend_left[i] == 0:
                    kind = self.pend_kind[i]
                    if kind == PEND_SCALE:
                        if self._succeeds(i, 10 + kind):
                            self.replicas[i] += 1
                            if self.fault[i] in SAT_CODES and \
                                    self.demand[i] / self.replicas[i] <= M.SAT_CLEAR:
                                self._clear(i)
                    elif kind == PEND_REVERT:
                        worked = self._succeeds(i, 10 + kind)
                        if self.fault[i] in REVERT_FIXES and worked:
                            self._clear(i)
                        if worked or self.fault[i] not in REVERT_FIXES:
                            self.has_config[i] = False
                    self.pend_kind[i] = PEND_NONE
            c = self.fault[i]
            if c in (F_POD_KILL, F_CONT_KILL):
                self.heal[i] -= 1
                if self.heal[i] <= 0:
                    self._clear(i)
            elif c == F_LEAK:
                self.leak[i] += self.leak_rate[i]
                if self.leak[i] >= 1.0:
                    self.oom[i] = self.ever_oom[i] = True
                    self.restarts[i] += 1
                    self.leak[i] = M.LEAK_RESET
            elif c == F_BAD_IMAGE:
                self.restarts[i] += 1
            elif c == F_LOSS and self.probe_failed(i):
                self.restarts[i] += 1            # liveness probes fail: the kubelet restarts it
        if self.spec.onset and self.key_t(self.t) == self.spec.onset:
            self._activate()
        self._signals()

    def resolved(self) -> bool:
        """No fault left and nothing still landing."""
        return not any(self.fault) and not any(self.roll_left) and not any(self.pend_left)

    # ----- symptoms ----------------------------------------------------------------------
    def _fault_down(self, i: int) -> float:
        c, r = self.fault[i], self.replicas[i]
        if c in (F_POD_FAILURE, F_BAD_IMAGE):
            return 1.0
        if c in (F_POD_KILL, F_CONT_KILL) and self.heal[i] > 0:
            return 1.0 if r == 1 else 1.0 / r
        if self.oom[i]:
            return 1.0 if r == 1 else 0.5
        if self.probe_failed(i):
            return 1.0
        return 0.0

    def probe_failed(self, i: int) -> bool:
        """A network fault bad enough that the service's own health probes fail."""
        c, sp = self.fault[i], self.spec
        return (c == F_DELAY and M.net_delay_ms(self.sev[i]) >= sp.probe_delay_ms) or \
            (c == F_LOSS and M.net_loss(self.sev[i]) >= sp.probe_loss)

    def down(self, i: int) -> float:
        """Share of node i's pods that are not serving."""
        d = self._fault_down(i)
        if self.roll_left[i] > 0 and self.replicas[i] == 1:
            d = 1.0
        return d

    def util(self, i: int) -> float:
        return self.demand[i] / self.replicas[i] if self.fault[i] in SAT_CODES else 0.0

    def _propagate(self, own_err, own_lat, cfg, loss, delay, down=None):
        n = self.n
        s_err, s_lat, c_err, c_lat = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
        for i in self.order:                                   # callees before callers
            ok, worst = 1.0 - own_err[i], 0.0
            for k in self.callee_edges[i]:
                j = self.edges[k][1]
                ok *= 1.0 - self.spec.edge_w[k] * c_err[j]
                lat = min(c_lat[j], M.SOFT_TIMEOUT_MS) if self.topo.is_soft(k) else c_lat[j]
                worst = max(worst, lat)
            s_err[i] = 1.0 - ok
            s_lat[i] = own_lat[i] + worst
            c_err[i] = 1.0 - (1.0 - s_err[i]) * (1.0 - loss[i]) * (1.0 - cfg[i])
            refused = 1.0 - (1.0 - (down[i] if down is not None else 0.0)) * (1.0 - cfg[i])
            c_lat[i] = (s_lat[i] + delay[i] + 400.0 * loss[i] + self.spec.fail_lat_ms * refused
                        + self.spec.mesh_overhead_ms + self.gap[i])
        return s_err, s_lat, c_err, c_lat

    def _baseline(self):
        """Healthy-state latencies and request rates: the 'normal' an SRE compares against."""
        n, sp = self.n, self.spec
        zero = [0.0] * n
        s_err, s_lat, c_err, c_lat = self._propagate(list(sp.base_err), list(sp.base_lat),
                                                     zero, zero, zero)
        return {"server_lat": s_lat, "client_lat": c_lat,
                "rps": [sp.base_rps[i] * sp.traffic for i in range(n)]}

    def _signals(self):
        n, sp = self.n, self.spec
        down = [self.down(i) for i in range(n)]
        cfg = [1.0 if self.fault[i] == F_CONFIG else 0.0 for i in range(n)]
        auth = [1.0 if self.fault[i] == F_AUTH else 0.0 for i in range(n)]
        loss = [M.net_loss(self.sev[i]) if self.fault[i] == F_LOSS else 0.0 for i in range(n)]
        delay = [M.net_delay_ms(self.sev[i]) if self.fault[i] == F_DELAY else 0.0
                 for i in range(n)]
        util = [self.util(i) for i in range(n)]
        own_err, own_lat = [0.0] * n, [0.0] * n
        for i in range(n):
            leak_on = self.fault[i] == F_LEAK
            leak_err = 0.02 if leak_on and self.leak[i] > 0.9 else 0.0
            own_err[i] = 1.0 - ((1.0 - down[i]) * (1.0 - sp.base_err[i])
                                * (1.0 - M.sat_error(None, util[i], sp.sat_err_scale))
                                * (1.0 - leak_err) * (1.0 - auth[i]))
            own_lat[i] = (sp.base_lat[i] * M.sat_latency_mult(None, util[i], sp.sat_lat_slope)
                          * (M.leak_latency_mult(None, self.leak[i]) if leak_on else 1.0))
        s_err, s_lat, c_err, c_lat = self._propagate(own_err, own_lat, cfg, loss, delay, down)

        # Traffic reaching each node: nothing gets past a node that is down,
        # unreachable or dropping packets.
        reach = [0.0] * n
        reach[self.entry] = 1.0
        for i in reversed(self.order):                         # callers before callees
            through = reach[i] * (1.0 - down[i]) * (1.0 - cfg[i]) * (1.0 - loss[i])
            for k in self.callee_edges[i]:
                j = self.edges[k][1]
                reach[j] = max(reach[j], through)
        rows = []
        for i in range(n):
            arrive = reach[i] * (1.0 - cfg[i]) * (1.0 - loss[i])
            rps = self.baseline["rps"][i] * arrive
            c = self.fault[i]
            cpu = sp.base_cpu[i] * (0.3 + 0.7 * arrive) + (HERRING_CPU if self.herring[i] else 0.0)
            mem, io = sp.base_mem[i], sp.base_io[i]
            shown = i not in self.sat_hidden
            if c == F_CPU and shown:
                cpu = max(cpu, M.sat_level(None, util[i], 0.9))
            elif c == F_MEM and shown:
                mem = max(mem, M.sat_level(None, util[i], 0.92))
            elif c == F_IO and shown:
                io = max(io, M.sat_level(None, util[i], 0.9))
            elif c == F_LEAK:
                mem = max(mem, self.leak[i])
            rows.append([s_err[i], s_lat[i], rps, min(cpu, 1.0), min(mem, 1.0), min(io, 1.0),
                         down[i], float(self.restarts[i])])
        self.history.append(rows)
        if len(self.history) > M.HISTORY:
            self.history.pop(0)
        self.now = {"down": down, "cfg": cfg, "auth": auth, "loss": loss, "delay": delay,
                    "util": util, "own_lat": own_lat, "server_err": s_err, "server_lat": s_lat,
                    "client_err": c_err, "client_lat": c_lat, "reach": reach}

    def sample(self, s: int) -> list[list[float]]:
        """True signals at time s (must be within the last HISTORY steps)."""
        k = len(self.history) - 1 - (self.t - s)
        if not 0 <= k < len(self.history):
            raise IndexError(f"time {s} is outside the history window at t={self.t}")
        return self.history[k]

    def impact(self) -> float:
        """User-facing harm right now, in [0, 1.5]: errors plus slowness that users see
        when they call the entry (the client view, so a broken entry Service counts)."""
        e = self.entry
        ratio = self.now["client_lat"][e] / self.baseline["client_lat"][e]
        slow = min(max(math.log10(max(ratio, 1e-9)), 0.0), 1.0)
        return self.now["client_err"][e] + 0.5 * slow
