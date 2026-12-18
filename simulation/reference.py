"""Reference incident simulator: one environment at a time, written for clarity.

This version is the specification. A faster vectorized version must produce
exactly the same results, checked by tests.

Model, in short:
- A topology is a graph of services and stores (see topologies.py).
- An incident is one or more hidden faults, at most one per node (faults.py).
- A node with an error fault returns errors; with a slow fault it responds
  slowly. Callers inherit the worst condition of anything they call, so
  symptoms spread upstream toward the frontend.
- The agent sees nothing until it inspects. Writes (restart, restore_config,
  scale_up) fix matching faults after a delay. A restart always takes the pod
  down briefly, even when nothing was wrong with it.
- The agent can wait, or escalate the incident to an LLM agent, which ends the
  episode and succeeds with a probability set by an LLMProfile.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from .faults import (ERROR_FAULTS, FIXES, INSPECT, SLOW_FAULTS, TOOLS, WRITE,
                     LLMProfile, ScenarioConfig, sample_scenario)
from .topologies import Topology

# Observation codes. 0 always means "not inspected yet".
STATUS = ("unknown", "ready", "not_ready")
LEVEL = ("unknown", "normal", "high")
CONFIG = ("unknown", "ok", "drift")
NETWORK = ("unknown", "ok", "delay", "loss")
METRICS = ("cpu", "memory", "io", "latency", "errors")

# Per-node observation width: status 3 + metrics 5x3 + config 3 + network 4 + recent write 1.
NODE_WIDTH = 3 + 3 * len(METRICS) + 3 + 4 + 1

OK, SLOW, ERROR = 0, 1, 2


@dataclass(frozen=True)
class RewardConfig:
    step: float = 0.05           # cost of every action
    node_gain: float = 0.5       # per node that becomes healthy (negative when one breaks)
    wasted_write: float = 0.15   # write that fixes nothing
    success: float = 3.0         # incident fully resolved
    unresolved: float = 2.0      # time ran out, or the escalation failed


@dataclass(frozen=True)
class SimConfig:
    max_steps: int = 50
    # Steps before a write takes effect (restart: steps the pod stays down).
    delays: dict[str, int] = field(default_factory=lambda: {w: 1 for w in WRITE})
    # Probability that an inspection misreports any one reading.
    noise: float = 0.0
    reward: RewardConfig = field(default_factory=RewardConfig)
    llm: LLMProfile = field(default_factory=LLMProfile)


class IncidentEnv:
    """One incident on one topology."""

    def __init__(self, topo: Topology, faults: dict[str, str],
                 cfg: SimConfig = SimConfig(), seed: int = 0):
        self.topo, self.cfg = topo, cfg
        self.n = topo.n
        self.rng = random.Random(seed)
        self._order = topo.callee_order()
        self._callees = [topo.callees(i) for i in range(self.n)]
        self._upstream = [topo.upstream(i) for i in range(self.n)]

        self.faults = {topo.index(node): f for node, f in faults.items()}
        self.initial_faults = dict(self.faults)
        self.recovering = [0] * self.n      # steps a restarted pod stays down
        self.pending = {}                   # node -> [steps left, fault it clears]

        # What the agent knows.
        self.known_status = [0] * self.n
        self.known_metrics = [[0] * len(METRICS) for _ in range(self.n)]
        self.known_config = [0] * self.n
        self.known_network = [0] * self.n
        self.recent_write = [0] * self.n

        self.t = 0
        self.done = False
        self.resolved = False
        self.escalated = False
        self.history = []                   # (action, result text)

    # ----- action ids -------------------------------------------------------
    @property
    def n_actions(self) -> int:
        return len(TOOLS) * self.n + 2

    @property
    def WAIT(self) -> int:
        return len(TOOLS) * self.n

    @property
    def ESCALATE(self) -> int:
        return len(TOOLS) * self.n + 1

    def action_id(self, tool: str, node: str | int) -> int:
        i = node if isinstance(node, int) else self.topo.index(node)
        return TOOLS.index(tool) * self.n + i

    def action_name(self, a: int) -> str:
        if a == self.WAIT:
            return "wait"
        if a == self.ESCALATE:
            return "escalate"
        tool, i = divmod(a, self.n)
        return f"{TOOLS[tool]} {self.topo.nodes[i]}"

    # ----- hidden state -----------------------------------------------------
    def serving(self) -> list[int]:
        """OK, SLOW or ERROR for every node, including inherited symptoms."""
        own = [OK] * self.n
        for i in range(self.n):
            f = self.faults.get(i)
            if self.recovering[i] > 0 or f in ERROR_FAULTS:
                own[i] = ERROR
            elif f in SLOW_FAULTS:
                own[i] = SLOW
        serve = [OK] * self.n
        for i in self._order:                       # callees before callers
            serve[i] = max([own[i]] + [serve[j] for j in self._callees[i]])
        return serve

    def healthy_count(self) -> int:
        return sum(s == OK for s in self.serving())

    def _is_resolved(self) -> bool:
        return not self.faults and not self.pending and not any(self.recovering)

    # ----- inspections ------------------------------------------------------
    def _read(self, high: bool) -> int:
        if self.cfg.noise and self.rng.random() < self.cfg.noise:
            high = not high
        return 2 if high else 1

    def _inspect(self, tool: str, i: int) -> str:
        f = self.faults.get(i)
        if tool == "inspect_status":
            down = f == "pod_failure" or self.recovering[i] > 0
            self.known_status[i] = self._read(down)
            return STATUS[self.known_status[i]]
        if tool == "inspect_metrics":
            serve = self.serving()[i]
            high = (f == "cpu_saturation", f == "memory_saturation",
                    f == "io_saturation", serve == SLOW, serve == ERROR)
            self.known_metrics[i] = [self._read(h) for h in high]
            return ", ".join(f"{m}={LEVEL[v]}" for m, v in zip(METRICS, self.known_metrics[i]))
        if tool == "inspect_config":
            self.known_config[i] = self._read(f == "config_error")
            return CONFIG[self.known_config[i]]
        if tool == "inspect_network":
            self.known_network[i] = {"network_delay": 2, "network_loss": 3}.get(f, 1)
            return NETWORK[self.known_network[i]]
        raise ValueError(tool)

    def _forget(self, i: int):
        """A write changes i and everything that calls it, so earlier readings are stale."""
        for j in self._upstream[i]:
            self.known_status[j] = 0
            self.known_metrics[j] = [0] * len(METRICS)
            self.known_config[j] = 0
            self.known_network[j] = 0

    # ----- dynamics ---------------------------------------------------------
    def _tick(self):
        """Advance timers: restarted pods come back, scheduled fixes land."""
        for i in range(self.n):
            if self.recovering[i] > 0:
                self.recovering[i] -= 1
            if self.recent_write[i] > 0:
                self.recent_write[i] -= 1
        for i in list(self.pending):
            self.pending[i][0] -= 1
            if self.pending[i][0] <= 0:
                if self.faults.get(i) == self.pending[i][1]:
                    del self.faults[i]
                del self.pending[i]

    def _write(self, tool: str, i: int) -> bool:
        """Apply a write. Returns True if it fixed nothing."""
        delay = self.cfg.delays[tool]
        f = self.faults.get(i)
        fixes = f in FIXES[tool]
        if tool == "restart":
            if fixes:
                del self.faults[i]
            self.recovering[i] = max(self.recovering[i], delay)
        elif fixes:
            if delay <= 0:
                del self.faults[i]
            else:
                self.pending[i] = [delay, f]
        self._forget(i)
        self.recent_write[i] = max(1, delay)
        return not fixes

    def step(self, a: int):
        if self.done:
            raise RuntimeError("episode ended")
        if not 0 <= a < self.n_actions:
            raise ValueError(f"invalid action {a}")
        r = self.cfg.reward
        self.t += 1
        reward = -r.step
        before = self.healthy_count()
        self._tick()
        info = {"wasted": False, "escalated": False, "llm_seconds": 0.0}

        if a == self.ESCALATE:
            self.escalated = info["escalated"] = True
            info["llm_seconds"] = self.cfg.llm.seconds
            reward -= self.cfg.llm.cost
            ok = all(self.rng.random() < self.cfg.llm.success[f]
                     for f in self.faults.values())
            if ok:
                self.faults.clear()
                self.pending.clear()
                self.recovering = [0] * self.n
                self.resolved = True
                reward += r.node_gain * (self.n - before) + r.success
            else:
                reward -= r.unresolved
            result = "resolved by LLM" if ok else "LLM failed"
            self.done = True
        elif a == self.WAIT:
            result = "waited"
        else:
            tool, i = divmod(a, self.n)
            tool = TOOLS[tool]
            if tool in INSPECT:
                result = self._inspect(tool, i)
            else:
                info["wasted"] = self._write(tool, i)
                if info["wasted"]:
                    reward -= r.wasted_write
                result = "acknowledged"

        if not self.escalated:
            reward += r.node_gain * (self.healthy_count() - before)
            if self._is_resolved():
                self.resolved = True
                self.done = True
                reward += r.success
            elif self.t >= self.cfg.max_steps:
                self.done = True
                reward -= r.unresolved

        self.history.append((self.action_name(a), result))
        info["success"] = self.resolved
        info["result"] = result
        return self.encode(), reward, self.done, info

    # ----- observation ------------------------------------------------------
    def encode(self) -> np.ndarray:
        x = np.zeros(1 + self.n * NODE_WIDTH, dtype=np.float32)
        x[0] = self.t / self.cfg.max_steps
        for i in range(self.n):
            b = 1 + i * NODE_WIDTH
            x[b + self.known_status[i]] = 1
            for k, v in enumerate(self.known_metrics[i]):
                x[b + 3 + 3 * k + v] = 1
            x[b + 18 + self.known_config[i]] = 1
            x[b + 21 + self.known_network[i]] = 1
            x[b + 25] = 1.0 if self.recent_write[i] else 0.0
        return x

    def describe(self) -> str:
        """Text view of what the agent knows, for an LLM agent."""
        lines = [f"step {self.t}/{self.cfg.max_steps}"]
        for i, node in enumerate(self.topo.nodes):
            parts = []
            if self.known_status[i]:
                parts.append(f"status={STATUS[self.known_status[i]]}")
            if self.known_metrics[i][0]:
                parts += [f"{m}={LEVEL[v]}" for m, v in zip(METRICS, self.known_metrics[i])]
            if self.known_config[i]:
                parts.append(f"config={CONFIG[self.known_config[i]]}")
            if self.known_network[i]:
                parts.append(f"network={NETWORK[self.known_network[i]]}")
            lines.append(f"{node}: {', '.join(parts) if parts else 'not inspected'}")
        return "\n".join(lines)


def make_env(topo: Topology, split: str, seed: int,
             cfg: SimConfig = SimConfig(),
             scenario: ScenarioConfig = ScenarioConfig()) -> IncidentEnv:
    """A random incident from the given split. Same seed, same incident."""
    rng = random.Random(seed)
    faults = sample_scenario(topo.nodes, split, rng, scenario)
    return IncidentEnv(topo, faults, cfg, seed=rng.randrange(2**31))
