"""Fault types, the tools an agent can use, and scenario sampling.

The fault list is MicroRemed's seven types (E2E-REME, FSE 2026), which are
injected with Chaos Mesh (runtime faults) or by editing configuration.
AIOpsLab injects the same families into Hotel Reservation (pod failure,
misconfiguration, network loss, network delay) plus MongoDB auth faults,
which we treat as configuration errors on the store.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

# Fault types (index order matters for the vector encoding).
FAULTS = (
    "pod_failure",        # pod crashes or is not ready
    "config_error",       # pod runs, but its configuration is wrong (bad port, revoked auth, ...)
    "cpu_saturation",
    "memory_saturation",
    "io_saturation",
    "network_delay",      # calls into the node are slow
    "network_loss",       # calls into the node fail
)

SATURATION = ("cpu_saturation", "memory_saturation", "io_saturation")
NETWORK = ("network_delay", "network_loss")

# Faults that make the node return errors vs. respond slowly.
ERROR_FAULTS = ("pod_failure", "config_error", "network_loss")
SLOW_FAULTS = SATURATION + ("network_delay",)

# Tools. Inspections read state; writes change it.
INSPECT = ("inspect_status", "inspect_metrics", "inspect_config", "inspect_network")
WRITE = ("restart", "restore_config", "scale_up")
TOOLS = INSPECT + WRITE

# Which write fixes which fault. Network faults have no fix in the toolkit:
# the policy is expected to escalate them.
FIXES = {
    "restart": ("pod_failure",),
    "restore_config": ("config_error",),
    "scale_up": SATURATION,
}


@dataclass(frozen=True)
class ScenarioConfig:
    # Probability of 1, 2 or 3 simultaneous faults. Assumption: most real
    # incidents have a single root cause.
    count_weights: tuple[float, ...] = (0.7, 0.2, 0.1)
    # Relative frequency of each fault type. Uniform until real frequencies
    # are measured.
    type_weights: dict[str, float] = field(default_factory=lambda: {f: 1.0 for f in FAULTS})
    # Share of fault combinations held out for validation and test.
    val_percent: int = 15
    test_percent: int = 15


def split_of(faults: dict[str, str], cfg: ScenarioConfig) -> str:
    """Deterministic train/val/test assignment of a fault combination."""
    key = repr(sorted(faults.items())).encode()
    bucket = int(hashlib.sha256(key).hexdigest(), 16) % 100
    if bucket < cfg.val_percent:
        return "val"
    if bucket < cfg.val_percent + cfg.test_percent:
        return "test"
    return "train"


def sample_scenario(nodes, split: str, rng: random.Random,
                    cfg: ScenarioConfig = ScenarioConfig()) -> dict[str, str]:
    """Draw {node: fault_type} from the given split (at most one fault per node)."""
    types = list(cfg.type_weights)
    weights = [cfg.type_weights[t] for t in types]
    while True:
        k = rng.choices(range(1, len(cfg.count_weights) + 1), cfg.count_weights)[0]
        chosen = rng.sample(list(nodes), k)
        faults = {node: rng.choices(types, weights)[0] for node in chosen}
        if split_of(faults, cfg) == split:
            return faults


@dataclass(frozen=True)
class LLMProfile:
    """What escalating to the LLM agent does, inside the simulator.

    PLACEHOLDER VALUES. These are not measurements. Replace them with the
    success rate, cost and time measured by running the real LLM agent on
    simulated incidents through the text interface.
    """
    success: dict[str, float] = field(default_factory=lambda: {f: 0.75 for f in FAULTS})
    cost: float = 1.0            # reward units charged per escalation
    seconds: float = 60.0        # wall-clock time per escalation (for accounting)
