"""Fault catalog, write tools, scenario splits and the LLM escalation profile.

Fault types follow the two benchmarks the simulator is modeled on:

- MicroRemed / E2E-REME (FSE 2026): pod failure, config error, CPU / memory /
  I/O saturation, network delay and network loss.
- Microsoft AIOpsLab (MLSys 2025): pod kill, container kill, a buggy image
  rollout, a memory leak shipped in a new version, and revoked database
  credentials.

Fault codes are stable: 0 is "no fault" and new types are appended.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

FAULTS = (
    "pod_failure",        # 1 the running pods stop serving (wedged); a restart (fresh pods) fixes it
    "config_error",       # 2 a config change breaks the Service (no endpoints): connection refused
    "cpu_saturation",     # 3 demand exceeds capacity; scaling out fixes it
    "memory_saturation",  # 4
    "io_saturation",      # 5
    "network_delay",      # 6 calls into the service are delayed; no tool fixes it
    "network_loss",       # 7 calls into the service time out; no tool fixes it
    "pod_kill",           # 8 a pod is deleted and its controller recreates it
    "container_kill",     # 9 a container is killed and the kubelet restarts it
    "bad_image",          # 10 a new image crashes on start (CrashLoopBackOff); roll back
    "memory_leak",        # 11 a new image leaks memory and is OOM-killed again and again; roll back
    "auth_failure",       # 12 a store's credentials are revoked; restore them
)
CODE = {name: k + 1 for k, name in enumerate(FAULTS)}
NAME = {v: k for k, v in CODE.items()}
NONE = 0
N_CODES = len(FAULTS) + 1

SATURATION = ("cpu_saturation", "memory_saturation", "io_saturation")
NETWORK = ("network_delay", "network_loss")
SELF_HEALING = ("pod_kill", "container_kill")
DEPLOY_CAUSED = ("bad_image", "memory_leak")     # appear as a deploy in the change log
CONFIG_CAUSED = ("config_error",)                # appear as a config change
STORE_ONLY = ("auth_failure",)

# Write tools and the faults each one removes. A restart also resets a leak's
# memory, but the leak comes back: only a rollback removes it.
WRITES = ("restart", "scale", "rollback", "revert_config")
FIXES = {
    "restart": ("pod_failure", "pod_kill", "container_kill"),
    "scale": SATURATION,
    "rollback": DEPLOY_CAUSED,
    "revert_config": ("config_error", "auth_failure"),
}
FIXABLE = tuple(f for f in FAULTS if any(f in v for v in FIXES.values()))
UNFIXABLE = tuple(f for f in FAULTS if f not in FIXABLE)   # the network faults


def fixed_by(fault: str) -> tuple[str, ...]:
    return tuple(w for w, fs in FIXES.items() if fault in fs)


@dataclass(frozen=True)
class ScenarioConfig:
    """Which incidents are drawn. All of these are assumptions until measured."""
    # Probability of 1, 2 or 3 simultaneous faults (most incidents have one cause).
    count_weights: tuple[float, ...] = (0.75, 0.2, 0.05)
    # Relative frequency of each fault type. Types missing here are never drawn.
    type_weights: dict[str, float] = field(default_factory=lambda: {f: 1.0 for f in FAULTS})
    # Share of fault combinations held out for validation and test.
    val_percent: int = 15
    test_percent: int = 15
    # Fault types kept out of train/val/test; the "ood" split draws them.
    holdout_types: tuple[str, ...] = ()
    # Share of incidents with no fault at all (false alarms). Not in "ood".
    no_fault_rate: float = 0.05


SPLITS = ("train", "val", "test", "ood")


def split_of(faults: dict[str, str], cfg: ScenarioConfig) -> str:
    """Deterministic split of a fault combination ({node: fault})."""
    if any(f in cfg.holdout_types for f in faults.values()):
        return "ood"
    key = repr(sorted(faults.items())).encode()
    bucket = int(hashlib.sha256(key).hexdigest(), 16) % 100
    if bucket < cfg.val_percent:
        return "val"
    if bucket < cfg.val_percent + cfg.test_percent:
        return "test"
    return "train"


def allowed_types(kind: str, cfg: ScenarioConfig) -> list[str]:
    return [t for t, w in cfg.type_weights.items()
            if w > 0 and (t not in STORE_ONLY or kind == "store")]


def sample_faults(nodes, kinds: dict[str, str], split: str, rng,
                  cfg: ScenarioConfig = ScenarioConfig()) -> dict[str, str]:
    """Draw {node: fault} from a split, at most one fault per node."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split}")
    if split == "ood" and not cfg.holdout_types:
        raise ValueError("the ood split needs ScenarioConfig.holdout_types")
    if split != "ood" and cfg.no_fault_rate > 0 and rng.random() < cfg.no_fault_rate:
        return {}
    nodes = list(nodes)
    for _ in range(100_000):
        k = rng.choices(range(1, len(cfg.count_weights) + 1), cfg.count_weights)[0]
        chosen = rng.sample(nodes, k)
        faults = {}
        for node in chosen:
            types = allowed_types(kinds[node], cfg)
            faults[node] = rng.choices(types, [cfg.type_weights[t] for t in types])[0]
        if split_of(faults, cfg) == split:
            return faults
    raise RuntimeError(f"could not draw an incident for split {split}")


@dataclass(frozen=True)
class LLMProfile:
    """What escalating to the LLM agent does inside the simulator.

    PLACEHOLDER VALUES until replaced by `llm/measure.py`, which runs a real
    model on simulated incidents through the same tools and records its
    per-fault success rate, dollars and seconds.
    """
    success: dict[str, float] = field(default_factory=lambda: {f: 0.75 for f in FAULTS})
    usd: float = 0.10            # dollars per escalated incident
    seconds: float = 120.0       # wall-clock time the LLM needs per incident
    measured: bool = False
