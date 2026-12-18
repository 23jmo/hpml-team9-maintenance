"""Constants and small formulas shared by the reference and vectorized simulators.

Everything here is a modeling assumption; README.md lists which ones matter
most and how they will be calibrated against recordings of a real cluster.
The formulas take an `xp` argument (the `math`-like module to use) so the
same code serves Python floats and PyTorch tensors.
"""
from __future__ import annotations

STEP_SECONDS = 30              # one agent action = 30 simulated seconds
WINDOW = 6                     # samples returned by get_metrics (3 minutes)
MAX_LAG = 1                    # metrics pipeline delay, in steps
HISTORY = WINDOW + MAX_LAG     # true-signal samples kept per node
PREROLL = HISTORY - 1          # steps the incident runs before the agent starts
PAGE_WAIT = 20                 # an incident starts when its first alert fires (at most this late)
CHANGE_HORIZON = 120           # get_recent_changes looks back 120 steps (60 minutes)
MAX_REPLICAS = 8

# Severity of a fault is drawn in [SEV_LO, SEV_HI].
SEV_LO, SEV_HI = 0.4, 1.0

# Memory leak: memory fraction after a restart, and the OOM point.
LEAK_RESET = 0.45
# Calls over a soft edge (graceful degradation) give up after this long.
SOFT_TIMEOUT_MS = 250.0
# A saturation fault is cleared once demand fits capacity (utilization <= 1),
# which is also where its symptoms stop.
SAT_CLEAR = 1.0

# ----- observation vocabularies (codes are part of the encoding) ---------------
STATUS = ("Running", "NotReady", "CrashLoopBackOff", "ContainerCreating", "OOMKilled",
          "RollingUpdate")
ST_RUNNING, ST_NOTREADY, ST_CRASHLOOP, ST_CREATING, ST_OOM, ST_ROLLING = range(6)
TERMINATION = ("none", "OOMKilled", "Error")

ALERTS = ("TargetDown", "HighErrorRate", "HighLatency", "TrafficDrop", "PodCrashLooping",
          "HighMemory", "HighCPU", "HighDiskIO")
AL_DOWN, AL_ERR, AL_LAT, AL_TRAFFIC, AL_CRASH, AL_MEM, AL_CPU, AL_IO = range(8)
FLAPPY = (AL_LAT, AL_CPU)      # alert types that can fire spuriously

# Log templates a service writes about itself.
LOG_OWN = ("panic", "memory_pressure", "auth_rejected", "slow_request")
LG_PANIC, LG_MEMORY, LG_AUTH_REJECTED, LG_SLOW = range(4)
# Log templates a caller writes about a call to one of its callees.
LOG_CALL = ("connection_refused", "auth_failed", "deadline_exceeded", "upstream_error",
            "slow_call")
LC_REFUSED, LC_AUTH, LC_TIMEOUT, LC_UPSTREAM, LC_SLOW = range(5)
N_CLUTTER = 8                  # benign log lines (see observe.CLUTTER)

CHANGE_KINDS = ("deploy", "config", "scale", "restart", "rollback", "revert_config")
CK_DEPLOY, CK_CONFIG, CK_SCALE, CK_RESTART, CK_ROLLBACK, CK_REVERT = range(6)

# True signals kept in the history buffer, per node per step.
SIGNALS = ("err", "lat", "rps", "cpu", "mem", "io", "down", "restarts")
S_ERR, S_LAT, S_RPS, S_CPU, S_MEM, S_IO, S_DOWN, S_RESTARTS = range(8)

# Thresholds used by alert rules and log templates.
ERR_ALERT = 0.05
LAT_ALERT = 3.0                # x baseline p99
TRAFFIC_ALERT = 0.3            # x baseline request rate
UTIL_ALERT = 0.9
ERR_LOG = 0.05
SLOW_LOG = 3.0
TIMEOUT_MS = 2000.0


def sev01(sev):
    """Severity rescaled to [0, 1]."""
    return (sev - SEV_LO) / (SEV_HI - SEV_LO)


def sat_demand(sev):
    """Load of a saturation fault, in units of one replica's capacity, per replica at onset."""
    return 1.15 + 0.85 * sev01(sev)


def net_delay_ms(sev):
    return 150.0 + 1350.0 * sev01(sev)


def net_loss(sev):
    return 0.3 + 0.6 * sev01(sev)


def sat_latency_mult(xp, u, slope=3.0):
    """Latency multiplier at utilization u (u = 0 when not saturated)."""
    return 1.0 + slope * xp_clip(xp, u - 1.0, 0.0, 3.0)


def sat_error(xp, u, scale=1.0):
    """Share of requests that time out at utilization u."""
    return xp_clip(xp, scale * 0.25 * (u - 1.0), 0.0, 0.3)


def sat_level(xp, u, lo):
    """Utilization reading of the saturated resource."""
    return lo + (1.0 - lo) * xp_clip(xp, u - 1.0, 0.0, 1.0)


def leak_latency_mult(xp, m):
    return 1.0 + 4.0 * xp_clip(xp, (m - 0.75) / 0.25, 0.0, 1.0)


def xp_clip(xp, x, lo, hi):
    if xp is None or isinstance(x, (int, float)):
        return min(max(x, lo), hi)
    return xp.clamp(x, lo, hi)
