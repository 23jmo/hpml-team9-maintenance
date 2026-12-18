"""Numeric encoding of what the agent has observed, for RL policies.

The observation is a set of per-node feature rows (one per service, same
layout for every app) plus a few global features. Policies built on it can
share weights across nodes and run on any topology.

Every row holds the latest reading of each tool that concerns the node, with
a "known" flag and the reading's age, so the policy can tell "never looked"
from "looked, and it was fine" and fresh evidence from stale evidence.
Evidence about a node also comes from its callers: their logs and traces say
how calls into it are failing.

Flat layout: [global (G) | node 0 (F) | node 1 (F) | ...].
"""
from __future__ import annotations

from . import model as M

AGE_CAP = 10.0


def _block(name, size):
    return name, size


BLOCKS = (
    _block("static", 5),     # is_store, is_entry, depth/3, callers/5, callees/7
    _block("alert", 2 + len(M.ALERTS)),
    _block("health", 7),     # known, age, down, missing, err, log10 lat ratio, log10 rps ratio
    _block("metric", 10),    # known, age, cpu, mem, io (latest), 3 slopes, missing share, down share
    _block("status", 2 + len(M.STATUS) + 3 + len(M.TERMINATION)),  # ..., ready, restarts, replicas
    _block("logs", 3 + len(M.LOG_OWN) + 1),     # known, age, unavailable, own flags, clutter
    _block("inbound", 2 + len(M.LOG_CALL)),      # from callers' logs
    _block("trace", 6),      # known, age, client err, log10 client/normal, log10 client/server, server missing
    _block("change", 8),     # known, age, deploy, deploy age, config, config age, scale, by agent
    _block("mine", 2 + 4),   # wrote here, steps since/5, last write kind one-hot
)
OFF = {}
_o = 0
for _name, _size in BLOCKS:
    OFF[_name] = _o
    _o += _size
F = _o                       # features per node
G = 5                        # t/max, alerts known, alerts age, changes known, alert count/10


def ratio_feature(x, base, lo, hi):
    import math
    if x is None or base is None or base <= 0 or x <= 0:
        return 0.0
    return min(max(math.log10(x / base), lo), hi)
