"""Counter-based random numbers shared by the reference and vectorized simulators.

Every random draw in an episode is a pure function of
(episode seed, time, node, channel, slot). Nothing is drawn from a stateful
generator, so:

- the reference (plain Python) and vectorized (PyTorch) simulators produce the
  same numbers without having to consume a generator in the same order;
- re-reading a stored metric sample returns the same value, as a real metrics
  database would, because the noise is keyed by the sample's time, not by when
  it is read;
- noise is only computed for what is actually read.

The mixer is Chris Wellons' improved 32-bit integer hash. All arithmetic stays
below 2**63 so it runs unchanged on int64 tensors.
"""
from __future__ import annotations

import math

M32 = 0xFFFFFFFF
# Wellons' improved 32-bit hash (shifts 16, 15, 15). Both multipliers are below
# 2**31, so x * c stays below 2**63 for x < 2**32: one int64 multiply, no overflow.
_C1, _C2 = 0x21F0AAAD, 0x735A2D97
_GOLDEN = 0x9E3779B9
TWO_PI = 2.0 * math.pi

# Channels: one per kind of random decision. Values are part of the contract.
CH_HEALTH = 1        # slots: 0 err jitter, 1 lat jitter, 2 rps jitter, 3 spike, 4 missing
CH_METRIC = 2        # slot = metric * 8 + field (0,1 normal pair, 2 spike, 3 missing)
CH_TRACE = 3         # slot = callee position * 8 + field
CH_LOG = 4           # slot = template * 32 + callee position (line dropped?)
CH_CLUTTER = 5       # slot 0: clutter present?, 1: which clutter line
CH_FLAP = 6          # slot = alert type
CH_FIX = 7           # slot 0: does the write succeed?
CH_ESCALATE = 8      # slot 0: does the LLM resolve this node's fault?
CH_STATUS = 9        # unused slots reserved for status noise
CH_RESET = 10        # vectorized env: which bank entry an environment restarts from
CH_REPLAY = 11       # replay.py: which recorded reading a tool returns (slot = piece * 16 + position)


def mix32(x):
    """32-bit integer hash. Works on Python ints and on int64 tensors."""
    x = x ^ (x >> 16)
    x = (x * _C1) & M32
    x = x ^ (x >> 15)
    x = (x * _C2) & M32
    x = x ^ (x >> 15)
    return x


def pack(node, channel, slot):
    """node < 256, channel < 16, slot < 2**20, in one 32-bit word."""
    return (node << 24) | (channel << 20) | slot


def seed_hash(seed):
    return mix32(_GOLDEN ^ seed)


def hash_key(seed, t, node, channel, slot, hs=None):
    """Three rounds: seed, time, then (node, channel, slot) packed. `hs` may carry a
    precomputed seed_hash(seed)."""
    h = seed_hash(seed) if hs is None else hs
    h = mix32(h ^ (t & M32))
    return mix32(h ^ pack(node, channel, slot))


def to_uniform(h):
    """Map a 32-bit hash to (0, 1)."""
    return (h + 0.5) / 4294967296.0


def uniform(seed: int, t: int, node: int, channel: int, slot: int) -> float:
    return to_uniform(hash_key(seed, t, node, channel, slot))


def normal(seed: int, t: int, node: int, channel: int, slot: int) -> float:
    """Standard normal from two uniforms (Box-Muller), slots `slot` and `slot + 1`."""
    u1 = uniform(seed, t, node, channel, slot)
    u2 = uniform(seed, t, node, channel, slot + 1)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(TWO_PI * u2)


# ----- tensor versions ------------------------------------------------------------

def t_uniform(seed, t, node, channel: int, slot, dtype=None, hs=None):
    """Tensor version of uniform(). Arguments broadcast; float64 unless `dtype`."""
    import torch
    h = hash_key(seed, t, node, channel, slot, hs)
    u = (h.to(torch.float64) + 0.5) / 4294967296.0
    return u if dtype is None else u.to(dtype)


def t_normal(seed, t, node, channel: int, slot, dtype=None, hs=None):
    import torch
    u1 = t_uniform(seed, t, node, channel, slot, hs=hs)
    u2 = t_uniform(seed, t, node, channel, slot + 1, hs=hs)
    z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(TWO_PI * u2)
    return z if dtype is None else z.to(dtype)
