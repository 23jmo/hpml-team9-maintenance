"""Shared-prefix packing for log-prob passes: every shared prefix is computed once.

In a GRPO step, the prompts overlap heavily. Every prompt starts with the
same system prompt, and every turn of every rollout of an incident repeats
that incident's briefing, so about three quarters of each prompt's tokens are
shared with other prompts (`python -m bench.grpo_pack` measures it). The
padded micro-batches in `llm.grpo.completion_logprobs` recompute the shared
part for every prompt, forward and backward.

Packing puts the sequences (prompt + completion) of a micro-batch into a
token trie and runs the trie as one sequence. Each token appears once, at
its position in the sequences that contain it, and attends to exactly the
tokens before it in those sequences: its ancestors in the trie. That is the
same context it has in each sequence alone, so the log-probs, and their
gradients, are the same as computing every sequence separately (up to
floating-point summation order). A shared token's gradient is the sum over
the sequences that contain it, which is what separate passes would add up.

Layout. Sequences are sorted, so a sequence shares the longest prefix with
the one before it, and only the rest is new. Emitting the new tokens in that
order gives a depth-first (preorder) numbering of the trie, in which the
subtree of a token is the contiguous run `[i, i + size[i])`. Token i may
attend to token j exactly when j is an ancestor of i or i itself:

    j <= i < j + size[j]

which is how the attention mask is built, as one comparison on the GPU. Each
token's position id is its depth, its position in its sequences.

Sequences are split into packs of at most `budget` distinct tokens.

Attention kernels. With SDPA or eager attention the mask is a dense N x N
tensor, and the kernel still computes the masked-out pairs, which grows with
the square of the pack. With `attn_implementation="flex_attention"` the mask
is a FlexAttention BlockMask, so blocks with no allowed pair are skipped: the
packed layout (each suffix attends to its prefix and itself) is mostly empty
blocks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class Pack:
    ids: list[int] = field(default_factory=list)       # tokens, in preorder
    pos: list[int] = field(default_factory=list)       # position id of each token (its depth)
    parent: list[int] = field(default_factory=list)    # index of the token before it (-1 at the root)
    members: list[int] = field(default_factory=list)   # which samples this pack holds
    pred: list[list[int]] = field(default_factory=list)    # per member: indices whose logits predict its completion
    target: list[list[int]] = field(default_factory=list)  # per member: its completion tokens
    tokens_in: int = 0                                  # prompt + completion tokens of the members

    def __len__(self):
        return len(self.ids)


def _lcp(a, b):
    n = min(len(a), len(b))
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return k


def plan_packs(samples: list[tuple[list[int], list[int]]], budget: int) -> list[Pack]:
    """Group (prompt, completion) samples into packs of at most `budget` distinct tokens.

    A sample longer than the budget gets a pack of its own.
    """
    seqs = [list(p) + list(c) for p, c in samples]
    order = sorted(range(len(seqs)), key=lambda k: seqs[k])
    packs: list[Pack] = []
    cur, prev, prev_path = None, None, None
    for k in order:
        s = seqs[k]
        if not s:
            raise ValueError("empty sample")
        if len(samples[k][0]) == 0:
            raise ValueError("a completion needs a prompt of at least one token")
        shared = _lcp(prev, s) if cur is not None else 0
        if cur is not None and len(cur) + len(s) - shared > budget and cur.members:
            cur, shared = None, 0
        if cur is None:
            cur = Pack()
            packs.append(cur)
            prev_path = []
        path = prev_path[:shared]
        for j in range(shared, len(s)):
            cur.ids.append(s[j])
            cur.pos.append(j)
            cur.parent.append(path[j - 1] if j > 0 else -1)
            path.append(len(cur.ids) - 1)
        L = len(samples[k][0])
        cur.members.append(k)
        cur.pred.append(path[L - 1:len(s) - 1])
        cur.target.append(s[L:])
        cur.tokens_in += len(s)
        prev, prev_path = s, path
    return packs


def subtree_sizes(parent: list[int]) -> list[int]:
    size = [1] * len(parent)
    for i in range(len(parent) - 1, -1, -1):        # children come after their parent
        if parent[i] >= 0:
            size[parent[i]] += size[i]
    return size


def attention_mask(size: torch.Tensor, dtype) -> torch.Tensor:
    """Additive [1, 1, N, N] mask: 0 where token i may attend to token j, -inf-ish elsewhere."""
    n = size.shape[0]
    i = torch.arange(n, device=size.device)
    allowed = (i[None, :] <= i[:, None]) & (i[:, None] < (i + size)[None, :])
    mask = torch.zeros((n, n), dtype=dtype, device=size.device)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask[None, None]


def block_mask(size: torch.Tensor):
    """FlexAttention BlockMask for the same rule, skipping blocks with no allowed pair."""
    from torch.nn.attention.flex_attention import create_block_mask
    n = size.shape[0]

    def allowed(b, h, q, kv):
        return (kv <= q) & (q < kv + size[kv])

    return create_block_mask(allowed, B=1, H=None, Q_LEN=n, KV_LEN=n, device=size.device)


def pack_logprobs(model, pack: Pack, device, pad_id: int, align: int = 128) -> list[torch.Tensor]:
    """Per-token log-probs of each member's completion, from one forward pass over the pack.

    Returned in the order of `pack.members`. The length is padded to a multiple of
    `align` (attention kernels want aligned masks; FlexAttention works in blocks of
    128); padding tokens attend only to themselves and are never read.
    """
    n = len(pack)
    total = -(-n // align) * align
    ids = torch.full((total,), pad_id, dtype=torch.long)
    pos = torch.zeros(total, dtype=torch.long)
    size = torch.ones(total, dtype=torch.long)
    ids[:n] = torch.tensor(pack.ids)
    pos[:n] = torch.tensor(pack.pos)
    size[:n] = torch.tensor(subtree_sizes(pack.parent))
    ids, pos, size = ids.to(device), pos.to(device), size.to(device)
    dtype = next(p.dtype for p in model.parameters() if p.is_floating_point())
    if getattr(model.config, "_attn_implementation", None) == "flex_attention":
        mask = block_mask(size)
    else:
        mask = attention_mask(size, dtype)
    rows = sorted({r for pr in pack.pred for r in pr})
    keep = torch.tensor(rows, dtype=torch.long, device=device)
    logits = model(input_ids=ids[None], position_ids=pos[None], attention_mask=mask,
                   logits_to_keep=keep).logits[0]
    logp = torch.log_softmax(logits.float(), -1)
    out = []
    for pr, tg in zip(pack.pred, pack.target):
        r = torch.searchsorted(keep, torch.tensor(pr, dtype=torch.long, device=device))
        t = torch.tensor(tg, dtype=torch.long, device=device)
        out.append(logp[r].gather(1, t[:, None]).squeeze(1))
    return out


def packed_logprobs(model, samples, budget, device, pad_id) -> list[torch.Tensor]:
    """Log-probs of every sample's completion (same order as `samples`), no gradient tricks:
    for evaluation and reference passes. Training calls `plan_packs` and `pack_logprobs`
    itself so that it can run backward one pack at a time."""
    res: list = [None] * len(samples)
    for pack in plan_packs(samples, budget):
        for k, lp in zip(pack.members, pack_logprobs(model, pack, device, pad_id)):
            res[k] = lp
    return res
