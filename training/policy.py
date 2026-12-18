"""Policy network that works on any service graph.

The observation is a set of per-node feature rows plus a few global features
(simulation/encoding.py). The network:
1. embeds every node with the same MLP;
2. runs a few rounds of message passing along the call graph, separately
   from callees and from callers, so evidence flows both ways (a caller's
   errors point at a callee; a callee's crash explains a caller's errors);
3. scores the 9 per-service tools for every node with a shared head, and the
   5 global actions (alerts, changes, wait, escalate, resolve) and the value
   from a pooled summary.

Nothing depends on the number of nodes, so one set of weights runs on Online
Boutique (11 nodes) and Hotel Reservation (17), and can be tested on an app
it never trained on. The graph is set with `set_topology`.
"""
from __future__ import annotations

import torch
from torch import nn

from simulation import encoding as E
from simulation import tools as T
from simulation.topologies import Topology


def adjacency(topo: Topology) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-normalized (callee, caller) adjacency: A_callee[i, j] = 1/deg if i calls j."""
    n = topo.n
    a = torch.zeros(n, n)
    for i, j in topo.edge_index():
        a[i, j] = 1.0
    callee = a / a.sum(1, keepdim=True).clamp(min=1.0)
    caller = a.t() / a.t().sum(1, keepdim=True).clamp(min=1.0)
    return callee, caller


class GraphPolicy(nn.Module):
    def __init__(self, hidden: int = 128, rounds: int = 2, topo: Topology | None = None):
        super().__init__()
        self.hidden, self.rounds = hidden, rounds
        self.node_in = nn.Sequential(nn.Linear(E.F, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.glob_in = nn.Sequential(nn.Linear(E.G, hidden), nn.SiLU())
        self.mix = nn.ModuleList([
            nn.Sequential(nn.Linear(4 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(rounds)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(rounds)])
        self.tool_head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                       nn.Linear(hidden, T.N_SERVICE_TOOLS))
        self.pool_head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU())
        self.global_head = nn.Linear(hidden, T.N_GLOBAL)
        self.value_head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.orthogonal_(self.tool_head[-1].weight, 0.01)
        nn.init.zeros_(self.tool_head[-1].bias)
        nn.init.orthogonal_(self.global_head.weight, 0.01)
        nn.init.zeros_(self.global_head.bias)
        self.register_buffer("a_callee", torch.zeros(1, 1), persistent=False)
        self.register_buffer("a_caller", torch.zeros(1, 1), persistent=False)
        self.n = 0
        if topo is not None:
            self.set_topology(topo)

    def set_topology(self, topo: Topology):
        callee, caller = adjacency(topo)
        dev = next(self.parameters()).device
        self.a_callee, self.a_caller = callee.to(dev), caller.to(dev)
        self.n = topo.n
        return self

    def forward(self, obs: torch.Tensor):
        """obs [B, G + n F] -> (logits [B, 9 n + 5], value [B])."""
        B, n = obs.shape[0], self.n
        g = self.glob_in(obs[:, :E.G])                               # [B, h]
        x = self.node_in(obs[:, E.G:].reshape(B, n, E.F))            # [B, n, h]
        for mix, norm in zip(self.mix, self.norm):
            x = norm(x + mix[2](mix[1](self._mix_in(mix[0], x, g))))
        return self._heads(x, g)

    def _mix_in(self, lin: nn.Linear, x, g):
        """lin(cat([x, A_callee x, A_caller x, g], -1)) without building the concatenation.

        The first layer of a mixing block is linear, so its weight splits into four
        blocks, W = [Wx | Wd | Wu | Wg], and the adjacency products can come after
        the weights: Wd (A x) = A (x Wd). One matmul gives x [Wx; Wd; Wu] ([B, n, 3h]),
        one small matmul with [A_callee | A_caller] mixes the neighbors, and the
        global part is computed once per graph, not once per node. Same function and
        same weights as the concatenating version (`forward_reference`).
        """
        h = self.hidden
        w = lin.weight                                               # [h, 4h]
        w3 = torch.cat([w[:, :h], w[:, h:2 * h], w[:, 2 * h:3 * h]], 0)  # [3h, h]: Wx, Wd, Wu
        y = x @ w3.t()                                               # [B, n, 3h]
        nb = torch.cat([y[..., h:2 * h], y[..., 2 * h:]], 1)         # [B, 2n, h]
        adj = torch.cat([self.a_callee, self.a_caller], 1).to(y.dtype)  # [n, 2n]
        gl = (g @ w[:, 3 * h:].t() + lin.bias).to(y.dtype)           # [B, h]
        return y[..., :h] + adj @ nb + gl.unsqueeze(1)

    def forward_reference(self, obs: torch.Tensor):
        """The straightforward version of `forward` (concatenate, then mix), for tests."""
        B, n = obs.shape[0], self.n
        g = self.glob_in(obs[:, :E.G])
        x = self.node_in(obs[:, E.G:].reshape(B, n, E.F))
        for mix, norm in zip(self.mix, self.norm):
            down = torch.einsum("ij,bjh->bih", self.a_callee, x)     # from the nodes i calls
            up = torch.einsum("ij,bjh->bih", self.a_caller, x)       # from the nodes calling i
            x = norm(x + mix(torch.cat([x, down, up, g.unsqueeze(1).expand(B, n, -1)], -1)))
        return self._heads(x, g)

    def _heads(self, x, g):
        B = x.shape[0]
        tool = self.tool_head(x)                                     # [B, n, 9]
        pooled = self.pool_head(torch.cat([x.mean(1), x.amax(1), g], -1))
        logits = torch.cat([tool.transpose(1, 2).reshape(B, -1), self.global_head(pooled)], -1)
        return logits, self.value_head(pooled).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, greedy: bool = False):
        logits, _ = self(obs)
        if greedy:
            return logits.argmax(-1)
        return torch.distributions.Categorical(logits=logits).sample()


class FlatPolicy(nn.Module):
    """The old design for comparison: an MLP on the flat vector, tied to one app's size."""

    def __init__(self, n: int, hidden: int = 256):
        super().__init__()
        self.n = n
        d = E.G + n * E.F
        self.body = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, T.n_actions(n))
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)

    def set_topology(self, topo: Topology):
        if topo.n != self.n:
            raise ValueError("FlatPolicy cannot change apps")
        return self

    def forward(self, obs):
        z = self.body(obs)
        return self.pi(z), self.v(z).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, greedy: bool = False):
        logits, _ = self(obs)
        return logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()


def make_policy(kind: str, topo: Topology, hidden: int = 128, rounds: int = 2):
    if kind == "graph":
        return GraphPolicy(hidden, rounds, topo)
    if kind == "flat":
        return FlatPolicy(topo.n, max(hidden, 256))
    raise ValueError(kind)
