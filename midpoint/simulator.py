"""Deterministic, in-memory maintenance POMDP. New Team 9 pilot, 2026-11-22."""
from collections import deque
from itertools import combinations, product
from random import Random
import numpy as np

NAMES = ('storage', 'dns', 'database', 'auth', 'api', 'frontend')
PARENTS = ((), (), (0,), (1, 2), (1, 2), (3, 4))
# Descendants whose cached effective status could become stale after a write.
AFFECTED = []
for root in range(6):
    affected = {root}
    for i, parents in enumerate(PARENTS):
        if affected.intersection(parents):
            affected.add(i)
    AFFECTED.append(sorted(affected))

# One fault per selected service: 1=availability, 2=configuration. Reserve
# entire typed fault combinations for each split, stratified by cardinality.
BANK = {s: [] for s in ('train', 'val', 'test')}
for k in (1, 2, 3):
    patterns = [tuple(zip(ids, types)) for ids in combinations(range(6), k)
                for types in product((1, 2), repeat=k)]
    Random(900+k).shuffle(patterns)
    n = max(1, len(patterns)//5)
    for name, section in zip(('val','test','train'), (patterns[:n],patterns[n:2*n],patterns[2*n:])):
        BANK[name].append(section)

def scenario(split, seed):
    rng = Random(seed)
    return rng.choice(rng.choice(BANK[split]))

# Per history slot: 24 action bits + out-of-range action bit + 6 result bits
# (healthy, unhealthy, valid config, bad config, ack, invalid). Zero = padding.
WIDTH = 31
DIM = 1 + 36 + 4 * WIDTH

class Env:
    def __init__(self, faults):
        self._faults = dict(faults)
        self.status = [0]*6
        self.config = [0]*6
        self.hist = deque(maxlen=4)
        self.t = 0
        self.done = False

    def _health(self):
        h = []
        for i, parents in enumerate(PARENTS):
            h.append(i not in self._faults and all(h[p] for p in parents))
        return h

    def obs(self):
        x = np.zeros(DIM, dtype=np.float32)
        x[0] = self.t / 20
        for i, state in enumerate(self.status + self.config):
            x[1 + 3*i + state] = 1  # explicitly encode unknown=0
        for j, (a,r) in enumerate(self.hist, 4-len(self.hist)):
            base = 37 + WIDTH*j
            x[base+a] = x[base+25+r] = 1
        return x

    def step(self, a):
        if self.done:
            raise RuntimeError('episode ended')
        before = self._health()
        reward = -0.05
        invalid = not isinstance(a,(int,np.integer)) or not 0 <= a < 24
        if invalid:
            a, result = 24, 5
            reward -= 0.5
        else:
            tool, i = divmod(int(a), 6)
            if tool == 0:
                self.status[i] = 1 if before[i] else 2
                result = self.status[i]-1
            elif tool == 1:
                self.config[i] = 2 if self._faults.get(i)==2 else 1
                result = self.config[i]+1
            else:
                if self._faults.get(i) == tool-1:
                    del self._faults[i]
                else:
                    reward -= 0.15  # no local fault of matching type
                # Same acknowledgement and invalidation pattern for every write,
                # including no-ops; never publish grader state to the actor.
                result = 4
                for j in AFFECTED[i]:
                    self.status[j] = 0
                if tool == 3:
                    self.config[i] = 0
        self.hist.append((a, result))
        self.t += 1
        after = self._health()
        success = all(after)
        reward += 0.5*(sum(after)-sum(before)) + 3.0*success
        self.done = success or self.t == 20
        return self.obs(), reward, self.done, {'success':success,'invalid':invalid}

def scripted(x):
    """Inspect in dependency order, then diagnose config before intervening."""
    visible = x[1:37].reshape(12,3).argmax(1)
    for i in range(6):
        if visible[i] == 0:
            return i
        if visible[i] == 2:
            return (1 if visible[6+i]==0 else 3 if visible[6+i]==2 else 2)*6 + i
    raise RuntimeError('nonterminal state without unresolved service')
