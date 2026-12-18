"""The JSON-only encoder reproduces the simulator's internal encoding."""
import random
import unittest

import numpy as np

from simulation.env import make_env
from simulation.jsonenc import JsonEncoder, classify_line
from simulation import model as M
from simulation.policies import ScriptedSRE
from simulation.tools import decode_action
from simulation.topologies import TOPOLOGIES


def check(test, topo, seeds, scripted):
    worst = 0.0
    for s in seeds:
        env = make_env(topo, "train", s)
        enc = JsonEncoder(topo, env.cfg.max_steps)
        enc.update("list_alerts", None, env.page, 0)
        np.testing.assert_allclose(enc.encode(env.t), env.encode(), atol=3e-3)
        pol = ScriptedSRE()
        pol.reset(env)
        rng = random.Random(s)
        while not env.done:
            a = pol.act(env) if scripted else rng.randrange(env.n_actions - 2)
            tool, i = decode_action(env.n, a)
            t = env.t
            obs, _, _, info = env.step(a)
            if scripted:
                pol.observe(env, a, info["result"])
            enc.update(tool, None if i is None else env.names[i], info["result"], t)
            got = enc.encode(env.t)
            diff = np.abs(got - obs)
            worst = max(worst, float(diff.max()))
            test.assertLess(diff.max(), 3e-3, f"seed {s} after {tool}: feature {diff.argmax()}")
    return worst


class JsonEncoderTests(unittest.TestCase):
    def test_matches_internal_encoding_random_actions(self):
        for topo in TOPOLOGIES.values():
            check(self, topo, range(12), scripted=False)

    def test_matches_internal_encoding_scripted_actions(self):
        for topo in TOPOLOGIES.values():
            check(self, topo, range(40, 70), scripted=True)

    def test_classifies_real_world_log_wording(self):
        callees = ["cartservice", "redis-cart"]
        cases = {
            "rpc error: code = Unavailable desc = connection error: dial tcp 10.0.0.1:7070: "
            "connect: connection refused (calling cartservice)": ("call", "cartservice", M.LC_REFUSED),
            "failed to get cart from redis-cart: context deadline exceeded":
                ("call", "redis-cart", M.LC_TIMEOUT),
            "NOAUTH Authentication required. talking to redis-cart": ("call", "redis-cart", M.LC_AUTH),
            "panic: runtime error: index out of range [3] with length 3": ("own", M.LG_PANIC),
            "java.lang.OutOfMemoryError: Java heap space": ("own", M.LG_MEMORY),
        }
        for line, want in cases.items():
            self.assertEqual(classify_line(line, callees), want, line)
        self.assertIsNone(classify_line("INFO request served in 3ms", callees))


if __name__ == "__main__":
    unittest.main()
