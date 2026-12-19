"""Training pipeline: graph policy, behavior cloning, PPO and checkpoint resume."""
import tempfile
import unittest
from pathlib import Path

import torch

from simulation import encoding as E
from simulation import tools as T
from simulation.env import make_env
from simulation.topologies import TOPOLOGIES
from training.policy import FlatPolicy, GraphPolicy
from training.ppo import PPOConfig, Trainer, load_policy

TINY = dict(envs=16, horizon=8, updates=2, bc_episodes=12, bc_epochs=1, eval_every=1,
            eval_episodes=8, bank=32, bank_refresh=1, save_every=1, hidden=32, rounds=1)


class PolicyTests(unittest.TestCase):
    def test_one_network_runs_on_both_apps(self):
        net = GraphPolicy(hidden=32, rounds=2)
        for topo in TOPOLOGIES.values():
            net.set_topology(topo)
            obs = torch.from_numpy(make_env(topo, "train", 0).encode()).unsqueeze(0)
            logits, value = net(obs)
            self.assertEqual(logits.shape, (1, T.n_actions(topo.n)))
            self.assertEqual(value.shape, (1,))

    def test_action_layout_matches_the_simulator(self):
        """Per-service logits are laid out tool-major, like tools.action_id."""
        topo = TOPOLOGIES["online_boutique"]
        net = GraphPolicy(hidden=16, rounds=1, topo=topo)
        with torch.no_grad():
            net.tool_head[-1].weight.zero_()
            net.tool_head[-1].bias.zero_()
            net.tool_head[-1].bias[T.SERVICE_TOOLS.index("get_logs")] = 5.0
            net.global_head.weight.zero_()
            net.global_head.bias.fill_(-5.0)
        obs = torch.from_numpy(make_env(topo, "train", 0).encode()).unsqueeze(0)
        a = net(obs)[0].argmax(-1).item()
        self.assertEqual(T.decode_action(topo.n, a)[0], "get_logs")

    def test_message_passing_is_permutation_free_of_node_count(self):
        net = GraphPolicy(hidden=16, rounds=2)
        n_params = sum(p.numel() for p in net.parameters())
        net.set_topology(TOPOLOGIES["hotel_reservation"])
        self.assertEqual(n_params, sum(p.numel() for p in net.parameters()))

    def test_fused_mixing_matches_concatenation(self):
        """The fused mixing layer computes the same function, with the same weights and
        gradients, as concatenating [x, A_callee x, A_caller x, g] and applying the linear."""
        torch.manual_seed(0)
        for topo in TOPOLOGIES.values():
            net = GraphPolicy(hidden=32, rounds=3, topo=topo).double()
            obs = torch.randn(64, E.G + topo.n * E.F, dtype=torch.float64)
            outs, grads = [], []
            for f in (net.forward, net.forward_reference):
                net.zero_grad()
                logits, value = f(obs)
                (logits.square().mean() + value.square().mean()).backward()
                outs.append((logits.detach(), value.detach()))
                grads.append([p.grad.clone() for p in net.parameters()])
            torch.testing.assert_close(outs[0], outs[1], rtol=1e-12, atol=1e-12)
            for a, b in zip(*grads):
                torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)

    def test_flat_policy_is_tied_to_one_app(self):
        net = FlatPolicy(TOPOLOGIES["online_boutique"].n)
        with self.assertRaises(ValueError):
            net.set_topology(TOPOLOGIES["hotel_reservation"])


class TrainerTests(unittest.TestCase):
    def test_bc_then_ppo_runs_and_logs(self):
        with tempfile.TemporaryDirectory() as d:
            tr = Trainer(PPOConfig(**TINY), Path(d), log=lambda *a: None)
            _, hist = tr.train()
            self.assertEqual(tr.update, 2)
            self.assertIn("bc_accuracy", hist[0])
            self.assertTrue((Path(d) / "latest.pt").exists())
            self.assertTrue((Path(d) / "best.pt").exists())
            self.assertTrue((Path(d) / "train.jsonl").read_text().strip())

    def test_two_apps_at_once(self):
        cfg = PPOConfig(**{**TINY, "topologies": ("online_boutique", "hotel_reservation"),
                           "updates": 1})
        tr = Trainer(cfg, None, log=lambda *a: None)
        _, hist = tr.train()
        self.assertEqual(set(hist[-1]["rollout"]), set(cfg.topologies))

    def test_resume_continues_where_it_stopped(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            tr = Trainer(PPOConfig(**TINY), out, log=lambda *a: None)
            tr.train()
            cfg = PPOConfig(**{**TINY, "updates": 3})
            tr2 = Trainer(cfg, out, log=lambda *a: None)
            tr2.restore(out / "latest.pt")
            self.assertEqual(tr2.update, 2)
            tr2.train()
            self.assertEqual(tr2.update, 3)
            policy, ck = load_policy(out / "final.pt")
            self.assertEqual(ck["update"], 3)


if __name__ == "__main__":
    unittest.main()
