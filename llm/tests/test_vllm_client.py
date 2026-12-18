"""The vLLM client prompts the model exactly as llm/grpo.py trained it."""
import unittest

from llm import protocol as P
from llm.agent import run_agent
from llm.clients import VLLMClient, make_client
from sre_mcp.server import SimBackend
from realcluster.runner import BackendEnv


class FakeVLLM(VLLMClient):
    def __init__(self, replies, **kw):
        super().__init__("m", **kw)
        self.replies, self.requests = replies, []

    def complete(self, system, user):
        self.requests.append((system, user))
        self.last_usage = {"prompt_tokens": 1000 + len(self.requests), "completion_tokens": 20}
        return self.replies[min(len(self.requests) - 1, len(self.replies) - 1)]


class VLLMClientTests(unittest.TestCase):
    def test_spec(self):
        c = make_client("vllm:qwen-r1@http://host:9000/v1")
        self.assertEqual((c.model, c.base_url), ("qwen-r1", "http://host:9000/v1"))
        self.assertEqual((c.keep, c.result_chars, c.max_turns, c.max_new_tokens),
                         (4, 800, 24, 96))
        self.assertEqual(make_client("vllm:q").base_url, "http://localhost:8000/v1")

    def test_prompts_match_training_and_calls_run(self):
        c = FakeVLLM(['TOOL: {"name": "list_alerts", "arguments": {}}',
                      'Look.\nTOOL: {"name": "get_pod_status", "arguments": {"service": "cartservice"}}',
                      "no tool here",
                      'TOOL: {"name": "resolve_incident", "arguments": {}}'])
        backend = SimBackend("online_boutique", "test", 3)
        env = BackendEnv(backend, "online_boutique", max_steps=25, verify=lambda: True)
        tr = run_agent(env, c, max_turns=c.max_turns)
        self.assertEqual([n for n, _ in env.history],          # the bad reply runs as wait
                         ["list_alerts", "get_pod_status cartservice", "wait", "resolve_incident"])
        self.assertEqual(tr.invalid, 1)
        system, user = c.requests[2]
        self.assertEqual(system, P.system_prompt())
        self.assertEqual([t["prompt_tokens"] for t in c.last.turns], [1001, 1002, 1003, 1004])
        self.assertTrue(all(t["exact_tokens"] for t in c.last.turns))
        self.assertEqual(tr.input_tokens, 1001 + 1002 + 1003 + 1004)
        hist = c.last.history[:2]
        self.assertEqual(user, P.turn_prompt(env.briefing(), hist, 3, 24, 4, None, limit=800))


if __name__ == "__main__":
    unittest.main()


class HandoffTests(unittest.TestCase):
    def test_ppo_escalation_is_handed_to_the_model_with_its_last_calls(self):
        import torch
        from realcluster.runner import handoff_to_llm, run_policy
        from simulation import tools as T

        backend = SimBackend("online_boutique", "test", 3)
        env = BackendEnv(backend, "online_boutique", max_steps=25, verify=lambda: True)
        plan = [env.action_id("list_alerts"), env.action_id("get_pod_status", "cartservice"),
                env.action_id("escalate")]

        class Stub(torch.nn.Module):                  # a "policy" playing a fixed plan
            def __init__(self):
                super().__init__()
                self.k = 0

            def set_topology(self, topo):
                pass

            def forward(self, obs):
                logits = torch.full((1, env.n_actions), -9.0)
                logits[0, plan[min(self.k, len(plan) - 1)]] = 9.0
                self.k += 1
                return logits, None

        res = run_policy(env, Stub(), stop_on_escalate=True)
        self.assertTrue(res["stopped_to_escalate"])
        self.assertFalse(env.done)                    # the incident is still open
        c = FakeVLLM(['TOOL: {"name": "resolve_incident", "arguments": {}}'])
        tr, seeded = handoff_to_llm(env, c)
        self.assertEqual(seeded, 2)
        self.assertTrue(env.done and env.resolved)
        _, user = c.requests[0]
        self.assertIn("Your last 2 of 2 tool calls:", user)
        self.assertIn("> get_pod_status {\"service\":\"cartservice\"}", user)
        self.assertIn("Step 3 of 24.", user)
        self.assertNotIn("triage agent", user)        # no handoff note: never seen in training
