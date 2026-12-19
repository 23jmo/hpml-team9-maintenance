"""LLM tier: text protocol, agent loop, Claude tool-use handling (mocked), measurement,
and GRPO. Nothing here makes a paid call."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from llm import protocol as P
from llm.agent import handoff, run_agent, triage_notes
from llm.clients import (ClaudeClient, ClaudeSession, PaidCallNotAllowed, PolicyClient, TextClient,
                         claude_tools, scripted_text)
from llm.grpo import GRPOConfig, group_advantages, train
from llm.measure import load_profile, measure, run_until_escalation, to_profile
from simulation.env import EnvConfig, IncidentEnv, make_env
from simulation.policies import ScriptedSRE
from simulation.topologies import ONLINE_BOUTIQUE as OB
from simulation.world import Variation, sample_spec


class ProtocolTests(unittest.TestCase):
    def test_parse_valid_and_invalid_calls(self):
        names = list(OB.nodes)
        ok = P.parse_tool_call('Cart looks bad.\nTOOL: {"name": "get_logs", "arguments": '
                               '{"service": "cartservice"}}', names)
        self.assertEqual(ok, ("get_logs", {"service": "cartservice"}))
        self.assertEqual(P.parse_tool_call('TOOL: {"name": "wait", "arguments": {}}', names),
                         ("wait", {}))
        self.assertIsNone(P.parse_tool_call("I think it is the cart.", names))
        self.assertIsNone(P.parse_tool_call('TOOL: {"name": "rm_rf", "arguments": {}}', names))
        self.assertIsNone(P.parse_tool_call('TOOL: {"name": "restart", "arguments": '
                                            '{"service": "nope"}}', names))
        self.assertIsNone(P.parse_tool_call('TOOL: {"name": "restart", "arguments": {', names))

    def test_last_tool_line_wins(self):
        text = ('TOOL: {"name": "wait", "arguments": {}}\nactually\n'
                'TOOL: {"name": "list_alerts", "arguments": {}}')
        self.assertEqual(P.parse_tool_call(text, list(OB.nodes)), ("list_alerts", {}))

    def test_round_trip_through_format_call(self):
        text = P.format_call("restart", {"service": "frontend"}, "Frontend pods are not ready.")
        self.assertEqual(P.parse_tool_call(text, list(OB.nodes)), ("restart", {"service": "frontend"}))

    def test_prompt_mentions_every_tool(self):
        sp = P.system_prompt()
        from simulation.tools import ALL_TOOLS
        for name in ALL_TOOLS:
            self.assertIn(name, sp)


class AgentTests(unittest.TestCase):
    def test_policy_client_resolves_incidents(self):
        client = PolicyClient(ScriptedSRE)
        solved = sum(run_agent(make_env(OB, "test", s), client).resolved for s in range(30))
        self.assertGreater(solved, 18)

    def test_text_client_follows_the_script(self):
        sp = sample_spec(OB, "train", 0, Variation.nominal(), faults={"emailservice": "pod_failure"})
        env = IncidentEnv(OB, sp)
        replies = [P.format_call("restart", {"service": "emailservice"}),
                   P.format_call("wait", {}), P.format_call("wait", {}),
                   P.format_call("resolve_incident", {})]
        tr = run_agent(env, TextClient(scripted_text(replies)))
        self.assertTrue(tr.resolved)
        self.assertEqual([c[0] for c in tr.calls], ["restart", "wait", "wait", "resolve_incident"])

    def test_invalid_replies_end_the_attempt(self):
        env = make_env(OB, "train", 1)
        tr = run_agent(env, TextClient(scripted_text(["no idea"])))
        self.assertFalse(tr.resolved)
        self.assertGreaterEqual(tr.invalid, 3)

    def test_escalate_means_giving_up(self):
        env = make_env(OB, "train", 2)
        tr = run_agent(env, TextClient(scripted_text([P.format_call("escalate", {"summary": "?"})])))
        self.assertTrue(tr.gave_up)
        self.assertFalse(tr.resolved)

    def test_handoff_continues_the_same_incident(self):
        for s in range(200):
            env = make_env(OB, "test", s)
            if run_until_escalation(env, ScriptedSRE()):
                break
        t = env.t
        notes = triage_notes(env)
        self.assertIn("get_", notes)
        tr = handoff(env, PolicyClient(ScriptedSRE), notes, budget_steps=10)
        self.assertGreaterEqual(env.t, t)
        self.assertLessEqual(tr.steps, 10)


def _block(**kw):
    return SimpleNamespace(**kw)


class FakeMessages:
    """Stands in for client.beta.messages: returns queued responses, records requests."""

    def __init__(self, responses):
        self.responses, self.requests = list(responses), []

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"], default=lambda o: o.__dict__)))
        return self.responses.pop(0)


def _resp(content, stop="tool_use", tin=100, tout=20):
    return SimpleNamespace(content=content, stop_reason=stop, model="claude-opus-5-5",
                           usage=SimpleNamespace(input_tokens=tin, output_tokens=tout))


class ClaudeLoopTests(unittest.TestCase):
    def _client(self, responses):
        c = ClaudeClient.__new__(ClaudeClient)
        c.model, c.backend, c.effort, c.max_tokens, c.prices = "claude-opus-5-5", "api", "low", 1000, None
        c.extra, c.fallback_model = {}, None
        c.client = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(responses)))
        c.anthropic = None
        c.name = "claude:test"
        return c

    def test_paid_client_needs_permission(self):
        with self.assertRaises(PaidCallNotAllowed):
            ClaudeClient(allow_paid=False)

    def test_tool_definitions_restrict_services(self):
        tools = claude_tools(list(OB.nodes))
        restart = next(t for t in tools if t["name"] == "restart")
        self.assertIn("cartservice", restart["input_schema"]["properties"]["service"]["enum"])

    def test_tool_loop_valid_invalid_and_thinking_kept(self):
        thinking = _block(type="thinking", thinking="", signature="sig")
        r1 = _resp([thinking, _block(type="tool_use", id="t1", name="list_alerts", input={}),
                    _block(type="tool_use", id="t2", name="restart", input={"service": "bogus"})])
        r2 = _resp([_block(type="tool_use", id="t3", name="resolve_incident", input={})])
        client = self._client([r1, r2])
        env = make_env(OB, "train", 4)
        session = client.session(P.system_prompt(), env.briefing(), env=env)
        rep = session.start()
        self.assertEqual([c.name for c in rep.calls], ["list_alerts"])
        self.assertTrue(rep.invalid)
        self.assertAlmostEqual(rep.usd, (100 * 4 + 20 * 20) / 1e6)
        result, *_ = env.call("list_alerts")
        rep2 = session.send([(rep.calls[0], result)])
        self.assertEqual(rep2.calls[0].name, "resolve_incident")
        sent = client.client.beta.messages.requests[1]
        self.assertEqual(sent[1]["content"][0].get("type"), "thinking")       # kept unchanged
        results = sent[2]["content"]
        self.assertEqual({r["tool_use_id"] for r in results}, {"t1", "t2"})
        self.assertTrue(next(r for r in results if r["tool_use_id"] == "t2")["is_error"])

    def test_refusal_stops_without_running_tools(self):
        r = _resp([_block(type="tool_use", id="t1", name="restart", input={"service": "frontend"})],
                  stop="refusal")
        client = self._client([r])
        env = make_env(OB, "train", 5)
        tr = run_agent(env, client)
        self.assertTrue(tr.refused)
        self.assertEqual(tr.calls, [])
        self.assertEqual(env.stats["writes"], 0)


class MeasureTests(unittest.TestCase):
    def test_measure_and_profile_round_trip(self):
        res = measure(PolicyClient(ScriptedSRE), "online_boutique", "test", 6, mode="scratch",
                      log=lambda *a: None)
        self.assertEqual(res["episodes"], 6)
        prof = to_profile(res)
        self.assertTrue(prof.measured)
        self.assertEqual(set(prof.success), set(to_profile(res).success))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p.json"
            path.write_text(json.dumps({**res, "profile": {"success": prof.success,
                                                            "usd": prof.usd,
                                                            "seconds": prof.seconds}}))
            self.assertEqual(load_profile(path).success, prof.success)

    def test_budget_guard_stops_measurement(self):
        class Pricey(PolicyClient):
            def session(self, *a, **k):
                s = super().session(*a, **k)
                orig = s._next

                def costly():
                    rep = orig()
                    rep.usd = 1.0
                    return rep
                s._next = costly
                return s
        res = measure(Pricey(ScriptedSRE), "online_boutique", "test", 50, mode="scratch",
                      max_usd=3.0, log=lambda *a: None)
        self.assertLess(res["episodes"], 50)
        self.assertLessEqual(res["total_usd"], 3.0 + 40)


class GRPOTests(unittest.TestCase):
    def test_group_advantages_normalize_within_groups(self):
        adv = group_advantages([1.0, 3.0, 10.0, 10.0], ["a", "a", "b", "b"])
        self.assertAlmostEqual(adv[0], -1.0, places=4)
        self.assertAlmostEqual(adv[1], 1.0, places=4)
        self.assertEqual(adv[2:], [0.0, 0.0])

    def test_tiny_grpo_with_lora_and_resume(self):
        base = dict(model="tiny", steps=1, group=2, incidents=1, max_turns=2, keep=1,
                    result_chars=120, microbatch=2, max_new_tokens=16, lora=True,
                    sft_steps=2, sft_episodes=1, save_every=1)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            _, _, hist = train(GRPOConfig(**base), out, log=lambda *a: None)
            self.assertEqual(len(hist), 1)
            self.assertTrue((out / "latest" / "adapter_model.safetensors").exists())
            self.assertLess(hist[0]["kl"], 1e-3)       # only the short warm start moved the adapters
            _, _, hist2 = train(GRPOConfig(**{**base, "steps": 2}), out, resume=True,
                                log=lambda *a: None)
            self.assertEqual([h["step"] for h in hist2], [2])

    def test_packed_and_padded_training_take_the_same_step(self):
        """One GRPO step (same rollouts) with shared-prefix packing and with padded
        micro-batches: same loss, same KL, same adapter weights afterwards."""
        base = dict(model="tiny", steps=1, group=3, incidents=2, max_turns=3, keep=2,
                    result_chars=200, microbatch=4, max_new_tokens=12, lora=True, sft_steps=2,
                    sft_episodes=2, kl_coef=0.05)
        res = {}
        for pack in (False, True):
            model, _, hist = train(GRPOConfig(**base, pack=pack, pack_tokens=4000), None,
                                   log=lambda *a: None)
            res[pack] = (hist[0], {n: p.detach().clone() for n, p in model.named_parameters()
                                   if p.requires_grad})
        (h0, w0), (h1, w1) = res[False], res[True]
        self.assertEqual(h0["seq_tokens"], h1["seq_tokens"])        # same rollouts
        self.assertLess(h1["run_tokens"], 0.6 * h0["run_tokens"])   # shared prefixes run once
        self.assertAlmostEqual(h0["loss"], h1["loss"], places=5)
        self.assertAlmostEqual(h0["kl"], h1["kl"], places=6)
        for n in w0:
            torch.testing.assert_close(w0[n], w1[n], rtol=1e-4, atol=1e-6)


class PackingTests(unittest.TestCase):
    def setUp(self):
        import random
        rng = random.Random(0)
        system = [rng.randrange(250) for _ in range(30)]
        self.samples = []
        for _ in range(3):                                  # incidents
            brief = [rng.randrange(250) for _ in range(25)]
            for r in range(4):                              # turns of several rollouts
                tail = [rng.randrange(250) for _ in range(rng.randrange(1, 15))]
                comp = [rng.randrange(250) for _ in range(rng.randrange(1, 8))]
                self.samples.append((system + brief + tail, comp))
        self.samples.append(self.samples[0])                # an exact duplicate
        p, _ = self.samples[1]
        self.samples.append((p, p[-3:] + [7]))              # same prompt, other completion

    def _models(self):
        from transformers import GPT2Config, GPT2LMHeadModel, Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        yield GPT2LMHeadModel(GPT2Config(vocab_size=258, n_positions=256, n_embd=32, n_layer=2,
                                         n_head=2, bos_token_id=256, eos_token_id=256,
                                         resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0))
        yield Qwen3ForCausalLM(Qwen3Config(vocab_size=258, hidden_size=32, intermediate_size=64,
                                           num_hidden_layers=2, num_attention_heads=4,
                                           num_key_value_heads=2, head_dim=8,
                                           max_position_embeddings=256))

    def test_plan_shares_prefixes_and_respects_the_budget(self):
        from llm.packing import plan_packs, subtree_sizes
        packs = plan_packs(self.samples, 10**6)
        self.assertEqual(len(packs), 1)
        distinct = len({tuple(p + c)[:k + 1] for p, c in self.samples for k in range(len(p + c))})
        self.assertEqual(len(packs[0]), distinct)           # one token per trie node
        self.assertEqual(subtree_sizes(packs[0].parent)[0], len(packs[0]))
        small = plan_packs(self.samples, 80)
        self.assertTrue(all(len(p) <= 80 for p in small))
        self.assertEqual(sorted(k for p in small for k in p.members), list(range(len(self.samples))))

    def test_packed_logprobs_and_gradients_match_padded(self):
        from llm.grpo import completion_logprobs
        from llm.packing import pack_logprobs, plan_packs
        for model in self._models():
            for impl in ("eager", "sdpa"):
                model.config._attn_implementation = impl
                model.zero_grad()
                ref = completion_logprobs(model, self.samples, 257, "cpu")
                sum((k + 1) * lp.sum() for k, lp in enumerate(ref)).backward()
                g_ref = [p.grad.clone() for p in model.parameters()]
                model.zero_grad()
                got = [None] * len(self.samples)
                for pack in plan_packs(self.samples, 90):   # several packs
                    lps = pack_logprobs(model, pack, "cpu", 257)
                    sum((k + 1) * lp.sum() for k, lp in zip(pack.members, lps)).backward()
                    for k, lp in zip(pack.members, lps):
                        got[k] = lp.detach()
                for a, b in zip(ref, got):
                    torch.testing.assert_close(a.detach(), b, rtol=0, atol=1e-5)
                for a, p in zip(g_ref, model.parameters()):
                    torch.testing.assert_close(a, p.grad, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "FlexAttention needs a GPU")
    def test_flex_attention_packs_match_padded(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from llm.grpo import completion_logprobs
        from llm.packing import pack_logprobs, plan_packs
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=258, hidden_size=64, intermediate_size=128,
                                             num_hidden_layers=2, num_attention_heads=4,
                                             num_key_value_heads=2, head_dim=16,
                                             max_position_embeddings=256)).cuda()
        model.config._attn_implementation = "sdpa"
        ref = completion_logprobs(model, self.samples, 257, "cuda")
        model.config._attn_implementation = "flex_attention"
        for pack in plan_packs(self.samples, 90):
            for k, lp in zip(pack.members, pack_logprobs(model, pack, "cuda", 257)):
                torch.testing.assert_close(ref[k], lp, rtol=0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
