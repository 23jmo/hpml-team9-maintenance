"""Run any agent on any tool backend, and judge the outcome from live signals.

`BackendEnv` gives a backend (the real cluster, or the simulator through the
same JSON interface) the interface agents already use:
- step(action_id) and encode() for RL policies, with the observation rebuilt
  from tool JSON by simulation.jsonenc (so a simulator-trained PPO policy can
  act on the real cluster unchanged);
- call(tool, service, summary) and briefing() for LLM agents;
- names, topo, page, action_id for the scripted policy.

On a real cluster there is no hidden state to read, so an incident counts as
resolved when the agent resolved it AND the system then stays healthy (no
error, latency or crash alerts, entry looking normal) for `verify_steps`.
"""
from __future__ import annotations

import time

from simulation import tools as T
from simulation.jsonenc import JsonEncoder
from simulation.topologies import TOPOLOGIES

BAD_ALERTS = ("TargetDown", "HighErrorRate", "HighLatency", "PodCrashLooping", "TrafficDrop")
HARD_ALERTS = ("TargetDown", "HighErrorRate", "PodCrashLooping")


class BackendEnv:
    def __init__(self, backend, topology: str, max_steps: int = 40, verify_steps: int = 4,
                 verify=None, encode_max_steps: int | None = None):
        """encode_max_steps: the episode length the policy was trained with, for the
        observation's time feature (t / max). A shorter real episode (max_steps) must not
        make the clock look further along than it ever did in training."""
        self.backend = backend
        self.topo = TOPOLOGIES[topology]
        self.names = list(self.topo.nodes)
        self.n = self.topo.n
        self.n_actions = T.n_actions(self.n)
        self.max_steps, self.verify_steps = max_steps, verify_steps
        self.verify = verify or self._verify_healthy
        self.t = 0
        self.done = self.resolved = self.escalated = False
        self.history: list[tuple[str, dict]] = []
        self.stats = {"steps": 0, "writes": 0, "reads": 0, "resolved": 0, "escalated": 0,
                      "premature_close": 0}
        # The page is free: it arrives with the incident, before the agent acts.
        self.page = backend.page() if hasattr(backend, "page") else backend.call("list_alerts")
        self.enc = JsonEncoder(self.topo, encode_max_steps or max_steps)
        self.enc.update("list_alerts", None, self.page, 0)
        self.cfg = type("Cfg", (), {"max_steps": max_steps})()

    def action_id(self, tool: str, service: str | int | None = None) -> int:
        i = service if service is None or isinstance(service, int) else self.names.index(service)
        return T.action_id(self.n, tool, i)

    def action_name(self, a: int) -> str:
        tool, i = T.decode_action(self.n, a)
        return tool if i is None else f"{tool} {self.names[i]}"

    def briefing(self) -> str:
        return self.backend.briefing()

    def encode(self):
        return self.enc.encode(self.t)

    def step(self, a: int):
        tool, i = T.decode_action(self.n, a)
        result, _, done, info = self.call(tool, None if i is None else self.names[i])
        return self.encode(), 0.0, done, info

    def call(self, tool: str, service: str | None = None, summary: str | None = None):
        if self.done:
            raise RuntimeError("episode ended")
        result = self.backend.call(tool, service=service, summary=summary)
        self.enc.update(tool, service, result, self.t)
        self.history.append((tool if service is None else f"{tool} {service}", result))
        if tool in T.WRITE_TOOLS:
            self.stats["writes"] += 1
        elif tool in T.READ_ONLY and tool != "wait":
            self.stats["reads"] += 1
        if tool not in ("escalate", "resolve_incident"):
            self.t += 1                          # as in the simulator: ending takes no time
        if tool == "escalate":
            self.done = self.escalated = True
            self.stats["escalated"] = 1
        elif tool == "resolve_incident":
            self.done = True
            self.resolved = self.verify()
            self.stats["premature_close"] = int(not self.resolved)
        elif self.t >= self.max_steps:
            self.done = True
        if self.done:
            self.stats["steps"], self.stats["resolved"] = self.t, int(self.resolved)
        return result, 0.0, self.done, {"result": result, "stats": dict(self.stats)}

    def _verify_healthy(self) -> bool:
        """Resolved means users are fine again: for verify_steps checks 30 s apart, no hard
        alert (target down, error rate, crash loop) anywhere, and the entry service's error
        rate and p99 latency back near normal. Latency alerts on low-traffic internal
        services are too noisy to judge by."""
        entry = self.topo.entry
        for k in range(self.verify_steps):
            alerts = self.backend.call("list_alerts").get("alerts", [])
            if any(a["alert"] in HARD_ALERTS for a in alerts):
                return False
            h = self.backend.call("get_service_health", service=entry)
            if h.get("status") == "no data" or "error" in h:
                return False
            normal = (h.get("normal") or {}).get("p99_latency_ms")
            if h["error_rate"] > 0.05 or (normal and h["p99_latency_ms"] and
                                          h["p99_latency_ms"] > 3 * normal):
                return False
            if k + 1 < self.verify_steps:
                time.sleep(getattr(self.backend, "verify_interval", 30))
        return True


class Shield:
    """A deployment-time guard for learned policies.

    - The same write to the same service at most `max_repeats` times per incident;
      beyond that the policy escalates instead. (A policy outside its training
      distribution can otherwise repeat a write in a loop, e.g. roll a service back
      again and again.)
    - With `verify_close`, closing is allowed only once users look fine (no hard alert,
      the entry service's error rate and p99 near normal: one check of the runner's own
      health test, through the same read tools the agent has). Otherwise the policy's
      best other action is taken (action masking). A real SRE checks before closing;
      a policy that misreads one unfamiliar signal can otherwise close a live incident."""

    def __init__(self, max_repeats: int = 2, verify_close: bool = False):
        self.max_repeats = max_repeats
        self.verify_close = verify_close
        self.counts: dict = {}
        self.blocked = 0
        self.blocked_close = 0

    def filter(self, env, a: int, logits=None) -> int:
        tool, i = T.decode_action(env.n, a)
        if self.verify_close and tool == "resolve_incident" and not users_ok(env):
            self.blocked_close += 1
            if logits is None:
                return env.action_id("escalate")
            masked = logits.clone()
            masked[a] = float("-inf")
            a = int(masked.argmax())
            tool, i = T.decode_action(env.n, a)
        if tool in T.WRITE_TOOLS:
            key = (tool, i)
            if self.counts.get(key, 0) >= self.max_repeats:
                self.blocked += 1
                return env.action_id("escalate")
            self.counts[key] = self.counts.get(key, 0) + 1
        return a


def users_ok(env) -> bool:
    """One check of BackendEnv._verify_healthy's test, without waiting."""
    alerts = env.backend.call("list_alerts").get("alerts", [])
    if any(x["alert"] in HARD_ALERTS for x in alerts):
        return False
    h = env.backend.call("get_service_health", service=env.topo.entry)
    if h.get("status") == "no data" or "error" in h:
        return False
    normal = (h.get("normal") or {}).get("p99_latency_ms")
    return not (h["error_rate"] > 0.05 or (normal and h["p99_latency_ms"] and
                                          h["p99_latency_ms"] > 3 * normal))


def run_policy(env: BackendEnv, policy, shield: Shield | None = None,
               stop_on_escalate: bool = False) -> dict:
    """Play a simulation.policies.Policy (scripted) or a torch policy (PPO) on env.

    With stop_on_escalate (torch policies), an escalation is not executed: the run stops
    with the incident still open and out["stopped_to_escalate"] set, so a second tier can
    take it over (handoff_to_llm)."""
    import torch
    stopped = False
    if hasattr(policy, "act") and hasattr(policy, "reset"):
        policy.reset(env)
        while not env.done:
            a = policy.act(env)
            _, _, _, info = env.step(a)
            policy.observe(env, a, info["result"])
    else:
        policy.eval()
        policy.set_topology(env.topo)
        observations = []
        while not env.done:
            o = env.encode()
            observations.append(o)
            obs = torch.from_numpy(o).unsqueeze(0)
            with torch.no_grad():
                logits, _ = policy(obs)
            a = int(logits[0].argmax())
            if shield is not None:
                a = shield.filter(env, a, logits[0])
            if stop_on_escalate and T.decode_action(env.n, a)[0] == "escalate":
                stopped = True
                break
            env.step(a)
    out = {"resolved": env.resolved, "escalated": env.escalated, "steps": env.t,
           "actions": [name for name, _ in env.history],
           # what the agent saw, for comparing with the simulator (bench/obs_gap.py)
           "results": [result for _, result in env.history]}
    if not (hasattr(policy, "act") and hasattr(policy, "reset")):
        out["observations"] = [[round(float(x), 4) for x in o] for o in observations]
    if stop_on_escalate:
        out["stopped_to_escalate"] = stopped
    if shield is not None:
        out["shield_blocked"] = shield.blocked
        out["shield_blocked_close"] = shield.blocked_close
    return out


def handoff_to_llm(env: BackendEnv, client, budget_turns: int | None = None, seed_calls: int = 4):
    """The second tier takes over an open incident that the first tier wanted to escalate.

    The model was trained without handoff notes (llm/grpo.py), so it gets none. Instead its
    history starts with the first tier's last `seed_calls` tool calls and their results, in
    the training format ("Your last 4 of 4 tool calls"); the training prompt only ever
    shows the last `keep` calls anyway. It then has the rest of its own turn budget
    (client.max_turns minus the seeded calls). An escalation by the model ends the incident
    with a human. Returns (llm.agent.Trace, number of seeded calls)."""
    from llm import protocol as P
    from llm.agent import drive
    seeded = []
    for name, result in env.history[-seed_calls:]:
        tool, _, svc = name.partition(" ")
        seeded.append((tool, {"service": svc} if svc else {}, result))
    turns = budget_turns if budget_turns is not None else \
        getattr(client, "max_turns", 24) - len(seeded)
    env.max_steps = env.t + turns
    env.cfg.max_steps = env.max_steps
    session = client.session(P.system_prompt(), env.briefing(), env=env)
    session.history = list(seeded)
    return drive(env, session, turns, max_turns=turns), len(seeded)
