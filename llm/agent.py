"""Run an LLM agent on an incident, through the same tools the RL policy uses.

Two uses:
- `run_agent(env, client)`: the model handles the incident from the page on.
- `handoff(env, client, notes)`: a triage policy worked on the incident and
  decided to escalate; the model continues the very same incident (pending
  rollouts, stale readings and all) with the triage agent's notes.

For the LLM tier, `escalate` means handing the incident to a human, which
counts as unresolved. The model never sees hidden state, only tool results.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from simulation.env import IncidentEnv

from . import protocol as P
from .clients import Reply


@dataclass
class Trace:
    resolved: bool = False
    gave_up: bool = False
    refused: bool = False
    invalid: int = 0
    turns: int = 0
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    usd: float = 0.0
    calls: list[tuple[str, dict]] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def add(self, rep: Reply):
        self.turns += 1
        self.input_tokens += rep.input_tokens
        self.output_tokens += rep.output_tokens
        self.seconds += rep.seconds
        self.usd += rep.usd
        self.refused |= rep.refused
        self.invalid += int(rep.invalid)


def drive(env: IncidentEnv, session, budget_steps: int, max_turns: int = 60,
          max_invalid: int = 3, max_usd: float | None = None) -> Trace:
    tr = Trace()
    start_t = env.t
    rep = session.start()
    tr.add(rep)
    bad = 0
    while not env.done and tr.turns <= max_turns:
        if rep.refused:
            break
        if max_usd is not None and tr.usd > max_usd:
            break
        if env.t - start_t >= budget_steps:
            break
        if not rep.calls:
            bad += 1
            if bad >= max_invalid:
                break
            rep = session.send([])
            tr.add(rep)
            continue
        bad = 0
        results = []
        for call in rep.calls:
            if call.name == "escalate":
                tr.gave_up = True
                break
            result, _, _, info = env.call(call.name, **call.arguments)
            tr.calls.append((call.name, call.arguments))
            results.append((call, result))
            if env.done or env.t - start_t >= budget_steps:
                break
        if tr.gave_up or env.done:
            break
        rep = session.send(results)
        tr.add(rep)
    tr.resolved = env.resolved
    tr.steps = env.t - start_t
    tr.stats = dict(env.stats)
    return tr


def run_agent(env: IncidentEnv, client, max_turns: int = 60, max_usd: float | None = None,
              system: str | None = None) -> Trace:
    session = client.session(system or P.system_prompt(), env.briefing(), env=env)
    return drive(env, session, env.cfg.max_steps - env.t, max_turns, max_usd=max_usd)


def handoff(env: IncidentEnv, client, notes: str, budget_steps: int = 30, max_turns: int = 60,
            max_usd: float | None = None, system: str | None = None) -> Trace:
    """Continue env (not yet ended) with the model for up to budget_steps more steps."""
    if env.done:
        raise ValueError("handoff needs an incident that has not ended")
    env.cfg = replace(env.cfg, max_steps=env.t + budget_steps)
    session = client.session(system or P.system_prompt(), env.briefing(), env=env, handoff=notes)
    return drive(env, session, budget_steps, max_turns, max_usd=max_usd)


def triage_notes(env: IncidentEnv, last: int = 8) -> str:
    """What a triage agent did so far, from the environment's action history."""
    if not env.history:
        return "Escalated immediately after the page."
    lines = []
    for name, result in env.history[-last:]:
        lines.append(f"- {name}: {P.compact(result, 300)}")
    return "\n".join(lines)
