"""Text protocol for models without native tool calling (small open models, GRPO).

Each turn is a fresh, self-contained prompt: the briefing (service graph and
the page), the most recent tool calls with their results, and the step
budget. The model answers with at most a couple of sentences of reasoning and
one line:

    TOOL: {"name": "get_logs", "arguments": {"service": "cartservice"}}

Fresh prompts keep the context short for small models, and let turns from
many episodes be batched together (GRPO rollouts, vLLM).
"""
from __future__ import annotations

import json

from simulation import tools as T

SYSTEM = """You are the on-call site reliability engineer for a microservice application \
running on Kubernetes. You were paged. Find what is wrong and fix it with as little \
user impact as possible, then resolve the incident.

You only learn about the system through tools. Every tool call takes 30 seconds.
Read-only tools:
{read_tools}
Tools that change the system (use them only on the service that is actually broken):
{write_tools}
Other actions:
{other_tools}

How symptoms behave: a service that calls a broken service also shows errors or \
latency, so follow errors and slowness from the entry service down the call graph \
to the service that is broken itself. Recent deploys and config changes are common \
causes. A restart of a service with one replica takes it down while it restarts. \
Fixes take a minute or two to roll out: wait and check before resolving. Resolve \
only when everything is healthy again; escalate when no tool can fix the problem.

Answer with at most two short sentences of reasoning, then exactly one line:
TOOL: {{"name": "<tool>", "arguments": {{...}}}}"""


def _tool_lines(names):
    out = []
    for t in T.mcp_tool_list():
        if t["name"] in names:
            arg = " <service>" if "service" in t["inputSchema"].get("properties", {}) else ""
            out.append(f"  {t['name']}{arg}: {t['description']}")
    return "\n".join(out)


def system_prompt() -> str:
    reads = [n for n in T.ALL_TOOLS if n in T.READ_ONLY and n != "wait"]
    return SYSTEM.format(read_tools=_tool_lines(reads), write_tools=_tool_lines(T.WRITE_TOOLS),
                         other_tools=_tool_lines(("wait", "escalate", "resolve_incident")))


def compact(result: dict, limit: int = 1200) -> str:
    """Tool result as compact JSON, cut to `limit` characters."""
    text = json.dumps(result, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit] + "...(truncated)"


def turn_prompt(briefing: str, history: list[tuple[str, dict, dict]], step: int,
                max_steps: int, keep: int = 6, handoff: str | None = None,
                limit: int = 1200) -> str:
    """history: (tool, arguments, result) for every call so far."""
    parts = [briefing]
    if handoff:
        parts.append(f"A first-line triage agent worked on this incident and escalated it to "
                     f"you. Its notes:\n{handoff}")
    if history:
        parts.append(f"Your last {min(keep, len(history))} of {len(history)} tool calls:")
        for tool, args, result in history[-keep:]:
            parts.append(f"> {tool} {json.dumps(args, separators=(',', ':'))}\n"
                         f"{compact(result, limit)}")
    else:
        parts.append("You have not called any tool yet.")
    parts.append(f"Step {step} of {max_steps}. What is your next tool call?")
    return "\n\n".join(parts)


def parse_tool_call(text: str, services: list[str]) -> tuple[str, dict] | None:
    """The (tool, arguments) on the last TOOL line of a reply, or None if it is not valid."""
    k = text.rfind("TOOL:")
    if k < 0:
        return None
    raw = text[k + len("TOOL:"):].lstrip()
    if not raw.startswith("{"):
        return None
    depth, end = 0, None
    for j, ch in enumerate(raw):        # first complete JSON object
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            end = j + 1
            break
    if end is None:
        return None
    try:
        call = json.loads(raw[:end])
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict):
        return None
    return validate(call.get("name"), call.get("arguments") or {}, services)


def validate(name, args, services) -> tuple[str, dict] | None:
    """Check a tool call against the catalog; None if it is not a valid call."""
    if name not in T.ALL_TOOLS or not isinstance(args, dict):
        return None
    if name in T.SERVICE_TOOLS:
        if args.get("service") not in services:
            return None
        return name, {"service": args["service"]}
    if name == "escalate":
        s = args.get("summary", "")
        return name, {"summary": s if isinstance(s, str) else ""}
    return name, {}


def format_call(tool: str, args: dict, reason: str = "") -> str:
    call = json.dumps({"name": tool, "arguments": args}, separators=(", ", ": "))
    return (reason + "\n" if reason else "") + f"TOOL: {call}"
