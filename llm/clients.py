"""Model clients for the LLM tier, all speaking the same tool catalog.

A client opens a `Session` per incident. `session.start()` and
`session.send(tool_results)` return a `Reply`: the tool calls the model
wants, plus usage, latency, cost and whether the model refused.

- PolicyClient: a hand-written policy dressed as a model. Free; for tests
  and for dry runs of the whole pipeline.
- TextClient: any text generator (a fixed script in tests, a local Hugging
  Face model, a vLLM server) using llm/protocol.py's TOOL line.
- ClaudeClient: Claude with native tool use, through Google Cloud Vertex AI
  (billed to the GCP project) or the Claude API.
- GeminiClient: Gemini with function calling on Vertex AI.

The paid clients refuse to start unless constructed with allow_paid=True, and
every Reply carries its dollar cost so callers can enforce a budget.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from simulation import tools as T

from . import protocol as P


@dataclass
class Call:
    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    calls: list[Call] = field(default_factory=list)
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    usd: float = 0.0
    refused: bool = False
    stop_reason: str = ""
    invalid: bool = False             # the model tried to call a tool but the call was malformed


class Session(Protocol):
    def start(self) -> Reply: ...
    def send(self, results: list[tuple[Call, dict]]) -> Reply: ...


class PaidCallNotAllowed(RuntimeError):
    pass


# USD per million tokens (input, output). Claude rates are first-party API list
# prices; Vertex AI bills Claude at its own rates, so check the GCP price list
# before quoting dollars measured on Vertex. Gemini prices must be supplied.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.0, 40.0),
}


def cost(model: str, tin: int, tout: int, prices: dict | None = None) -> float:
    p = (prices or PRICES).get(model)
    return 0.0 if p is None else (tin * p[0] + tout * p[1]) / 1e6


# ----- free clients ---------------------------------------------------------------------

class PolicyClient:
    """Wraps a simulation.policies.Policy. It needs the env to compute actions, so it
    only works on the simulator; useful to test the agent loop and measurement end to end."""

    def __init__(self, make_policy: Callable, name: str = "policy", seconds: float = 2.0):
        self.make_policy, self.name, self.seconds = make_policy, name, seconds

    def session(self, system: str, briefing: str, env=None, **_) -> "PolicySession":
        if env is None:
            raise ValueError("PolicyClient needs the environment")
        return PolicySession(self, env)


class PolicySession:
    def __init__(self, client, env):
        self.client, self.env = client, env
        self.policy = client.make_policy()
        self.policy.reset(env)
        self.k = 0
        self.last = None

    def _next(self) -> Reply:
        a = self.policy.act(self.env)
        tool, i = T.decode_action(self.env.n, a)
        args = {"service": self.env.names[i]} if i is not None else {}
        self.last = a
        self.k += 1
        return Reply([Call(f"call_{self.k}", tool, args)], seconds=self.client.seconds)

    def start(self) -> Reply:
        return self._next()

    def send(self, results) -> Reply:
        for call, result in results:
            self.policy.observe(self.env, self.last, result)
        return self._next()


class TextClient:
    """A model driven through the text protocol. `generate(prompts) -> texts`."""

    def __init__(self, generate: Callable[[list[str]], list[str]], name: str = "text",
                 keep: int = 6, max_steps: int = 40):
        self.generate, self.name, self.keep, self.max_steps = generate, name, keep, max_steps

    def session(self, system: str, briefing: str, env=None, handoff: str | None = None,
                services=None, **_) -> "TextSession":
        services = services or (env.names if env is not None else [])
        return TextSession(self, system, briefing, services, handoff)


class TextSession:
    def __init__(self, client, system, briefing, services, handoff):
        self.client, self.system, self.briefing = client, system, briefing
        self.services, self.handoff = services, handoff
        self.history: list[tuple[str, dict, dict]] = []
        self.k = 0
        self.prompts: list[str] = []
        self.replies: list[str] = []

    def prompt(self) -> str:
        return P.turn_prompt(self.briefing, self.history, len(self.history) + 1,
                             self.client.max_steps, self.client.keep, self.handoff)

    def _ask(self) -> Reply:
        prompt = self.prompt()
        t0 = time.perf_counter()
        text = self.client.generate([self.system + "\n\n" + prompt])[0]
        self.prompts.append(prompt)
        self.replies.append(text)
        call = P.parse_tool_call(text, self.services)
        self.k += 1
        n_in = (len(self.system) + len(prompt)) // 4
        rep = Reply(text=text, input_tokens=n_in, output_tokens=len(text) // 4,
                    seconds=time.perf_counter() - t0)
        if call is None:
            rep.invalid = True
            return rep
        rep.calls = [Call(f"call_{self.k}", call[0], call[1])]
        return rep

    def start(self) -> Reply:
        return self._ask()

    def send(self, results) -> Reply:
        for call, result in results:
            self.history.append((call.name, call.arguments, result))
        return self._ask()


def scripted_text(replies: list[str]) -> Callable[[list[str]], list[str]]:
    """A generate() that returns fixed replies in order (tests)."""
    state = {"k": 0}

    def gen(prompts):
        out = []
        for _ in prompts:
            out.append(replies[min(state["k"], len(replies) - 1)])
            state["k"] += 1
        return out
    return gen


# ----- Claude ------------------------------------------------------------------------------

def claude_tools(services: list[str]) -> list[dict]:
    """The catalog as Claude tool definitions."""
    return [{"name": t["name"], "description": t["description"], "input_schema": t["inputSchema"]}
            for t in T.mcp_tool_list(services)]


class ClaudeClient:
    """Claude with native tool use (manual agentic loop: we run each tool on the simulator).

    backend="vertex": Claude on Google Cloud Vertex AI, authenticated with gcloud
    application-default credentials and billed to `project_id`. Vertex has no
    server-side refusal fallback, so the SDK's client-side middleware retries a
    declined request on `fallback_model`.
    backend="api": the Claude API (credentials from `ant auth login` or
    ANTHROPIC_API_KEY), with the server-side fallback.

    Thinking is adaptive (always on for these models); `effort` sets its depth.
    Thinking blocks are passed back unchanged with each turn.
    """

    def __init__(self, model: str = "claude-opus-5-5", backend: str = "vertex",
                 project_id: str | None = None, region: str = "global", effort: str = "medium",
                 max_tokens: int = 8192, fallback_model: str | None = "claude-opus-4-8",
                 allow_paid: bool = False, prices: dict | None = None):
        if not allow_paid:
            raise PaidCallNotAllowed("ClaudeClient makes billed calls; pass allow_paid=True")
        import anthropic
        self.model, self.backend, self.effort, self.max_tokens = model, backend, effort, max_tokens
        self.fallback_model, self.prices = fallback_model, prices
        self.name = f"claude:{model}"
        self.extra = {}
        if backend == "vertex":
            mw = []
            if fallback_model:
                mw = [anthropic.BetaRefusalFallbackMiddleware([{"model": fallback_model}])]
            self.client = anthropic.AnthropicVertex(project_id=project_id, region=region,
                                                    middleware=mw)
        elif backend == "api":
            self.client = anthropic.Anthropic()
            if fallback_model:
                self.extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        else:
            raise ValueError(backend)
        self.anthropic = anthropic

    def session(self, system: str, briefing: str, env=None, handoff: str | None = None,
                services=None, **_) -> "ClaudeSession":
        services = services or env.names
        first = briefing if not handoff else (
            f"{briefing}\n\nA first-line triage agent worked on this incident and escalated it "
            f"to you. Its notes:\n{handoff}")
        return ClaudeSession(self, system, first, services)


class ClaudeSession:
    def __init__(self, client: ClaudeClient, system, first, services):
        self.c, self.system, self.services = client, system, services
        self.tools = claude_tools(services)
        self.messages = [{"role": "user", "content": first + "\n\nInvestigate and fix the "
                          "incident using the tools, then call resolve_incident."}]
        self.state = client.anthropic.BetaFallbackState() if client.backend == "vertex" else None

    def _create(self) -> Reply:
        c = self.c
        t0 = time.perf_counter()
        kwargs = dict(model=c.model, max_tokens=c.max_tokens, system=self.system,
                      tools=self.tools, tool_choice={"type": "auto"},
                      output_config={"effort": c.effort}, messages=self.messages, **c.extra)
        if self.state is not None:
            with self.state:
                resp = c.client.beta.messages.create(**kwargs)
        else:
            resp = c.client.beta.messages.create(**kwargs)
        secs = time.perf_counter() - t0
        tin, tout = resp.usage.input_tokens, resp.usage.output_tokens
        rep = Reply(text="".join(b.text for b in resp.content if b.type == "text"),
                    input_tokens=tin, output_tokens=tout, seconds=secs,
                    usd=cost(resp.model, tin, tout, c.prices), stop_reason=resp.stop_reason or "")
        if resp.stop_reason == "refusal":
            rep.refused = True
            return rep                       # never run tools from a declined turn
        # Keep the whole assistant turn (thinking blocks included) in the history.
        self.messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "max_tokens":
            rep.invalid = True               # a cut-off tool input must not be executed
            self._pending = []
            return rep
        calls = []
        self._bad = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            ok = P.validate(b.name, b.input if isinstance(b.input, dict) else {}, self.services)
            if ok is None:
                self._bad.append(b)
                rep.invalid = True
            else:
                calls.append(Call(b.id, ok[0], ok[1]))
        rep.calls = calls
        return rep

    def start(self) -> Reply:
        return self._create()

    def send(self, results) -> Reply:
        content = [{"type": "tool_result", "tool_use_id": call.id,
                    "content": json.dumps(result)} for call, result in results]
        for b in getattr(self, "_bad", []):
            content.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                            "content": f"Invalid arguments for {b.name}: {json.dumps(b.input)}. "
                                       f"Valid services: {self.services}"})
        if not content:
            content = [{"type": "text", "text": "Please continue by calling one of the tools."}]
        self.messages.append({"role": "user", "content": content})
        return self._create()


# ----- Gemini ------------------------------------------------------------------------------

class GeminiClient:
    """Gemini on Vertex AI with function calling (automatic function calling off)."""

    def __init__(self, model: str, project_id: str | None = None, location: str = "global",
                 allow_paid: bool = False, prices: dict | None = None):
        if not allow_paid:
            raise PaidCallNotAllowed("GeminiClient makes billed calls; pass allow_paid=True")
        from google import genai
        self.genai, self.model, self.prices = genai, model, prices or {}
        self.client = genai.Client(vertexai=True, project=project_id, location=location)
        self.name = f"gemini:{model}"

    def session(self, system, briefing, env=None, handoff=None, services=None, **_):
        services = services or env.names
        first = briefing if not handoff else f"{briefing}\n\nTriage agent notes:\n{handoff}"
        return GeminiSession(self, system, first, services)


class GeminiSession:
    def __init__(self, c: GeminiClient, system, first, services):
        types = c.genai.types
        self.c, self.types, self.services = c, types, services
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["inputSchema"])
                 for t in T.mcp_tool_list(services)]
        self.config = types.GenerateContentConfig(
            system_instruction=system, tools=[types.Tool(function_declarations=decls)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        self.contents = [types.Content(role="user", parts=[types.Part(text=first)])]
        self.k = 0

    def _generate(self, tries: int = 6):
        """generate_content with patient backoff on 429 (per-minute quotas on Vertex AI)."""
        from google.genai import errors
        for k in range(tries):
            try:
                return self.c.client.models.generate_content(
                    model=self.c.model, contents=self.contents, config=self.config)
            except errors.ClientError as e:
                if getattr(e, "code", None) != 429 or k == tries - 1:
                    raise
                time.sleep(min(60 * 2 ** k, 600))

    def _create(self) -> Reply:
        t0 = time.perf_counter()
        resp = self._generate()
        secs = time.perf_counter() - t0
        u = resp.usage_metadata
        tin, tout = (u.prompt_token_count or 0), (u.candidates_token_count or 0)
        rep = Reply(input_tokens=tin, output_tokens=tout, seconds=secs,
                    usd=cost(self.c.model, tin, tout, self.c.prices))
        cand = resp.candidates[0] if resp.candidates else None
        if cand is None or cand.content is None:
            rep.refused = True
            return rep
        self.contents.append(cand.content)
        for part in cand.content.parts or []:
            if part.function_call:
                ok = P.validate(part.function_call.name, dict(part.function_call.args or {}),
                                self.services)
                self.k += 1
                if ok is None:
                    rep.invalid = True
                else:
                    rep.calls.append(Call(f"g{self.k}", ok[0], ok[1]))
            elif part.text:
                rep.text += part.text
        return rep

    def start(self) -> Reply:
        return self._create()

    def send(self, results) -> Reply:
        parts = [self.types.Part.from_function_response(name=call.name, response=result)
                 for call, result in results]
        if not parts:
            parts = [self.types.Part(text="Please continue by calling one of the tools.")]
        self.contents.append(self.types.Content(role="user", parts=parts))
        return self._create()


# ----- A model served by vLLM (OpenAI-compatible), e.g. the GRPO-trained Qwen ---------------
class VLLMClient:
    """A model behind a vLLM OpenAI-compatible server, prompted exactly as llm/grpo.py
    trained it: the system prompt and P.turn_prompt as two chat messages, the model's
    chat template with thinking off (Qwen3), the last `keep` tool results, each cut to
    `result_chars` characters, at most `max_new_tokens` per reply. Defaults are the
    round-1 GRPO run's config (runs/grpo-Qwen3-4B/config.json) and its evaluation
    temperature. Free: the server is our own."""

    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1", keep: int = 4,
                 result_chars: int = 800, max_turns: int = 24, max_new_tokens: int = 96,
                 temperature: float = 0.6, timeout: float = 120.0, name: str | None = None):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.keep, self.result_chars, self.max_turns = keep, result_chars, max_turns
        self.max_new_tokens, self.temperature, self.timeout = max_new_tokens, temperature, timeout
        self.name = name or f"vllm:{model}"

    SERVER_TIMERS = ("e2e_request_latency", "time_to_first_token", "request_prefill_time",
                     "request_decode_time", "request_queue_time")

    def server_timers(self) -> dict | None:
        """vLLM's own cumulative request timers (sum and count of seconds), from /metrics."""
        import urllib.request
        root = self.base_url.removesuffix("/v1")
        try:
            with urllib.request.urlopen(f"{root}/metrics", timeout=10) as r:
                text = r.read().decode()
        except OSError:
            return None
        out = {}
        for line in text.splitlines():
            for t in self.SERVER_TIMERS:
                for part in ("sum", "count"):
                    if line.startswith(f"vllm:{t}_seconds_{part}{{"):
                        out[(t, part)] = out.get((t, part), 0.0) + float(line.rsplit(" ", 1)[1])
        return out

    def complete(self, system: str, user: str) -> str:
        import json as _json
        import urllib.request
        body = {"model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "max_tokens": self.max_new_tokens, "temperature": self.temperature,
                # As in training and its evaluation (vLLM SamplingParams with no top_k/top_p):
                # set explicitly, so a server applying the model's generation_config defaults
                # (Qwen3: top_k 20, top_p 0.95) cannot change the sampling.
                "top_p": 1.0, "top_k": -1, "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=_json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = _json.load(r)
                self.last_usage = data.get("usage") or {}
                return data["choices"][0]["message"]["content"] or ""
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))

    def server_info(self) -> dict:
        """Which server instance answers (vLLM reports when it loaded each model)."""
        import json as _json
        import urllib.request
        import re
        try:
            with urllib.request.urlopen(f"{self.base_url}/models", timeout=10) as r:
                ms = _json.load(r)["data"]
            m = next((x for x in ms if x["id"] == self.model), ms[0])
            info = {"model": m["id"], "root": m.get("root")}
            # Which server process, on which card: the process start time, and the KV-cache
            # size, which depends on the GPU's memory (40 GB and 80 GB A100s differ).
            with urllib.request.urlopen(f"{self.base_url.removesuffix('/v1')}/metrics",
                                        timeout=10) as r:
                text = r.read().decode()
            for key, pat in (("process_start", r"^process_start_time_seconds (\S+)"),
                             ("num_gpu_blocks", r'^vllm:cache_config_info\{.*num_gpu_blocks="(\d+)"'),
                             ("gpu_memory_utilization",
                              r'^vllm:cache_config_info\{.*gpu_memory_utilization="([^"]+)"')):
                hit = re.search(pat, text, re.M)
                info[key] = hit.group(1) if hit else None
            return info
        except (OSError, KeyError, IndexError, ValueError) as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def session(self, system: str, briefing: str, env=None, handoff: str | None = None,
                services=None, **_) -> "VLLMSession":
        services = services or (env.names if env is not None else [])
        self.last = VLLMSession(self, system, briefing, services, handoff)
        return self.last


class VLLMSession(TextSession):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.turns: list[dict] = []

    def prompt(self) -> str:
        c = self.client
        return P.turn_prompt(self.briefing, self.history, len(self.history) + 1, c.max_turns,
                             c.keep, self.handoff, limit=c.result_chars)

    def _ask(self) -> Reply:
        prompt = self.prompt()
        before = self.client.server_timers()
        t0 = time.perf_counter()
        text = self.client.complete(self.system, prompt)
        seconds = time.perf_counter() - t0
        after = self.client.server_timers()
        server = None
        # The server's own seconds for this request: valid only if exactly one request
        # finished between the two reads (another client could share the server).
        if before and after and after.get(("e2e_request_latency", "count"), 0) - \
                before.get(("e2e_request_latency", "count"), 0) == 1:
            server = {t: round(after.get((t, "sum"), 0) - before.get((t, "sum"), 0), 4)
                      for t in self.client.SERVER_TIMERS}
        u = getattr(self.client, "last_usage", None) or {}
        tin = u.get("prompt_tokens", (len(self.system) + len(prompt)) // 4)
        tout = u.get("completion_tokens", len(text) // 4)
        # Per turn, for comparing time per decision across tiers (wall seconds include the
        # network round trip from this machine to the server).
        self.turns.append({"prompt_tokens": tin, "completion_tokens": tout,
                           "laptop_wall_seconds": round(seconds, 4), "exact_tokens": bool(u),
                           "server_seconds": server})
        self.prompts.append(prompt)
        self.replies.append(text)
        call = P.parse_tool_call(text, self.services)
        self.k += 1
        rep = Reply(text=text, input_tokens=tin, output_tokens=tout, seconds=seconds)
        if call is None:
            # As in training (llm/grpo.py rollout): a reply that does not parse is counted
            # as invalid and executed as "wait", so the incident goes on and the call shows
            # up in the history.
            rep.invalid = True
            call = ("wait", {})
        rep.calls = [Call(f"call_{self.k}", call[0], call[1])]
        return rep


def make_client(spec: str, project_id: str | None = None, allow_paid: bool = False, **kw):
    """`scripted` (free), `claude:<model>[@api]`, `gemini:<model>`, or
    `vllm:<model>@<base url>` (our own server, free; default url localhost:8000/v1)."""
    kind, _, arg = spec.partition(":")
    if kind == "scripted":
        from simulation.policies import ScriptedSRE
        return PolicyClient(ScriptedSRE, name="scripted")
    if kind == "claude":
        model, _, backend = (arg or "claude-opus-5-5").partition("@")
        return ClaudeClient(model, backend or "vertex", project_id, allow_paid=allow_paid, **kw)
    if kind == "gemini":
        if not arg:
            raise ValueError("gemini:<model> needs a model name")
        return GeminiClient(arg, project_id, allow_paid=allow_paid, **kw)
    if kind == "vllm":
        model, _, url = arg.partition("@")
        if not model:
            raise ValueError("vllm:<model>@<base url> needs a model name")
        return VLLMClient(model, url or "http://localhost:8000/v1", **kw)
    raise ValueError(f"unknown client {spec}")
