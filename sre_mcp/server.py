"""MCP server exposing the SRE tool catalog over a backend.

Backends implement three methods:
- services() -> list of service names
- briefing() -> the page and service graph, as text
- call(tool, service=None, summary=None) -> JSON-able result

`SimBackend` runs one simulated incident; `realcluster.backend.KubernetesBackend`
answers the same tools from a real cluster. An MCP-capable agent (Claude,
Gemini, or anything else) cannot tell which one it is talking to, which is
what makes simulator-trained behavior testable on the real system.

    python3 -m sre_mcp.server --backend sim --topology online_boutique --seed 3
    python3 -m sre_mcp.server --backend k8s --namespace boutique --topology online_boutique
"""
from __future__ import annotations

import argparse
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from simulation import tools as T
from simulation.env import IncidentEnv, make_env
from simulation.topologies import TOPOLOGIES


class SimBackend:
    """One simulated incident. `new_incident` starts another."""

    def __init__(self, topology: str = "online_boutique", split: str = "test", seed: int = 0):
        self.topology, self.split = topology, split
        self.new_incident(seed)

    def new_incident(self, seed: int) -> str:
        self.env: IncidentEnv = make_env(TOPOLOGIES[self.topology], self.split, seed)
        return self.briefing()

    def services(self) -> list[str]:
        return list(self.env.names)

    def briefing(self) -> str:
        return self.env.briefing()

    def page(self) -> dict:
        """The alerts that paged the on-call (free: no time passes)."""
        return self.env.page

    def call(self, tool: str, service: str | None = None, summary: str | None = None) -> dict:
        if self.env.done:
            return {"error": "the incident is closed", "resolved": self.env.resolved}
        result, reward, done, info = self.env.call(tool, service, summary)
        return result


def build_server(backend, name: str = "sre-tools") -> MCPServer:
    services = backend.services()
    Service = Literal[tuple(services)]                      # becomes a JSON Schema enum
    server = MCPServer(name, instructions=(
        "Tools of an on-call SRE for one microservice application. Read the "
        "`incident://briefing` resource first: it has the page and the service graph."))

    for name_, desc, ro in T.PER_SERVICE:
        def make(tool):
            def fn(service):
                return backend.call(tool, service=service)
            fn.__name__ = tool
            # Real objects, not strings: the schema needs the enum of service names.
            fn.__annotations__ = {"service": Service, "return": dict}
            return fn
        server.add_tool(make(name_), name=name_, description=desc,
                        annotations=ToolAnnotations(read_only_hint=ro, destructive_hint=not ro))
    for name_, desc, ro in T.GLOBAL:
        if name_ == "escalate":
            def fn(summary=""):
                return backend.call("escalate", summary=summary)
            fn.__annotations__ = {"summary": str, "return": dict}
        else:
            def make_g(tool):
                def g():
                    return backend.call(tool)
                g.__name__ = tool
                g.__annotations__ = {"return": dict}
                return g
            fn = make_g(name_)
        server.add_tool(fn, name=name_, description=desc,
                        annotations=ToolAnnotations(read_only_hint=ro, destructive_hint=not ro))

    def briefing():
        """The page that started the incident and the service graph."""
        return backend.briefing()
    briefing.__annotations__ = {"return": str}
    server.resource("incident://briefing")(briefing)

    return server


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=("sim", "k8s"), default="sim")
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--split", default="test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--namespace", default="default")
    p.add_argument("--prometheus", default="http://localhost:9090")
    p.add_argument("--jaeger", default="http://localhost:16686")
    p.add_argument("--allow_writes", action="store_true",
                   help="k8s backend: let write tools change the cluster")
    p.add_argument("--transport", default="stdio", choices=("stdio", "streamable-http"))
    a = p.parse_args(argv)
    if a.backend == "sim":
        backend = SimBackend(a.topology, a.split, a.seed)
    else:
        from realcluster.backend import KubernetesBackend
        backend = KubernetesBackend(a.topology, a.namespace, a.prometheus, a.jaeger,
                                    allow_writes=a.allow_writes)
    build_server(backend).run(a.transport)


if __name__ == "__main__":
    main()
