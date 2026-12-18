"""The agent's tools, as an SRE team would expose them through MCP servers.

One catalog serves every backend: the reference simulator, the vectorized
simulator (as action ids), and the real-cluster backend (realcluster/). Each
tool has a name, a description, a JSON Schema for its arguments and a
read-only flag, which is exactly what an MCP `tools/list` response carries.

Action ids for RL: per-service tools first (tool index * n + node index), then
the global tools.
"""
from __future__ import annotations

from . import model as M

SERVICE_ARG = {"type": "object",
               "properties": {"service": {"type": "string", "description": "Service name"}},
               "required": ["service"], "additionalProperties": False}
NO_ARGS = {"type": "object", "properties": {}, "additionalProperties": False}

# name, description, read_only
PER_SERVICE = (
    ("get_service_health",
     "Request rate, error rate and p99 latency of a service over the last minute "
     "(server side), with its normal values for comparison.", True),
    ("get_metrics",
     "CPU, memory and I/O utilization of a service's pods, one sample every 30 s "
     "for the last 3 minutes.", True),
    ("get_pod_status",
     "Kubernetes status of a service's pods: phase, readiness, restart counts and "
     "the reason the last container terminated.", True),
    ("get_logs",
     "Recent log lines from a service, including errors it got calling other services.", True),
    ("get_traces",
     "For each service this one calls: error rate and p99 latency seen by the caller, "
     "and the callee's own server-side p99, from distributed traces.", True),
    ("restart",
     "Rolling restart of a service's pods (kubectl rollout restart). With one replica "
     "the service is down until the new pod is ready.", False),
    ("scale",
     "Add one replica to a service (kubectl scale).", False),
    ("rollback",
     "Roll a service back to its previous image (kubectl rollout undo).", False),
    ("revert_config",
     "Re-apply a service's last known good configuration and credentials.", False),
)
GLOBAL = (
    ("list_alerts", "Alerts currently firing, with the service and value.", True),
    ("get_recent_changes",
     "Deploys, config changes and operations in the last 60 minutes, newest first.", True),
    ("wait", "Do nothing for 30 seconds, e.g. while a change rolls out.", True),
    ("escalate",
     "Hand the incident to the escalation tier (a stronger agent or a human) with a "
     "short summary. Ends your work on the incident.", False),
    ("resolve_incident",
     "Declare the incident resolved. Only do this when everything is healthy again.", False),
)
SERVICE_TOOLS = tuple(t[0] for t in PER_SERVICE)
GLOBAL_TOOLS = tuple(t[0] for t in GLOBAL)
ALL_TOOLS = SERVICE_TOOLS + GLOBAL_TOOLS
READ_ONLY = {name for name, _, ro in PER_SERVICE + GLOBAL if ro}
WRITE_TOOLS = ("restart", "scale", "rollback", "revert_config")
READ_SERVICE_TOOLS = SERVICE_TOOLS[:5]
N_SERVICE_TOOLS, N_GLOBAL = len(SERVICE_TOOLS), len(GLOBAL_TOOLS)
T_HEALTH, T_METRICS, T_STATUS, T_LOGS, T_TRACES, T_RESTART, T_SCALE, T_ROLLBACK, T_REVERT = \
    range(N_SERVICE_TOOLS)
G_ALERTS, G_CHANGES, G_WAIT, G_ESCALATE, G_RESOLVE = range(N_GLOBAL)


def n_actions(n: int) -> int:
    return N_SERVICE_TOOLS * n + N_GLOBAL


def action_id(n: int, tool: str, node: int | None = None) -> int:
    if tool in SERVICE_TOOLS:
        if node is None:
            raise ValueError(f"{tool} needs a service")
        return SERVICE_TOOLS.index(tool) * n + node
    return N_SERVICE_TOOLS * n + GLOBAL_TOOLS.index(tool)


def decode_action(n: int, a: int) -> tuple[str, int | None]:
    if not 0 <= a < n_actions(n):
        raise ValueError(f"invalid action {a}")
    if a < N_SERVICE_TOOLS * n:
        k, i = divmod(a, n)
        return SERVICE_TOOLS[k], i
    return GLOBAL_TOOLS[a - N_SERVICE_TOOLS * n], None


def mcp_tool_list(services: list[str] | None = None) -> list[dict]:
    """Tool definitions in MCP `tools/list` form (name, description, inputSchema)."""
    out = []
    for name, desc, ro in PER_SERVICE:
        schema = {**SERVICE_ARG, "properties": {"service": {**SERVICE_ARG["properties"]["service"]}}}
        if services:
            schema["properties"]["service"]["enum"] = list(services)
        out.append({"name": name, "description": desc, "inputSchema": schema,
                    "annotations": {"readOnlyHint": ro, "destructiveHint": not ro}})
    for name, desc, ro in GLOBAL:
        schema = NO_ARGS
        if name == "escalate":
            schema = {"type": "object",
                      "properties": {"summary": {"type": "string",
                                                 "description": "What you found and tried"}},
                      "additionalProperties": False}
        out.append({"name": name, "description": desc, "inputSchema": schema,
                    "annotations": {"readOnlyHint": ro, "destructiveHint": not ro}})
    return out


# ----- JSON rendering of readings -------------------------------------------------------

def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def _pct(x):
    return None if x is None else round(100.0 * float(x), 1)


CALL_LINES = {
    M.LC_REFUSED: "ERROR failed to call {callee}: rpc error: code = Unavailable desc = "
                  "connection refused",
    M.LC_AUTH: "ERROR query to {callee} failed: (Unauthorized) command requires authentication",
    M.LC_TIMEOUT: "ERROR call to {callee} failed: rpc error: code = DeadlineExceeded "
                  "desc = context deadline exceeded",
    M.LC_UPSTREAM: "ERROR {callee} returned an error: rpc error: code = Internal "
                   "desc = upstream request failed",
    M.LC_SLOW: "WARN call to {callee} took {ms:.0f}ms",
}
OWN_LINES = {
    M.LG_PANIC: "panic: runtime error: invalid memory address or nil pointer dereference",
    M.LG_MEMORY: "WARN heap usage above 90% of container limit; GC overhead high",
    M.LG_AUTH_REJECTED: "ERROR Authentication failed: UserNotFound or insufficient privileges "
                        "for client connection",
    M.LG_SLOW: "WARN slow request: handled in {ms:.0f}ms",
}
CHANGE_DETAIL = {
    M.CK_DEPLOY: "image {svc}:v0.10.7 -> {svc}:v0.10.8",
    M.CK_CONFIG: "ConfigMap and Service updated (selector changed)",
    M.CK_SCALE: "replicas +1",
    M.CK_RESTART: "kubectl rollout restart",
    M.CK_ROLLBACK: "kubectl rollout undo",
    M.CK_REVERT: "last known good config re-applied",
}


def render_health(svc: str, h) -> dict:
    out = {"service": svc, "window": "1m",
           "normal": {"p99_latency_ms": _r(h.base_lat, 3), "request_rate_rps": _r(h.base_rps, 2)}}
    if h.down:
        return {**out, "status": "no data", "reason": "scrape target down"}
    if h.missing:
        return {**out, "status": "no data", "reason": "query returned no samples"}
    return {**out, "error_rate": _r(h.err, 4), "p99_latency_ms": _r(h.lat, 3),
            "request_rate_rps": _r(h.rps, 2)}


def render_metrics(svc: str, series) -> dict:
    return {"service": svc, "interval_seconds": M.STEP_SECONDS,
            "cpu_utilization_pct": [_pct(v) for v in series[0]],
            "memory_utilization_pct": [_pct(v) for v in series[1]],
            "io_utilization_pct": [_pct(v) for v in series[2]]}


def render_status(svc: str, st, seed: int) -> dict:
    pods = []
    for k in range(st.replicas):
        ok = k < st.ready
        status = M.STATUS[st.code]
        if st.code == M.ST_ROLLING:
            status = "Running"
        elif ok and st.code in (M.ST_OOM,):
            status = "Running"
        pods.append({"name": f"{svc}-{(seed * 7919 + k * 104729) % 0xFFFFF:05x}-{k}",
                     "status": status, "ready": ok, "restarts": st.restarts,
                     "last_termination": M.TERMINATION[st.termination]})
    out = {"service": svc, "replicas": st.replicas, "ready": st.ready, "pods": pods}
    if st.code == M.ST_ROLLING:
        out["rollout"] = "in progress"
    return out


def render_logs(svc: str, reading, callees: list[str], counts: list[int], ms: dict) -> dict:
    unavailable, own, calls, clutter = reading
    if unavailable:
        return {"service": svc, "error": "container not running: no logs available"}
    from .observe import CLUTTER
    lines = []
    for k, on in enumerate(own):
        if on:
            lines.append(OWN_LINES[k].format(ms=ms.get("own", 0.0)))
    for p, tmpl in enumerate(calls):
        if tmpl >= 0:
            line = CALL_LINES[tmpl].format(callee=callees[p], ms=ms.get(callees[p], 0.0))
            lines.append(f"{line} (x{counts[p]})" if counts[p] > 1 else line)
    if clutter >= 0:
        lines.append(CLUTTER[clutter])
    return {"service": svc, "since": "5m", "lines": lines}


def render_traces(svc: str, reading, names: list[str]) -> dict:
    unavailable, calls = reading
    if unavailable:
        return {"service": svc, "error": "no spans in the last 5m (service receives no traffic)"}
    return {"service": svc, "calls": [
        {"to": names[j], "error_rate": _r(err, 4), "p99_latency_ms": _r(cl, 3),
         "callee_server_p99_ms": _r(sl, 3), "normal_p99_ms": _r(base, 3)}
        for j, err, cl, sl, base in calls]}


def render_alerts(alerts, names: list[str]) -> dict:
    def summary(i, a, v):
        svc = names[i]
        return {
            M.AL_DOWN: f"{svc}: all scrape targets down",
            M.AL_ERR: f"{svc}: error rate {100 * v:.1f}% > 5%",
            M.AL_LAT: f"{svc}: p99 latency {v:.0f}ms > 3x normal",
            M.AL_TRAFFIC: f"{svc}: request rate {v:.1f}/s < 30% of normal",
            M.AL_CRASH: f"{svc}: containers restarting ({int(v)} restarts)",
            M.AL_MEM: f"{svc}: memory {100 * v:.0f}% of limit",
            M.AL_CPU: f"{svc}: CPU {100 * v:.0f}% of limit",
            M.AL_IO: f"{svc}: disk I/O {100 * v:.0f}% busy",
        }[a]
    return {"alerts": [{"alert": M.ALERTS[a], "service": names[i], "value": round(float(v), 4),
                        "summary": summary(i, a, v)} for i, a, v in alerts]}


def render_changes(changes, names: list[str], replicas: list[int]) -> dict:
    rows = []
    for i, kind, ago, by in changes:
        svc = names[i]
        rows.append({"service": svc, "kind": M.CHANGE_KINDS[kind],
                     "minutes_ago": round(ago * M.STEP_SECONDS / 60, 1),
                     "by": "you" if by else ("ci-bot" if kind == M.CK_DEPLOY else "platform-team"),
                     "detail": CHANGE_DETAIL[kind].format(svc=svc)})
    return {"window": "60m", "changes": rows}
