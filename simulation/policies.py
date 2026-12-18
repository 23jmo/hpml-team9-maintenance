"""Hand-written baseline policies. They use only what the agent can observe."""
from __future__ import annotations

from .reference import IncidentEnv

HIGH = 2


class ScriptedTriage:
    """Follow symptoms from the frontend down to the root cause, then act.

    At each node, inspect metrics of the node and its callees. If a callee is
    unhealthy, move to it; if none is, the current node is the root cause.
    Diagnose it (status, metrics, config, network) and apply the matching fix,
    or escalate if no tool fixes it. After every write, wait one step.
    """

    def act(self, env: IncidentEnv) -> int:
        if any(env.recent_write):
            return env.WAIT
        located = self._locate(env)
        if located[0] == "inspect":
            return env.action_id("inspect_metrics", located[1])
        return self._treat(env, located[1])

    @staticmethod
    def _sick(env: IncidentEnv, i: int) -> bool:
        m = env.known_metrics[i]
        return m[3] == HIGH or m[4] == HIGH or env.known_status[i] == HIGH

    def _locate(self, env: IncidentEnv):
        i = env.topo.index(env.topo.entry)
        for _ in range(env.n):
            if env.known_metrics[i][0] == 0:
                return ("inspect", i)
            callees = env._callees[i]
            for j in callees:
                if env.known_metrics[j][0] == 0:
                    return ("inspect", j)
            sick = [j for j in callees if self._sick(env, j)]
            if not sick:
                return ("root", i)
            i = sick[0]
        return ("root", i)

    def _treat(self, env: IncidentEnv, i: int) -> int:
        m = env.known_metrics[i]
        if env.known_status[i] == 0:
            return env.action_id("inspect_status", i)
        if env.known_status[i] == HIGH:
            return env.action_id("restart", i)
        if HIGH in m[:3]:
            return env.action_id("scale_up", i)
        if env.known_config[i] == 0:
            return env.action_id("inspect_config", i)
        if env.known_config[i] == HIGH:
            return env.action_id("restore_config", i)
        if env.known_network[i] == 0:
            return env.action_id("inspect_network", i)
        return env.ESCALATE      # network fault, or nothing the toolkit explains


def run_episode(env: IncidentEnv, policy) -> dict:
    total = 0.0
    while not env.done:
        _, r, _, info = env.step(policy.act(env))
        total += r
    return {"return": total, "steps": env.t, "success": env.resolved,
            "escalated": env.escalated}
