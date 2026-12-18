"""Run triage agents on real injected faults: the sim-to-real test.

For each (fault, service) in the plan and each agent:
1. wait until the app is healthy, and note every Deployment's replica count;
2. inject the fault and wait for the page (the first alert);
3. let the agent work the incident through the same tools it used in the
   simulator (writes allowed), one action every `pace` seconds;
4. judge the outcome from live signals: resolved only if the agent resolved
   it and the app then stays healthy for `verify_steps` checks;
5. undo the fault and anything the agent scaled, and wait for recovery.

Agents: `scripted`, `ppo:<checkpoint>`, or an LLM client spec such as
`gemini:gemini-4-neon` (paid: needs --allow_paid).

    python3 -m realcluster.evaluate_real --agents scripted ppo:runs/ppo-gpu/best.pt \\
        --namespace boutique --out results_real/eval.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from simulation import tools as T
from simulation.env import EnvConfig

from .backend import KubernetesBackend
from .clients import Kubectl
from .faults import HOTEL_AUTH, Injector
from .record import default_plan, load_capacity
from .runner import BAD_ALERTS, BackendEnv, Shield, run_policy


HARD = ("TargetDown", "HighErrorRate", "PodCrashLooping")


def healthy(backend) -> bool:
    """Hard signals only, for waiting between experiments (latency alerts on low-traffic
    services are noisy)."""
    try:
        alerts = backend.list_alerts()["alerts"]
    except Exception:                                  # a monitoring hiccup: not healthy yet
        return False
    return not any(a["alert"] in HARD for a in alerts)


def wait_healthy(backend, timeout_s=600, log=print) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if healthy(backend):
            return True
        time.sleep(30)
    log("warning: app did not become healthy")
    return False


def make_agent(spec: str, project: str | None, allow_paid: bool):
    if spec == "scripted":
        from simulation.policies import ScriptedSRE
        return ("policy", ScriptedSRE())
    if spec.startswith("tier:"):              # tier:<ppo spec>|<llm spec>: PPO first, then the LLM
        first, _, second = spec[5:].partition("|")
        _, policy = make_agent(first, project, allow_paid)
        _, client = make_agent(second, project, allow_paid)
        return ("tier", (policy, "verify" in first.split("+")[1:], client))
    if spec.startswith("ppo:"):
        from training.ppo import load_policy
        path, *flags = spec[4:].split("+")
        policy, _ = load_policy(path, "cpu")
        if "verify" in flags:                     # +shield+verify: also verify before closing
            return ("verified", policy)
        return ("shielded" if "shield" in flags else "policy", policy)
    from llm.clients import make_client
    return ("llm", make_client(spec, project, allow_paid))


def golden_deployments(k: Kubectl, services) -> dict:
    """Every Deployment's spec as it is now (call once, while the app is healthy)."""
    out = {}
    for svc in services:
        dep = k.deployment(svc)
        out[svc] = json.dumps({"apiVersion": "apps/v1", "kind": "Deployment",
                               "metadata": {"name": svc, "namespace": k.ns},
                               "spec": {key: dep["spec"][key] for key in
                                        ("replicas", "selector", "strategy", "template")
                                        if key in dep["spec"]}})
    return out


def restore(k: Kubectl, golden: dict):
    """Put every Deployment back to its saved spec (no-op where nothing changed)."""
    for svc, manifest in golden.items():
        want = json.loads(manifest)["spec"]
        have = k.deployment(svc)["spec"]
        if have.get("template") != want["template"] or have.get("replicas") != want["replicas"] \
                or have.get("strategy") != want.get("strategy"):
            k.run("replace", "-f", "-", stdin=manifest)


def run_one(backend, injector, k: Kubectl, topology, fault, target, agent_spec, agent,
            max_steps, pace, golden=None, log=print) -> dict:
    replicas = {svc: k.deployment(svc)["spec"].get("replicas", 1) for svc in backend.services()}
    if golden:
        restore(k, golden)
    if not wait_healthy(backend, log=log):
        # Never inject into an app that is already broken: the episode would measure the
        # leftover breakage, not the agent. Recorded as skipped (not paged), so --resume
        # runs it again once the copy is repaired.
        return {"fault": fault, "target": target, "agent": agent_spec, "paged": False,
                "skipped": "app not healthy before injection",
                "alerts_before": [(a["service"], a["alert"])
                                  for a in backend.list_alerts().get("alerts", [])]}
    before = backend.revisions()               # after the previous restore: its rollout is not news
    t_inject = time.time()
    backend.changes_since = t_inject - 5      # earlier experiments' changes are not this incident's
    injector.inject(fault, target)
    page = None
    try:
        # The page: the first alert, up to 10 minutes. A memory leak can take more than 5
        # minutes to show (its sidecar fills its limit slowly at 50m CPU, and with the median
        # latency baseline the rollout's brief latency bump no longer pages by itself).
        for _ in range(20):
            alerts = backend.list_alerts()
            if alerts["alerts"]:
                page = alerts
                break
            time.sleep(30)
        if page is None:
            return {"fault": fault, "target": target, "agent": agent_spec, "paged": False}
        backend.page_alerts, backend.agent_changes = page, []
        backend.mark_injected_deploys(before, t_inject)
        backend.pace = pace
        env = BackendEnv(backend, topology, max_steps=max_steps, verify_steps=3,
                         encode_max_steps=EnvConfig().max_steps)
        t0 = time.time()
        kind, obj = agent
        try:
            if kind == "policy":
                res = run_policy(env, obj)
            elif kind == "tier":
                from .runner import Shield, handoff_to_llm
                policy, verify, client = obj
                res = run_policy(env, policy, Shield(max_repeats=2, verify_close=verify),
                                 stop_on_escalate=True)
                res["tier1_steps"] = env.t
                res["tier1_actions"] = list(res["actions"])
                res.pop("observations", None)
                if res.pop("stopped_to_escalate") and not env.done:
                    tr, seeded = handoff_to_llm(env, client)
                    res.update({"handed_off": True, "seeded_calls": seeded,
                                "resolved": env.resolved,
                                "escalated": env.escalated or tr.gave_up,
                                "steps": env.t, "actions": [n for n, _ in env.history],
                                "results": [r for _, r in env.history],
                                "llm_input_tokens": tr.input_tokens,
                                "llm_output_tokens": tr.output_tokens,
                                "llm_model_seconds": round(tr.seconds, 3),
                                "llm_invalid": tr.invalid, "llm_turns": tr.turns})
                    if hasattr(client, "server_info"):
                        res["llm_server"] = client.server_info()
                    if getattr(client, "last", None) is not None:
                        res["llm_replies"] = list(client.last.replies)
                        res["llm_turn_stats"] = list(getattr(client.last, "turns", []))
                else:
                    res["handed_off"] = False
                res["resolved_by"] = ("llm" if res.get("handed_off") else "ppo") \
                    if res["resolved"] else None
            elif kind in ("shielded", "verified"):
                from .runner import Shield
                res = run_policy(env, obj, Shield(max_repeats=2, verify_close=kind == "verified"))
            else:
                res = None
        except Exception as e:                    # record the failure, keep evaluating
            res = {"resolved": False, "escalated": False, "steps": env.t,
                   "actions": [n for n, _ in env.history], "agent_error": f"{type(e).__name__}: {e}"}
        if res is not None:
            pass
        else:
            from llm.agent import run_agent
            server = obj.server_info() if hasattr(obj, "server_info") else None
            try:
                tr = run_agent(env, obj, max_turns=getattr(obj, "max_turns", 60))
                res = {"resolved": env.resolved, "escalated": env.escalated or tr.gave_up,
                       "steps": env.t, "actions": [n for n, _ in env.history],
                       "results": [r for _, r in env.history],
                       "llm_tokens": tr.input_tokens + tr.output_tokens,
                       "llm_invalid": tr.invalid, "llm_turns": tr.turns}
                res["llm_input_tokens"], res["llm_output_tokens"] = tr.input_tokens, tr.output_tokens
                res["llm_model_seconds"] = round(tr.seconds, 3)
                if server is not None:
                    res["llm_server"] = server
                if getattr(obj, "last", None) is not None:
                    res["llm_replies"] = list(obj.last.replies)
                    res["llm_turn_stats"] = list(getattr(obj.last, "turns", []))
            except Exception as e:                # record the failure, keep evaluating
                res = {"resolved": False, "escalated": False, "steps": env.t,
                       "actions": [n for n, _ in env.history],
                       "agent_error": f"{type(e).__name__}: {e}"}
        backend.pace = 0.0
        # Was the app actually fine when the agent stopped? Separates a needed escalation
        # (or timeout) from one made after the problem had already gone away.
        env.verify_steps = 1
        res["healthy_at_end"] = env._verify_healthy()
        writes = [a for a in res["actions"] if a.split(" ")[0] in T.WRITE_TOOLS]
        res["injected_deploys"] = sorted(backend.injected_deploys or {})
        res["writes_accepted"] = [a for a, r in zip(res["actions"], res.get("results") or [])
                                  if a.split(" ")[0] in T.WRITE_TOOLS
                                  and (r or {}).get("status") == "accepted"]
        return {"fault": fault, "target": target, "agent": agent_spec, "paged": True,
                "page": [(a["service"], a["alert"]) for a in page["alerts"]],
                "seconds_to_page": round(t0 - t_inject, 1), "agent_seconds": round(time.time() - t0, 1),
                **res, "writes": writes,
                "writes_on_target": sum(w.endswith(" " + target) for w in writes)}
    finally:
        backend.pace = 0.0
        backend.changes_since = None
        backend.injected_deploys = None
        try:
            injector.clear()
        finally:
            if golden:                           # undo whatever the agent changed
                restore(k, golden)
            else:
                for svc, r in replicas.items():
                    if k.deployment(svc)["spec"].get("replicas", 1) != r:
                        k.run("scale", f"deployment/{svc}", f"--replicas={r}")
            wait_healthy(backend, log=log)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents", nargs="+", default=["scripted"])
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--namespace", default="boutique")
    p.add_argument("--prometheus", default="http://localhost:9090")
    p.add_argument("--plan", nargs="*")
    p.add_argument("--max_steps", type=int, default=30)
    p.add_argument("--pace", type=float, default=30.0, help="seconds per agent action")
    p.add_argument("--project")
    p.add_argument("--allow_paid", action="store_true")
    p.add_argument("--load_capacity", type=Path,
                   help="JSON {service: requests/s per replica} for cpu_saturation "
                        "(from validate_faults --calibrate_load)")
    p.add_argument("--pause_file", type=Path, default=None,
                   help="while this file exists, finish the episode in flight and inject nothing new")
    p.add_argument("--resume", action="store_true",
                   help="skip (fault, target, agent) episodes already in OUT")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    plan = [tuple(x.split(":")) for x in a.plan] if a.plan else \
        default_plan(a.topology, matched_only=True)
    k = Kubectl(a.namespace)
    backend = KubernetesBackend(a.topology, a.namespace, a.prometheus, kubectl=k, allow_writes=True)
    injector = Injector(k, HOTEL_AUTH if a.topology == "hotel_reservation" else None,
                        load_qps_per_replica=load_capacity(a.load_capacity))
    wait_healthy(backend)
    backend.snapshot()
    backend.capture_baseline()
    golden = golden_deployments(k, backend.services())
    agents = {spec: make_agent(spec, a.project, a.allow_paid) for spec in a.agents}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.resume and a.out.exists():          # episodes already in OUT are not run again
        for line in a.out.read_text().splitlines():
            r = json.loads(line)
            if r.get("paged") and "agent_error" not in r:
                done.add((r["fault"], r["target"], r["agent"]))
    with open(a.out, "a") as f:
        for fault, target in plan:
            for spec, agent in agents.items():
                if (fault, target, spec) in done:
                    print(f"{fault} on {target}: {spec} (done before)", flush=True)
                    continue
                kind, obj = agent
                if a.pause_file and a.pause_file.exists():   # hold between episodes on request
                    print(f"holding: {a.pause_file} present", flush=True)
                    while a.pause_file.exists():
                        time.sleep(10)
                    print("resumed", flush=True)
                srv = obj[2] if kind == "tier" else obj
                if hasattr(srv, "server_info"):     # a model server: never inject while it is down
                    waited = 0
                    while "error" in srv.server_info():
                        if waited == 0:
                            print(f"model server for {spec} not answering; waiting", flush=True)
                        time.sleep(30)
                        waited += 30
                    if waited:
                        print(f"model server back after {waited} s", flush=True)
                print(f"{fault} on {target}: {spec}", flush=True)
                row = run_one(backend, injector, k, a.topology, fault, target, spec, agent,
                              a.max_steps, a.pace, golden)
                print(json.dumps({k: v for k, v in row.items()
                                  if k not in ("observations", "results")}), flush=True)
                f.write(json.dumps(row) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
