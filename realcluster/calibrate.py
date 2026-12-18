"""Fit the simulator to recordings, and measure how faithful it is.

    python3 -m realcluster.calibrate fit rec/real.jsonl --topology online_boutique --out calib.json
    python3 -m realcluster.calibrate compare rec/sim.jsonl rec/real.jsonl --out fidelity.json

fit: from the healthy phase, the normal latency, traffic and resource use of
each service, how much readings jitter, and how often queries return nothing.
These become narrower `Variation` ranges for training.

compare: for every (fault, service) recorded in both files, a signature of
what the fault looks like through the tools (status of the broken service,
whether its own metrics show it, what its callers' traces and logs say, which
alerts fire, how the entry is hurt, whether the change log points at it), and
how often the simulator's signature agrees with the real one. A faithful
simulator gives the same evidence an SRE (or a policy) would act on.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from simulation.jsonenc import classify_line
from simulation import model as M
from simulation.topologies import TOPOLOGIES


def load(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _log_sd(xs):
    xs = [x for x in xs if x and x > 0]
    if len(xs) < 3:
        return None
    med = st.median(xs)
    return st.pstdev([math.log(x / med) for x in xs])


def fit(rows: list[dict], topology: str) -> dict:
    topo = TOPOLOGIES[topology]
    healthy = [r for r in rows if r["phase"] == "healthy"]
    lat, rps, cpu, mem = (defaultdict(list) for _ in range(4))
    missing, total = 0, 0
    for r in healthy:
        res, svc = r["result"], r["service"]
        if r["tool"] == "get_service_health":
            total += 1
            if res.get("status") == "no data":
                missing += 1
                continue
            if res.get("p99_latency_ms") is not None:   # stores report no latency
                lat[svc].append(res["p99_latency_ms"])
            if res.get("request_rate_rps") is not None:
                rps[svc].append(res["request_rate_rps"])
        elif r["tool"] == "get_metrics":
            cpu[svc] += [v / 100 for v in res["cpu_utilization_pct"] if v is not None]
            mem[svc] += [v / 100 for v in res["memory_utilization_pct"] if v is not None]
    per = {}
    for svc in topo.nodes:
        per[svc] = {"p99_ms": st.median(lat[svc]) if lat[svc] else None,
                    "rps": st.median(rps[svc]) if rps[svc] else None,
                    "cpu": st.median(cpu[svc]) if cpu[svc] else None,
                    "mem": st.median(mem[svc]) if mem[svc] else None,
                    "jitter_lat": _log_sd(lat[svc]), "jitter_rps": _log_sd(rps[svc])}
    span = lambda xs, lo=0.0: (round(min(xs), 4), round(max(xs), 4)) if xs else None
    svcs = [s for s in topo.nodes if topo.kinds[s] == "service"]
    stores = [s for s in topo.nodes if topo.kinds[s] == "store"]
    entry = per[topo.entry]["rps"]
    jit = [v for p in per.values() for v in (p["jitter_lat"], p["jitter_rps"]) if v]
    suggested = {
        "service_latency_ms": span([per[s]["p99_ms"] for s in svcs if per[s]["p99_ms"]]),
        "store_latency_ms": span([per[s]["p99_ms"] for s in stores if per[s]["p99_ms"]]),
        "entry_rps": (round(entry * 0.7, 2), round(entry * 1.3, 2)) if entry else None,
        "rps_share": span([per[s]["rps"] / entry for s in topo.nodes
                           if s != topo.entry and entry and per[s]["rps"]]),
        "cpu": span([per[s]["cpu"] for s in topo.nodes if per[s]["cpu"] is not None]),
        "mem": span([per[s]["mem"] for s in topo.nodes if per[s]["mem"] is not None]),
        "sigma": (round(min(jit), 4), round(max(jit), 4)) if jit else None,
        "p_missing": (0.0, round(missing / max(total, 1), 4)),
    }
    return {"topology": topology, "healthy_samples": len(healthy), "per_service": per,
            "variation": {k: v for k, v in suggested.items() if v is not None},
            "note": "p99 here includes time spent in callees; the simulator's service latency "
                    "is a service's own time, so the latency range is an upper bound."}


def signatures(rows: list[dict], topology: str) -> dict:
    """(fault, target) -> signature dict, from the fault phase."""
    topo = TOPOLOGIES[topology]
    by = defaultdict(list)
    for r in rows:
        if r["phase"] == "fault":
            by[(r["fault"], r["target"])].append(r)
    out = {}
    for (fault, target), rs in by.items():
        ti = topo.index(target)
        callers = [topo.nodes[i] for i in topo.callers(ti)]
        status, alerts, call_logs, own_logs = Counter(), Counter(), Counter(), Counter()
        entry_err, entry_lat, gap, caller_err, health_down, traffic_drop = [], [], [], [], [], []
        change = False
        steps = len({r["t"] for r in rs})
        for r in rs:
            res, svc, tool = r["result"], r["service"], r["tool"]
            if tool == "get_pod_status" and svc == target:
                for p in res["pods"]:
                    status[p["status"]] += 1
                    if p["last_termination"] != "none":
                        status["terminated:" + p["last_termination"]] += 1
            elif tool == "list_alerts":
                for a in res["alerts"]:
                    alerts[(a["alert"], "target" if a["service"] == target else
                            "caller" if a["service"] in callers else "other")] += 1
            elif tool == "get_service_health":
                if svc == topo.entry and "error_rate" in res:
                    entry_err.append(res["error_rate"])
                    n = res["normal"]["p99_latency_ms"]
                    if n and res["p99_latency_ms"]:
                        entry_lat.append(res["p99_latency_ms"] / n)
                if svc == target:
                    health_down.append(res.get("reason") == "scrape target down")
                    if "request_rate_rps" in res and res["normal"]["request_rate_rps"]:
                        traffic_drop.append(res["request_rate_rps"] <
                                            M.TRAFFIC_ALERT * res["normal"]["request_rate_rps"])
            elif tool == "get_traces" and svc in callers and "calls" in res:
                for c in res["calls"]:
                    if c["to"] == target:
                        caller_err.append(c["error_rate"])
                        if c["callee_server_p99_ms"] and c["p99_latency_ms"]:
                            gap.append(c["p99_latency_ms"] / c["callee_server_p99_ms"])
            elif tool == "get_logs" and "lines" in res:
                callees = [topo.nodes[j] for j in topo.callees(topo.index(svc))]
                for line in res["lines"]:
                    cls = classify_line(line, callees)
                    if cls and cls[0] == "call" and cls[1] == target:
                        call_logs[M.LOG_CALL[cls[2]]] += 1
                    elif cls and cls[0] == "own" and svc == target:
                        own_logs[M.LOG_OWN[cls[1]]] += 1
            elif tool == "get_recent_changes":
                change |= any(c["service"] == target and c["by"] != "you" for c in res["changes"])
        mean = lambda xs: st.mean(xs) if xs else None
        out[f"{fault}:{target}"] = {
            "steps": steps,
            "status": status.most_common(1)[0][0] if status else None,
            "terminated": sorted(k for k in status if k.startswith("terminated:")),
            "target_down": mean([float(x) for x in health_down]),
            "target_traffic_drop": mean([float(x) for x in traffic_drop]),
            "caller_error_rate": mean(caller_err),
            "trace_gap": mean(gap),
            "caller_log": call_logs.most_common(1)[0][0] if call_logs else None,
            "own_log": own_logs.most_common(1)[0][0] if own_logs else None,
            "alerts": sorted({f"{a}@{w}" for (a, w), c in alerts.items() if c >= max(1, steps // 3)}),
            "entry_error_rate": mean(entry_err),
            "entry_latency_ratio": mean(entry_lat),
            "change_points_at_target": change,
        }
    return out


def compare(sim_rows, real_rows, topology) -> dict:
    s, r = signatures(sim_rows, topology), signatures(real_rows, topology)
    keys = sorted(set(s) & set(r))
    checks = defaultdict(list)
    detail = {}
    for k in keys:
        a, b = s[k], r[k]
        row = {}
        for f in ("status", "caller_log", "own_log", "change_points_at_target"):
            row[f] = (a[f], b[f], a[f] == b[f])
            checks[f].append(a[f] == b[f])
        for f in ("target_down", "target_traffic_drop"):
            if a[f] is not None and b[f] is not None:
                ok = (a[f] > 0.5) == (b[f] > 0.5)
                row[f] = (a[f], b[f], ok)
                checks[f].append(ok)
        for f, thr in (("caller_error_rate", 0.05), ("entry_error_rate", 0.05),
                       ("trace_gap", 3.0), ("entry_latency_ratio", 3.0)):
            if a[f] is not None and b[f] is not None:
                ok = (a[f] > thr) == (b[f] > thr)
                row[f] = (a[f], b[f], ok)
                checks[f].append(ok)
        sa, sb = set(a["alerts"]), set(b["alerts"])
        jac = len(sa & sb) / len(sa | sb) if sa | sb else 1.0
        row["alerts_jaccard"] = jac
        checks["alerts_jaccard"].append(jac)
        detail[k] = row
    summary = {f: round(sum(map(float, v)) / len(v), 3) for f, v in checks.items() if v}
    overall = st.mean(summary.values()) if summary else None
    return {"pairs": len(keys), "agreement": summary, "overall": overall,
            "only_in_sim": sorted(set(s) - set(r)), "only_in_real": sorted(set(r) - set(s)),
            "detail": detail}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("recording", type=Path)
    f.add_argument("--topology", default="online_boutique")
    f.add_argument("--out", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("sim", type=Path)
    c.add_argument("real", type=Path)
    c.add_argument("--topology", default="online_boutique")
    c.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "fit":
        res = fit(load(a.recording), a.topology)
    else:
        res = compare(load(a.sim), load(a.real), a.topology)
    text = json.dumps(res, indent=2, default=str)
    print(text if a.cmd == "fit" else json.dumps({k: res[k] for k in ("pairs", "agreement", "overall")},
                                                 indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)


if __name__ == "__main__":
    main()
