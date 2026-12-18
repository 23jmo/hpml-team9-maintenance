"""Collect many real recordings at once, sharded across several copies of the app.

Each copy is a "target": a Kubernetes context and namespace, plus the Prometheus
URL that sees it. Targets can be app copies in one cluster, each on its own node
pool (cluster/add_copy.sh), or separate clusters (one kube context each). The
plan is every matched fault, repeated N times; the repeats rotate over target
services and load levels. Every plan item becomes one realcluster.record run
(a short healthy baseline, the fault, and recovery) on whichever target is
free. A failed item is cleaned up and retried on another target.

    python3 -m realcluster.collect --targets boutique boutique2 boutique3 boutique4 \\
        --repeats 8 --users 20 40 80 --out recordings/collect1
    python3 -m realcluster.collect ... --dry_run         # print the plan and stop
    python3 -m realcluster.collect ... --merge_only      # rebuild merged.jsonl

Target syntax: [CONTEXT/]NAMESPACE[@PROMETHEUS_URL]. Without a context, the
current kube context is used.

Output, in OUT:
    shards/KEY.jsonl     one item's recording, exactly as realcluster.record wrote it
    logs/KEY.N.log       the recorder's output for attempt N
    manifest.jsonl       one line per attempt: item, target, outcome, minutes
    merged.jsonl         every shard, with unique run names ("fault:target#rR",
                         "healthy#KEY") and the item's cluster, namespace, users
                         and repeat on every line

A rerun with the same OUT skips the items already in shards/, so an interrupted
collection resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from simulation.topologies import TOPOLOGIES

ROOT = Path(__file__).resolve().parent.parent
CHAOS_KINDS = "podchaos,networkchaos,stresschaos,iochaos,httpchaos"
# The same standard targets as record.default_plan.
TARGET_SERVICES = {"online_boutique": ["cartservice", "currencyservice", "productcatalogservice",
                                       "paymentservice", "redis-cart"],
                   "hotel_reservation": ["geo", "rate", "profile", "user", "mongodb-user"]}


@dataclass(frozen=True)
class Target:
    context: str | None
    namespace: str
    prometheus: str = "http://localhost:9090"

    @property
    def name(self) -> str:
        return f"{self.context}/{self.namespace}" if self.context else self.namespace

    @classmethod
    def parse(cls, text: str) -> "Target":
        prom = "http://localhost:9090"
        if "@" in text:
            text, prom = text.split("@", 1)
        ctx, ns = text.split("/", 1) if "/" in text else (None, text)
        return cls(ctx, ns, prom)


@dataclass
class Item:
    fault: str
    target: str
    repeat: int
    users: int
    attempts: int = 0
    failed_on: set = field(default_factory=set)

    @property
    def key(self) -> str:
        return f"{self.fault}-{self.target}-r{self.repeat}-u{self.users}"


def make_plan(topology: str, repeats: int, users: list[int], faults=None) -> list[Item]:
    """Every matched fault, `repeats` times. Repeat r of the i-th fault goes to target
    service (r + i) mod n and load users[r mod len(users)], so services and loads vary
    within a fault and are not tied to each other. The list is ordered by repeat, so a
    collection stopped early still has the same number of recordings for every fault,
    and the first k repeats of a fault are a fixed nested subset."""
    from .faults import SUPPORTED, can_inject
    faults = list(faults or SUPPORTED[topology])
    plan = []
    for r in range(repeats):
        for i, fault in enumerate(faults):
            ok = [s for s in TARGET_SERVICES[topology] if can_inject(topology, fault, s)]
            if not ok:
                raise ValueError(f"no target service can take {fault}")
            plan.append(Item(fault, ok[(r + i) % len(ok)], r, users[r % len(users)]))
    return plan


# ----- talking to a target -------------------------------------------------------------
def kube_env(target: Target, out: Path) -> dict:
    """Environment for the recorder subprocess, which has no context flag: a target
    with a context gets its own minimal kubeconfig."""
    env = dict(os.environ)
    if target.context:
        cfg = out / "kubeconfigs" / f"{target.context}.yaml"
        if not cfg.exists():
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(subprocess.run(
                ["kubectl", "config", "view", "--minify", "--flatten", "--context", target.context],
                check=True, capture_output=True, text=True).stdout)
        env["KUBECONFIG"] = str(cfg)
    return env


def kubectl(target: Target, out: Path, *args, check=True, timeout=300) -> str:
    ctx = ["--context", target.context] if target.context else []
    r = subprocess.run(["kubectl", *ctx, "-n", target.namespace, *args], capture_output=True,
                       text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}: {r.stderr.strip()[:300]}")
    return r.stdout


class Cluster:
    """The real operations on a target: set the load, record one item, clean up."""

    def __init__(self, topology: str, out: Path, steps: int, healthy_steps: int,
                 recovery_steps: int, settle_s: int = 120, timeout_min: float = 45,
                 stall_min: float = 12):
        self.topology, self.out = topology, out
        self.steps, self.healthy_steps, self.recovery_steps = steps, healthy_steps, recovery_steps
        self.settle_s, self.timeout_s, self.stall_s = settle_s, timeout_min * 60, stall_min * 60
        self._golden: dict[str, tuple[dict, dict]] = {}

    def prepare(self, target: Target):
        """Save the healthy Deployment and Service specs, to restore after a failure."""
        from .clients import Kubectl
        from .evaluate_real import golden_deployments
        deps = golden_deployments(Kubectl(target.namespace, target.context),
                                  list(TOPOLOGIES[self.topology].nodes))
        svcs = {}
        for s in json.loads(kubectl(target, self.out, "get", "svc", "-o", "json"))["items"]:
            svcs[s["metadata"]["name"]] = {"selector": s["spec"].get("selector"),
                                           "ports": s["spec"].get("ports")}
        self._golden[target.name] = (deps, svcs)

    def users(self, target: Target) -> int | None:
        dep = json.loads(kubectl(target, self.out, "get", "deploy", "loadgenerator", "-o", "json"))
        for e in dep["spec"]["template"]["spec"]["containers"][0].get("env", []):
            if e["name"] == "USERS":
                return int(e["value"])
        return None

    def set_users(self, target: Target, users: int, log):
        if self.users(target) == users:
            return
        log(f"{target.name}: load generator -> {users} users")
        kubectl(target, self.out, "set", "env", "deploy/loadgenerator", f"USERS={users}")
        kubectl(target, self.out, "rollout", "status", "deploy/loadgenerator", "--timeout=5m")
        time.sleep(self.settle_s)              # let rates and percentiles settle

    def record(self, target: Target, item: Item, dest: Path, logfile: Path) -> bool:
        """Run realcluster.record for one item. True if it wrote the whole fault and
        recovery for it."""
        cmd = [sys.executable, "-u", "-m", "realcluster.record", "--backend", "k8s",
               "--topology", self.topology, "--namespace", target.namespace,
               "--prometheus", target.prometheus, "--plan", f"{item.fault}:{item.target}",
               "--steps", str(self.steps), "--healthy_steps", str(self.healthy_steps),
               "--recovery_steps", str(self.recovery_steps), "--out", str(dest)]
        with open(logfile, "w") as lf:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                                 env=kube_env(target, self.out))
            rc = wait_or_stop(p, [dest, logfile], self.timeout_s, self.stall_s)
        return rc == 0 and complete(dest, item, self.steps + self.recovery_steps)

    def cleanup(self, target: Target, log):
        """After a failed item: remove any chaos, put Deployments and Services back as
        they were, and replace every pod (dead mesh proxies, half-applied chaos)."""
        from .clients import Kubectl
        from .evaluate_real import restore
        log(f"{target.name}: cleaning up")
        kubectl(target, self.out, "delete", CHAOS_KINDS, "--all", "--timeout=120s", check=False)
        deps, svcs = self._golden.get(target.name, ({}, {}))
        if deps:
            restore(Kubectl(target.namespace, target.context), deps)
        for name, spec in svcs.items():
            patch = json.dumps({"spec": spec})
            kubectl(target, self.out, "patch", "svc", name, "--type", "merge", "-p", patch,
                    check=False)
        kubectl(target, self.out, "delete", "pod", "--all", "--wait=false", check=False)
        time.sleep(20)
        kubectl(target, self.out, "wait", "--for=condition=Available", "deployment", "--all",
                "--timeout=10m", check=False, timeout=700)
        time.sleep(self.settle_s)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return -1


def wait_or_stop(p: subprocess.Popen, watch: list[Path], timeout_s: float, stall_s: float,
                 poll_s: float = 15) -> int | None:
    """Wait for the recorder. Stop it if it runs longer than timeout_s, or if none of
    the `watch` files grows for stall_s (a Prometheus query or kubectl call that hangs
    past its own timeouts, e.g. on a stalled port-forward). A stopped recorder gets
    SIGINT first, so its injector removes the fault. Returns the exit code (None or
    nonzero if stopped)."""
    t0 = last_change = time.time()
    sizes = [_size(w) for w in watch]
    while True:
        try:
            return p.wait(timeout=poll_s)
        except subprocess.TimeoutExpired:
            pass
        now = time.time()
        new = [_size(w) for w in watch]
        if new != sizes:
            sizes, last_change = new, now
        if now - t0 > timeout_s or now - last_change > stall_s:
            break
    p.send_signal(signal.SIGINT)
    try:
        p.wait(timeout=180)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    return None


def complete(path: Path, item: Item, n_steps: int) -> bool:
    """Whether a recording holds every fault and recovery step of the item."""
    if not path.exists():
        return False
    run, seen = f"{item.fault}:{item.target}", set()
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            return False                       # a torn last line: the run was cut off
        if r.get("run") == run:
            seen.add(r["t"])
    return seen == set(range(n_steps))


# ----- scheduling ------------------------------------------------------------------
class Collector:
    """Hands plan items to targets, one at a time each, until the plan is done.

    A target prefers the next item at the load it already has (changing the load
    costs a few minutes of settling), looking a few items ahead in plan order. An
    item that failed on a target goes to another target, if there is one; after
    max_attempts it is dropped and reported. A target that fails `retire_after`
    items in a row is taken out of the collection (its copy is probably broken)."""

    def __init__(self, targets: list[Target], plan: list[Item], out: Path, cluster,
                 max_attempts: int = 3, lookahead: int | None = None, retire_after: int = 3,
                 log=print):
        self.targets, self.out, self.cluster = targets, out, cluster
        self.max_attempts, self.log, self.retire_after = max_attempts, log, retire_after
        self.alive = {t.name for t in targets}
        self.streak: dict[str, int] = {}
        self.lookahead = lookahead or 2 * len(targets)
        (out / "shards").mkdir(parents=True, exist_ok=True)
        (out / "logs").mkdir(parents=True, exist_ok=True)
        self.pending = [it for it in plan if not (out / "shards" / f"{it.key}.jsonl").exists()]
        self.skipped = len(plan) - len(self.pending)
        self.failed: list[Item] = []
        self.busy = 0
        self.lock = threading.Lock()
        self.current_users: dict[str, int | None] = {}

    def _take(self, target: Target) -> Item | None:
        """The next item for this target, or None if none is left for it."""
        while True:
            with self.lock:
                if not self.pending:
                    return None
                n_alive = len(self.alive)
                usable = [it for it in self.pending
                          if target.name not in it.failed_on or len(it.failed_on) >= n_alive]
                if usable:
                    window = usable[:self.lookahead]
                    want = self.current_users.get(target.name)
                    item = next((it for it in window if it.users == want), window[0])
                    self.pending.remove(item)
                    self.busy += 1
                    return item
                if self.busy == 0:             # only items this target failed, nobody else left
                    item = self.pending.pop(0)
                    self.busy += 1
                    return item
            time.sleep(5)                      # another target may take them

    def _manifest(self, row: dict):
        with self.lock, open(self.out / "manifest.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def _work(self, target: Target):
        while True:
            item = self._take(target)
            if item is None:
                return
            item.attempts += 1
            t0 = time.time()
            ok, err = False, None
            tmp = self.out / "shards" / f"{item.key}.partial"
            try:
                self.cluster.set_users(target, item.users, self.log)
                self.current_users[target.name] = item.users
                self.log(f"{target.name}: {item.key} (attempt {item.attempts})")
                ok = self.cluster.record(target, item, tmp,
                                         self.out / "logs" / f"{item.key}.{item.attempts}.log")
            except Exception as e:             # noqa: BLE001 -- any failure is retried
                err = f"{type(e).__name__}: {e}"[:300]
            minutes = round((time.time() - t0) / 60, 1)
            self._manifest({"item": item.key, "fault": item.fault, "target": item.target,
                            "repeat": item.repeat, "users": item.users, "on": target.name,
                            "attempt": item.attempts, "ok": ok, "error": err, "minutes": minutes,
                            "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
            if ok:
                tmp.rename(self.out / "shards" / f"{item.key}.jsonl")
                self.log(f"{target.name}: {item.key} done in {minutes} min")
            else:
                self.log(f"{target.name}: {item.key} FAILED ({err or 'incomplete'})")
                tmp.unlink(missing_ok=True)
                try:
                    self.cluster.cleanup(target, self.log)
                except Exception as e:         # noqa: BLE001
                    self.log(f"{target.name}: cleanup failed: {e}")
                self.current_users[target.name] = None
                item.failed_on.add(target.name)
            with self.lock:
                self.busy -= 1
                self.streak[target.name] = 0 if ok else self.streak.get(target.name, 0) + 1
                retire = self.streak[target.name] >= self.retire_after and len(self.alive) > 1
                if retire:
                    self.alive.discard(target.name)
                if not ok:
                    if item.attempts < self.max_attempts:
                        self.pending.insert(0, item)
                    else:
                        self.failed.append(item)
            if retire:
                self.log(f"{target.name}: {self.retire_after} failures in a row, retired")
                return

    def run(self) -> list[Item]:
        """Collect everything pending; returns the items that failed every attempt."""
        self.log(f"{len(self.pending)} items to record on {len(self.targets)} targets "
                 f"({self.skipped} already done)")
        threads = [threading.Thread(target=self._work, args=(t,), daemon=True)
                   for t in self.targets]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return self.failed


# ----- merging ---------------------------------------------------------------------
def merge(out: Path, plan: list[Item], cluster_name: str = "", commit: str = "") -> Path:
    """One file with every shard. Run names become unique per item, and every line
    carries the item's provenance (where and under what load it was recorded)."""
    ok_on = {}
    if (out / "manifest.jsonl").exists():
        for line in (out / "manifest.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["ok"]:
                ok_on[r["item"]] = r["on"]
    dest = out / "merged.jsonl"
    n = 0
    with open(dest, "w") as f:
        for item in plan:
            shard = out / "shards" / f"{item.key}.jsonl"
            if not shard.exists():
                continue
            on = ok_on.get(item.key, "")
            ns = on.split("/")[-1] if on else ""
            for line in shard.read_text().splitlines():
                r = json.loads(line)
                r["run"] = (f"healthy#{item.key}" if r["run"] == "healthy"
                            else f"{r['run']}#r{item.repeat}")
                r.update({"cluster": on.split("/")[0] if "/" in on else cluster_name,
                          "namespace": ns, "users": item.users, "repeat": item.repeat,
                          "item": item.key, "commit": commit})
                f.write(json.dumps(r) + "\n")
            n += 1
    print(f"merged {n} recordings into {dest}")
    return dest


def _git_commit() -> str:
    if os.environ.get("COLLECT_COMMIT"):       # a copy of the code without git (a VM)
        return os.environ["COLLECT_COMMIT"]
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                       text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "realcluster", "simulation"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + ("+dirty" if dirty else "")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--targets", nargs="+", required=True,
                   help="[CONTEXT/]NAMESPACE[@PROMETHEUS_URL] for every app copy")
    p.add_argument("--topology", default="online_boutique")
    p.add_argument("--faults", nargs="*", help="default: every matched fault (faults.SUPPORTED)")
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--users", type=int, nargs="+", default=[40, 20, 80],
                   help="load-generator users, rotated over repeats (the first is the default)")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--healthy_steps", type=int, default=4)
    p.add_argument("--recovery_steps", type=int, default=6)
    p.add_argument("--settle_s", type=int, default=120)
    p.add_argument("--max_attempts", type=int, default=3)
    p.add_argument("--stall_min", type=float, default=12,
                   help="stop a recording that writes nothing for this long")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--merge_only", action="store_true")
    a = p.parse_args(argv)

    targets = [Target.parse(t) for t in a.targets]
    plan = make_plan(a.topology, a.repeats, a.users, a.faults)
    a.out.mkdir(parents=True, exist_ok=True)
    cluster_name = subprocess.run(["kubectl", "config", "current-context"], capture_output=True,
                                  text=True).stdout.strip()
    commit = _git_commit()
    if a.dry_run:
        for it in plan:
            print(it.key)
        print(f"{len(plan)} items, {len(targets)} targets: {[t.name for t in targets]}")
        return
    if not a.merge_only:
        (a.out / "config.json").write_text(json.dumps(
            {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
             "commit": commit, "context": cluster_name}, indent=1))
        cluster = Cluster(a.topology, a.out, a.steps, a.healthy_steps, a.recovery_steps,
                          a.settle_s, stall_min=a.stall_min)
        for t in targets:
            cluster.prepare(t)
        log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)   # noqa: E731
        failed = Collector(targets, plan, a.out, cluster, a.max_attempts, log=log).run()
        for t in targets:                      # leave every copy at the default load
            try:
                cluster.set_users(t, a.users[0], log)
            except Exception as e:             # noqa: BLE001
                log(f"{t.name}: could not reset the load: {e}")
        if failed:
            log(f"{len(failed)} items failed every attempt: {[it.key for it in failed]}")
    merge(a.out, plan, cluster_name, commit)


if __name__ == "__main__":
    main()
