"""Thin clients for Kubernetes (kubectl) and Prometheus (HTTP API).

Both are small, synchronous and easy to replace with fakes in tests. kubectl
is used instead of the Kubernetes Python client so the same commands can be
copied into a terminal when something looks off.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request


# kubectl errors that mean the request never reached the API server.
TRANSIENT = ("Unable to connect to the server", "TLS handshake timeout", "connection refused",
             "i/o timeout", "net/http: request canceled", "the server is currently unable")


class Kubectl:
    def __init__(self, namespace: str = "default", context: str | None = None,
                 binary: str = "kubectl", timeout: float = 30.0, retries: int = 4):
        self.ns, self.context, self.binary, self.timeout = namespace, context, binary, timeout
        self.retries = retries

    def run(self, *args: str, stdin: str | None = None, namespaced: bool = True) -> str:
        cmd = [self.binary]
        if self.context:
            cmd += ["--context", self.context]
        if namespaced:
            cmd += ["-n", self.ns]
        cmd += list(args)
        for attempt in range(self.retries + 1):
            try:
                out = subprocess.run(cmd, input=stdin, capture_output=True, text=True,
                                     timeout=self.timeout)
            except subprocess.TimeoutExpired:
                if attempt == self.retries:
                    raise
                time.sleep(5 * (attempt + 1))
                continue
            if out.returncode == 0:
                return out.stdout
            # The API server itself was unreachable (e.g. a GKE control-plane hiccup): the
            # command never ran, so it is safe to send again. Any other error is final.
            if attempt < self.retries and any(s in out.stderr for s in TRANSIENT):
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"{' '.join(cmd)} failed: {out.stderr.strip()}")

    # ----- reads: through `kubectl proxy` when KUBE_PROXY is set -------------------------
    # Every kubectl call is a new process (plus an auth plugin); a recorder makes dozens
    # per 30 s step, so many recorders at once saturate the machine running them. With
    # KUBE_PROXY (e.g. http://localhost:8001, from `kubectl proxy`), the reads below are
    # plain HTTP requests to the Kubernetes API instead, with the same credentials.
    # Writes always go through kubectl.
    @property
    def proxy(self) -> str | None:
        return None if self.context else os.environ.get("KUBE_PROXY")

    def _api(self, path: str, params: dict | None = None, raw: bool = False):
        url = self.proxy.rstrip("/") + path + ("?" + urllib.parse.urlencode(params) if params else "")
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as r:
                    body = r.read().decode()
                return body if raw else json.loads(body)
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == self.retries:
                    raise RuntimeError(f"GET {path} failed: HTTP {e.code} {e.read()[:200]!r}")
            except (TimeoutError, ConnectionError, urllib.error.URLError, OSError):
                if attempt == self.retries:
                    raise
            time.sleep(3 * (attempt + 1))

    def _core(self, plural: str, name: str = "") -> str:
        return f"/api/v1/namespaces/{self.ns}/{plural}" + (f"/{name}" if name else "")

    def _apps(self, plural: str, name: str = "") -> str:
        return f"/apis/apps/v1/namespaces/{self.ns}/{plural}" + (f"/{name}" if name else "")

    def json(self, *args: str, namespaced: bool = True) -> dict:
        # `get services` and `get service|configmap NAME` are the snapshot's generic reads
        if self.proxy and namespaced and args and args[0] == "get":
            rest = [a for a in args[1:] if a != "--show-managed-fields"]
            if rest == ["services"]:
                return self._api(self._core("services"))
            if len(rest) == 2 and rest[0] in ("service", "configmap"):
                obj = self._api(self._core(rest[0] + "s", rest[1]))
                if "--show-managed-fields" not in args:
                    obj.get("metadata", {}).pop("managedFields", None)
                return obj
        return json.loads(self.run(*args, "-o", "json", namespaced=namespaced))

    def pods(self, app: str) -> list[dict]:
        if self.proxy:
            return self._api(self._core("pods"), {"labelSelector": f"app={app}"})["items"]
        return self.json("get", "pods", "-l", f"app={app}")["items"]

    def deployment(self, app: str) -> dict:
        if self.proxy:
            return self._api(self._apps("deployments", app))
        return self.json("get", "deployment", app)

    def replicasets(self, app: str) -> list[dict]:
        if self.proxy:
            return self._api(self._apps("replicasets"), {"labelSelector": f"app={app}"})["items"]
        return self.json("get", "replicasets", "-l", f"app={app}")["items"]

    @staticmethod
    def _seconds(since: str) -> int:
        m = re.fullmatch(r"(\d+)([smh])", since)
        return int(m.group(1)) * {"s": 1, "m": 60, "h": 3600}[m.group(2)]

    def logs(self, app: str, since: str = "5m", tail: int = 400) -> str:
        """The app container's logs (not the injected mesh proxy's)."""
        c = self.deployment(app)["spec"]["template"]["spec"]["containers"][0]["name"]
        if self.proxy:
            # like `kubectl logs deployment/X`: one pod, preferring running and ready ones
            def rank(p):
                st = p.get("status", {})
                ready = any(c_.get("type") == "Ready" and c_.get("status") == "True"
                            for c_ in st.get("conditions", []))
                return (st.get("phase") == "Running", ready, p["metadata"]["creationTimestamp"])
            pods = sorted(self.pods(app), key=rank, reverse=True)
            if not pods:
                raise RuntimeError(f"no pods for deployment/{app}")
            return self._api(self._core("pods", pods[0]["metadata"]["name"]) + "/log",
                             {"container": c, "sinceSeconds": self._seconds(since),
                              "tailLines": tail}, raw=True)
        return self.run("logs", f"deployment/{app}", "-c", c, f"--since={since}", f"--tail={tail}")

    def top(self, app: str) -> list[tuple[str, int, int]]:
        """(pod, cpu millicores, memory MiB) from metrics-server."""
        if self.proxy:
            rows = []
            data = self._api(f"/apis/metrics.k8s.io/v1beta1/namespaces/{self.ns}/pods",
                             {"labelSelector": f"app={app}"})
            for item in data["items"]:
                cpu = mem = 0
                for c_ in item["containers"]:
                    cpu += _millicores(c_["usage"]["cpu"])
                    mem += _mebibytes(c_["usage"]["memory"])
                rows.append((item["metadata"]["name"], cpu, mem))
            return rows
        out = self.run("top", "pods", "-l", f"app={app}", "--no-headers")
        rows = []
        for line in out.strip().splitlines():
            name, cpu, mem = line.split()[:3]
            rows.append((name, int(cpu.rstrip("m")), int(mem.rstrip("Mi"))))
        return rows

    def apply(self, manifest: str):
        return self.run("apply", "-f", "-", stdin=manifest)

    def delete(self, manifest: str):
        return self.run("delete", "--ignore-not-found", "-f", "-", stdin=manifest)


def _millicores(q: str) -> int:
    """A Kubernetes CPU quantity (n, u, m or cores) in millicores, rounded up as kubectl top does."""
    units = {"n": 1e-6, "u": 1e-3, "m": 1.0}
    if q[-1] in units:
        return math.ceil(float(q[:-1]) * units[q[-1]])
    return math.ceil(float(q) * 1000)


def _mebibytes(q: str) -> int:
    """A Kubernetes memory quantity in MiB, rounded up as kubectl top does."""
    units = {"Ki": 1 / 1024, "Mi": 1.0, "Gi": 1024.0, "k": 1000 / 1048576, "M": 1e6 / 1048576,
             "G": 1e9 / 1048576}
    for u in sorted(units, key=len, reverse=True):
        if q.endswith(u):
            return math.ceil(float(q[:-len(u)]) * units[u])
    return math.ceil(float(q) / 1048576)


class Prometheus:
    def __init__(self, url: str = "http://localhost:9090", timeout: float = 10.0,
                 retries: int = 4):
        self.url, self.timeout, self.retries = url.rstrip("/"), timeout, retries

    def _get(self, path: str):
        """GET and parse JSON, retrying when the connection fails or times out (a
        port-forward that drops for a moment, a slow scrape)."""
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(f"{self.url}{path}", timeout=self.timeout) as r:
                    return json.load(r)
            except (TimeoutError, ConnectionError, urllib.error.URLError, OSError):
                if attempt == self.retries:
                    raise
                time.sleep(3 * (attempt + 1))

    def query(self, promql: str) -> list[dict]:
        """Instant query: list of {"metric": {...}, "value": float}."""
        q = urllib.parse.urlencode({"query": promql})
        data = self._get(f"/api/v1/query?{q}")
        if data.get("status") != "success":
            raise RuntimeError(f"prometheus query failed: {data}")
        return [{"metric": x["metric"], "value": float(x["value"][1])}
                for x in data["data"]["result"]]

    def scalar(self, promql: str) -> float | None:
        res = self.query(promql)
        if not res:
            return None
        v = res[0]["value"]
        return None if v != v else v                  # NaN means no traffic

    def range(self, promql: str, minutes: int = 3, step_s: int = 30) -> list[tuple[float, float]]:
        import time
        end = time.time()
        q = urllib.parse.urlencode({"query": promql, "start": end - 60 * minutes, "end": end,
                                    "step": step_s})
        data = self._get(f"/api/v1/query_range?{q}")
        res = data["data"]["result"]
        if not res:
            return []
        return [(float(t), float(v)) for t, v in res[0]["values"]]
