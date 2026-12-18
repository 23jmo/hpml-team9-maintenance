# Real cluster: Online Boutique on GKE with Linkerd and Chaos Mesh

This is the "real system" the simulator is checked against. Every script
asks before it creates or deletes anything that costs money.

## What gets installed

| Piece | Why |
|---|---|
| GKE Standard cluster, 3 x e2-standard-4, one zone | Runs the app; CPU only |
| Online Boutique v0.10.7 (release manifest, includes its load generator) | The app; same topology as `simulation/topologies.py` |
| Linkerd (edge release) + linkerd-viz | Request rate, error rate and p99 latency per service and per call edge, with no app changes. Its Prometheus answers `get_service_health` and `get_traces` |
| metrics-server (built into GKE) | CPU and memory for `get_metrics` |
| Chaos Mesh (Helm) | Injects the runtime faults (`realcluster/faults.py`) |

## Steps

```bash
cluster/budget.sh            # budget alert on the education billing account
cluster/create.sh            # cluster (about $0.40-0.50 per hour on demand)
cluster/install.sh           # app, mesh, chaos tooling
cluster/port-forward.sh      # Prometheus on localhost:9090 (leave running)
python3 -m realcluster.record --backend k8s --namespace boutique \
    --topology online_boutique --out recordings/real.jsonl
python3 -m realcluster.record --backend sim --topology online_boutique \
    --out recordings/sim.jsonl
python3 -m realcluster.calibrate compare recordings/sim.jsonl recordings/real.jsonl
cluster/teardown.sh          # delete the cluster when done
```

The default recording plan (`realcluster/record.py`) is 10 fault types x 5
services, 12 steps each plus recovery: about 9 minutes per pair, roughly 7.5
hours in total, or about $4 of cluster time. Pass `--plan` to record fewer.

## Running agents on the cluster

```bash
python3 -m sre_mcp.server --backend k8s --namespace boutique --topology online_boutique
```

exposes the same tools over MCP. `realcluster/runner.py` runs the scripted
policy, a trained PPO policy (`training/ppo.py` checkpoint) or an LLM agent
on the cluster through `BackendEnv`. Write tools only act when
`--allow_writes` / `allow_writes=True` is given.

## The sim-to-real test

```bash
python3 -m realcluster.evaluate_real --agents scripted ppo:runs/ppo-gpu/best.pt \
    --namespace boutique --out results_real/eval.jsonl
```

injects each fault, waits for the page, lets each agent work the incident
with writes allowed (one action per 30 s), and counts it resolved only if
the app then stays healthy. Faults are cleaned up idempotently (saved specs,
not `rollout undo`) and any scaling the agent did is reverted.

## Faults: same remedy on the cluster as in the simulator

An agent is judged on the cluster by whether its fix works, so each injected
fault must have the simulator's correct remedy (`simulation/faults.py`
`FIXES`). The first injectors did not: Chaos Mesh re-applied pod-failure to
restarted pods, a restart removed StressChaos and NetworkChaos, and a
changed targetPort had no effect behind Linkerd. `realcluster/faults.py`
now injects the faults below. The guiding choice was to reproduce a
realistic incident with the simulator's remedy, not to keep Chaos Mesh's
defaults; the simulator's rules are unchanged.

| Fault | How it is injected on the cluster | Correct remedy in the simulator | Correct remedy on the cluster | Match? What still differs |
|---|---|---|---|---|
| `pod_failure` | Chaos Mesh pod-failure on the pods of the service's current ReplicaSet, named one by one (Chaos Mesh never re-selects). A follower thread puts the same fault on any new pod of that ReplicaSet within 5 s. | `restart` | `restart`: it rolls out a new ReplicaSet, whose pods are left alone. `scale` adds pods of the old ReplicaSet, which get the fault too. | Yes. In a real incident, scaling out a wedged service would often help; the follower enforces the simulator's rule instead. |
| `pod_kill`, `container_kill` | PodChaos pod-kill or container-kill, one pod, once. | Heals by itself (or `restart`) | Heals by itself within seconds | Yes. On the cluster it heals faster, often before the page. |
| `cpu_saturation` | Real demand. A fortio Deployment `sim-load-<svc>` sends gRPC health checks through the mesh. The rate is `sat_demand(severity)` x replicas x the per-replica capacity, the same sizing as the simulator. | `scale`, possibly several times | `scale`: Linkerd balances per request, so each new replica takes a share. A restart does not reduce demand. | Yes, if the capacity is measured (`validate_faults --calibrate_load`; the default of 500 requests/s per replica is a guess). The target's request rate rises, which the simulator does not show. Stores are excluded. |
| `memory_saturation` | StressChaos memory inside the pods (unchanged) | `scale` | `restart` (fresh pods have no stressor) | **No** (`UNMATCHED`). Kept for recordings and left out of the evaluation. No load pattern was found that drives an Online Boutique service's memory with demand. |
| `io_saturation` | IOChaos on a Hotel Reservation store's volume | `scale` | `restart`; scaling a single-instance store is not a real fix | **No** (`UNMATCHED`) |
| `network_delay`, `network_loss` | NetworkChaos on the service's pods, named one by one. A follower puts it on every new pod of the service (after a restart, scale or rollback) within 5 s, as if the fault were in the network path to the service. | None: escalate | None: new pods get the fault too | Yes. Each new pod is clean for up to 5 s. As calibrated, a delay of about 1 s or heavy loss also fails the pods' own probes. |
| `config_error` | `kubectl patch` of the Service selector from `app=<svc>` to `app=<svc>-v2`. The Service has no endpoints, so callers fail fast through the mesh and the service gets no traffic. | `revert_config` | `revert_config`, which re-applies the Service saved at the start | Yes. The change log says "service X updated"; the simulator says "ConfigMap and Service updated (selector changed)". |
| `bad_image` | A new revision whose container command is `/nonexistent`, rolled out with maxUnavailable=1 | `rollback` | `rollback` (`rollout undo`). Restart and scale only add more broken pods. | Yes |
| `memory_leak` | A new revision with a busybox sidecar that grows to its 96 MiB limit and is OOM-killed about every 3 minutes | `rollback` (a restart only resets it) | `rollback`; a restart only resets it | Yes. The OOM kills hit a sidecar, not the app container. |
| `auth_failure` | MongoDB roles revoked through `kubectl exec` (Hotel Reservation) | `revert_config` | Only the injector's clear; `revert_config` re-applies the Service and ConfigMap, not the roles | **No** (`UNMATCHED`) |

`faults.SUPPORTED` lists the matched faults; `evaluate_real.py` uses only
those. `record.py` also records the `UNMATCHED` ones, because for
calibration only their appearance matters. Recordings made before this
change used StressChaos for `cpu_saturation` and the targetPort change for
`config_error`, so record those two again before recalibrating.

Write availability now follows the simulator as well:

- `rollback` is rejected unless the change log shows a recent deploy of that
  service that the agent did not make, and it works once per incident. A
  second `rollout undo` would switch back to the bad revision.
- `revert_config` is rejected unless there is a recent config change, or the
  target is a store.

Before this change, `rollout undo` with an old ReplicaSet in the history
acted like a restart. In `results_real/eval_pass2.jsonl` it was used on
`pod_failure`. The agent's own restarts, scales and reverts are no longer
listed as deploys or config changes "by ci-bot" or "by platform-team".

Every injector has a `clear()` that can run twice, after the agent already
fixed the fault, or after a partial injection. It runs every undo even if
one fails, and it forces out a Chaos Mesh finalizer that hangs because the
pods it named are gone. If a run dies before it clears, clean up by hand:
`kubectl -n boutique delete podchaos,networkchaos,stresschaos --all` and
`kubectl -n boutique delete deployment -l sim-load`, then re-apply the saved
Services and Deployments.

### Checking it on the cluster

```bash
# free dry run of the same procedure on the simulator
python3 -m realcluster.validate_faults --sim --out results_real/validate_sim.json
# on the cluster: measures load capacity first, then every matched fault x
# {wait, restart, scale, rollback, revert_config}; about 12-20 minutes a trial
python3 -m realcluster.validate_faults --namespace boutique --calibrate_load \
    --out results_real/validate.json
# later runs reuse the measured capacity
python3 -m realcluster.evaluate_real ... --load_capacity results_real/load_capacity.json
```

For each trial, the runbook injects the fault and waits for symptoms. It
checks that the change log shows what the simulator shows, applies the
remedy, and calls the app recovered only if a watch list stays clean for
330 s. The watch list covers hard alerts, the target's and its callers'
alerts, the entry's error rate and p99, the callers' calls to the target,
pod readiness, and container restarts. Each outcome is compared with the
simulator, including whether a write is rejected. The JSON report has one
row per trial and a per-fault summary.

On the simulator, the same procedure reproduces every rule for every
fault: 3,300 trials (both apps, 30 seeds) with nominal settings. With the
noisier default and calibrated ranges (with `p_fix` set to 1 so that
correct writes always work), 3 of 6,600 trials disagree. All three are
mild saturation on Hotel Reservation, where the readings hover around the
alert threshold.

Only a live run can show:

- that the pause-image pods and the follower behave as described, and that
  Chaos Mesh recovers or force-cleans experiments whose pods are gone;
- that fortio's gRPC health checks reach every Online Boutique service
  through Linkerd, that the measured capacity makes `scale` clear the
  overload while a restart does not, and how the extra request rate looks
  to the agent;
- that an empty Service (changed selector) gives callers fast failures that
  the backend's route-level metrics report, and that `kubectl apply` of the
  saved Service restores the selector;
- how long new pods run before the follower reaches them, and whether that
  matters for the network faults;
- the change log on the live API: managedFields times for the Service patch,
  and ReplicaSet creation times for restarts and rollbacks.

## What was learned bringing it up (December 2026)

- The Homebrew `linkerd` build reports `version-2.20`, which has no published
  images: use the official edge CLI (`edge-26.12.3` worked) and check its
  SHA-256 against the GitHub release digest.
- Linkerd needs the Gateway API CRDs first (kubernetes-sigs v1.2.1).
- GKE's Service range (34.118.224.0/20 here) must be added to Linkerd's
  `clusterNetworks`.
- Exclude probe traffic (`route_name="probe"`) and the proxy admin port 4191
  from inbound metrics.
- When a callee has no endpoints, the classic `response_total` loses its
  `dst_*` labels; the route-level `outbound_http_route_*` metrics keep the
  Service name and count FAIL_FAST errors, so the backend uses both.
- Redis traffic is plain TCP with long-lived connections: measure it by bytes.
- Real logs name IP:port, not services: the backend annotates Service IPs.
- Run the 57 reads of a snapshot in parallel threads, or a snapshot takes
  1-2 minutes instead of under 10 s.

## Things to verify on first contact

- Linkerd metric names and labels in `realcluster/backend.py` (`QUERIES`).
- The Online Boutique frontend's handling of ad and recommendation failures
  (the topology marks those edges as soft: an assumption).
- Hotel Reservation's MongoDB user and database names (`HOTEL_AUTH`).
- The load image (`faults.LOAD_IMAGE`, fortio) and its flags, and that each
  target answers `grpc.health.v1.Health/Check`.
