# Incident simulators

Fast simulators of real microservice apps with injected faults, for training
and testing triage agents. Everything runs in memory; nothing touches a cluster.

## Layout

| Path | What it is |
|---|---|
| `topologies.py` | Service graphs of real apps, with the source of every edge |
| `faults.py` | Fault types, tools, scenario sampling and splits, LLM escalation profile |
| `reference.py` | Reference simulator: one environment at a time, written for clarity. It is the specification a vectorized version must match. |
| `policies.py` | Hand-written baselines (`ScriptedTriage`) and `run_episode` |
| `legacy/six_service.py` | Copy of the original 6-service simulator from `src/simulator.py`, unchanged. `src/` keeps its own copy because the draft's results were produced with it. |
| `tests/` | `python3 -m unittest discover -s simulation/tests -t .` from the repo root |

## Apps

| Topology | Nodes | Call edges | Source |
|---|---|---|---|
| `online_boutique` | 11 (10 services + redis-cart) | 15 | Google microservices-demo release manifest v0.10.7 (`*_ADDR` env vars) |
| `hotel_reservation` | 17 (8 services + 6 MongoDB + 3 memcached) | 16 | DeathStarBench `services/*/server.go`, `cmd/*/main.go`, `config.json` |
| Train-Ticket | 42 containers listed | not yet verified | Not runnable until its call edges are read from source |

Left out on purpose: Online Boutique's load generator and its undeployed
shopping assistant; Hotel Reservation's `review` and `attractions` (no
Kubernetes manifests), and Consul and Jaeger (infrastructure).

## Faults and tools

Faults are MicroRemed's seven types, which AIOpsLab also injects into Hotel
Reservation (MongoDB auth faults count as configuration errors):

| Fault | Node behaves | Seen with | Fixed by |
|---|---|---|---|
| `pod_failure` | errors | `inspect_status` → not_ready | `restart` |
| `config_error` | errors | `inspect_config` → drift | `restore_config` |
| `cpu_saturation`, `memory_saturation`, `io_saturation` | slow | `inspect_metrics` → that resource high | `scale_up` |
| `network_delay` | slow | `inspect_network` → delay | no tool: escalate |
| `network_loss` | errors | `inspect_network` → loss | no tool: escalate |

Callers inherit the worst condition of anything they call, so symptoms spread
upstream to the frontend. Actions are 7 tools × nodes, plus `wait` and
`escalate`: 79 actions for Online Boutique, 121 for Hotel Reservation.

## Assumptions to revisit

These are modeling choices, not measurements:

- Every call edge is a hard dependency. Real apps sometimes degrade gracefully
  (for example, a page that renders without ads, or a cache miss that falls
  back to the database).
- Restart does not clear saturation, config or network faults.
- Each fix takes one step; restarting any pod takes it down for one step.
- 70% of incidents have one fault, 20% two, 10% three; fault types are uniform.
- **The LLM escalation profile is a placeholder** (75% success for every fault
  type, cost 1.0). It must be replaced with values measured by running the real
  LLM agent through `IncidentEnv.describe()`.
- Inspections are exact unless `SimConfig.noise` is set.
