# Incident simulator

A fast simulator of real microservice apps with injected faults, observed
only through the tools an on-call SRE would use. It trains and tests triage
agents (RL policies and LLMs) without touching a cluster.

## Layout

| File | What it is |
|---|---|
| `topologies.py` | Service graphs of Online Boutique and Hotel Reservation, edges read from their source; soft (gracefully degrading) edges marked as assumptions |
| `faults.py` | The 12 fault types, which write fixes which, scenario splits (train/val/test by fault combination, `ood` for held-out types), the LLM escalation profile |
| `model.py` | Shared constants and formulas: time step, thresholds, vocabularies, how severity maps to symptoms |
| `world.py` | The hidden state of one incident and how it evolves; `Variation` (ranges every episode is drawn from) and `EpisodeSpec` (one fully specified incident) |
| `observe.py` | What each read-only tool returns: noisy raw monitoring data, never a diagnosis |
| `tools.py` | The tool catalog (MCP-style names, descriptions, JSON Schemas, read-only flags), action ids, JSON rendering |
| `env.py` | The reference environment: `call(tool, ...)` returns JSON (LLMs, MCP), `step(action)` returns the numeric encoding (RL); rewards and safety stats |
| `encoding.py` | Layout of the RL observation: one feature row per service plus a few global features |
| `jsonenc.py` | Rebuilds that observation from tool JSON alone, so an RL policy runs on a real cluster |
| `hashrng.py` | Counter-based random numbers shared by both simulators |
| `vector.py` | Batched PyTorch simulator (CPU or GPU), step-for-step identical to `env.py` |
| `vector_graph.py` | Captures one batched step in a CUDA graph (several times faster at moderate batch sizes) |
| `replay.py` | Replay mode: tool results sampled from real recordings of a service in the same condition |
| `vector_replay.py` | Replay mode of the batched simulator, step-for-step identical to the reference replay |
| `policies.py` | Baselines: scripted SRE playbook, always-escalate, random |
| `legacy/six_service.py` | The original six-service simulator, unchanged |

## What the agent sees and can do

Per service (9 tools x services): `get_service_health` (request rate, error
rate, p99, with normal values), `get_metrics` (CPU, memory, I/O over 3
minutes), `get_pod_status`, `get_logs`, `get_traces` (per call: client error
rate and p99, the callee's own p99), and the writes `restart`, `scale`,
`rollback`, `revert_config`. Global: `list_alerts`, `get_recent_changes`,
`wait`, `escalate`, `resolve_incident`. Online Boutique has 104 actions,
Hotel Reservation 158. An incident starts with the page (the alerts firing).
Every action is 30 simulated seconds.

## How faults behave

| Fault | What it looks like | What fixes it |
|---|---|---|
| `pod_failure` | pods not ready, no metrics, callers get connection refused | `restart` |
| `config_error` | a recent config change; the service gets no traffic; callers get connection refused, their traces have no server span | `revert_config` |
| `cpu/memory/io_saturation` | that resource pegged, latency up, some timeouts | `scale`, possibly several times |
| `network_delay` | callers see slow calls while the service's own latency is normal (trace gap) | none: escalate |
| `network_loss` | callers see timeouts while the service looks fine | none: escalate |
| `pod_kill`, `container_kill` | pod recreating or a container restarting | heals by itself (or `restart`) |
| `bad_image` | a recent deploy, CrashLoopBackOff, panics in its log | `rollback` |
| `memory_leak` | a recent deploy, memory climbing, repeated OOM kills | `rollback` (a restart only resets it) |
| `auth_failure` (stores) | callers log auth errors, the store logs failed logins | `revert_config` |

How each fault is injected on the real cluster so that it has the same
remedy, and where it still differs, is in `cluster/README.md`.

Also: false alarms (no fault; a batch job pegs a CPU), red herrings (harmless
recent deploys, benign log lines, flapping alerts), fixes that sometimes do
not take effect, single-replica restarts that cause downtime, and symptoms
that spread to callers in proportion to how much traffic uses each call.

## Randomness

Every episode draws its settings from `Variation` ranges: replicas, normal
latencies, traffic, resource use, how much each call matters, fault
severity, timings, fix success rate, and monitoring noise (jitter, spikes,
missing samples, metric lag, log clutter, flapping alerts). The defaults are
broad guesses; `realcluster/calibrate.py` fits them to recordings of a real
cluster. All draws are keyed by (episode, time, node, channel, slot), so the
same seed gives the same incident and the same readings in both simulators.

There are three presets, selected by name with `Variation.named(...)` and by
the `--variation` flag of `training.ppo`, `training.evaluate`,
`bench.variation_difficulty` and `realcluster.record`:

| Preset | What it is for |
|---|---|
| `default` | Broad guesses; the original model |
| `calibrated` | Fitted to recordings of the real cluster (next section) |
| `robust` | Much wider ranges plus signature variants, so a policy cannot memorize crisp simulator-only patterns (section "Robust settings") |

## Calibration to a real cluster

`Variation` has five calibration controls. Their defaults reproduce the
original model exactly (and draw no random numbers, so existing incidents are
unchanged); `Variation.calibrated()` sets them from recordings of Online
Boutique on GKE (see `RESULTS_LOG.md`, section 4):

| Control | Meaning | Calibrated range |
|---|---|---|
| `sat_lat_slope` | latency growth per unit of overload | 6 to 12 |
| `sat_err_scale` | how much overload turns into timeouts | 0 to 0.2 |
| `fail_lat_ms` | extra latency on calls that fail (retries, timeouts) | 800 to 2500 ms |
| `probe_delay_ms`, `probe_loss` | network delay or loss bad enough that the service's own health probes fail (pods unready or restarting) | about 1 s; 50 to 70% loss |
| `mesh_overhead_ms` | client-side proxy cost on every call | 0.6 to 1.2 ms |

Killed pods also come back within one step in the calibrated settings.
`python -m training.ppo --variation calibrated` trains on them.

## Robust settings

A policy trained on the default or calibrated settings can learn patterns that
only the simulator has. Each fault there has one crisp, unique signature and
the noise is narrow, so rules such as "a client/server trace gap means a
network fault" or "a missing server span means the service is down" work
every time. On the real cluster they did not: every call carries about 1 ms of
mesh overhead (so fast services show healthy 2x gaps), p99 is noisy on
services with little traffic, alerts fire before the cause is visible, failed
calls are slow, overload raises latency without errors, and network delay can
kill pods through failed probes. `Variation.robust()` randomizes much more
aggressively so that such rules stop working, and adds variants in which the
same evidence comes from different causes. It leaves `Variation()` and
`Variation.calibrated()` unchanged.

Wider ranges. Each robust range contains the default and the calibrated one,
except where the default means "never" (the probe thresholds) and where the
robust preset deliberately raises the floor (harmless recent changes are more
frequent):

| Setting | Default | Calibrated | Robust |
|---|---|---|---|
| `sigma` (metric jitter) | 0.02 to 0.15 | same | 0.02 to 0.4 |
| `p_missing` (no data) | 0 to 0.05 | same | 0 to 0.2 |
| `p_spike` (latency spikes) | 0 to 0.05 | same | 0 to 0.2 |
| `lag` (metric lag, steps) | 0 to 1 | same | 0 to 1 (see note) |
| `p_clutter` (benign log lines) | 0.05 to 0.4 | same | 0 to 0.8 |
| `p_log_drop` (dropped log lines) | 0 to 0.1 | same | 0 to 0.4 |
| `p_flap` (flapping alerts) | 0 to 0.02 | same | 0 to 0.06 |
| `p_fix` (a correct write works) | 0.8 to 1 | same | 0.5 to 1 |
| `delays` (steps for restart, scale, rollback, revert) | 1-2, 1-2, 1-3, 1-2 | same | 1-3, 1-4, 1-4, 1-3 |
| `pod_kill_heal` (steps) | 1 to 3 | 1 | 1 to 4 |
| `cont_kill_heal` (steps, new) | 1 | 1 | 1 to 3 |
| `leak_steps` (leak speed, steps to OOM) | 4 to 10 | same | 2 to 16 |
| `leak_start` (memory at onset) | 0.45 to 0.8 | same | 0.45 to 0.9 |
| `mesh_overhead_ms` | 0 | 0.6 to 1.2 | 0 to 3 |
| `fail_lat_ms` (failed calls are slow) | 0 | 800 to 2500 | 0 to 3000 |
| `sat_lat_slope` (overload latency) | 3 | 6 to 12 | 1.5 to 15 |
| `sat_err_scale` (overload errors) | 1 | 0 to 0.2 | 0 to 1.5 |
| `probe_delay_ms` (delay that fails probes) | never | 900 to 1100 | 400 to 3000 |
| `probe_loss` (loss that fails probes) | never | 0.5 to 0.7 | 0.35 to 1.2 (above 0.9: never) |
| `call_share` (share of requests using a call) | 0.2 to 1 | same | 0.05 to 1 |
| `rps_share` (traffic of inner services) | 0.3 to 1 | same | 0.05 to 1 |
| `entry_rps` | 50 to 200 | same | 10 to 400 |
| `traffic` (traffic level) | 0.6 to 1.4 | same | 0.3 to 2 |
| `soft_weight` | 0 to 0.3 | same | 0 to 0.5 |
| `replicas` | 1, 1, 2, 3 | same | 1, 1, 2, 3, 4 |
| `herring_cpu` (batch job on a healthy node) | 0 to 0.15 | same | 0 to 0.3 |
| `herring_change` (harmless recent change) | 0 to 0.4 | same | 0.3 to 0.9 |
| `deploy_minutes_ago`, `config_minutes_ago` | 5 to 40, 3 to 30 | same | 1 to 45 (kept inside the change log's 60-minute window) |

Metric lag stays at 0 to 1 steps: a longer lag needs a longer metric history
and pre-roll (`model.MAX_LAG`), which would change every existing incident.
The early-page variant below covers the case of readings that trail the cause.

Signature variants. Each is drawn per episode with a probability that is
itself drawn from the range shown, and each is an `EpisodeSpec` field:

| Variant | `Variation` knob (robust) | `EpisodeSpec` field | What happens | What overlaps |
|---|---|---|---|---|
| Leak without a deploy | `p_leak_no_deploy` (0 to 0.5 per leak) | `no_deploy` | A memory leak with no recent deploy in the change log. Rollback is rejected and a restart only resets memory, so escalation is the right call; the stats count the leak as unfixable. | A leak after a deploy, where rollback is right |
| Hidden saturation | `p_sat_hidden` (0 to 0.4 per saturated service) | `sat_hidden` | Overload of something no metric shows (a thread or connection pool, a rate limit): latency and possibly timeouts, but CPU, memory and I/O look normal and there is no memory-pressure log line. Scaling out still fixes it. | Network delay, a slow callee, a leak before it shows |
| Overload mix | `sat_err_scale` and `sat_lat_slope` ranges | (existing fields) | Overload sometimes fails many requests and sometimes only slows them down. | Error-only and latency-only faults |
| Network faults that kill pods | `probe_delay_ms` and `probe_loss` ranges | (existing fields) | Delay or loss bad enough that the service's own probes fail sometimes makes its pods unready and restarting, so it looks like a crashing service; sometimes it does not. A restart does not help. | Pod failure, container kill |
| Early page | `p_early_page` (0 to 0.4) | `onset` | The faults begin only 0 to 2 steps before the agent could first be paged, instead of at least 6 steps before. The metric history is mostly from before the fault, restart counts and OOM kills have not built up, a leak has not climbed, and with metric lag the first health readings can still predate the fault while a status or upstream alert has already fired. Killed pods heal at the same time as without the variant. | A transient blip; a fault that has not shown itself yet |
| Red herring next to the fault | `herring_near` (0 to 0.6) | an extra entry in `changes` | A harmless recent deploy or config change on a caller or callee of a faulty service, 1 to 30 minutes ago, on top of the usual harmless changes (`herring_change`). | The deploy or config change behind a real fault |
| Healthy service with a trace gap | `p_gap` (0 to 0.25 per healthy service), `gap_ms` (5 to 80 ms) | `gap_ms` | Callers of a healthy service always see extra client-side latency (a slow sidecar, a cross-zone hop). It is part of normal, so the call is not slower than usual, but the client/server gap looks like a network delay. | Network delay |
| Noisy p99 on low traffic | `p99_noise` (0 to 0.4) | `p99_noise` | Latency readings (health p99, trace client and server p99) of a service get extra log-normal jitter, up to `p99_noise` for services under 20 requests per second (`world.lat_sigmas`). | Saturation, network delay |

All new draws happen after the existing ones and only for open ranges, so the
default and calibrated presets draw no extra random numbers and every
existing incident is exactly the same as before. The batched simulator mirrors
each variant and is checked against the reference under the robust preset
(`tests/test_vector.py`, `RobustEquivalenceTests`).

How much harder it is for the hand-written baselines
(`python -m bench.variation_difficulty --episodes 300`, test incidents, seeds
777 to 1076, placeholder LLM profile):

| App | Preset | Scripted SRE resolved | Scripted SRE without LLM | Scripted SRE return | Always escalate return |
|---|---|---|---|---|---|
| Online Boutique | default | 0.853 | 0.650 | +0.639 | +0.218 |
| Online Boutique | calibrated | 0.850 | 0.640 | +0.331 | +0.105 |
| Online Boutique | robust | 0.807 | 0.480 | +0.116 | +0.376 |
| Hotel Reservation | default | 0.877 | 0.670 | +0.839 | +0.322 |
| Hotel Reservation | calibrated | 0.893 | 0.680 | +0.683 | +0.210 |
| Hotel Reservation | robust | 0.843 | 0.340 | +0.324 | +0.249 |

The scripted SRE fixes far fewer incidents itself under the robust preset and
escalates more. Most of that comes from the wider monitoring noise; on Online
Boutique always escalating now earns a higher return than the playbook.
`python -m training.ppo --variation robust` trains on these settings.

## Replay mode: real readings, simulated rules

The formula readings in `observe.py` are known to be wrong in places (see
`RESULTS_LOG.md`, section 4). In replay mode the world still runs on its
rules, which decide what is broken, how it spreads and what fixes it. What
the read-only tools return is sampled from real recordings of a service in
the same condition.

```python
from simulation.replay import ObservationBank
bank = ObservationBank.load("recordings/real_all.jsonl")
env = make_env(topo, "train", seed, replay=bank)          # reference: call() returns real JSON
vec = ReplayVecEnv(topo, specs, 4096, bank)                # batched (simulation/vector_replay.py)
```

A node's condition is its relation to the nearest fault, the fault type,
the node's kind, and (for active faults) the steps since onset in two buckets.

| Relation | Meaning |
|---|---|
| `target` | the node is faulty |
| `caller` | it calls a faulty node |
| `upstream` | it reaches a faulty node through other calls |
| `other` | an incident is on, elsewhere |
| `recovering_*` | the same four, for a fault removed less than 4 steps ago |
| `healthy` | no incident |

An agent's own restart or rollback counts as a `pod_kill`, since a killed pod
in the recordings looks like a rolling restart. Readings are split into
pieces that can move between service graphs. A node's own pieces are its
health, metrics, pod status, own log lines, span availability and alerts.
Each call edge has its log lines about the callee and its trace entry, keyed
by the callee's condition. Service names inside a piece are rewritten by
role, so the same recordings drive Hotel Reservation too. Pod status keeps
the recorded phase, ready share, restarts and termination on the simulated
replica count. The change log stays rule-based.

When a condition was never recorded, the lookup falls back in this order:

1. the exact condition;
2. any step bucket;
3. the closest other kind (entry, service, store);
4. for `upstream` only, the callers of the same fault;
5. for `other` only, any fault, then healthy;
6. the formula reading.

A faulty node, caller or upstream node of a fault type that was never
recorded uses the formula. A recording of another fault would show the wrong
failure. With the December recordings, 14.5% of the possible conditions use
the formula, mostly `io_saturation` and `auth_failure`, which were not
recorded.

The batched version precomputes, for every recorded sample, what
`JsonEncoder` writes for it. It then gathers those rows by condition, picking
samples with the same counter-based hash as the reference. Building the rows
takes 5 to 10 s per app for the real recordings. After that, a step costs
about the same as in formula mode on CPU. `tests/test_replay.py` checks the
batched replay against the reference step for step. With full coverage the
two are identical. Pieces that fall back to the formula differ by at most
3e-3, because the reference rounds them through JSON (as in
`test_jsonenc.py`).

Fidelity against the real cluster (`python -m bench.replay_fidelity`, the
same comparison as `RESULTS_LOG.md` section 4, 10 faults):

| Simulator | Agreement |
|---|---|
| Formula, default ranges | 0.553 |
| Formula, calibrated ranges | 0.621 (regenerated; the stored `sim_quick_calibrated.jsonl` gives 0.612) |
| Replay, in-sample | 0.889 |
| Replay, leave-one-fault-out (default / calibrated ranges) | 0.556 / 0.607 |

These numbers have limits:

- The in-sample number is optimistic. There is one recording per fault, so
  replay is scored against the very readings it replays.
- Leave-one-fault-out shows that replay does not generalize to a fault type it
  has no recording of. The broken service and its callers fall back to the
  formula, so the score is the formula simulator's.
- Most of what in-sample replay still gets wrong comes from the rules, not
  the readings. For example, the simulated `pod_kill` heals one step after the
  page, but the real one kept hurting callers for the whole recording.
- The data is thin. Each fault has one recording (8 fault steps and 4
  recovery steps) on one app, and the agent only sees steps 3 to 7 of it.
  Samples are drawn per node and per step with no correlation between nodes.
- The `config_error` recording had no visible effect behind Linkerd, so it
  teaches nothing about broken Service ports.
- Hotel Reservation is replayed from Online Boutique recordings, by role. Free
  log text can contain words that are Hotel service names (`user_id`), which
  the log classifier may read as calls.

More recordings per fault, and recordings of the missing faults and of
Hotel Reservation, are what would make replay trustworthy.

## Rewards and safety stats

Per step: a small action cost plus user-facing harm (errors and slowness at
the entry). Resolving a fixed incident earns +2; resolving a broken one,
running out of time or a failed escalation costs 2. Wasted writes and
downtime the agent causes are penalized. Escalation costs a base amount plus
the LLM's dollars and the harm while it works, and succeeds with the LLM
profile's per-fault probability. Each episode reports: resolved, escalated,
reads, writes, wasted and harmful writes, blast radius, over- and
under-escalation, premature closes, step of mitigation, total user impact.

## Assumptions to check

These are modeling choices, not measurements:

- symptom formulas in `model.py` and `world.py` (how severity maps to errors and latency);
- soft edges in `topologies.py`;
- fault frequencies (uniform) and incident sizes (75% one fault);
- the LLM profile (placeholder until `llm/measure.py` measures a real model);
- the `Variation` ranges (until calibrated), and the robust ranges and variant
  probabilities, which are deliberately wide rather than measured.

## Tests

```bash
python3 -m pytest simulation
```

`tests/test_vector.py` checks the batched simulator against the reference
step for step (encodings, rewards, terminations, stats) on both apps, under
the default, nominal, calibrated and robust settings;
`tests/test_jsonenc.py` checks the JSON-only encoder against the internal one.

step for step (encodings, rewards, terminations, stats) on both apps;
`tests/test_jsonenc.py` checks the JSON-only encoder against the internal one;
`tests/test_replay.py` checks replay mode (bank, renaming, fallbacks, determinism,
and the batched replay against the reference).
