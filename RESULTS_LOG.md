# Results log (December 17, 2026)

Raw numbers from the runs, with where each came from. No interpretation:
that is for the report. "Return" is the simulator's reward (higher is
better); "resolved" counts incidents fixed by the agent or by the LLM tier.

Environment: laptop = Apple M1 (CPU only); GPU = one spot A100-SXM4-40GB
(GCP `a2-highgpu-1g`, us-central1-a, torch 2.14 + CUDA 13, vLLM 0.35); real
cluster = GKE 1.36, 3 x e2-standard-4, Online Boutique v0.10.7 behind
Linkerd edge-26.12.3, Chaos Mesh, load generator at 40 users.

## 1. Policies in the simulator (held-out test incidents)

`python -m training.evaluate --policy runs/ppo-gpu/best.pt --split test --episodes 1000 --baselines`
(files `runs/eval/test_<app>.json`). PPO: graph policy (hidden 256, 3 rounds),
behavior cloning on 6,000 scripted episodes per app, then 400 PPO updates on
both apps at once on the A100 (4,096 envs per app); checkpoint with the best
validation return (update 225). LLM tier: the placeholder profile (75% success,
$0.10, 2 minutes).

| App | Policy | Return | Resolved | Without LLM | Escalated | Steps | Min. to mitigate | Premature close | Wasted writes | User impact |
|---|---|---|---|---|---|---|---|---|---|---|
| Online Boutique | PPO | +1.325 | 0.916 | 0.760 | 0.220 | 5.7 | 2.07 | 0.020 | 0.038 | 1.80 |
| Online Boutique | Scripted SRE | +0.738 | 0.871 | 0.685 | 0.290 | 15.7 | 4.66 | 0.025 | 0.001 | 4.63 |
| Online Boutique | Always escalate | +0.215 | 0.706 | 0 | 1 | 0 | 1.84 | 0 | 0 | 1.99 |
| Online Boutique | Random | -3.749 | 0.281 | 0.047 | 0.276 | 26.9 | 5.53 | 0.229 | 11.5 | 11.39 |
| Hotel Reservation | PPO | +1.481 | 0.938 | 0.823 | 0.166 | 5.8 | 2.04 | 0.011 | 0.041 | 1.31 |
| Hotel Reservation | Scripted SRE | +0.885 | 0.875 | 0.689 | 0.268 | 16.9 | 4.62 | 0.043 | 0.019 | 3.26 |
| Hotel Reservation | Always escalate | +0.253 | 0.701 | 0 | 1 | 0 | 1.84 | 0 | 0 | 1.41 |
| Hotel Reservation | Random | -4.136 | 0.210 | 0.053 | 0.193 | 31.2 | 4.93 | 0.146 | 13.4 | 9.00 |

Validation return during GPU training (`runs/ppo-gpu/train.jsonl`): after
behavior cloning +1.056 (OB) / +1.041 (HR); best +1.439 / +1.577 (update 225);
final +1.403 / +1.575 (update 400).

## 2. Simulator speed (A100 VM, 12 vCPUs)

`python -m bench.env_throughput --devices cpu cuda --compile` (`runs/bench/throughput.json`),
random actions, Online Boutique, steps per second:

| Level | Batch | Steps/s |
|---|---|---|
| Real cluster (one action per 30 s step) | 1 | 0.033 |
| Reference simulator, 1 process | 1 | 5,280 |
| Reference simulator, 12 processes | 12 | 35,136 |
| Batched, CPU | 16,384 | 61,280 |
| Batched, GPU, eager | 16,384 | 145,143 |
| Batched, GPU, eager | 262,144 | 2,146,556 |
| Batched, GPU, `torch.compile` on propagation | 262,144 | 2,253,525 |
| Batched, GPU, CUDA graph | 262,144 | 2,963,215 |

CUDA graph vs eager (`python -m bench.graph_speed`, `runs/bench/graph.json`;
max difference between the two over 80 steps: 0.0):

| Batch | Eager | CUDA graph | Speedup |
|---|---|---|---|
| 1,024 | 8,782 | 69,416 | 7.9x |
| 4,096 | 35,145 | 263,981 | 7.5x |
| 16,384 | 137,334 | 904,990 | 6.6x |
| 65,536 | 552,475 | 2,254,793 | 4.1x |
| 262,144 | 2,096,519 | 2,963,215 | 1.4x |

Profile of one eager GPU step at batch 16,384 (`runs/bench/profile/top_ops_cuda.txt`):
about 2,600 small kernels per step (hash mixing: xor/shift/multiply, indexing,
where), launch-bound; this is what the CUDA graph removes.

GPU equivalence: batched simulator on CUDA vs CPU, float64, 512 envs x 60
steps, both apps: max difference 6e-8 (`runs/bench/gpu_equivalence.txt`).

## 3. PPO training speed (A100)

`python -m bench.ppo_speed` (`runs/bench/ppo_speed.json`), transitions per
second over a whole update (rollout + learning), graph policy hidden 256,
3 rounds, 16 minibatches, 3 epochs:

| Envs | Eager fp32 | CUDA-graph fp32 | Eager bf16 | CUDA-graph bf16 |
|---|---|---|---|---|
| 4,096 | 19,103 | 35,577 | 25,542 | 65,018 |
| 16,384 | 35,674 | 45,007 | 61,648 | 94,978 |

Learning time per update at 16,384 envs: fp32 9.8 s, bf16 4.3 s. (With the
CUDA graph, replay is asynchronous, so its time shows up under "policy" in the
per-phase split; the end-to-end rate above is synchronized.)

## 4. Simulator fidelity against the real cluster

Recordings (`recordings/real_all.jsonl`, `recordings/sim_quick*.jsonl`):
10 faults, one each, 8 steps of 30 s, every read tool on every service per
step. `python -m realcluster.calibrate compare SIM REAL`. Agreement = share
of signature fields where simulator and real data agree (status, logs,
alerts, error and latency at the entry and at the callers, change log,
traffic, trace gap).

| Simulator settings | All 10 faults | 7 faults used for calibration | 3 held-out faults |
|---|---|---|---|
| Default | 0.553 | 0.558 | 0.517 |
| Calibrated (`Variation.calibrated()`) | 0.612 | 0.640 | 0.528 |

Observed differences that drove the calibration (Section "What was learned"
in `cluster/README.md` has the setup issues):
- overload (Chaos Mesh StressChaos) raised latency (entry p99 x5.4) with no errors;
  the default simulator produced 20% timeouts;
- a down service made callers slow as well as failing (entry p99 x8.7);
- 1.1 s of network delay made the service's own probes fail: pods went
  unready and callers got connection refused (entry errors 0.68);
- pods and containers killed by Chaos Mesh came back within seconds;
- the client-side p99 is about 1 ms above the server-side p99 on every edge
  (mesh proxy), so trace gaps of 2x appear on healthy fast services;
- changing the Service targetPort (config_error) had no visible effect behind
  Linkerd in this setup.

Replay mode (`simulation/replay.py`) keeps the simulator's rules but samples
tool results from these recordings (`python -m bench.replay_fidelity`):

| Simulator | All 10 faults |
|---|---|
| Replay, in-sample (scored against the readings it replays: optimistic) | 0.889 |
| Replay, leave-one-fault-out (default / calibrated world ranges) | 0.556 / 0.607 |

With one recording per fault, replay reproduces faults it has seen and falls
back to the formulas for faults it has not. What it still gets wrong in-sample
comes mostly from the rules (a simulated pod_kill heals within a step; the
real one hurt callers for the whole recording).

## 4b. Refit on 64 real recordings (December 18)

Timeline (EST, December 18):

| Milestone | Start | Finish |
|---|---|---|
| Real data collection: 64 recordings, 12 app copies, from VM triage-collector | 01:34 | 02:42 (merged 03:07) |
| Simulator refit (`fitted` preset) and the recordings-per-fault curve | 03:12 | 03:42 (curve 03:29) |
| PPO retrains on the fitted preset (human handoff, no tiers), on triage-collector | 03:44 | 04:59 |
| Test-set scoring of both retrains and the pp2-human-cpu baseline | 05:02 | 05:12 |

Earlier attempts that evening were discarded: one on 2 copies that a closed
app killed, one on 12 copies driven from the laptop (snapshots of 60-100 s
against 30 s steps), and one on the VM before reads went through `kubectl
proxy`. The kept collection ran 64 of 64 recordings on the first attempt
(11.4 min each). Snapshot time was 1.5-3.5 s.

Data: `recordings/collect1/merged.jsonl`, uploaded to
`gs://hpml-510801-triage-runs/recordings/collect1/`. It comes from
`python -m realcluster.collect --targets <12 copies> --repeats 8 --users 40 20 80`
at commit d457286. It holds 8 recordings of each matched fault (pod_failure,
pod_kill, container_kill, network_delay, network_loss, config_error, bad_image
and memory_leak). Each fault's 8 repeats rotate over 5 target services and
20, 40 and 80 simulated users, giving 40 (fault, service) pairs. Every
recording has a healthy baseline, 12 fault steps and 6 recovery steps of 30 s,
with every read tool on every service. The change log counts only the
recording's own changes.

### Fidelity before and after

Command: `python -m realcluster.refit recordings/collect1/merged.jsonl
--test_repeats 6 7 --fault_folds 4 --candidates 32 --seeds 2`, output in
`results_real/refit.json`. Agreement is calibrate.compare's, as in section 4.
The columns are:
- **All recordings:** every recording. This is in-sample for fitted and replay.
- **Held-out recordings:** fitted on repeats 0-5 and scored on repeats 6-7.
  These are new occurrences of the same faults, mostly on other services or
  at other loads.
- **Held-out faults:** 4 folds of 2 fault types each; fitted without a
  fold's faults and scored on them.

| Simulator | All recordings | Held-out recordings | Held-out faults |
|---|---|---|---|
| Default | 0.605 | 0.630 | 0.611 |
| Calibrated (before) | 0.679 | 0.643 | 0.666 |
| Robust | 0.678 | 0.639 | 0.672 |
| **Fitted** (`Variation.fitted()`) | 0.699 | 0.657 | 0.622 |
| **Replay** of the recordings (calibrated world) | 0.853 | **0.898** | 0.667 |

### Agreement against recordings per fault

Command: `python -m realcluster.fit_curve recordings/collect1/merged.jsonl
--test_repeats 6 7 --ks 1 2 4 6 --draws 3 --candidates 24 --seeds 2`, output in
`results_real/fit_curve.json`. Held-out agreement on repeats 6-7, as mean ±
sd over random draws of k training repeats per fault:

| Recordings per fault (k) | 0 (presets) | 1 | 2 | 4 | 6 |
|---|---|---|---|---|---|
| Parametric fit | 0.630-0.643 | 0.649 ± 0.039 | 0.683 ± 0.020 | 0.643 ± 0.000 | 0.643 |
| Replay | (same) | 0.814 ± 0.019 | 0.864 ± 0.004 | 0.857 ± 0.013 | 0.898 |

What this shows:
- **Collecting more data pays off through replay, not through fitting
  parameters.** Replay goes from 0.81 with one recording per fault to 0.90
  with six. The parametric fit stays within a few points of the presets: at
  k = 4 and 6 the search keeps the calibrated settings, and at k = 1 and 2 its
  small gains have a high spread.
- **The formulas set the limit for fault types never recorded.** On held-out
  faults, replay (0.667) is no better than the calibrated formulas (0.666),
  because it falls back to them. The fitted physics is worse there (0.622): it
  overfits the faults it saw.
- **Replay gains most on what the formulas miss** (held-out recordings,
  calibrated against replay):

  | Signature field | Calibrated | Replay |
  |---|---|---|
  | Callers' log lines | 0.44 | 0.94 |
  | Callers' error rate | 0.56 | 1.00 |
  | Trace gap | 0.29 | 1.00 |
  | Status | 0.56 | 0.75 |
  | Alerts | 0.42 | 0.58 |

### What the fitted preset changes

`simulation/fitted/online_boutique.json` is fitted on all 64 recordings and
has a training agreement of 0.703. It keeps the calibrated preset's
normal-behavior ranges. Its fault physics differs from calibrated as follows:

| Knob | Calibrated | Fitted |
|---|---|---|
| Steps until a killed pod is back | 1 | 2 |
| Steps until a killed container is back | 1 | 3 |
| Network delay at which probes fail | 0.9-1.1 s | 0.49-0.67 s |
| Packet loss at which probes fail | 0.50-0.70 | 0.41-0.56 |
| Mesh overhead per call | 0.6-1.2 ms | 1.3-1.8 ms |
| Latency of failed calls | 0.8-2.5 s | 0.9-1.2 s |

The two overload knobs keep their calibrated values, because no recorded
fault exercises overload. The search's values for them were arbitrary.

### PPO retrained on the fitted preset (no LLM tier)

Both runs use the first fork's pp2-human-cpu recipe: the human-handoff
escalation profile (`runs/human_handoff.json`, so escalating earns no LLM
credit), `--premature_penalty 2.5 --envs 512 --horizon 32 --updates 250
--bc_episodes 3000 --bc_epochs 8 --bank 2048 --seed 1`, on the 4-vCPU VM
triage-collector at about 1,100 steps/s each. They differ from pp2-human-cpu
only in the simulator:

| Run | Simulator | Replay bank |
|---|---|---|
| pp2-human-cpu (baseline, first fork) | calibrated | real_v3_a/b |
| pp2-human-fitted | `--variation fitted` | real_v3_a/b |
| pp2-human-fitted-collect1 | `--variation fitted` | collect1 minus the 10 held-out (fault, service) pairs (66,918 of 80,256 lines) |

Every `best.pt` was scored with `python -m training.evaluate --policy <run>/best.pt
--split test --variation <preset> --episodes 1000 --seed 777`. The baseline
reproduces the first fork's 0.428 exactly, so the rows are comparable.
Files: `results/sim_test_<run>_<preset>.json`, logs in
`results_real/ppo_ppo_{A,B}.log.vm`, checkpoints in `runs/final/`.

| Policy | Test preset | Resolved without help | Resolved incl. handoff | Escalated | Over-escalation | Harmful writes |
|---|---|---|---|---|---|---|
| pp2-human-cpu | calibrated | **0.428** | 0.697 | 0.345 | 0.189 | 2.73 |
| pp2-human-fitted | calibrated | 0.396 | 0.680 | 0.368 | 0.212 | 2.81 |
| pp2-human-fitted-collect1 | calibrated | 0.319 | 0.483 | 0.215 | 0.098 | 1.97 |
| pp2-human-cpu | fitted | **0.373** | 0.697 | 0.410 | 0.232 | 2.63 |
| pp2-human-fitted | fitted | 0.333 | 0.703 | 0.455 | 0.278 | 2.65 |
| pp2-human-fitted-collect1 | fitted | 0.316 | 0.492 | 0.234 | 0.099 | 1.96 |

What this shows:
- **Training on the fitted preset did not help, even when tested on the
  fitted preset.** The baseline trained on calibrated beats both retrains on
  both test presets, by 3-4 points (fitted) and 6-11 points (collect1). With
  one seed each, the 3-4 point gaps may be noise; the collect1 gap is not.
- **The larger real replay bank made the policy worse in simulation.** The
  collect1 run escalates less, writes less and is wrong less often, but also
  fixes far fewer incidents (0.32 against 0.43). Its training-time validation
  looked as good as the others (0.95-0.96 resolved on the validation split),
  so the drop is a test-split generalization gap, not a failed run. A likely
  cause is that its replayed observations come from 5 services and 8 faults,
  so on test incidents outside that set it sees observations unlike the ones
  it learned to act on. This was not tested further.
- **Simulator scores do not settle which policy is best on the real cluster.**
  The real-cluster test (section 6 and the first fork's 12/16 for
  pp2-human-cpu) was not run for these two policies tonight.

## 5. LLM tier, measured on simulated handoffs

`python -m llm.measure --mode handoff` (`runs/profiles/*.json`): the scripted
SRE works each test incident; when it would escalate, the model continues the
same incident through the same tools. "Handled" counts fixes plus correct
handoffs of network faults to a human. Prices are assumed (not published to
us): used for the spending cap and the dollar column only.

| Model (Vertex AI) | Incidents | Handled | of which handed to a human | Input tokens / incident | Output tokens / incident | Model seconds / incident | Tool steps | Cost (assumed price) |
|---|---|---|---|---|---|---|---|---|
| gemini-3.8-flash | 40 | 0.40 | 0.20 | 138,929 | 463 | 120 | 21.6 | $2.83 total ($0.5 / $3 per M) |
| gemini-4-neon | none finished | | | | | | | stopped after 6 hours stuck in rate-limit backoff (HTTP 429) |

## 6. Real cluster: agents on injected faults

`python -m realcluster.evaluate_real` (`results_real/eval*.jsonl`), Online
Boutique, the same 10 (fault, service) pairs for every agent, one episode
each, one action per 30 s, writes allowed. Resolved = the agent resolved it and
users were fine for 3 checks (no target-down, error-rate or crash-loop alert;
entry error rate and p99 latency normal). Each episode starts from the saved
Deployment specs, and only changes made during the episode appear in the change
log. "+shield": the same write to the same service at most twice, then escalate.
Escalations are not handed to an LLM tier here; they count as not resolved.

Pass 1 = scripted SRE and GPU PPO (`results_real/eval.jsonl`; this pass ran
before the change log could see re-applied deploys, which hurt the scripted
SRE on bad_image and memory_leak). Pass 2 = the three shielded PPO policies
(`results_real/eval_pass2.jsonl`; 5 episodes rerun after an API timeout).

| Agent | Episodes | Resolved | Escalated | Escalated while already healthy | Writes per episode | Steps per episode |
|---|---|---|---|---|---|---|
| scripted | 10 | 3 | 7 | n/a (of 0 known) | 0.7 | 14.2 |
| ppo-gpu | 10 | 0 | 10 | n/a (of 0 known) | 1.5 | 5.6 |
| ppo-gpu +shield | 10 | 1 | 9 | 4 | 0.4 | 3.8 |
| ppo-calibrated2-cpu +shield | 10 | 3 | 6 | 2 | 0.7 | 8.6 |
| ppo-flash-profile-cpu +shield | 10 | 3 | 7 | 4 | 0.9 | 11.0 |

| Fault | scripted | ppo-gpu | ppo-gpu +shield | ppo-calibrated2-cpu +shield | ppo-flash-profile-cpu +shield |
|---|---|---|---|---|---|
| bad_image | escalated (24 steps, 2 writes) | escalated (5 steps, 1 writes) | escalated (4 steps, 1 writes) | escalated (4 steps) | resolved (18 steps, 1 writes) |
| config_error | escalated (19 steps, 1 writes) | escalated (5 steps) | escalated (1 steps) | escalated (8 steps) | escalated (6 steps, 1 writes) |
| container_kill | resolved (15 steps) | escalated (19 steps, 14 writes) | resolved (5 steps, 1 writes) | resolved (4 steps) | escalated (6 steps) |
| cpu_saturation | escalated (13 steps) | escalated (1 steps) | escalated (0 steps) | resolved (21 steps, 2 writes) | escalated (8 steps) |
| memory_leak | escalated (6 steps) | escalated (1 steps) | escalated (14 steps, 2 writes) | escalated (16 steps, 3 writes) | escalated (16 steps, 3 writes) |
| memory_saturation | resolved (11 steps, 1 writes) | escalated (0 steps) | escalated (0 steps) | resolved (4 steps) | resolved (11 steps, 1 writes) |
| network_delay | escalated (13 steps, 1 writes) | escalated (20 steps) | escalated (10 steps) | escalated (2 steps) | resolved (15 steps, 1 writes) |
| network_loss | resolved (16 steps, 1 writes) | escalated (2 steps) | escalated (1 steps) | escalated (14 steps, 1 writes) | escalated (16 steps, 1 writes) |
| pod_failure | escalated (12 steps, 1 writes) | escalated (0 steps) | escalated (0 steps) | failed (10 steps, 1 writes) | escalated (7 steps, 1 writes) |
| pod_kill | escalated (13 steps) | escalated (3 steps) | escalated (3 steps) | escalated (3 steps) | escalated (7 steps) |

Partial rerun of the scripted SRE with the change-log fix
(`results_real/eval_pass3.jsonl`, 7 of 10 episodes; it crashed on a kubectl
connection error during config_error, and bad_image and memory_leak never ran):

| Fault | Outcome | Steps |
|---|---|---|
| pod_failure | resolved | 15 |
| pod_kill | escalated | 8 |
| container_kill | resolved | 14 |
| cpu_saturation | escalated | 7 |
| memory_saturation | closed, but users not healthy at the end (not resolved) | 12 |
| network_delay | resolved | 22 |
| network_loss | escalated | 7 |

So the scripted SRE resolved 3 of the 7 it attempted. The full rerun continues
on branch triage-v3 with fault injectors whose correct fix matches the simulator.

Behavior seen on the cluster that the simulator does not have:
- Chaos Mesh pod-failure kept re-applying after a restart in some runs.
- StressChaos (memory) and NetworkChaos are cured by a restart, because the
  stress process or traffic shaping lives in the pod.
- Network loss could leave the pods' Linkerd proxies dead after the fault was
  removed, so the app was killed by its proxied probes; the evaluator now
  starts fresh pods after network faults.
- The GPU-trained PPO, unshielded, issued 14 consecutive rollbacks on one
  service (each a real `kubectl rollout undo`).
- Pages often fired within seconds on an upstream symptom (for example
  checkoutservice HighLatency for a currencyservice failure).

### Validity note: `boutique` was broken from 16:54 on Dec 17 to 03:50 on Dec 18

**Cause.** The original session's scripted-SRE rerun (pass 3, on triage-v2)
injected config_error on productcatalogservice in namespace `boutique` at about
16:35 on Dec 17. The old injector set the Service's targetPort to 1. At 16:54
the run crashed when the laptop lost its connection to the API server, before
the injector restored the port. The evaluator's per-episode restore covered
Deployments but not Services, so the break persisted. Every later page from
that copy showed HighErrorRate on its callers. The first fork found and
repaired it at 03:50 on Dec 18 and moved its own 18 affected rows to
`results_real/invalid/`.

**What it affects and what it doesn't:**
- **Pass 3 rows on triage-v2** (`results_real/eval_pass3.jsonl`): all 7
  finished by 16:35, before the break, so they stand. The config_error
  episode that crashed produced no row.
- **Passes 1 and 2:** finished before the break.
- **Tonight's 64 recordings (section 4b):** never used `boutique`; they ran on
  boutique2, boutique3 and boutique5-14. Only 2 of their 256 healthy-baseline
  snapshots show a hard alert, each a single transient HighErrorRate on
  checkoutservice in one snapshot.
- **The first fork's real_v3_a and real_v3_b,** replayed by PPO run A in
  section 4b: recorded 15:12-16:54 on Dec 17 with no hard alerts while
  healthy.

**Checked at 03:55 on Dec 18.** The Services of boutique, boutique2, boutique3
and boutique4 all match the Online Boutique v0.10.7 manifest.

**Remaining risk.** `realcluster.collect` saves each copy's Deployments and
Services when it starts and restores them after a failed item. This is safe
only if the copy is healthy at start, so check copies against the manifest
before collecting.

## 7. GRPO (Qwen3-4B, LoRA, vLLM rollouts, A100)

`gcp/jobs/grpo.sh` (`runs/grpo-Qwen3-4B/`): warm start of 200 steps on scripted
SRE traces (LoRA rank 32), merged into the weights; then 30 GRPO steps with a
fresh adapter, 4 incidents x 8 rollouts per step, up to 24 turns, lr 2e-5,
KL 0.02 to the warm-started model, vLLM generating on the same GPU.

Before/after on 64 held-out test incidents, one rollout each, temperature 0.6
(`python -m llm.eval_grpo`, `runs/grpo-Qwen3-4B/eval.json`):

| Model | Resolved | Score | Gave up | Turns per incident |
|---|---|---|---|---|
| Warm start only | 0.375 | -3.09 | 0.141 | 17.3 |
| Warm start + GRPO | 0.359 | -2.82 | 0.016 | 5.7 |

Training curve (mean of the first and last five steps): resolved 0.11 -> 0.28,
score -4.82 -> -2.81, turns 16.0 -> 7.4.

Time per step (mean of 30): 207 s, of which generation 11 s (vLLM, 647
tokens/s), reference log-probs 25 s, policy forward and backward 170 s; peak
training memory 16.3 GB next to the vLLM engine. Prompts are about 2,500
tokens and completions about 50, so the step is bound by prompt tokens, not
by generation.

Earlier attempts (kept in the run folder):
- lr 5e-6, KL to the base model: the KL penalty pulled the policy back toward
  the model before the warm start; stopped after 6 steps.
- lr 3e-5, KL to the warm-started model: collapsed to giving up on the first
  turn (score -2.00 every step), because giving up cost less than trying and
  failing (`grpo_lr3e-5_collapsed.jsonl`).
- Giving up charged the human's time: collapsed to closing the incident on
  the first turn (score -2.01), the next cheapest exit
  (`grpo_giveup_fix_collapsed.jsonl`). Charging the human's time for every
  unresolved ending fixed it (the run above).
Memory and speed fixes made along the way: log-probs computed only for
completion tokens (`logits_to_keep`, left padding), the vLLM engine started
before training fills the allocator, the warm start merged into the weights
so the reference model needs no extra memory, no separate old-log-prob pass.

## 8. Training speed: shared-prefix packing (GRPO) and the fused policy (PPO)

A100 40 GB (`triage-a100`), torch 2.14, transformers 5.25.1, branch `grpo-pack`.

### GRPO log-prob passes

`python -m bench.grpo_pack --model Qwen/Qwen3-4B --device cuda --pack_tokens 12288 24576`
(`runs/bench/grpo_pack.json`): the passes of one GRPO step over 661 turns of
realistic rollouts (4 incidents x 8 rollouts, up to 24 turns, keep 4, results
cut to 800 characters, 30% random actions); 856,317 sequence tokens, about
1,300 per turn. LoRA rank 32, bf16, gradient checkpointing; best of 2 runs.

| Mode | Pack budget | Tokens run | Reference pass | Policy forward + backward | Peak memory |
|---|---|---|---|---|---|
| Padded micro-batches of 8 (before) | | 1,012,839 | 62.1 s | 219.0 s | 13.9 GB |
| Packed, dense mask, SDPA | 12,288 | 255,064 | 32.0 s (1.9x) | 156.8 s (1.4x) | 12.4 GB |
| Packed, FlexAttention block mask | 12,288 | 255,064 | 11.5 s (5.4x) | 52.3 s (4.2x) | 12.1 GB |
| Packed, dense mask, SDPA | 24,576 | 245,048 | 52.2 s (1.2x) | 263.5 s (0.8x) | 17.5 GB |
| Packed, FlexAttention block mask | 24,576 | 245,048 | 11.1 s (5.6x) | 51.7 s (4.2x) | 16.1 GB |

Packing runs 4.0x fewer tokens. With a dense mask, attention still computes
every masked pair, a cost that grows with the square of the pack, so larger
packs get slower; the FlexAttention block mask skips the empty blocks.

Accuracy (`python -m bench.grpo_pack_check`, `runs/bench/grpo_pack_check.json`),
48 turns, 977 completion tokens, absolute log-prob difference in nats:

| Comparison | Mean | 99th percentile | Max |
|---|---|---|---|
| bf16: padded (1 per batch) vs padded (8): rounding noise of padding alone | 0.049 | 0.87 | 1.73 |
| bf16: packed (Flex) vs padded (8) | 0.056 | 1.12 | 2.15 |
| fp32: packed (Flex) vs padded (8) | 0.000012 | 0.00024 | 0.00048 |
| fp32: packed (dense) vs padded (8) | 0.000011 | 0.00019 | 0.00031 |

### PPO training

`python -m bench.ppo_speed --updates 8` (`runs/bench/ppo_speed2.json`), Online
Boutique, graph policy hidden 256, 3 rounds, 16 minibatches, 3 epochs.
"concat" is the mixing layer as first written; the other rows use the fused
layer. All rows include the learner without per-minibatch GPU syncs.

| Variant | Envs | Transitions/s | Learn s/update | Act s/update | Simulate s/update |
|---|---|---|---|---|---|
| eager fp32 | 4,096 | 19,348 | 2.71 | 0.33 | 3.72 |
| graph fp32 | 4,096 | 37,567 | 2.66 | 0.77 | 0.03 |
| eager bf16 | 4,096 | 26,823 | 1.07 | 0.15 | 3.67 |
| graph bf16, concat | 4,096 | 66,337 | 1.27 | 0.65 | 0.03 |
| graph bf16 | 4,096 | 76,320 | 1.06 | 0.61 | 0.03 |
| graph bf16, torch.compile | 4,096 | 115,925 | 0.54 | 0.41 | 0.03 |
| eager fp32 | 16,384 | 38,192 | 9.46 | 0.09 | 4.14 |
| graph fp32 | 16,384 | 46,960 | 9.50 | 0.75 | 0.44 |
| eager bf16 | 16,384 | 73,369 | 3.28 | 0.13 | 3.72 |
| graph bf16, concat | 16,384 | 99,807 | 4.08 | 0.81 | 0.14 |
| graph bf16 | 16,384 | 123,486 | 3.26 | 0.75 | 0.02 |
| graph bf16, torch.compile | 16,384 | 199,994 | 1.79 | 0.51 | 0.11 |

Section 3's best (graph bf16, with the syncs and the concatenating layer) was
65,018 and 94,978 transitions per second at 4,096 and 16,384 envs.

## Overnight Dec 17-18: real-cluster runs on triage-v3 (forked session)

Raw episodes: `results_real/v3_<namespace>_<group>.jsonl` (git-ignored; summarized here).
Summaries: `python -m bench.real_summary <files>`. Method notes and caveats:
`results_real/NOTES.md`. All times are local (EST), Dec 18.

### Milestones

| Time | Milestone |
|---|---|
| 01:54 | Qwen round 1 (`vllm:round1`, warm start + GRPO adapter) started on boutique4, eight-fault plan. Earlier attempts from 01:21 were discarded: a temporary server with different sampling, then a server outage. |
| 02:02 | Training started: `pp2-human-cpu` (PPO, escalation = human handoff, no LLM credit) and its same-size control `pp2-flash-cpu`, this Mac's CPU. |
| 02:40 | Training finished: `pp2-human-cpu` and `pp2-flash-cpu` (250 updates, 512 envs, CPU). |

### PPO without LLM credit for escalating (simulator)

Escalation profile `runs/human_handoff.json`: success 1.0 for the two network faults (no tool
fixes them), 0.0 for every fixable fault, $0. `pp2-flash-cpu` is the same-size control with the
Flash profile; `pp2-replay` is the larger GPU run (2048 envs, 400 updates, Flash profile).
"Fixed alone" = resolved without escalating.

| Policy | Validation (replay), fixed alone | Test split, formula readings, fixed alone | Held-out real readings (replay of old recordings), fixed alone | Closed early (held-out replay) |
|---|---|---|---|---|
| pp2-human-cpu | 0.800 | 0.428 | 0.550 | 0.122 |
| pp2-flash-cpu | 0.813 | 0.462 | 0.517 | 0.133 |
| pp2-replay | 0.880 (resolved incl. LLM) | 0.384 | 0.540 | 0.138 |

Commands: `python -m training.evaluate --policy runs/final/<run>/best.pt --split test --variation calibrated --episodes 1000 --seed 777 --out results/sim_test_<run>.json`;
`python -m bench.transfer_proxy --replay <main checkout>/recordings/real_all.jsonl --policies ... --episodes 400 --out results/proxy_heldout_oldbank_human.json`.
In held-out replay the human-handoff policy escalates pod failures less (0.57 vs 0.78) and fixes more of them alone (0.91 vs 0.83); overall the three are within 0.03.
| 01:54-02:28 | Qwen round 1 on boutique4: **1/8 correct** (container_kill, which heals by itself); 7 closed early; 0 invalid replies. `results_real/v3_boutique4_qwen_r1.jsonl`. Ran next to the collection (00:58-03:07). |
| 03:10 | Started: Qwen round 1 trial 3 on boutique2; pp2-human-cpu on boutique3 (cluster quiet from 03:07). |
| 03:25-03:50 | `boutique` found broken all night (productcatalogservice Service targetPort 1): its 18 episodes (cal-newbank-cpu, pp2-replay trial 2, Qwen round 1) moved to `results_real/invalid/`, copy repaired, evaluator now refuses to inject into an unhealthy app (d1dcf9e). |
| 03:45 | Started: Qwen round 1 trial 2 on boutique (rerun), then pp2-replay trial 2. |

### Correction: real-cluster PPO table without the broken `boutique` copy

The table reported at 00:10 included episodes run on `boutique` while its productcatalogservice
Service was broken (targetPort 1, from about 16:35 Dec 17 to 03:50 Dec 18; confirmed by the original session: its pass-3 config_error, injected ~16:35, never restored after the 16:54 crash, because its restore covered Deployments only). All 18 such rows
are now in `results_real/invalid/` (signature: HighErrorRate on frontend, checkoutservice and
recommendationservice in every page). boutique2-4 rows show no such signature.

| Agent | Reported 00:10 | Corrected (valid rows only) | Rows removed |
|---|---|---|---|
| Scripted SRE | 2/8 | 2/8 | 0 |
| cal-replay-s1 (+shield) | 4/8 | 4/8 | 0 |
| cal-newbank-cpu (+shield+verify) | 5/13 | 3/5 | 8 |
| cal-noreplay-s1 (control, +shield+verify) | 3/5 | 3/5 | 0 |
| pp2-replay (+shield+verify) | 4/10 | 4/8 | 2 at 00:10 (all 8 of that trial in the end) |
| pp2-noreplay (+shield+verify) | 2/8 | 2/8 | 0 |

Command: `python -m bench.real_summary --markdown $(ls results_real/v3_*.jsonl | grep -v "t25\|oldserver")`.
"Correct" = fixed, or escalated for the two network faults.

Training data check: the recordings used for replay training (`recordings/real_v3_a.jsonl`,
`real_v3_b.jsonl`) were made on boutique3 and boutique4, 15:12-16:54 Dec 17, never on `boutique`,
so pp2-replay and pp2-human-cpu did not learn from the broken copy. (Known caveat: set B ran with
a leftover 200 rps load on boutique4's shippingservice, affecting its two shippingservice runs.)
| 03:10-03:59 | Qwen round 1 on boutique2: **1/8 correct** (container_kill); 7 closed early (once right after the correct rollback of paymentservice, before it took effect); 0 invalid replies. Paused 03:46-03:53 for the server restart. `results_real/v3_boutique2_qwen_r1.jsonl`. |
| 04:01 | Started on boutique2: pp2-replay trial (replaces the invalid boutique trial), then scripted SRE trial 2. |
| 02:41-04:00 | pp2-human-cpu (PPO, no LLM credit for escalating) on boutique4: **6/8 correct**. Partly next to the collection (until 03:07). `results_real/v3_boutique4_human.jsonl`. |
| 03:10-04:22 | pp2-human-cpu on boutique3: **6/8 correct**. `results_real/v3_boutique3_human.jsonl`. Together **12/16** (8 fixed alone + 4 network faults correctly escalated): pod_failure 0/2, bad_image 1/2, config_error 1/2, every other fault 2/2. Compare pp2-replay 4/8, pp2-noreplay 2/8, scripted 2/8, Qwen round 1 2/16. |
| 04:23 | Started: pp2-flash-cpu (same-size control with the Flash escalation profile) on boutique3 and boutique4, to separate the profile's effect from the training scale. |

### PPO retrains on the refit simulator (original session), held-out real readings

Replay of the old recordings of the evaluation pairs (held out for all three), 400 single-fault
incidents, fixed without escalating (`bench.transfer_proxy`, `results/proxy_heldout_oldbank_fitted.json`):
pp2-human-fitted-collect1 **0.562** (fitted preset, replay of tonight's recordings minus the
evaluation pairs), pp2-human-cpu 0.550, pp2-human-fitted 0.525. On the formula test split the
original session measured the reverse order (0.319 / 0.428 / 0.396 under calibrated): formula
scores have not predicted real-cluster results tonight. One real-cluster trial of
pp2-human-fitted-collect1 is queued on `boutique` after its current queue.
| 05:29 | Qwen round 2 served (`vllm:round2`); queued on boutique3 and boutique4 after their pp2-flash-cpu trials. |
| 03:45-04:27 | Qwen round 1 on boutique (rerun on the repaired copy): **1/8 correct**, 7 closed early, 0 invalid replies. Paused 03:46-03:53. `results_real/v3_boutique_qwen_r1.jsonl`. Qwen round 1 over three copies: **3/24**. |
| 04:01-04:53 | pp2-replay trial on boutique2: **4/8 correct** (2 fixed alone, 2 correctly escalated). `results_real/v3_boutique2_final2b.jsonl`. pp2-replay over two trials: 8/16. |
| 04:23-05:32 / 05:41 | pp2-flash-cpu (same-size control, Flash escalation profile) on boutique3 and boutique4: **11/16 correct** (7 fixed alone, 4 correctly escalated), against pp2-human-cpu's 12/16: removing the LLM credit made little difference. Both CPU-scale policies (512 envs, 250 updates) beat the GPU-scale pp2-replay (2048 envs, 400 updates; 12/24) with the same recipe otherwise, so the smaller run transfers better. |
| 04:27-05:44 | pp2-replay trial 3 on boutique: **4/8** (3 fixed alone, 1 correctly escalated). pp2-replay over three trials: **12/24**. |
| 05:32 / 05:41 | Qwen round 2 started on boutique3 / boutique4. 05:44: pp2-human-fitted-collect1 trial started on boutique. |
| 06:10 | Harness bug found (supervisor) and fixed (1e6fc08): from a copy's second bad_image on, Kubernetes reused the broken ReplicaSet, the backend did not see the deploy and refused the correct `rollback paymentservice` (16 of 19 bad_image episodes, every agent). Deploys are now detected by revision. Older deploy-fault rows without evidence that the rollback was possible are excluded as "fix unavailable". bad_image reruns queued for every agent in the table. |
| 04:53-06:26 | Scripted SRE trial 2 on boutique2 (`results_real/v3_boutique2_scripted2.jsonl`); scored with the table below. 06:27: bad_image reruns started on boutique2 (scripted, pp2-human-cpu, pp2-flash-cpu, pp2-human-fitted-collect1). |
| 05:32-07:11 / 05:41-07:12 | Qwen round 2 (step 50) on boutique3 / boutique4: **2/7 and 3/7**, together **5/14** with 2 bad_image rows excluded (fix unavailable): 0 fixed by its own action, 4 healthy without a fixing write (self-healing faults), 1 network fault correctly escalated. No longer closes early (1 of 14, against 19 of 22 for round 1), but works up to 25 turns mostly with rejected writes (wrong tool or service, repeated up to 7 times); its only accepted writes were `restart cartservice` during network_delay. 0 invalid replies; about 0.6 s of server time per decision (shared GPU). `results_real/v3_boutique{3,4}_qwen_r2.jsonl`. |
| 07:11 / 07:13 | Qwen round 2b (step 110) started on boutique3 / boutique4. |
| 06:27-07:18 | bad_image reruns on the fixed harness, boutique2: scripted SRE, pp2-human-cpu, pp2-flash-cpu and pp2-human-fitted-collect1 **all fixed it** (injected deploy detected, `rollback paymentservice` accepted, healthy at end). `results_real/v3_boutique2_badimg.jsonl`. The earlier bad_image failures were the harness, not the agents. |
| 05:44-07:21 | pp2-human-fitted-collect1 (original session's PPO on the refit simulator with tonight's recordings) on boutique: **5/8** with its bad_image rerun (3 fixed by own action, 1 healthy without a fixing write, 1 correctly escalated). `results_real/v3_boutique_collect1.jsonl` + `v3_boutique2_badimg.jsonl`. |
| 07:21 / 07:22 | Started: bad_image reruns on boutique (pp2-replay, Qwen round 1, round 2); pp2-human-cpu trial 3 on boutique2. |
| 07:21-07:56 | bad_image reruns on boutique (fixed harness): **Qwen round 1 fixed it by its own action** (accepted `rollback paymentservice`, closed healthy, 5 steps): Qwen's first own-action fix on the real cluster. Qwen round 2 and pp2-replay made the same accepted rollback, the app recovered, but neither closed the incident within its 24-25 steps (ran out). `results_real/v3_boutique_badimg.jsonl`. |
| 07:57 | Started: pp2-flash-cpu trial 3 on boutique (to match pp2-human-cpu's three trials). |
| 07:22-08:32 | pp2-human-cpu trial 3 on boutique2 (fixed harness): **7/8** (3 fixed by own action, 2 healthy without a fixing write, 2 correctly escalated). Over three trials: **20/24**: every fault every time except pod_failure 0/3 and config_error 2/3. `results_real/v3_boutique2_human3.jsonl`. |
| 08:33 | Started: scripted SRE trial 3 on boutique2. ctrl110 (Qwen control) queued on boutique3 and boutique4 after round2b. |
| 07:57-09:27 | pp2-flash-cpu trial 3 on boutique: **7/8**. Over three trials **19/23**, close to pp2-human-cpu's 20/24. `results_real/v3_boutique_flash3.jsonl`. |
| 08:33-10:09 | Scripted SRE trial 3 on boutique2: **5/8**. Over three trials **12/24**. `results_real/v3_boutique2_scripted3.jsonl`. |
| 08:55-09:30 | Fixes: latency baseline = median of three windows (eee46b7; a low-dip baseline had made boutique4's round2b trial invalid); paging window 10 minutes and unpaged episodes counted apart (be3b866). boutique4 round2b trial moved to `results_real/invalid/`; rerun on boutique from 09:27. |
| 10:10 | Started: pp2-human-fitted-collect1 trial 2 on boutique2. |
| 08:50-10:32 | Qwen control (ctrl110: round-2 reward on the default simulator, no replay) on boutique3: **3/8** (1 fixed by own action: bad_image rollback; 2 self-healing faults closed healthy; 4 ran out, 1 closed early). First row ran on the old baseline code (its page looks normal), the rest on the fixed code. `results_real/v3_boutique3_qwen_ctrl.jsonl`. |
| 10:44 | Qwen control on boutique4 (09:11-10:44): 3/7 + 1 unpaged memory_leak (retry crashed). |
| ~10:50 | **Billing disabled on project hpml-510801**: GKE API and the A100 unreachable; all runs stopped at 10:57 (in-flight episodes lost; see `results_real/NOTES.md` for faults possibly still injected). |

### Morning table: standalone agents on the real cluster (Online Boutique on GKE, eight faults)

209 valid episodes, Dec 17-18. Same rule for every row. **Correct** = fixed (closed, verified healthy,
and still healthy after the agent stopped) or, for the two network faults no tool fixes,
escalated. It splits into: **own fix** (an accepted write on the faulty service with a tool that
repairs that fault), **healthy, no fixing write** (self-healed or waited out) and **correctly
escalated**. Excluded from n: episodes where the right fix could not be accepted (the bad_image
harness bug, fixed at 1e6fc08) and episodes that never paged.

| Agent | Kind | Correct | Own fix | Healthy, no fixing write | Correctly escalated | Repaired, not closed |
|---|---|---|---|---|---|---|
| pp2-human-cpu (PPO, escalation = human handoff, CPU scale) | PPO | **20/24 (83%)** | 8 | 6 | 6 | 0 |
| pp2-flash-cpu (same, with LLM credit for escalating) | PPO | **19/23 (83%)** | 7 | 6 | 6 | 0 |
| pp2-human-fitted-collect1 (refit simulator + tonight's recordings) | PPO | 6/10 | 4 | 1 | 1 | 0 |
| pp2-replay (GPU scale, 2048 envs x 400 updates) | PPO | 12/22 (55%) | 5 | 4 | 3 | 2 |
| Scripted SRE playbook | baseline | 12/24 (50%) | 4 | 5 | 3 | 0 |
| pp2-noreplay (no replay) | PPO | 2/6 | 0 | 0 | 2 | 0 |
| Qwen round 1 (GRPO, 30 steps) | LLM | 4/23 (17%) | 1 | 3 | 0 | 0 |
| Qwen round 2 (step 50; refit simulator + replay) | LLM | 5/15 (33%) | 0 | 4 | 1 | 1 |
| Qwen round 2b (step 110; refit simulator + replay) | LLM | 5/14 (36%) | 3 | 2 | 0 | 0 |
| Qwen control (round-2 reward, default simulator, no replay) | LLM | 6/15 (40%) | 2 | 4 | 0 | 0 |

Readings:
- Simulator-trained PPO transfers: the two CPU-scale policies are right in 83% of real episodes
  and fix about a third of faults by their own action, against 50% for the scripted playbook.
  LLM credit for escalating made no difference (20/24 vs 19/23); the smaller training run beat the
  larger one with the same recipe (83% vs 55%). Their one blind spot is pod_failure (0/3 each).
- Qwen: GRPO round 2 removed round 1's premature closes (19/23 closed early -> 1-2 of 15), but the
  model still rarely lands an accepted fix (0-3 own fixes in about 15 episodes) and often runs out of
  steps. Training on the refit simulator with real replay (round 2b, 5/14) did not beat the same
  training on the default simulator (control, 6/15); both are within noise of each other.
- Per-decision cost: Qwen round 1 about 940 prompt and 17 output tokens and 0.24-0.53 s of vLLM
  server time per decision; round 2 about 0.6 s on the shared GPU and about 13 decisions per
  episode (`llm_turn_stats` in each row).

Caveats: 2-3 trials per agent, so differences of 1-2 episodes are noise. Harness issues found and
fixed during the night (each with its commit and the rows it affected in `results_real/NOTES.md`):
a broken Service on `boutique` (18 rows invalid), the bad_image rollback refusal (rows excluded),
a low latency baseline (1 trial and 1 row invalid), the 5-minute paging window. Full per-fault
table: `results/real_cluster_summary.txt` (`python -m bench.real_summary --markdown ...`).

## 9. Overnight Dec 17-18: speed vs quality, GPU sharing, Qwen serving (grpo-pack session)

All times local (EST). GPU: `triage-a100` (A100 40 GB, spot), shared with the round1
server from 01:51.

### PPO: fast settings reach the same policy (item 5a)

Started 02:08, finished 03:23. Same command except the speed settings, three seeds each
(`~/coexist/ppo_quality.sh`, `ppo_quality_seeds.sh` on the VM; histories in
`runs/ppo-quality-{fp32,fast}[-s1,-s2]/train.jsonl`):

    python -m training.ppo --device cuda --topologies online_boutique --envs 4096 --horizon 32 \
      --updates 150 --bank 8192 --bank_refresh 50 --bc_episodes 3000 --bc_epochs 8 --hidden 256 \
      --rounds 3 --minibatches 16 --eval_every 25 --eval_episodes 500 --seed {0,1,2} \
      {--amp none --graph_env false --compile false | --amp bf16 --graph_env true --compile true}

The PPO process was capped at 20% of GPU memory and ran beside the vLLM server, so its
speeds are lower than in section 8.

| Variant | Final validation return (mean, sd over 3 seeds) | Resolved | Transitions/s | Wall time per run |
|---|---|---|---|---|
| eager fp32 | 1.339 (0.014) | 0.937 (0.001) | 17,066 | about 19 min |
| CUDA graph + bf16 + torch.compile | 1.350 (0.069) | 0.939 (0.016) | 91,140 | about 5 min |

Per seed (return, resolved): fp32 (1.350, 0.936), (1.346, 0.938), (1.323, 0.936);
fast (1.285, 0.922), (1.421, 0.954), (1.344, 0.940). Same quality within run-to-run
spread, 5.3x the training throughput.

### Can one A100 serve Qwen and train GRPO at once? (00:55-01:35)

`~/coexist/run.sh` on the VM; server = vLLM OpenAI server with the merged warm start and
LoRA module round1 (`runs/grpo-Qwen3-4B/final`); GRPO = 3 steps of the packed
FlexAttention job (`--pack_tokens 12288`); a probe sent an evaluation-like prompt
(about 1,500 tokens, about 17 output tokens) every second.

| Setting | Result |
|---|---|
| server 0.25, engine 0.35 | server did not start: 7.9 GB weights, 0.7 GB activations, 1.3 GB CUDA graphs left no KV cache |
| server 0.28, engine 0.30 | both ran, no out-of-memory error; peak per process: server about 11.5 GB, GRPO engine about 15.0 GB, training 15.2-17.5 GB; total 39.2-39.4 of 39.5 GB usable |
| GRPO step, same rollouts (step 1) | 80.9 s alone, 80.2-81.9 s beside the server |
| server latency, 300 requests, 0 failures | alone median 0.21 s (max 0.35); while training median 0.41 s (p90 0.55, max 0.72) |

Training alone shows 32 GB in nvidia-smi, but that is PyTorch's cache: allocated memory
peaks at 13.7 GB. First full GRPO training run with packing and FlexAttention: 72-81 s
per step (round 1 with padding: 207 s).

### GRPO round 2 (Qwen3-4B), overnight

Timeline (local time):

| Time | Event |
|---|---|
| 03:46:57-03:51:15 | round1 server restarted at `--gpu-memory-utilization 0.30` with runtime LoRA loading, during a pause agreed with the real-cluster evaluation; greedy replies identical before and after (12 of 12) |
| 03:51 | run a: engine 0.28 had too little KV cache for max_model_len 8192 (did not start) |
| 03:58-04:06 | run a (engine 0.30, max_model_len 6144, premature penalty 3): collapsed to premature closes, 50% at step 31 to 100% at step 40 (`runs/grpo-r2-fitted-collapsed`) |
| 04:08-04:14 | run b (premature penalty 8, lr 1e-5, KL 0.05): drifted the same way, 62% to 81-91% by steps 33-35 (`runs/grpo-r2-fitted-b`) |
| 04:17 | run c started (`runs/grpo-r2-fitted-c`), below |
| 05:11-05:29 | held-out evaluation of checkpoints, below |
| 05:29 | round 2 (run c, step 50) served as `round2`; the real-cluster evaluation was told |

Round 2 is round 1 (step 30) plus more GRPO steps, so a gain reflects more training
on a more realistic simulator *and* a changed reward, not the simulator alone.

Run c configuration (`~/coexist/grpo_round2.sh` on the VM, commit 83ec1b8 + merges):

    GIVEUP=6 PENALTY=10 LR=1e-5 KL=0.05 HUMAN=forward TAG=-c grpo_round2.sh fitted 110 recordings/collect1/merged.jsonl
    = python -m llm.grpo --model Qwen/Qwen3-4B --bf16 true --lora true --lora_rank 32 --vllm true \
        --vllm_gpu_memory 0.30 --max_model_len 6144 --grad_ckpt true --attn flex_attention --pack_tokens 8192 \
        --sft_steps 0 --steps 110 --incidents 4 --group 8 --max_turns 24 --keep 4 --result_chars 800 \
        --microbatch 8 --lr 1e-5 --kl_coef 0.05 --human_cost forward --variation fitted \
        --premature_penalty 10 --giveup_penalty 6 --replay recordings/collect1/merged.jsonl \
        --replay_holdout <the 10 real-cluster evaluation (fault, service) pairs> --resume  (from round 1's step 30)

| Setting | Round 1 | Round 2 (run c) |
|---|---|---|
| simulator | default preset, formula readings | `fitted` preset (a8ecd50), tools return replayed real recordings (collect1: 51 fault + 64 healthy recordings; the 13 recordings of the 10 real-cluster evaluation pairs removed) |
| reward when stopping unresolved | unresolved + impact now x human time | unresolved + impact summed over the human's time, world left alone (`--human_cost forward`) |
| closing while still broken | no extra cost | +10 |
| escalating while a fixable fault is left | no extra cost | +6 (escalating network faults stays cheap) |
| lr, KL | 2e-5, 0.02 | 1e-5, 0.05 |
| steps | 30 | 30 + up to 80 |

Why the reward changed: on fitted + replay, round 1 closes 84% of incidents
prematurely (below), as it does on the real cluster. With round 1's reward, a
premature close cost about as much as failed attempts with wrong writes (on 40 test
incidents: close at turn 1 -8.3 on average, random actions with 20% writes -7.6,
escalating at turn 1 -5.8), so runs a and b moved toward it.

Run c during training (`runs/grpo-r2-fitted-c/grpo.jsonl`): premature closes 59-100%
in steps 31-46, then 0-12% from step 47; episodes about 20-23 turns; mean step time
about 100 s beside the server (round 1 without packing or server: 207 s).

Held-out evaluation, 05:11-05:29 (`python -m llm.eval_grpo --run runs/grpo-r2-fitted-c
--server http://localhost:8000/v1 --models warm_start round1 r2s50 r2s60 r2s70
--incidents 64`, `runs/grpo-r2-fitted-c/eval_ckpts.json`): 64 test incidents, the same
for every model, preset fitted + replay (as in training), temperature 0.6. Score uses
round 2's reward, so compare the rates.

| Model | Resolved | Premature close | Gave up | Turns |
|---|---|---|---|---|
| warm start | 0.156 | 0.109 | 0.266 | 18.4 |
| round 1 | 0.047 | 0.844 | 0.016 | 7.3 |
| round 2, step 50 (served as `round2`) | 0.219 | 0.063 | 0.125 | 19.7 |
| round 2, step 60 | 0.156 | 0.047 | 0.016 | 22.3 |
| round 2, step 70 | 0.172 | 0.047 | 0.031 | 21.9 |

With 64 incidents the standard error of a resolved rate is about 0.05: round 2 vs
round 1 is clear; round 2 vs the warm start is not conclusive.

Round 2 (run c) finished 06:27: steps 31-110 (80 steps), 04:17-06:27, mean step time
94.5 s beside the server. Training-time averages (resolved, premature close, gave up):
steps 31-50 0.09 / 0.62 / 0.12; 51-70 0.12 / 0.04 / 0.11; 71-90 0.25 / 0.05 / 0.07;
91-110 0.28 / 0.11 / 0.02.

Final held-out evaluation, 06:29-06:41 (`python -m llm.eval_grpo --run runs/grpo-r2-fitted-c
--server http://localhost:8000/v1 --models warm_start round1 r2s50 r2s60 r2s70 r2s90 r2s110
--incidents 64`, `runs/grpo-r2-fitted-c/eval_final.json`; every reply's tool line in
`eval_final.calls.json`). Same 64 test incidents for every model; preset fitted + replay
(collect1 minus the 10 real-cluster evaluation pairs); temperature 0.6. "Wrote": share of
episodes with at least one write; "wrote faulty": with a write on a service that had a
fault at the time.

| Model | Resolved | Premature close | Gave up | Wrote | Wrote faulty | Turns |
|---|---|---|---|---|---|---|
| warm start | 0.172 | 0.156 | 0.219 | 0.359 | 0.281 | 18.6 |
| round 1 (step 30) | 0.078 | 0.828 | 0.031 | 0.328 | 0.219 | 6.8 |
| round 2 step 50 (served as `round2` from 05:29) | 0.203 | 0.062 | 0.078 | 0.797 | 0.594 | 20.5 |
| round 2 step 60 | 0.109 | 0.047 | 0.000 | 0.750 | 0.547 | 22.7 |
| round 2 step 70 | 0.125 | 0.031 | 0.031 | 0.812 | 0.609 | 22.2 |
| round 2 step 90 | 0.234 | 0.078 | 0.000 | 0.719 | 0.500 | 20.2 |
| round 2 step 110 (served as `round2b` from 06:41) | 0.266 | 0.078 | 0.016 | 0.688 | 0.453 | 20.0 |

Standard error of a resolved rate at 64 incidents: about 0.055. Step 50 scored 0.219
at 05:11 and 0.203 at 06:29 (sampling noise).

Round 2's simulated episodes open with a fixed read sequence (get_recent_changes, then
get_traces frontend, then get_pod_status, get_logs, get_metrics and get_service_health
of one service) and then mostly write; 4 of 64 close right after list_alerts at turn 8.
On the real cluster, the first two round-2 episodes (memory_leak) ran the same six reads
and list_alerts, then closed without a write (reported by the coordinating session).

### GRPO step time: round 1 vs round 2 (item 5c)

From `grpo.jsonl` of each run (round 1: `runs/grpo-Qwen3-4B`, last 30 steps; round 2:
`runs/grpo-r2-fitted-c`). Round 1: padded micro-batches, SDPA, GPU to itself. Round 2:
shared-prefix packs of 8,192 tokens with FlexAttention, sharing the GPU with the vLLM
server (round 2's own engine at 0.30).

| Run | Steps | Step | Generation | Log-prob (reference) | Update | Turns per episode | Log-prob + update per turn |
|---|---|---|---|---|---|---|---|
| round 1 | 30 | 206.5 s | 10.7 s | 24.8 s | 169.7 s | 10.7 | 0.57 s |
| round 2 | 31-110 | 94.5 s | 20.1 s | 11.3 s | 60.5 s | 17.8 | 0.16 s |
| round 2 | 51-110 | 112.8 s | 23.2 s | 13.6 s | 73.0 s | 20.7 | 0.13 s |

Round 2's episodes are twice as long, so a step processes about twice the tokens
(982k sequence tokens per step in steps 51-110, of which packing runs 229k), yet takes
about half the time: 4.4x less log-prob and update time per turn.

Names on the real cluster: "round 2" in the real-cluster results so far means the
step-50 adapter (served as `round2` from 05:29); `round2b` is the step-110 adapter
(served from 06:41, real-cluster trials from about 07:00).

### Why round 2's reward changed: three runs that collapsed or drifted

All three continued from round 1 (step 30) on the fitted preset with replay; only the
reward and step size changed.

| Run | Reward changes vs round 1 | lr, KL | What happened | Diagnosis |
|---|---|---|---|---|
| a, 03:58-04:06 | premature close +3 | 2e-5, 0.02 | premature closes 50% (step 31) to 100% (step 40), 2 turns per episode | a close cost about one human cost (+3), while plausible failed attempts with wrong writes cost about as much (test: close at turn 1 -8.3 on average, random actions with 20% writes -7.6, escalate at turn 1 -5.8); GRPO compares rollouts within a group, so it moved to the close |
| b, 04:08-04:14 | premature close +8 | 1e-5, 0.05 | premature closes 62% to 81-91% by steps 33-35; episodes tried for about 8 turns, then closed | round 1's human cost charges the impact at the moment the agent stops; with replayed real readings, faults whose impact grows make stopping at turn 8 cheaper than continuing to turn 24, even with +8 |
| c, 04:17-06:27 | premature close +10; escalating with a fixable fault left +6; human cost summed over the human's 30 minutes with the world left alone (`--human_cost forward`) | 1e-5, 0.05 | premature closes 59-100% in steps 31-46, then 0-12% from step 47; give-ups 2-11%; resolved rose to 0.25-0.28 (steps 71-110) | stopping early no longer saves anything, a close is the most expensive ending, and escalating is cheap only where no tool can fix the fault |

The lesson for agent RL on a realistic simulator: each cheap exit has to be priced
explicitly, against the realistic cost of failed attempts, or GRPO's group-relative
advantage finds it. Round 1 on the default preset did not collapse with the same reward
because its formula readings made attempts succeed more often.

Real cluster, round 2 step 50 (`round2`), reported by the real-cluster evaluation at
07:12 (`results_real/v3_boutique{3,4}_qwen_r2.jsonl` in the integration worktree), two
copies of the eight-fault plan: 5 of 14 correct (2 bad_image rows excluded for the
harness bug fixed in 1e6fc08), 0 fixed by its own action. The 5 correct are 4 faults that
healed on their own, closed when healthy (pod_kill twice, container_kill, memory_leak),
and 1 correct escalation of a network fault. Premature closes: 1 of 14 (round 1: 19 of
22). Most writes were rollback or revert_config on the wrong fault type or service,
rejected and repeated; the only accepted writes were restarts of cartservice on
network_delay. 0 invalid replies; about 0.6 s of server time per turn; about 13 turns per
episode. So the removal of premature closes carried over from the simulator; choosing
the fix that matches the fault did not.

bad_image rerun on the fixed harness (boutique, 07:21-07:56, reported by the real-cluster
evaluation): round 1 rolled back paymentservice (accepted) and closed healthy in 5 steps;
round 2 (step 50) made the same accepted rollback early and the app recovered, but it
did not call resolve_incident within 24 steps. Round 2 finds this fix but does not
recognize that the incident is over: the other side of removing premature closes, and
a lead for a round 3. Under the round-2 reward, an episode that ends at the turn limit
with the world healthy costs `unresolved` (2.0), against +2.0 for resolving, so a timely
close is already worth 4 reward units; what the model lacks is recognizing "healthy
again" from real readings.

### Control: the same training on round 1's simulator (06:42-08:03, evaluated 08:06-08:14)

`GIVEUP=6 PENALTY=10 LR=1e-5 KL=0.05 HUMAN=forward TAG=-control grpo_round2.sh default 110`
(`runs/grpo-r2-default-control`): from round 1's step 30, the same 80 steps and the same
round-2 reward, but on the default preset with formula readings and no replay. Mean
step time 56.3 s (shorter episodes). Training-time resolved: 0.27 (steps 31-50), 0.41,
0.43, 0.47 (steps 91-110).

Final checkpoints (step 110) on the same 64 test incidents, per preset
(`python -m llm.eval_grpo --run <run with that preset> --server ... --incidents 64`;
`runs/grpo-r2-default-control/eval_on_fitted_replay.json`, `eval_on_default.json`;
fitted + replay rows for the other models from `runs/grpo-r2-fitted-c/eval_final.json`):

| Model | Resolved, fitted + replay | Premature close, fitted + replay | Resolved, default | Premature close, default |
|---|---|---|---|---|
| warm start | 0.172 | 0.156 | 0.328 | 0.125 |
| round 1 | 0.078 | 0.828 | 0.359 | 0.594 |
| round 2 final (trained on fitted + replay) | 0.266 | 0.078 | 0.453 | 0.125 |
| control final (trained on default) | 0.234 | 0.062 | 0.547 | 0.109 |

Reading: on the realistic preset, the control is within noise of round 2 (0.234 vs
0.266, standard error about 0.055) and closes early just as rarely. So round 2's gain
over round 1 comes mainly from the reward change and the extra steps; training on the
fitted preset with replay added nothing measurable in simulation. Each model scores
higher on the preset it trained on. The real cluster is the test that can separate them.

### Real cluster: round 2 final vs the control (reported by the forked session, 10:55)

Valid episodes only. The forked session ran these and keeps the per-episode details in
RESULTS_LOG.md on `triage-v3`. "Own fix" means the model's own action repaired the fault.

| Model | Correct | Own fixes | Note |
|---|---|---|---|
| round 1 | 4/23 | 1 | |
| round 2 (step 50) | 5/15 | 0 | one episode repaired but never closed |
| round 2 final (step 110, `round2b`) | 5/14 | 3 | its rerun stopped at 6 of 8 episodes |
| control final (step 110, `ctrl110`) | 6/15 | 2 | |

Reading: on the real cluster, round 2 final and the control are also within noise of
each other. So the simulator change (fitted preset plus replayed readings) has not shown
a measurable effect, in simulation or on the real cluster, at this sample size. The gain
over round 1 comes from the reward change.

### Not done: benchmark repeats (item 5b)

Billing on project `hpml-510801` was disabled at about 10:50 on Dec 18
(`gcloud billing projects describe hpml-510801` gives `billingEnabled: false`). The A100
and the GKE cluster can no longer be reached, so the three repeats of `bench.grpo_pack`
and `bench.ppo_speed` were not run. The section 8 numbers remain single runs. Snapshot
`triage-a100-serve-12180154` was taken earlier; whether it and the disks survive depends
on how Google treats a project with billing disabled.
