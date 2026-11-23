# Team 9 HPML maintenance pilot | November 22, 2026

**New local midpoint pilot generated November 22, not evidence of prior team work.** Based on `HPML_RL_Proposal.pdf`. No real service or industrial data; no cloud compute, package installation, publication or submission. This answers two narrow questions: does batching the MLP reduce collection time, and does one short serial PPO run outperform simple policies?

## Findings from the saved run

**3.11× faster collection; no demonstrated PPO success gain.** With 16 envs × 32 ticks (512 transitions), serial median = **24.48 ms / 20,918 transitions/s**; batched = **7.88 ms / 64,977 transitions/s**. Ranges across 8 timed repetitions: 23.10–25.45 ms vs 6.98–8.66 ms. Forward-call medians fell from 17.53 to 1.92 ms; simulator/reset medians were 4.58 vs 4.22 ms. Component medians need not sum to the total median. These are workload timings, not independent learning runs or end-to-end training speedups.

All actors faced the same 128 validation episodes (repeated fault combinations possible). Returns are undiscounted. Mean actions are **conditional on success**, not mean episode length.

| Policy | Restored / 128 | Mean return | Actions / success |
|---|---:|---:|---:|
| Uniform random | 41 (32.03%) | −0.003 | 11.49 |
| Blind sweep: restart each, then repair each | 128 (100%) | 4.014 | 7.45 |
| Scripted: topological status check, inspect config, targeted write | 128 (100%) | 4.684 | 9.91 |
| Untrained sampled MLP | 40 (31.25%) | −0.062 | 11.53 |
| Final sampled PPO | 40 (31.25%) | −0.314 | 11.58 |

Invalid-action rate was zero for every actor: their action spaces contain only syntactically legal tools. This does not indicate they avoided unnecessary repairs. Blind sweep guarantees restoration within 12 actions, so success alone cannot establish diagnosis. The scripted policy earns higher return despite using more actions. Final PPO matched the untrained success count but earned a lower mean return. At 4,096 / 8,192 / 12,288 / 16,384 transitions, PPO restored 39 / 36 / 35 / 40 validation episodes. The final checkpoint was fixed by budget, not selected for best validation performance.

## Run or audit

From this directory (reruns overwrite results, logs and weights; copy the directory first to preserve the measured run):

```bash
./run.sh                   # uses installed ~/.pyenv/versions/3.11.8/bin/python
# Or choose an existing Python with NumPy and PyTorch installed:
PYTHON=/path/to/python ./run.sh
# Simulator tests only (NumPy needed):
~/.pyenv/versions/3.11.8/bin/python -B -m unittest -v
```

`simulator.py` contains the scenario bank, dynamics, grader and scripted policy. `pilot.py` contains all learning/evaluation/benchmark logic. `test_simulator.py` tests deterministic replay, disjoint typed combinations, masking, no-op vs effective write observations, history, transitive cache invalidation, rewards, both terminal conditions and scripted restoration on all development combinations. **8/8 passed.** `results.json` includes metadata, 32 per-update timings, checkpoints' validation summaries, per-episode rows `[scenario_seed,success,return,invalid_count,actions]`, and every warmup/timed row including hashes. `ppo_final.pt` contains just the final model state dict. `inventory.log`, `hardware.log`, `tests.log` and `run.log` are the environment and execution records.

## What was controlled

- **Environment.** Storage and DNS are roots. Database requires storage; auth and API each require DNS + database; frontend requires auth + API. One to three distinct services each have either an availability fault or a configuration fault. Effective health requires healthy ancestors. Actions 0–5 inspect effective status; 6–11 inspect local configuration; 12–17 restart; 18–23 restore predefined configuration. Only matching interventions clear faults. End at all-healthy or action 20. Grader per step: −0.05, plus 0.5 per newly healthy service, +3 on success, −0.15 on unnecessary intervention, −0.50 on invalid action. An episode reaching its 20th action is a true finite-horizon terminal, not a rollout truncation.
- **Information boundary.** Actor input is 161 float32 values: normalized time, twelve three-way status/config fields (unknown is explicit), then four right-aligned action/tool-result pairs with all-zero padding. All states initially unknown. Writes always acknowledge identically and invalidate any potentially stale cached statuses irrespective of effectiveness. Configuration writes also clear the local configuration cache. Neither seed, grader reward, info, service health vector nor private fault map is fed into an actor or critic. PPO uses rewards as training targets only. This is an interface separation, not a sandbox against adversarial Python code.
- **Splits.** Enumerate all 232 exact typed combinations, stratify by fault count, shuffle each stratum with `Random(900+k)` and partition into train/validation/test (140/46/46). `scenario()` uniformly selects a cardinality, then an exact combination within that split. Training used scenario seeds 0–1019 inclusive, not 1,020 independent training runs; benchmark stream starts at 600,000 on train combinations. Validation seeds 1,000,000–1,000,127 use separate reserved combinations. Final test combinations and evaluation are untouched; for a future final test reserve seeds starting at 2,000,000. Only split membership, not test outcomes, is unit-tested.
- **Training.** One initialization/minibatch seed 947, independent rollout RNG 737. Shared MLP 161→64→64 with tanh and 24-action/1-value heads, 16,153 parameters. CPU fp32, sampled categorical actions. Serial per-env policy forwards; common post-forward sampler. PPO with Adam lr 0.0005, gamma .99, GAE lambda .95, ratio clip .2, 3 epochs, minibatch 128, entropy coefficient .01, value MSE coefficient .5, gradient norm clip .5, normalized advantages. 16 envs × 32 rollout steps × 32 updates = 16,384 transitions. Bootstrap from critic at nonterminal rollout boundaries only; zero across either episode terminal. Use common validation action uniforms (RNG 18021) at each episode/step across stochastic policies. The **2.278 s** measured serial collection + optimization total excludes imports, validation, benchmark, file I/O and setup. There is no batched training-loop time to compare it with.
- **Measurement.** Apple MacBook Pro MacBookPro18,4, M1 Max (8 performance + 2 efficiency cores), 64 GB; macOS 26.3.1(a) build 25D771280a; arm64 CPython 3.11.8, NumPy 2.1.3, PyTorch 2.9.0 eager CPU float32; one PyTorch intra-op and one inter-op thread, BLAS/OMP variables set to 1. No GPU, workers, affinity pinning or external profiler. Use `time.perf_counter()`. Freeze final actor/critic. Alternate mode order each pair; run 2 warmups then 8 timed pairs. Every repetition resets identical logical environments and RNG 249. One mode makes 512 forwards of size one and concatenates outputs; the other makes 32 forwards of size 16. Same subsequent sampling, sequential simulation, auto-reset, CPU data path and buffer allocation. Timed region includes full collection; setup and post-timer trajectory hashing are separate. SHA-256 of observations/actions/rewards/terminal flags/final observations matched in all 20 runs. The fixed-workload speed ratio is serial median wall time divided by batched median wall time. Initialization recorded from script entry, not OS process launch. Host load and timing can vary between runs.

**Not established:** end-to-end 25% training-time reduction, ≤2 percentage-point quality loss, a validation-success threshold, multi-seed learning variability, memory peaks, multiprocessing, buffer reuse ablations, GPU transfers, or real maintenance generalization. Before scaling training, use validation to redesign the task so that unnecessary writes have a meaningful consequence; freeze the revised grader and scenario bank before any final test. Then compare complete training runs with equal budgets and multiple model seeds.


## Collaboration handoff

See [HANDOFF.md](HANDOFF.md) for the live Slides link and remaining work. The no-publication statement above describes the initial pilot; this private repository was created afterward for collaboration.
