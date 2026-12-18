# Faster Reinforcement Learning for a Simulated Maintenance Agent

**Team 9 · COMS 6998 High Performance Machine Learning · Columbia University · Fall 2026**  
Final draft · [Review checklist](REVIEW.md) · [AI use disclosure](#9-ai-use-disclosure)

**One batch per simulator tick reduced median training-loop time by 36.8% in the primary series and 43.5% on repeat.** The paired test records matched across all four modes. The learned policy restored service in 54.57% of held-out trials, compared with 100% for a blind repair sweep.

## Team Information

| Member | UNI | Responsibility recorded at midpoint |
|---|---|---|
| Johnathan Mo | jym2117 | PPO and integration |
| David Li | dl3664 | Simulator and tests |
| Leo Sun | lys2121 | Profiling and benchmarks |
| Alex Qi | aq2272 | Evaluation and reporting |

### Contribution Statements

The table records the midpoint division of work. Each member’s own final statement and supporting commits are pending. It does not assign authorship of generated files.

## Submission Links

- [Project repository](https://github.com/23jmo/hpml-team9-maintenance/tree/final-draft) · private review branch. The original pilot is in [midpoint/](midpoint/).
- [Primary dashboard](results/dashboard/index.html) · [Repeat dashboard](results/dashboard/replication.html) · [Training curves](results/dashboard/training.html). Extract the archive and open the HTML files in a browser.
- [IEEE report](deliverables/Team9_HPML_Final_Report.pdf) · [Editable presentation](deliverables/Team9_HPML_Final_Presentation.pptx) · [LaTeX source](report/main.tex)

### Presenting the CPU experiment

Download [the offline slideshow](deliverables/Team9_Live.html) and open it locally in Chrome. Press F for full screen, use the arrows to move, and press T on slide 12 to switch between transitions and elapsed time. Press Q for questions. [PDF backup](deliverables/Team9_HPML_Final_Presentation.pdf) · [Editable PowerPoint](deliverables/Team9_HPML_Final_Presentation.pptx). Slide 15 records midpoint assignments, not verified final contributions.

## 1. Problem Statement

A simulator has to wait for its next observation, but 16 independent simulators can share a policy call at the same tick. The benchmark asks how much that change reduces CPU training time when the simulator and PPO update budget stay fixed. Its targets are at least 25% less loop time and no more than a two-percentage-point drop in held-out restoration success. No checkpoint reached the separate 60% validation target.

## 2. Model and Setup

| Field | Recorded configuration |
|---|---|
| Model | 161 inputs, two tanh layers of width 64, 24 policy logits and a scalar value; 16,153 trainable parameters |
| Runtime | Python 3.11.8; NumPy 2.1.3; PyTorch 2.9.0 eager, FP32 CPU. No GPU or accelerator metrics. |
| Host | Apple M5 Max, 18 cores, 64 GB, macOS 27.2.1. One intra-op and one inter-op thread; no affinity pinning. [Host](results/hardware.txt) |
| Cases | Local simulator, not industrial data. Six services; one to three faults. 232 typed combinations split 140/46/46. Each episode ends at restoration or 20 actions. [Generator](src/simulator.py) |
| PPO | Adam 0.0005, gamma 0.99, GAE lambda 0.95, clip 0.2, three epochs, minibatch 128, entropy 0.01, value weight 0.5, max gradient norm 0.5. |
| Budget | 16 lanes × 32 steps × 256 updates = 131,072 transitions per run. Seeds 947, 948, 949. Train scenario seeds i + 16k in lane i. Action RNG seed = model seed + 10,000. |
| Sources | Team 9 midpoint simulator, tests and PPO update from private commit `188ea6d`. Local additions include lane-local reset streams, modes, evaluator, timers, logs and viewer. |

## 3. Baseline, Bottleneck and Optimizations

| Run tag | Rollout call shape per tick | Arrays | Environment steps |
|---|---|---|---|
| serial / baseline | 16 × 1 | allocate per update | local |
| batch / optimized | 1 × 16 | allocate per update | local |
| reuse / optimized | 1 × 16 | reuse six arrays | local |
| workers / optimized | 1 × 16 | allocate per update | two spawned processes, eight lanes each, pipes |

The serial policy consumed 2.315 of 5.078 mean loop seconds (45.6%). The largest timed block was the sequence of small policy calls, including the split and concatenation. The [serial trace](results/serial-trace.json.gz) recorded 2,100 linear calls for one update; [reuse](results/reuse-trace.json.gz) recorded 180. Each network evaluation executes four linear layers. Removing 480 rollout forwards removes 1,920 linear calls, while the bootstrap and twelve optimizer minibatches remain. See [serial operators](results/serial-operators.txt) and [reuse operators](results/reuse-operators.txt).

| Question | Change | What the comparison can identify | Recorded effect |
|---|---|---|---|
| Do repeated calls dominate? | Batch vs Serial | Grouping 16 rows changes dispatch, tensor handling and matrix shape together. | Mean forward time fell from 2.315 to 0.245 s. |
| Do repeated allocations matter? | Reuse vs Batch | Six arrays persist across updates; copies still run. | Median time fell 4.1% initially and rose 5.6% on repeat. |
| Can concurrent simulation offset messaging? | Workers vs Batch | Two children exchange data through pipes each tick. | Mean environment time including IPC was 1.360 vs 0.653 s, then 0.947 vs 0.665 s. |

These are comparisons of the proposed mechanisms, not post hoc numerical predictions. [Derived measurements](results/contrasts.json) · [primary records](results/summary.json) · [repeat records](results/replication/summary.json).

## 4. Results Summary

Machine-derived values; recompute with `node scripts/records.mjs`. Each row includes three model seeds. Columns are median training-loop seconds, transitions per median second, and test wins across the three seeds. Replication is a separate execution of the same configurations, not three new model seeds.

| Mode | Primary s | Steps/s | Wins / 4,416 | Repeat s | Sources |
|---|---:|---:|---:|---:|---|
| serial | 4.756 | 27,558 | 2,410 | 5.096 | [primary](results/metrics.csv) · [repeat](results/replication/metrics.csv) |
| batch | 3.007 | 43,583 | 2,410 | 2.879 | [primary](results/metrics.csv) · [repeat](results/replication/metrics.csv) |
| reuse | 2.884 | 45,451 | 2,410 | 3.040 | [primary](results/metrics.csv) · [repeat](results/replication/metrics.csv) |
| workers | 2.899 | 45,215 | 2,410 | 3.188 | [primary](results/metrics.csv) · [repeat](results/replication/metrics.csv) |

Timers: `perf_counter` from collection through GAE and optimizer, including synchronous worker exchanges. Validation, setup, warm-up, logging and checkpoint writes are outside this interval. Warm-up uses one disposable update and fresh initialization. Worker warm-up uses local batched collection; spawn time is in setup. No GPU synchronization. `other_s` is residual collection time. Peak RSS covers parent process lifetime to checkpoint save; largest child peak is separate, not a summed peak. See [protocol](configs/protocol.md), [selection](results/selection.json) and [repeat selection](results/replication/selection.json). The primary series used a separate evaluation command on saved checkpoints. The repeat used the packaged script end to end.

### Training loop versus complete training script

The primary selection rule picked Reuse (39.4% less loop time than Serial); the repeat picked Batch. Plain batching improved every matched seed in both series. Reuse and Workers did not consistently improve on Batch. [Recomputed contrasts](results/contrasts.json)

The broader script timer starts before numerical-library imports and ends after the checkpoint write. It includes setup, warm-up, validation and logging but excludes interpreter launch, the final JSON write and separate held-out testing.

| Mode | Primary script | Savings vs. Serial | Repeat script | Savings vs. Serial |
|---|---:|---:|---:|---:|
| Serial | 6.013 s | N/A | 6.379 s | N/A |
| Batch | 4.390 s | 27.0% | 4.166 s | 34.7% |
| Reuse | 4.100 s | 31.8% | 4.449 s | 30.3% |
| Workers | 4.852 s | 19.3% | 5.182 s | 18.8% |

The 25% reduction target still holds for Batch and Reuse with the broader timer, but not for Workers. All values use ratios of medians within a series. [Primary logs](results/summary.json) · [Repeat logs](results/replication/summary.json)

## 5. Repository Structure

- `src/`: simulator, PPO, lane and worker control, experiment, evaluation, trace and consistency checks.
- `configs/`: locked protocol and metadata snapshots for all 12 configurations. Executable constants live in `src/experiment.py` and `src/ppo.py`; snapshots are outputs, not inputs.
- `scripts/`: run order, summaries, figure and dashboard builders. `dashboard.mjs` renders the interactive viewer.
- `results/`: raw JSONL per update, per-run JSON + PyTorch state dicts, per-episode CSVs, CPU traces and tables. `replication/` contains the independent rerun; `dashboard/` is the static export. `docs/` mirrors the interactive views.
- `report/`: IEEEtran LaTeX source. `deliverables/`: editable presentation and compiled paper draft.

## 6. How to Reproduce

### 6.1 Environment

From the extracted Team9 directory, with Python 3.11.8 on macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s src -v
```

### 6.2 Data

No download or network service is required after installation. `src/simulator.py` enumerates typed patterns and shuffles each stratum using seed 900 + fault count. Training samples cardinality first. Evaluation enumerates all patterns equally, not the midpoint's sampled validation distribution. Draw seeds 1,000,000 and 2,000,000 supply fixed uniforms by episode and step for validation and test, respectively.

### 6.3 Baseline and Optimized Runs

```bash
OUTPUT=fresh bash scripts/run.sh
OUTPUT=fresh python -B src/check.py
```

Choose a fresh output directory for each sweep. Each mode runs in a new process. `run.sh` specifies the order and invokes evaluation. Raw checkpoints are small and included. Wall times vary; no fixed timing equality is asserted.

### 6.4 Evaluation

```bash
# Optional replay from a COPY of the saved checkpoints, without retraining:
mkdir audit && cp results/*.pt results/*-9??.json results/hardware.txt audit/
OUTPUT=audit python -B src/analyze.py
cmp audit/reuse-947-test.csv results/reuse-947-test.csv
```

`selection.json` is written before test evaluation. Validation uses 8 action draws per pattern every 32 updates. Test uses 32 draws per pattern for final checkpoints. Controls: random, blind sweep, scripted, untrained seed 947. Repeated draws reuse the same 46 patterns. Actions per win are conditional on success; returns and writes cover all episodes. The threshold field is null when no checkpoint reached 60%.

### 6.5 Profiling

```bash
OUTPUT=trace-replay python -B src/trace_cpu.py
```

Separate PyTorch CPU profiles use the second update after one warm-up update, seed 947. Open the gzipped Chrome traces locally in a compatible trace viewer. They are not timing trials. Operator tables are plain text.

### 6.6 Quickstart: Headline Result

```bash
# Check and view the supplied measurements, no retraining:
python -B src/check.py
cat results/metrics.csv results/replication/metrics.csv
# Optional: rebuild the two static views, SVGs and paper tables with Node 26.15.0:
bash scripts/build.sh
```

For a new measurement series allow a few minutes on the recorded host. Run §6.3 and `OUTPUT=fresh node scripts/records.mjs` to write `fresh/metrics.csv`. For Overleaf, upload all four `.tex` files from `report/` together and set `main.tex` as the root. The local PDF was compiled using IEEEtran conference mode, not uploaded to Overleaf.

## 7. Experiment Tracking

Local JSONL records, HTML/JS static export. Open `results/dashboard/index.html` after extracting the archive. Training loss is the final minibatch of each update; throughput is cumulative. Validation plots use each checkpoint, test metrics use final weights. No hyperparameter sweep. Raw configs include tags; no external tracking account was modified. The export is local; it does not yet have a public URL.

## 8. Correctness, Trade-offs and Observations

[8 simulator tests](results/tests.log) · [short rollout hashes and checks](results/checks.log) · [replication log](results/replication/replication.log). `check.py` hashes observations, actions, rewards, terminal flags and next observations for three seed-947 updates; this is not a full-training hash. Reproduction compares each mode to its own rerun. [Primary test rows, reuse 947](results/reuse-947-test.csv) · [training figure](results/figures/reuse-947.svg).

The proposal allowed a two-point loss in success so that a faster training loop would not count as a win if it materially reduced service restoration. For every model seed, the paired records match across all four modes. This tests observed test outcomes under common draws, not equality of network weights. Every mode reached 54.57% test success; none reached the 60% validation target during the budget. The maximum measured validation checkpoint was 58.97%. See [test and validation metrics](results/summary.json).

- **Where the saving came from.** In Batch, forward time fell by 2.070 s out of a 2.164 s mean improvement. GAE and PPO then occupied 61.4% of mean loop time. [Phase means](results/contrasts.json)
- **What did not replicate.** Reuse and Workers ranked ahead of plain batching by median in the first series but behind it on repeat. For seed 947, Reuse spent 3.233 s on GAE and PPO compared with 1.856 s for Batch, outside the changed allocation path. The records do not isolate the cause. [Reuse](results/reuse-947.json) · [Batch](results/batch-947.json)
- **Worker cost.** Median worker-mode setup took 0.581 s, and the largest child peak was about 210 MiB at the median. The child peak must not be added to parent RSS as if the two were simultaneous. [Records](results/summary.json)
- **Task quality.** The blind sweep and scripted controller both restored all cases. Scripted diagnosis averaged 2.65 writes versus 9.24 for the sweep, which explains the higher return despite taking more actions. PPO averaged 13.74 writes and about 2.20 inspections. The 46 patterns recur across evaluation draws; the nominal 4,416 trials are not independent faults. [Controls](results/summary.json) · [Per-pattern breakdown](results/contrasts.json)
- **Next test.** Randomize timing order, time pipe waits separately and vary simulator cost. Evaluate a three-write intervention budget on new patterns before making claims about diagnosis.

![Median training time by execution mode](results/figures/paired.svg)

![Validation checkpoint means](results/figures/validation.svg)

## 9. AI Use Disclosure

![AI use disclosure in red. Plain text follows.](results/figures/ai-disclosure.svg)

<details>
<summary>AI use disclosure · accessible text</summary>

Team 9 used Aside, an AI assistant, for the midpoint pilot and report. For the final draft, Aside wrote the benchmark and evaluation code, chose the run settings and validation selection rule, ran the experiments, collected CPU traces, and built the dashboard and verification scripts. Aside also drafted the literature review, profiling interpretations, performance analysis, conclusions, README and presentation. Automated checks included unit tests, replay hashes, trace counts, comparisons of paired test records and a second run of the full suite. These checks do not replace independent review by the team.

</details>

## 10. License and Citation

The code has not been licensed for public distribution. [Proposed MIT license](LICENSE.proposed) for contributor review.

 Team 9, *Faster Reinforcement Learning for a Simulated Maintenance Agent*, COMS 6998, Columbia University, Fall 2026. Project contact: jym2117@columbia.edu.
