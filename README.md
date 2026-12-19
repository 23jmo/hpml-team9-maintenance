# Fast PPO Training for Kubernetes Incident Response

**Team 9 · COMS 6998 High Performance Machine Learning · Columbia University · Fall 2026**

Agents that repair a broken Kubernetes application cannot be trained on a real cluster, because a real cluster gives one action every 30 seconds. This project builds a gym-style simulator of incidents, makes it fast enough to train a PPO policy on, and checks that policy on a real GKE cluster.

**The focus is the PPO pipeline:** the batched GPU simulator, fast PPO training, and the transfer of the trained policy to a real cluster. A language-model agent trained in the same simulator is a side experiment, kept in section 9.

**Headline result.** The simulator went from 5,280 steps per second to 2.96 million steps per second on one A100. PPO training ran 5.3 times faster with the same policy quality over three seeds. A PPO policy trained only in the simulator handled 20 of 24 real incidents correctly, against 12 of 24 for a scripted baseline.

Every number in this README comes from [RESULTS_LOG.md](RESULTS_LOG.md), which records the command and output file for each one.

## Team Information

| Member | UNI |
|---|---|
| Johnathan Mo | jym2117 |
| David Li | dl3664 |
| Leo Sun | lys2121 |
| Alex Qi | aq2272 |

### Contribution Statements

**Johnathan Mo**

> I built the midpoint pilot that proved the idea could work, with a first simulator and a small PPO run. From there I wrote the incident simulator the whole project stands on. It models one incident as hidden cluster state that advances every 30 seconds, covers eight kinds of faults, and gives the agent the same 14 tools an on-call engineer would reach for.

**Alex Qi**

> I made the simulator fast and trained the policy on it. I rewrote the environment to step thousands of incidents at once on the GPU, added the CUDA-graph version of the step, and built the benchmarks behind our speed numbers. I wrote the PPO training and evaluation code on top of that. I also ran our side experiment with a language-model agent, which meant building the agent harness, the MCP server for the tools, and GRPO fine-tuning for Qwen3-4B.

**Leo Sun**

> I built the real-cluster side of the project. I set up the GKE cluster running Online Boutique with Linkerd and Chaos Mesh, and I wrote the backend that answers the same 14 tools from a live cluster instead of the simulator. I implemented injection and validation for all eight fault types on real pods, and I wrote the evaluator that takes a policy trained in simulation and runs it against real incidents.

**David Li**

> I architected the project idea, which was to train an incident-response agent in a fast simulator and then prove it on a real cluster. I owned the link between those two worlds. I recorded real monitoring data during injected faults, fitted the simulator to those recordings, and built the replay mode and the fidelity benchmarks that show how closely the simulator tracks the cluster. I then ran the final experiments that produced our headline results, including the three-seed PPO runs and the 24 real-cluster trials.

### AI Use Disclosure

Our team used Claude to explain concepts related to Kubernetes and the Online Boutique deployment, which we checked against the live cluster and official documentation. We also used Claude to help debug the simulator, assist with setup scripts and tool installation, and create plots. We checked this assistance by running tests, comparing results against the baseline, executing scripts and inspecting their outputs, and checking plotted values against the recorded results. Finally, we used Claude to edit the report for readability. Team members reviewed the text and checked each reported number against our experiment records.

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

## Submission Links

- Repository: https://github.com/23jmo/hpml-team9-maintenance
- Experiment dashboard: https://23jmo.github.io/hpml-team9-maintenance/
- Final report: [Team9_HPML_Final_Report.pdf](deliverables/Team9_HPML_Final_Report.pdf)
- Final presentation: [Team9_HPML_Final_Presentation.pptx](deliverables/Team9_HPML_Final_Presentation.pptx)

## 1. Problem Statement

An on-call engineer is paged when an application misbehaves, reads monitoring data, finds the broken service and repairs it. We train a PPO policy to do this for eight fault types on Online Boutique, an 11-service demo application.

The workload has two parts:

- **Training** happens in a simulator. This is where the performance work is.
- **Testing** happens on a real GKE cluster with faults injected by Chaos Mesh.

Both sit behind the same 14 tools, so an agent trained in the simulator runs unchanged on the cluster.

## 2. Model and Setup

The main agent is a small graph network trained with PPO in the batched simulator. It chooses one of 104 action numbers, each of which stands for a tool applied to a service. On the cluster it runs with two wrappers: a shield against repeated actions, and a health check before it may close an incident.

A second, exploratory agent fine-tunes a small language model in the same simulator. It is described in section 9 and is not part of the main results.

| Item | Value |
|---|---|
| Fault types | pod_failure, pod_kill, container_kill, network_delay, network_loss, config_error, bad_image, memory_leak |
| Tools | Five reads per service, four repairs per service (restart, scale, rollback, revert config), and five global tools |
| Training hardware | One A100 40 GB with 12 vCPUs on Google Cloud; small PPO runs on a laptop CPU |
| Real cluster | GKE with Online Boutique v0.10.7, Linkerd and Chaos Mesh |
| Software on the GPU machine | torch 2.14 |

## 3. Baseline, Bottleneck and Optimizations

| Step | What we did |
|---|---|
| Baseline | A reference simulator in plain Python: 5,280 steps per second in one process, 35,136 with 12 processes. The real cluster gives 0.033 steps per second. |
| Measure | Profiled the batched GPU step. One eager step launches about 2,600 small GPU kernels. |
| Bottleneck | At small and medium batch sizes the time goes to launching kernels, not to arithmetic. |
| Optimizations | Batched the simulator across incidents; captured the step in a CUDA graph; trained PPO in bf16 with a compiled, fused policy. |

## 4. Results Summary

### Simulator speed

| Version | Steps per second | Batch size |
|---|---|---|
| Real cluster | 0.033 | 1 |
| Reference simulator, 1 process | 5,280 | 1 |
| Reference simulator, 12 processes | 35,136 | 12 |
| Batched, CPU | 61,280 | 16,384 |
| Batched, GPU, eager | 2,146,556 | 262,144 |
| Batched, GPU, CUDA graph | 2,963,215 | 262,144 |

The CUDA graph is 7.9 times faster than eager stepping at 1,024 incidents and 1.4 times faster at 262,144, because the launch overhead it removes matters most at small batches.

### Training speed

| Measure | Before | After |
|---|---|---|
| PPO transitions per second at 16,384 incidents | 35,674 | 94,978 |
| PPO at 4,096 incidents, mean of three seeds | 17,100 | 91,100 |

### Quality checks

| Check | Result |
|---|---|
| CUDA graph against eager stepping | Identical over 80 steps |
| GPU against CPU | Largest difference 6e-8 |
| PPO fast against plain training, three seeds | Return 1.350 against 1.339 |

### Real cluster

| Agent | Correct | Fixed by its own action |
|---|---|---|
| PPO without escalation credit | 20 of 24 | 8 |
| PPO control at the same scale | 19 of 23 | 7 |
| Scripted baseline | 12 of 24 | 4 |

"Correct" counts three outcomes: the agent fixed the fault with an accepted repair, the agent correctly escalated a network fault that no tool can fix, or the agent correctly left alone an application that had healed.

## 5. Repository Structure

| Folder | Contents |
|---|---|
| `simulation/` | The simulator: world model, faults, tools, batched CPU and GPU versions, replay of real recordings |
| `training/` | PPO training and evaluation |
| `llm/` | The exploratory language-model agent (section 9). The evaluator and PPO training import its clients and profiles. |
| `sre_mcp/` | An MCP server that exposes the 14 tools |
| `realcluster/` | The real-cluster backend, fault injection, the evaluator, recording and simulator fitting |
| `cluster/` | Scripts that create the GKE cluster and install the application |
| `gcp/` | Scripts that create the GPU machine and queue jobs on it |
| `bench/` | Speed benchmarks and the real-cluster summary script |
| `results/`, `results_real/`, `runs/` | Saved outputs that the results log cites |
| `report/`, `deliverables/` | Report source, report PDF and slides |
| `src/`, `configs/`, `scripts/` | The earlier project (see the next section) |

More detail is in [ARCHITECTURE.md](ARCHITECTURE.md), [simulation/README.md](simulation/README.md), [cluster/README.md](cluster/README.md) and [gcp/README.md](gcp/README.md).

### If you worked on the earlier project

Before December 17 this repository held a different study: batching policy calls for a six-service maintenance simulator. That code is still here and still runs.

| Earlier project | Where it is now |
|---|---|
| Simulator, PPO and experiment code | `src/` |
| Run configurations | `configs/` |
| Build and dashboard scripts | `scripts/` and `dashboard.mjs` |
| Its results and dashboard | `results/` |
| `simulation/reference.py` | Removed. `simulation/` now holds the new incident simulator. |

To move an existing checkout to the current code:

```bash
git fetch origin
```

```bash
git checkout main
```

```bash
git pull
```

Then reinstall the dependencies as in section 6.1, because the new code needs a newer Python and more packages.

## 6. How to Reproduce

### 6.1 Environment

The code was developed with Python 3.13 on macOS and Linux.

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt pytest
```

The language-model agent and the MCP server need more packages. They are only required for `llm/` and `sre_mcp/`.

```bash
python -m pip install -r requirements-llm.txt
```

Check the install by running the tests, which take about a minute on a laptop and need no GPU or cluster:

```bash
python -m pytest simulation/tests training/tests realcluster/tests llm/tests sre_mcp/tests
```

### 6.2 Data

Training needs no dataset; the simulator generates incidents from a seed. The 64 recordings from the real cluster are too large for git (121 MB) and are kept in Cloud Storage; `recordings/` holds their configuration and manifest.

### 6.3 Baseline and optimized runs

Simulator speed on a CPU:

```bash
python -m bench.env_throughput --devices cpu --out runs/bench/throughput.json
```

Simulator speed on a GPU, with eager and CUDA-graph stepping:

```bash
python -m bench.env_throughput --devices cpu cuda --compile --out runs/bench/throughput.json
```

```bash
python -m bench.graph_speed --batches 1024 4096 16384 65536 --out runs/bench/graph.json
```

PPO training speed, plain against fast settings:

```bash
python -m bench.ppo_speed --updates 8 --out runs/bench/ppo_speed.json
```

Train a small PPO policy on a laptop:

```bash
python -m training.ppo --out runs/ob --updates 300
```

### 6.4 Evaluation

In the simulator, on held-out incidents:

```bash
python -m training.evaluate --policy runs/ob/best.pt --split test
```

On the real cluster. This needs the cluster from `cluster/README.md`:

```bash
python -m realcluster.evaluate_real --agents scripted ppo:runs/ob/best.pt --namespace boutique
```

```bash
python -m bench.real_summary results_real/v3_*.jsonl
```

### 6.5 Profiling and correctness

```bash
python -m bench.profile_step --device cpu --batch 4096 --out runs/bench/profile
```

```bash
python -m bench.gpu_equivalence --device cuda
```

### 6.6 Quickstart: headline result

On any machine, with no GPU, this shows the batched simulator's speed against the reference figure of 5,280 steps per second:

```bash
python -m bench.env_throughput --devices cpu --out runs/bench/throughput.json
```

The 2.96 million figure needs an A100 and the GPU command in section 6.3.

## 7. Experiment Tracking

Each run writes a JSON or JSONL file, and [RESULTS_LOG.md](RESULTS_LOG.md) lists every reported number with the command and file that produced it. The [public experiment dashboard](https://23jmo.github.io/hpml-team9-maintenance/) compares baseline and optimized runs, training curves, quality checks, and real-cluster results.

## 8. Correctness, Trade-offs and Observations

- **The speedups do not change results.** The CUDA graph matches eager stepping exactly, and fast PPO training reaches the same return as plain training over three seeds.
- **The scope is narrow.** There are eight fault types and a fixed menu of 14 tools. Two faults have no repair on the menu, so escalating them is the correct answer.
- **Most of the PPO score is not repairs.** Of 20 correct episodes, 8 were fixed by the agent's own action.
- **The simulator is only moderately faithful.** It agrees with real readings on about 0.70 of 11 coarse symptom checks. Replaying real recordings raises this to 0.85 to 0.90 for fault types that have been recorded.
- **The evidence is thin in places.** There are 24 real episodes per agent, and most speed benchmarks are single runs.

## 9. Exploratory: fine-tuning a language model in the simulator

This is a side experiment and not part of the main results. Qwen3-4B, with a LoRA adapter of rank 32, was warm-started on scripted traces and then trained with GRPO in the simulator, using the same 14 tools as the PPO agent and no wrappers.

| Measure | Result |
|---|---|
| GRPO step time after packing turns that share a prompt prefix | 94.5 s, down from 206.5 s |
| Tokens processed per training step | 4.0 times fewer |
| Correct on the real cluster after round 1 | 4 of 23 |
| Correct on the real cluster after round 2 | 5 of 14 |

It did not transfer well. The model is small, it had very little training, and a better-fitted simulator gave it no gain over a control. A smoke run of the packing benchmark needs no GPU:

```bash
python -m bench.grpo_pack --model tiny
```

## 10. Contributing

1. Set up the environment as in section 6.1 and confirm the tests pass.
2. Create a branch from `main` for your change.
3. Add or update tests next to the code you change. Each package has a `tests/` folder.
4. Run the tests before you commit.
5. If you add a result, record the command, the output file and the number in `RESULTS_LOG.md`.
6. Commit under your own GitHub account and open a pull request against `main`.

Nothing in the tests needs a GPU, a cluster or a cloud account. The real-cluster and GPU steps are described in `cluster/README.md` and `gcp/README.md`.

## 11. License and Citation

The license is still to be confirmed by the team. A [proposed MIT license](LICENSE.proposed) is in the repository.

Team 9, *Fast PPO Training for Kubernetes Incident Response*, COMS 6998, Columbia University, Fall 2026.
