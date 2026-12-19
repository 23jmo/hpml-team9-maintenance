# Result data and how to regenerate the figures

Everything the report, slides and dashboard need is in this folder. Each number in
`RESULTS_LOG.md` comes from one of these files.

| Folder or file | What it holds |
|---|---|
| `bench/throughput.json` | Simulator steps per second for the reference simulator, batched CPU and batched GPU |
| `bench/graph.json` | Eager against CUDA graph at five batch sizes, with the equivalence check |
| `bench/ppo_speed.json`, `bench/ppo_speed2.json` | PPO transitions per second and seconds per update split into simulator, policy and learning |
| `bench/top_ops_cuda.txt` | torch.profiler output for ten eager steps on the A100 |
| `bench/grpo_pack*.json` | Prefix-packing benchmark for the language-model side experiment |
| `ppo_quality/` | Training logs for eager fp32 and the fast setting, three seeds each (validation return every 25 updates) |
| `gpu_util/` | GPU utilisation and per-process memory, sampled twice a second during PPO training on the A100 |
| `real_cluster/v3_*.jsonl` | One row per real-cluster episode: fault, page, every action, what the cluster accepted, outcome |
| `real_cluster/invalid/` | Episodes excluded from the tables, with the reason in `real_cluster/NOTES.md` |
| `real_cluster/demo_timelapse_*` | The episode recorded for the demo time lapse |
| `policies/pp2-human-cpu/` | The PPO policy used for the headline real-cluster result, with its config and training log |
| `../results_real/refit.json`, `fit_curve.json` | Simulator fidelity against the 64 real recordings |
| `figures/presentation/` | The finished figures, the two Mermaid diagrams and the demo time lapse |

## Regenerate the figures

Run these from the repository root. They need `matplotlib` and `numpy`.

```bash
python scripts/plots/plots_main.py
python scripts/plots/plots_breakdown_scaling_profiler.py
python scripts/plots/plot_training_curve.py
python scripts/plots/plot_gpu_utilisation_memory.py
```

The real-cluster table comes from:

```bash
python -m bench.real_summary --markdown results/real_cluster/v3_*.jsonl
```

The two diagrams are Mermaid sources in `scripts/plots/*.mmd`.
