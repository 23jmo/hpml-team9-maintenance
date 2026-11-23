# Team 9 HPML handoff

## Links
- Google Slides: https://docs.google.com/presentation/d/1i_xh6wEvsvx3vLxSq5E-a2mVc9Nxw17I1CNNQIUjWLM/edit
- Private GitHub: https://github.com/23jmo/hpml-team9-maintenance
- Assignment: https://courseworks2.columbia.edu/courses/251549/assignments/1764165

## Status
New AI-assisted local pilot created November 22, 2026. Nothing submitted. The eight-slide deck/PDF are review drafts. The PDF predates repository creation: replace its missing-GitHub text with the repo link above. Slides currently restricted to Johnathan; request access. Private GitHub requires collaborator invitations.

## Completed
- Six-service seeded simulator, masked inputs, deterministic grader; disjoint train/validation/test combinations.
- Serial PPO plus random/scripted/untrained/blind controls. Eight tests pass.
- One 16,384-transition training run; 128 fixed validation episodes per policy/checkpoint.
- Frozen-policy collection benchmark: 2 warmups, 8 timed pairs, exact trajectory hashes match.
- Median 24.48 ms serial vs 7.88 ms batched per 512 transitions: 3.11x COLLECTION speedup only.
- PPO and untrained both 40/128 validation successes; random 41/128. No learning gain demonstrated.
- Scripted and blind sweep both 128/128: success does not demonstrate diagnosis.
- Code, logs, raw results, checkpoint, run script, proposal, template, PDF and README included.

## Next work (suggested, not assigned)
1. Review task design: blind repairs solve every case within 12 actions. Improve intervention costs/constraints and freeze the benchmark.
2. Check PPO learning, advantages/value behavior and reward scale before longer training.
3. Compare complete serial/batched training at equal transition budgets with three model seeds; then multiprocessing, memory and profiler measurements.
4. Review/format Slides; confirm individual team roles; add repository and experiment-dashboard links and grader access.
5. One member submits reviewed PDF/PPTX by Nov22 11:59pm Eastern. Nothing submitted yet.

## Reproduce
Use an existing Python with requirements.txt versions. Run PYTHON=/path/to/python bash run.sh from a COPY: reruns overwrite results/logs/checkpoint. README has exact configurations and limitations. No cloud credits used. Final test outcomes remain reserved.
