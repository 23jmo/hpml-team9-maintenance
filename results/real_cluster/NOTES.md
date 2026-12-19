- Dec 18, ~00:45 to ~03:00: the original session ran 10 more Online Boutique copies (boutique5 to
  boutique14, no node selector) on all 7 nodes, recording pod-scoped faults. Any `boutique`
  final2rep episode ending in that window ran next to those recordings.
- Dec 18 from ~01:25: Qwen round 1 (vllm:round1 = sft_merged + LoRA runs/grpo-Qwen3-4B/final, served on
  triage-a100 port 8000 next to a GRPO process; temperature 0.6, keep 4, result_chars 800, 24 turns)
  on boutique4, then boutique. Ran next to the original session's collection (boutique5-14, the
  collect pool) until ~02:45-03:00. No verify guard: the model's own resolve/escalate decisions count.
- Qwen run restarted at 01:28 on code that records, per turn (llm_turn_stats): exact prompt and
  completion tokens from vLLM's usage field; laptop_wall_seconds (this Mac's round trip, inflated
  while the Mac was saturated, load > 300, until ~02:45); server_seconds from vLLM's own /metrics
  (e2e, time to first token, prefill, decode, queue), only when exactly one request finished
  between the two reads. Per episode, llm_server fingerprints the serving process and card:
  process_start, num_gpu_blocks (168 at gpu_memory_utilization 0.28 = the 40 GB A100, from 01:28),
  so a switch to the 80 GB A100 shows up as a different block count. Episode pacing (30 s a step)
  can slip on the loaded Mac: agent_seconds / steps gives the real pace per episode.
- Server outage, Dec 18 01:41: triage-a100 was stopped while Qwen ran on boutique4 (not a model
  failure). Rows in v3_boutique4_qwen_r1.jsonl with agent_error ConnectionResetError / Connection
  refused (bad_image, config_error, network_loss) are outage rows; --resume reruns them and the
  summary must drop them. While the server was down the evaluator kept injecting faults that failed
  at once, and stopping it mid-episode left a NetworkChaos on boutique4/cartservice (removed 01:50).
  Fixed: evaluate_real now waits for a model server to answer before injecting each fault.
  The memory_leak row (01:28-01:41) ran with the server up and counts.
- Correction (01:55): the server used from 01:21 was the second fork's temporary fit-test server
  (stopped ~01:35). It ran without --generation-config vllm, so requests that left top_k unset got
  Qwen3's generation_config default top_k 20; training and its evaluation sampled with no top_k.
  So even the memory_leak row does not count. All rows of that period are in
  v3_boutique4_qwen_r1_oldserver.jsonl and are excluded. From now on the client sends
  temperature 0.6, top_p 1.0 and top_k -1 explicitly, and the server runs with
  --generation-config vllm.
- 01:54: server back (triage-a100, us-central1-a; round1 and warm_start; vLLM --generation-config
  vllm; checked by the second fork to give the same prompt tokens and greedy replies as training).
  The boutique4 process resumed at 01:54 on code that re-asks after an unparseable reply instead of
  executing it as "wait" (training's rule, adopted at 01:55). The two agree exactly when a reply
  never fails to parse, so a boutique4 row with llm_invalid == 0 counts as is; rows with
  llm_invalid > 0 are rerun on the current code. The boutique queue starts on the current code.
- 02:05: per the user (relayed by the supervisor session), PPO and Qwen are two separate pipelines,
  each evaluated alone. The tier:<ppo>|<llm> handoff mode in commit 4bf8810 is NOT run tonight,
  and no Gemini or other paid calls are made. After round 1: third trials of Qwen round 1 and
  pp2-replay on the same eight faults (one per copy), then Qwen round 2 when it is served.
- Shared-server windows (second fork's own requests to the round1 server, approximate local
  times): 01:54-01:58 (18 requests, one at a time), 02:07-02:10 (up to 4 at once). Qwen turns in
  these windows may have server_seconds = null (more than one request finished between the two
  /metrics reads) and longer laptop-measured latency. From now on its simulated evaluations use
  at most 8 concurrent requests, and it reports each burst's start and end.
- 03:10: the original session's collection is over (its window: 00:58-03:07; boutique5-14 and the
  collect pool deleted). Episodes that ran inside 00:58-03:07 are flagged "next to collection".
  boutique2 and boutique3 returned: from ~03:12 boutique2 runs Qwen round 1 (trial 3), boutique3
  runs pp2-human-cpu (trial 1); boutique4 runs pp2-human-cpu after its Qwen round 1.
- 03:25-03:50: the `boutique` copy was broken for all 18 of its episodes tonight (cal-newbank-cpu x8,
  pp2-replay final2rep x8, Qwen round 1 x2): its productcatalogservice Service had targetPort 1
  (its last-applied config too), so every call into productcatalogservice failed and frontend,
  checkout and recommendation errors were in every page. Probably the old (triage-v2) config_error
  injector of pass 3, which crashed at ~16:54 Dec 17 before cleaning up; later runs then saved the
  broken Service as "last known good" and restored it. The evaluator warned "app did not become
  healthy" but injected anyway. Those rows moved to results_real/invalid/*_brokenapp.jsonl and do
  not count. boutique2-4 show no such signature (checked every episode's page).
  Repair: Service targetPort -> 3550; restarted productcatalogservice, frontend, checkoutservice,
  recommendationservice (stale proxies); recommendationservice crash-looped under load at startup,
  so the load generator was paused until it was ready. Healthy at 03:50.
  Fix: evaluate_real now skips (and records as skipped) any episode whose app is not healthy
  before injection; --resume retries it.
- Confirmed by the original session (03:55): pass 3 injected config_error (targetPort=1) on
  boutique/productcatalogservice at ~16:35 Dec 17 and crashed at 16:54 before restoring (its
  restore covered Deployments only). Its 7 pass-3 rows finished by 16:35 and stand. At 03:55 all
  four copies' Services matched the v0.10.7 manifest.
- Server restart 03:46:57-03:51:15 (evaluators paused, nothing injected). New server: same names,
  weights and settings, --gpu-memory-utilization 0.30, runtime LoRA loading; same greedy replies on
  12/12 fixed prompts. Its fingerprint in llm_server changes (new process_start, num_gpu_blocks).
  Second-fork request bursts: 03:25:11-03:25:21 and 03:51:15-03:51:30 (12 sequential each).
  From ~03:55, GRPO round 2 trains on the same GPU: Qwen turns after that share the card.
- Shared-server burst from 05:11:09 (second fork: 5 models x 64 simulated incidents, up to 8
  requests at once, ~15-25 min; end time to follow). round1 requests may queue behind round-2 LoRA
  batches: Qwen turns in this window have inflated latency and often server_seconds = null.
- 05:29: Qwen round 2 served as "round2" (round 1 + 20 GRPO steps, step 50 of grpo-r2-fitted-c,
  fitted preset + replay with all 10 evaluation pairs held out; reward with premature-close and
  give-up penalties). Same server, same request format as round1. Queued on boutique3 and boutique4
  after their pp2-flash-cpu trials. The second fork's burst ended 05:28:57.
- Shared-server bursts (second fork): 05:11:09-05:28:57 (5 models, up to 8 at once) and
  05:54:06-05:58:18 (r2s50, up to 8 at once); next expected ~06:25-06:50. Qwen round 2 turns in
  these windows (boutique3 from 05:32, boutique4 from 05:41) may show queueing in their latency and
  server_seconds = null; round2 stays on step 50 throughout.
- Shared-server burst 06:29 to ~06:55 (second fork: 7 models x 64 simulated incidents, up to 8 at
  once). GRPO training ended before it, so the GPU is otherwise lighter. round2 stays on step 50.
- 06:42: "round2b" served (step 110 of grpo-r2-fitted-c; held-out simulator resolved 0.266 vs 0.203
  for round2). Queued on boutique3 and boutique4 after their round2 trials. Burst ended 06:41:38.
- Shared-server burst 08:06 to ~08:25 (second fork: control model "ctrl110" on 64 simulated
  incidents, up to 8 at once). Round 2b turns on boutique3/4 in this window may queue.
- 08:15: "ctrl110" (Qwen control: same GRPO training as round2b, 80 steps, but on round 1's simulator
  without replay) queued on boutique2 and boutique3 after their current trials: the real-cluster
  test of whether training on replayed real readings helped Qwen. Burst ended 08:13:54.
- 08:55: the boutique4 round2b trial (07:13-08:49) is invalid: its evaluator's latency baseline was
  captured during a frontend p99 dip (18 ms vs 150-190 at rest), so frontend HighLatency fired in
  all 8 episodes and every close-time health check failed. Moved to
  results_real/invalid/v3_boutique4_qwen_r2b_lowbaseline.jsonl; rerun on boutique4 after ctrl110.
  Fix (eee46b7): latency baseline = median of three 1-minute windows. The two ctrl110 runs started
  08:50 on the old code; they restart on the fixed code at their next episode boundary (their first
  row kept, to be checked for the same signature).
- 09:00: round2b rerun moved to `boutique` (after pp2-flash-cpu trial 3), to finish near the ctrl110
  trials; table notes the copy. Baseline sanity check: frontend "normal" p99 recorded in agents'
  get_service_health results is 98-187 ms in every trial where it appears (rest: ~100-190 ms); no
  low outlier outside the invalidated boutique4 round2b trial.
- 09:06: boutique4 ctrl110 row 1 (memory_leak, run on the old baseline code) had frontend normal
  p99 = 16.8 ms: same artifact, moved to results_real/invalid/; rerun (--resume) queued on boutique4
  after its ctrl110 run. boutique3 ctrl110 row 1 shows no such sign (normal not read; page normal).
- 09:06-09:13: boutique4 ctrl110 restarted cleanly. Replacing its results file under the running
  process (to drop the bad row 1) would have lost its later rows, so that run was stopped; its
  interruption left the memory_leak sidecar, and the next queued run had snapshotted that state.
  Stopped too, boutique4 cleaned by hand and checked against boutique2 (identical deployments,
  all pods ready), and ctrl110 started on boutique4 from scratch at ~09:13 on the fixed code.
  Lesson for the harness: never edit a results file while its evaluator runs.
- 09:25: boutique4 ctrl110's memory_leak (09:11, fixed baseline) was not paged in 5 minutes. All
  earlier memory_leak pages (6-56 s) were the injection rollout's brief currencyservice latency bump,
  which can stay under 3x the median-based normal; the leak's own OOM restart can take longer than
  5 minutes. Paging window extended to 10 minutes (be3b866); unpaged episodes are a separate column
  and are retried with --resume (queued for boutique4 ctrl110).
- ~10:50 Dec 18: billing on project hpml-510801 was disabled (gcloud: billingEnabled false; every
  API call: "This API method requires billing to be enabled"); the GKE API server and the A100
  became unreachable. All evaluators, queues and tunnels were stopped at 10:57. Episodes in flight
  were lost: round2b rerun on boutique (pod_kill; 6 of 8 done), pp2-human-fitted-collect1 trial 2
  on boutique2 (config_error; 2 of 8 done), ctrl110 memory_leak retry on boutique4 (crashed at
  start). Faults possibly still injected, to remove before any further run if billing returns:
  boutique2 productcatalogservice Service selector (config_error: app=productcatalogservice-v2),
  boutique PodChaos sim-pod-kill-cartservice (one-shot; harmless but leftover object).
