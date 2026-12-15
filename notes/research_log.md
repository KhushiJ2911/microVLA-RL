# microVLA-RL research log

Post-training a flow-matching VLA (microVLA, 10.5M params) on LIBERO.

Conventions: every entry is dated; numbers are copied from logs, never typed from memory; each experiment states its
hypothesis, budget and result. Modal spend is tracked per stage.

## 2026-12-03 — Setup and plan

**Goal (headline demo).** Train the tiny VLA on only K demos per task (K≈5 of ~43), then post-train it with its own
rollouts, and show how much of the gap to full-demo SFT (v3, 270/300 = 90% on Spatial inits 20-49) self-generated data closes.

**Why LIBERO-Spatial.** The tiny model works there (v1 210/300, v3 270/300), but scores 0/100 on Goal, Object and LIBERO-10
(runs/libero_eval_*_summary.json in microVLA), so sparse success rewards would give no signal on those suites. Ten tasks with
the same objects, differing only in which bowl the instruction names: success needs language and spatial grounding.
220-step episodes keep rollouts cheap. Reference points: pi0.5 NF4 98/100, full-demo tiny SFT 90%.

**Data.** Demos: HuggingFaceVLA/libero Spatial subset (432 demos, 52,970 frames), already cached at 128 px in
microVLA/runs/libero_cache_128. Post-training data: the policy's own rollouts (images, state, full 16x7
proposal, executed actions, success). Splits: benchmark init states 0-19 = dev, 20-49 = final test; RL rollouts use
randomly sampled resets (to verify) so benchmark states stay untouched.

**Compute.** Modal (~$20 credit, no persistent volume): CPU containers for parallel rollouts.
Laptop (RTX 3050 4 GB, 15 W cap): SFT and post-training updates, data storage. v3 SFT took ~9 h wall on the laptop
(tb timestamps 09:34 to 18:30, 2026-11-14), so laptop SFT runs must be short.

**Method ladder** (from the Doc §15 and review's brainstorm, scratch report kept in notes/probe_brainstorm_2026-12-03.md):
1 RFT (success-filtered flow matching) → 2 AWR / RECAP → 3 FPO → 4 πRL Flow-SDE PPO (GRPO advantages) → extensions
(DSRL, residual RL, best-of-N critic, DAgger with pi0.5).

**Milestone 1 (first results):** generic policy interface, local + Modal rollout collector, few-demo SFT (K=5), baseline
parity check laptop vs Modal, first RFT round.

## 2026-12-03 — Initial implementation (Milestone 1)
- workflow A (workflow): `sft.py`, `common.py` — few-demo SFT, K demos/task for both distillation and flow matching, full-data action normalization kept so units match v3.
- workflow B (workflow): `policies.py` (generic Policy interface; adapters TinyVLA + any LeRobot policy), `envs.py`, `rollout.py`, `evaluate.py`, `modal_app.py` (CPU fan-out, no Volume), `posttrain.py` (weighted FM: demo / all / rft).
- review (workflow, read-only): random resets vs benchmark inits, determinism, CPU software rendering, demo stats, per-task headroom.

## 2026-12-03 — review data findings (full report: scratch, summarized here)
- Raw LIBERO `reset()` samples fresh placements (global numpy RNG via env.seed); 3 seeded resets on task 0 fall inside the
  ranges of the 50 benchmark states. LeRobot wrapper needs init_states=False, hard_reset=True for fresh starts. Keep the 10 settle steps.
- Replay is bit-identical when reset seed AND init state are fixed (fixture poses come from the reset seed, not the init vector).
- Headless software EGL (llvmpipe) works: 146 ms per env step with two 256x256 cameras on the i5-13500H. OSMesa not installed.
  Debian packages: libegl1 libegl-mesa0 libgl1-mesa-dri libgl1 libopengl0.
- Demos per task 35-47 (median length 123 frames). K=5 -> ~6,100 frames.
- Per-task test success (of 30), v1 / v3: t0 28/29, t1 26/24, t2 29/29, t3 23/29, t4 (top drawer) 10/26, t5 (on ramekin) 10/25,
  t6 28/30, t7 28/30, t8 15/27, t9 (wooden cabinet) 13/21. Failures always hit the 220-step cap.
- Laptop eval wall time ~9-10 s/episode, policy ~2 s of that.

## 2026-12-03 — SFT K=5 started (laptop)
`sft.py --demos-per-task 5 --steps 5500 --distill-steps 500 --batch-size 16 --distill-batch-size 8 --lr 3e-4 --ema 0.999
--color-jitter --seed 0 --compile --out runs/sft_k5 --wandb online`. 50 demos. ~2.9 steps/s, peak VRAM 0.93 GB, ETA ~30 min.

## 2026-12-03 23:00-23:45 — First runs
- SFT K=5 (laptop) finished: 5,500 steps, final train loss 0.080, val loss 0.220 (step 5250). Checkpoint runs/sft_k5/latest.pt.
- Modal rollout smoke test passed (image build fixed twice: cmake for egl_probe; base64 for multi-line build script).
  1 episode v1 task 0 init 0: success in 79 steps, 54.9 s wall, est. $0.0023. Software EGL on 2 vCPU is ~6x slower per
  episode than the laptop with iGPU rendering (laptop ~9-10 s/episode).
- Local v1 collection on random resets (laptop, iGPU EGL) got 27 episodes (22 successes) before an OOM kill with
  4 workers + SFT running (each worker ~2.6 GB RSS). Rollout shards are ~0.75 MB/episode.
- **User directive (23:40): no training on the laptop; all training on Modal.** Laptop stopped; it orchestrates and stores data.
- Modal SFT sweep K=2,10 (L4, same recipe as laptop K=5) running; only ~3-4 it/s, likely CPU/data-bound; workflow D asked to fix.
- Paired Modal eval v1 vs SFT-K5 on bench dev inits 10-19 running.
- workflow D writing modal_posttrain.py + rl_loop.py (collect on Modal -> post-train on Modal GPU -> eval on Modal -> wandb, with a $ budget stop).
- SFT sweep on Modal L4 done: K=2 (20 demos) and K=10 (100 demos), same recipe as laptop K=5. 16.6-17.0 it/s,
  ~372 GPU s each, est. $0.10 each (vs ~30+ min on the laptop). Final train loss K=2 0.019 (memorizing), K=10 0.105.
  Wandb group "sft". Dev evals (bench 10-19, 100 episodes each) of K=2/K=10 launched on Modal, paired with v1/K=5.

## 2026-12-03 23:45 — Dev eval, Modal (bench inits 10-19, noise seed 0, 100 episodes per arm)
| Arm | Success | Per task (of 10) t0..t9 |
|---|---:|---|
| v1 (full data) | 65/100 (Wilson 55-74%) | 7 8 8 8 3 2 9 9 4 7 |
| SFT K=5 | 10/100 (6-17%) | 2 1 4 0 0 0 2 1 0 0 |
Paired: only-v1 56, only-K5 1, McNemar p=8e-16.
- Platform parity: v1 was 71/100 on the laptop on the same inits (different renderer + noise stream); 65 is inside the
  interval and the weak tasks match (t4 drawer, t5 ramekin, t8). Accept Modal numbers, but compare arms only within Modal.
- Mean Modal wall time per episode 50 s (v1) / 66 s (K5, more failures run to 220 steps).
- K=5 is too weak for sparse-reward RFT (5 tasks at 0/10). Waiting on K=10/K=2 before choosing the few-demo base.

## 2026-12-03 23:50 — Demo-count curve (dev 10-19, Modal, same recipe 500 distill + 5,500 FM steps, batch 16)
| Demos/task | Total demos | Dev success | Per task t0..t9 |
|---:|---:|---:|---|
| 2 | 20 | 7/100 | 2 0 3 1 0 0 0 1 0 0 |
| 5 | 50 | 10/100 | 2 1 4 0 0 0 2 1 0 0 |
| 10 | 100 | 15/100 | 2 1 2 1 1 0 3 3 1 1 |
| ~43 (v1 recipe) | 432 | 65/100 | 7 8 8 8 3 2 9 9 4 7 |
K2 vs K10 McNemar p=0.096. Success falls off steeply below the full dataset. 15% leaves sparse-reward RFT with ~15
successes per 100 episodes, so training K=20 (est. 30-50%) as the few-demo RL base. The curve itself is a demo plot.
- Real Modal spend so far (billing summary): $1.67 of credits (in-script estimates under-count image builds/startup).
- v1 RFT loop round 0: collection 69/100 on fresh random resets 0-9, est. $0.17.

## 2026-12-04 00:01 — FIRST RL RESULT: v1 + RFT round 0
Config: rl_loop.py --mode rft, 100 collection episodes (10/task, fresh random resets 0-9), 69 successes -> 1,482
decisions; 500 steps, lr 1e-4, batch 8, EMA .999, freeze vision+prefix, 25% demo replay (5 demos/task), from v1.
Train 52.6 L4-seconds ($0.015). Collect est. $0.17, dev eval est. $0.17.
**Dev (bench 10-19, noise 0): 65/100 -> 74/100. Paired: only-base 3, only-RFT 12, McNemar exact p=0.035.**
Caveat: dev is also used to monitor; final claim needs test inits 20-49. Round 1 running.

## 2026-12-04 00:20 — K=20 base and few-demo RFT track
- SFT K=20 (200 demos): dev 27/100, per task 2 3 3 2 0 0 6 5 5 1. Curve 2/5/10/20/~43 demos per task ->
  7/10/15/27/65%. K=20 chosen as the few-demo RL base (successes on 8/10 tasks).
- v1 RFT round 1 collect: 69/100 (round-0 model on fresh resets 10-19).
- Launched k20-rft: 3 rounds x 200 episodes (20/task), same update recipe as v1-rft, demo replay restricted to the base's
  own 20 demos/task, budget $3. Real Modal spend before launch: $2.46.

## 2026-12-04 00:40 — AWR implemented (commit 062e9a1), k20-awr launched
- value.py: MLP V(pooled prefix features of the round's starting policy, task one-hot), BCE on G_t = success * 0.95^(decisions
  to success). A_t = G_t - V; w = min(20, exp(A/0.1)) normalized to mean 1; demos weight 1. Logs held-out AUC/Brier vs per-task baseline.
- k20-awr matches k20-rft exactly (3 rounds x 200 episodes, 500 steps, lr 1e-4, batch 8, freeze vision+prefix, 25% replay of
  the base's demos, no previous-round data) so the only difference is the per-sample weight. Runs from a frozen worktree
  (../microVLA-RL-awr at 062e9a1).
- v1-rft round 1 trained on 1,529 decisions (round-0 model's collection 69/100).

## 2026-12-04 00:35 — Incident: k20-rft stalled 00:18-00:33
The k20-rft loop ran from the live repo. workflow E's AWR edit made posttrain.py import value.py, but the running loop's
Modal image (built from the old source list) lacked it -> train_on_gpu crash-looped at container start
(DeserializationError: 'value' module not available). No results lost; negligible cost. Fix: stopped the app, resumed
the loop (state.json) from the frozen worktree at 062e9a1. Rule from now on: experiments run only from frozen worktrees.
- k20-awr round 0: collect 47/200, trained on all 7,874 decisions (pack 385 MiB, 162.8 L4-seconds, est. $0.046).

## 2026-12-04 00:50 — Course correction (user feedback)
K20 after one round: RFT 29/100 (p=0.84 vs 27), AWR 24/100 (p=0.68); AWR value head AUC 0.79, Brier 0.099 vs task-mean
0.109, weights success 5.5 / failure 0.23 (AWR ~ soft RFT). Both loops stopped (rounds 1+ not run).
User: too little data to separate methods; using a weak base was a poor choice. Agreed: a weak policy's failures are mostly
perceptual (which/where bowl), which self-imitation with a frozen encoder cannot fix, and 27% success yields little signal.
New plan: strong base (v1, later v3); proper RL (review to pick: Flow-SDE GRPO / FPO); much more data per update, made
affordable by render-on-demand + vectorized rollout workers (workflow F); larger, power-analysed evals.
Real spend so far: $5.10.

## 2026-12-04 01:00-01:40 — Approvals and gates (user now approves every spend)
- review design for the next block saved to notes/probe_rl_design_2026-12-04.md: v1 base; πRL Flow-SDE (one stochastic
  denoising step per chunk) + GRPO (groups of 4 episodes per reset), 5 updates x 768 episodes, weak tasks oversampled;
  controls matched-data RFT and online RFT; dev 240 (power ~86% for +8 pp), final test 300; budget $7-12.
- Gate 1 APPROVED (user, ~01:20): rollout benchmark, 20 episodes x 4 configs, <= $0.30. Spend before: $5.23. Running.
- Gate 2 APPROVED (user, ~01:40): workflow G implements Flow-SDE + GRPO in worktree ../microVLA-RL-grpo (branch grpo). No spend.
- Gate 3 (sanity checks on Modal, ~$0.25-0.50) and gate 4 (full block) NOT yet approved.

## 2026-12-04 (after reboot) — Paused
- Laptop rebooted ~01:45: benchmark died during arm cpu2-old before printing results (spend $5.23 -> $5.29); workflow G
  (Flow-SDE + GRPO) died mid-implementation — partial edits uncommitted in ../microVLA-RL-grpo (grpo.py, protocols.py,
  sampler changes). Nothing running on Modal.
- User approved GRPO and DSRL as ablations (code). User then said: don't run anything on the laptop for now. All work paused.
- New rule: no local sim/training, briefs kept in notes/briefs/.

## 2026-12-04 ~02:05 — GRPO code done, DSRL started
- User clarified: workflow + Modal are fine; just no heavy local compute.
- Flow-SDE + GRPO finished (branch grpo, commit fecbdef). 35 tests pass, 2 skipped. workflow reported that the real-checkpoint
  parity tests fail; re-run on the real machine: they pass on both main and grpo (sandbox artifact).
  Reviewed SDE math: s^2 = h*0.09*t/(1-t); mu = x - h[v + sigma_t^2/(2t) * eps_hat], eps_hat = x + (1-t) v (the model's
  implied noise for the linear path), i.e. the score-corrected, marginal-preserving reverse step.
- DSRL ablation (workflow H) being written on branch grpo: frozen v1; Gaussian noise policy on pooled prefix features + task,
  initialised to N(0,I) (= v1 sampler); same GRPO group manifests, PPO clip on log pi(z|o), KL to N(0,I) prior.
- Benchmark rerun (arms cpu2-on-demand, cpu8-vector, gpu-vector) running on Modal within the approved $0.30 cap.

## 2026-12-04 02:10 — Overnight autonomy granted
User (going to sleep): complete good experiments so there is something to learn from; keep all budget under $20; use
review when stuck. Interpretation: cumulative Modal spend (billing summary) <= ~$19.5 total (was $5.29), i.e. <= ~$14 more.
Plan: benchmark -> gate-3 sanity (GRPO ratio, SDE-vs-Euler zero-update, DSRL init == v1) -> main block (Flow-SDE GRPO,
DSRL, matched-data RFT, online RFT if budget) -> final test evals (bench 20-49) -> learning summary.
Correction (user): budget is ~$20 MORE, i.e. ~$26 cumulative. Hard cap used: $25.5 cumulative (billing summary).

## 2026-12-04 02:05 — Rollout benchmark (20 v1 episodes on random resets per arm; real spend $5.29 -> $5.43)
| Arm | est. $/episode | worker s/episode | successes/20 |
|---|---:|---:|---:|
| cpu2 old path (earlier runs) | ~0.0035 | ~50 | - |
| cpu2 render-on-demand | **0.00072** | 21.9 | 13 |
| cpu8 vectorized (6 envs) | 0.0018 | 13.8 | 14 |
| T4 vectorized (6 envs, NVIDIA EGL works on Modal) | 0.0026 | 8.8 | 14 |
- Choose cpu2 render-on-demand, many containers in parallel (~5x cheaper than before).
- Noise streams identical across arms (540-550 shared chunks), but physics traces differ bitwise across machines/batching
  (0/20 bitwise identical) and outcomes agree only 15-17/20. LIBERO episodes are chaotic: tiny float differences flip
  outcomes. Consequence: compare arms only on the same worker type; rely on large paired evals, not single episodes.

## 2026-12-04 ~02:10 — DSRL code done; review red-team review (full: microVLA-RL-grpo/notes/briefs/probe_redteam_report.md)
DSRL committed on branch grpo (40 tests pass). review's must-fix list before any spend:
1. KL checked before the step -> overshooting weights can be saved. Need post-step KL on a fixed stratified audit set
   (>=512 decisions) with rollback; nonfinite -> reject.
2. sigma 0.3: per-coord SD 0.032 at t=0.1 vs 0.285 at t=0.9; same velocity change costs 81x more KL at t=0.1. Keep 0.3
   for the zero-update check, log KL/action change per injection time.
3. GRPO clip 0.1 on a joint 112-D ratio: ~48% of ratios outside the clip at KL 0.01 (Gaussian reference). Keep lr 1e-5,
   KL ceiling 0.02, cap 400 minibatches; log accepted steps.
4. Uniform 20 groups/task (training weights = eval weights). Matched-data RFT = round 1 of online RFT on the identical
   GRPO shards. Online RFT keeps its lr 1e-4 + EMA .999 recipe -> a recipe comparison; report it as such.
5. Base v1 (proven same-platform signal); re-run baseline on tonight's worker; full 240-job paired dev every round.
6. DSRL as written is unsafe (clip 0.2 on joint ratio, prior KL gives no bound): fix std at 1, lr 3e-5, 1 epoch,
   rollback; run only after GRPO/RFT if budget allows.
7. Spending: single cumulative ledger vs real billing, bounded submission waves, no client-side recompression.
Plan: gate 1 (pilot 40 episodes + replay ratio check), gate 2 (v1 Euler vs v1 SDE, 240 paired dev, SDE loss <= 5 pts),
3 rounds x (GRPO + online RFT) with mixed-group gate (>= 50/200), per-round dev, then 300-job test once.
Budget (40% margin, 1 h GPU allowance per update): ~$17 more -> ~$22.5 cumulative (< $25.5 cap).
workflow I implementing the must-fixes.

## 2026-12-04 ~02:20 — Safeguards done (grpo 504da28, 54 tests pass); night run started
Run dir: runs/v1-grpo-rft-night1 (frozen source snapshot in source/, env.sh, gate scripts). Spend guard reads metered
billing ($7.87 metered incl. $2.41 storage covered by free tier; credits used $5.41); cap 25.5 applied to metered, so
~$2.4 stricter than needed. Gate 1 (40-episode recorded pilot + L4 replay ratio check at all 9 times) running.

## 2026-12-04 ~02:25 — Gate 1 caught a reset bug (task 4)
Pilot: 40 episodes collected (10 groups x 4 replicas, 11.2 episodes/min, est. $0.027). The group check failed: in task 4
(bowl in the top drawer) all 4 replicas had different settled pose/obs hashes; robot state identical, but first images
differ by 3.6-5.0/255 mean abs. The other 9 tasks matched exactly. So part of the task-4 scene is randomised outside our
reset seed. GRPO assumes identical starts within a group, so this must be fixed (it also adds noise to every task-4 eval).
Pilot outcomes per group (replicas): t0 FFFF, t1 TFFT, t2 TTTT, t3 TTFT, t4 FTFF, t5 FTTT, t6 TFTT, t7 TTTT, t8 FFTT,
t9 TFFF -> 7/10 groups mixed (good signal density). workflow J investigating the seeding.
Root cause (workflow J): LIBERO appends a duplicate drawer-joint (and stove) sampler on every hard reset; each consumes a numpy
draw before fixture placement, so the cabinet pose for a given seed depended on the process's reset history. Benchmark
init vectors omit fixtures, so bench evals were affected too (all earlier task-4 evals, incl. microVLA's, had
history-dependent cabinet poses). Fix: rebuild samplers + seed sim startup on every hard reset; verified bit-for-bit.
Old pilot/source moved aside; all tonight's arms (incl. v1 baseline) are re-run under the fixed reset.

## 2026-12-04 ~02:35 — Gate 1 PASSED (fixed resets, snapshot 4ec2330)
40 pilot episodes (25 successes), 10/10 groups with identical settled poses, 7/10 mixed. Replay on L4 of CPU-collected
SDE transitions at all 9 injection times (512 decisions): max ratio error 4.6e-5 (<1e-3), max KL 2.8e-10 (<1e-6).
Recorded-rollout cost $0.00072/episode (same as unrecorded benchmark). Pack 39 MiB for 1,219 decisions.
Gate 2 (v1 Euler vs v1 Flow-SDE, zero updates, 240 paired dev jobs) started.

## 2026-12-04 ~02:45 — Gate 2 (zero-update, v1 Euler vs v1 Flow-SDE, 240 paired dev jobs)
| Subset | Euler | Flow-SDE | Euler-only / SDE-only | McNemar p |
|---|---:|---:|---:|---:|
| all 240 | 166 (69.2%) | 169 (70.4%) | 24 / 27 | 0.78 |
| 192 pairs with identical settled starts | 146 (76.0%) | 149 (77.6%) | 17 / 20 | 0.74 |
| bench 0-19 (200) | 139 | 143 | 19 / 23 | 0.64 |
| random reserved (40) | 27 | 26 | 5 / 4 | 1.00 |
Per task Euler/SDE (of 24): t0 18/19, t1 21/19, t2 20/23, t3 21/20, t4 11/9, t5 6/9, t6 21/22, t7 21/23, t8 14/14, t9 13/11.
-> The stochastic step costs nothing (criterion: lose <= 5 pts). v1 dev baseline under the new protocol: 69.2%.
BUT pairing check failed: 48/240 jobs had different settled poses between arms (tasks 4:20, 5:12, 2:8, 8:8; 40 bench,
8 random) -> resets still depend on process history. workflow K investigating; main run blocked on it.
Real cost: gate 2 = $0.72 for 480 episodes (~$0.0015/episode all-in, 2x benchmark due to container startup).
Metered $8.71.
Root cause #2 (workflow K): heterogeneous Modal CPUs. OpenBLAS picks different kernels per CPU -> controller torques differ
during the 10 settle steps -> different settled poses; llvmpipe picks different SIMD paths -> different pixels from
identical poses. The 48 mismatches were 6 complete shards (= 6 containers). Fix: pin OPENBLAS_CORETYPE=Haswell and
llvmpipe 256-bit path in the image; clear all mjData before restoring bench states. Re-running gate 2 to verify across containers.

## 2026-12-04 ~03:00 — Gate 2 rerun on c6aa8e8: pinning NOT sufficient
Still 52/240 mismatched settled starts across containers. Results reconfirm the SDE gate: Euler 165/240, SDE 168/240
(Euler-only 24, SDE-only 27). Decision: co-locate all arms of each job in the same container (job-major shards) instead
of chasing cross-machine bit-exactness; record host CPU per row. Metered $9.09.

## 2026-12-04 03:20 — Gate 2 PASSED with co-located arms (snapshot = grpo HEAD after co-location commit)
240/240 jobs co-located, 0 settled mismatches. Rows show 5 distinct host CPU flag sets (confirms heterogeneous hardware).
v1 Euler 163/240 (67.9%), v1 Flow-SDE 175/240; Euler-only 18, SDE-only 30 (p~0.11) -> SDE sampler does not hurt.
Metered $9.32. Main block round 1 (GRPO + online RFT sharing the first 800 episodes, then 3-arm paired dev) started.

## 2026-12-04 03:38 — Round 1 collection (shared by GRPO and online RFT)
800 episodes (200 resets x 4 replicas, 20 per task), Flow-SDE sampler, v1: 552/800 successes (69%), est. $0.55.
Mixed groups 95/200 (gate: >= 50 over >= 6 tasks: PASS). Per task successes/80 (mixed groups/20):
t0 67 (7), t1 64 (9), t2 78 (2), t3 70 (9), t4 28 (15), t5 15 (11), t6 68 (9), t7 73 (6), t8 43 (11), t9 46 (16).

## 2026-12-04 03:45 — GRPO round-1 update stopped by the KL trust region after 4 minibatches
Replay check fine (ratio err 4.6e-5). Update: 4 accepted minibatches of 48 decisions (190 unique of 23,113), then the
5th overshot the 0.02 ceiling (0.022). KL by injection time: t=.1 0.136, .2 0.015, .3 0.006, .5 0.0017, .9 0.0001 ->
the t=0.1 step (s^2 ~ 1e-3) dominates: tiny mean changes = big KL while executed actions moved only 0.0036 RMS.
Lesson: with Flow-SDE, KL per injection time scales like 1/s_t^2; a single averaged KL budget is governed by the
least-noisy step. Online RFT round 1 runs meanwhile (independent of the GRPO update). review consulted on the fix
(proposal: train/audit only t >= 0.3 and larger minibatches 48 -> 384).
review pushed back on my proposal (drop t<0.3): at t=.1 the RMS latent mean displacement is 0.0165 vs 0.0082 at t=.2
(from E|dmu|^2 = 2 s^2 KL), i.e. the low-t step genuinely moved most; filtering would hide real change and bias the
surrogate; a restricted sampler would need a fresh Gate 2. Adopted review's config: keep all 9 times and the .02 rollback,
lr 1e-5 -> 3e-6, batch 48+16 -> 384+64, one pass without replacement (<= 61 steps), stop when accepted KL >= .01,
log 2 s^2 KL per time. Also: online RFT now gates only on the shared round's collection checks. workflow M implementing.
03:55 — Spend guard refused a submission: Modal's billing summary dropped ($10.45 -> $9.91; provisional usage is revised).
Fix (2d68afa): keep the higher ledger value instead of refusing (conservative). Round-1 GRPO retrain resumed.

## 2026-12-04 04:00 — Round 1 updates done (review config)
GRPO: 61/61 accepted steps = one full pass over all 23,113 decisions; final KL 0.0041 (well under the .01 target),
clip fraction .14, gripper flips 0, executed-action change 0.0038 RMS; KL by t: .1 0.026, .2 0.005, .3 0.002, ... .9 1e-4.
L4 297 s ($0.085). Online RFT: 12,201 success decisions (552 episodes), L4 195 s ($0.056). 3-arm paired dev running.
Note: the trust region is now not binding; with lr 3e-6 this is a conservative step (review's intent).

## 2026-12-04 04:12 — Round 1 paired dev (240 jobs, 3 arms co-located, 0 start mismatches)
| Arm | Success | vs v1 gained/lost | McNemar p |
|---|---:|---:|---:|
| v1 | 168 (70.0%, Wilson 64-75%) | - | - |
| online RFT r1 | 167 (69.6%) | 26 / 27 | 1.00 |
| GRPO r1 | 162 (67.5%) | 20 / 26 | 0.46 |
GRPO vs RFT: 25 / 30, p=0.59. No arm moved. Even near-identical policies differ on ~50 of 240 paired episodes
(chaotic contact dynamics) -> this dev set can only resolve ~6-point changes. Metered $10.59. review consulted on rounds 2-3.
review plan (adopted): rounds 2-3 with GRPO up to 3 reshuffled passes (lr 3e-6, stop at KL .01, rollback >.02), RFT
unchanged; dev after round 2 only (collapse check); final test bench 20-49 x 300 for GRPO r3, RFT r3, v1, plus 3 extra
noise seeds on the same starts for GRPO vs RFT with a start-clustered paired CI. DSRL skipped this cycle (a 4th arm
answers a different question while the primary comparison is still imprecise). Dev MDE at 240 pairs ~8 pts (80% power).

## 2026-12-04 04:50 — Round 2 GRPO (3 passes)
Collection with GRPO r1: 575/800 (71.9%; round 1 with v1 was 552/800, different resets so unpaired), 93 mixed groups.
Update: 177/177 accepted steps = 3 full passes; KL 0.0035 (target .01 never reached), clip .18, gripper flips 0.0004,
executed-action change 0.0092 RMS (2.4x round 1); L4 803 s. KL by t: .1 .017, .2 .005, .3 .003 ... .9 2e-4.
Interesting: KL vs the collection policy stays small even after 3 passes; the PPO clip (.1) limits per-decision movement.

## 2026-12-04 05:20 — Round 2 paired dev (240 jobs, 3 arms co-located): FIRST SIGNIFICANT EFFECT
| Arm | Success | vs v1 gained/lost | McNemar p |
|---|---:|---:|---:|
| v1 | 164 (68.3%) | - | - |
| online RFT r2 | 185 (77.1%) | 34 / 13 | 0.003 |
| GRPO r2 (3 passes) | 168 (70.0%) | 24 / 20 | 0.65 |
RFT vs GRPO: 34 / 17, p=0.024. RFT gains are broad (wins >= losses on 9/10 tasks; biggest on the hard tasks
4 (+5/-0) and 5 (+5/-1)). GRPO's per-decision updates stayed tiny (KL .0035) -> no measurable change yet.
Interpretation so far: filtered BC with lr 1e-4 moves the policy much further per round than clipped PPO at lr 3e-6.
This is a DEV result (dev was used for monitoring); the held-out test (bench 20-49) after round 3 is the real verdict.
Round 2 GRPO collect 575/800, RFT collect 573/800. Metered ~$12.9.
05:25 — Spend guard refused round 3 (projected $23.54 > $23.50 round cap; metered $13.43). Cause: completed jobs keep
their full reservation estimate (e.g. $0.672 per L4 job vs $0.06-0.23 real), so ~$6.2 of overestimates accumulate in the
ledger permanently. Code bug: receipts should shrink to measured cost on completion. I did not hand-edit the ledger
(safety guard; left for the user). Decision: skip round 3; run the held-out test (bench 20-49, 300 starts) on the
round-2 checkpoints (GRPO r2, RFT r2, v1) + 3 extra noise seeds for GRPO vs RFT, within the guard's admitted budget.

## 2026-12-04 05:40 — HELD-OUT TEST, seed 0 (bench inits 20-49, 300 paired starts, 3 arms co-located, 0 mismatches)
| Arm | Success | Wilson 95% | vs v1 gained/lost | McNemar p | paired 95% CI of diff |
|---|---:|---|---:|---:|---|
| v1 | 201/300 (67.0%) | 61.5-72.1 | - | - | - |
| GRPO r2 | 214/300 (71.3%) | 66.0-76.2 | 32 / 19 | 0.09 | -0.3 .. +9.0 pts |
| online RFT r2 | 213/300 (71.0%) | 65.6-75.8 | 38 / 26 | 0.17 | -1.2 .. +9.2 pts |
GRPO vs RFT: 31 / 30, p=1.0. The dev gap (RFT +9 pts, GRPO +2) did NOT replicate: on held-out starts both arms are
~+4 pts over v1, not significant. Lesson: dev was looked at every round -> selection/winner's curse; one paired 240-run
has ~8-pt MDE. 3 more noise seeds for GRPO vs RFT on the same 300 starts are running.
Per task, held-out seed 0 (v1 / GRPO r2 / RFT r2, of 30): t0 27/27/27, t1 22/23/27, t2 30/29/26, t3 22/22/23,
t4 11/17/14, t5 6/9/10, t6 28/26/24, t7 26/28/26, t8 17/17/17, t9 12/16/19 -> both RL arms gain on the HARD tasks
(4, 5, 9: v1 29/90 -> GRPO 42/90, RFT 43/90) and give a little back on easy ones (2, 6), consistent with
learning from mixed-outcome groups / successes concentrated where v1 fails often.
05:45 — 3-noise-seed replicate run refused by the spend guard (projected $26.77 > $25.50) due to the same ~$6 stale
reservations; real metered $14.53. Night run ends here. Pending user decision: fix receipt reconciliation (shrink
completed receipts to measured cost) or approve a manual ledger reconcile; then round 3 and/or the replicates (~$4-6).

## Night summary (2026-12-04)
- Infrastructure lessons (the bulk of the night): LIBERO resets were history-dependent (duplicate drawer/stove samplers)
  and Modal's heterogeneous CPUs give different settled states (BLAS/llvmpipe) -> co-locate all arms of a start in one
  container; 0 start mismatches since. This also affected all earlier task-4 evals.
- Flow-SDE GRPO: replay exact (ratio err 5e-5); KL is dominated by the least-noisy injection step (t=.1).
  lr 3e-6 / batch 384 / up to 3 passes kept KL < .005 and moved executed actions ~0.01 RMS per round.
- Result: after 2 rounds, held-out test GRPO 71.3% and online RFT 71.0% vs v1 67.0% (p=.09/.17), equal to each other;
  gains concentrate on the 3 hardest tasks. Dev showed RFT +9 pts (p=.003) but did not replicate on test.

## 2026-12-04 — Next experiment approved by user (~$5 tier): offline RECAP
review (notes/briefs/probe_recap_report.md) changed the plan: no hard-task round yet (confounds); primary
hypothesis = RECAP from v1 beats success-filtered RFT from v1 trained on the SAME 2,720-episode pool (only 480 distinct
starts). Critic cross-fit by start; advantage = 3-decision bootstrap V(s_t+3)-V(s_t), per-task 70th pct threshold;
zero-init label offset on the first instruction embedding; deploy I=1, no CFG. Fresh locked test (bench 20-49 already
influenced choices): 60 unseen random starts/task = 600 starts x 4 arms (RECAP, matched RFT, RFT r2, v1; v1 kept as
reference by me, review had 3 arms x 750). Budget ~$4.65. Also fixing the spend-guard over-reservation (workflow O).
13:20 — User closing laptop: RECAP run paused by request. RECAP checkpoint trained and saved
(microVLA-RL-grpo/runs/v1-offline-recap/recap/latest.pt); matched RFT was still packing (no checkpoint). Chain and
Modal app stopped. Metered ~$14.30. Resume: rerun run.sh with the RECAP training step skipped.

## 2026-12-04 18:15 — Offline RECAP: critic + hard-task dev (collapse check passed)
Critic (cross-fit by start, 5 folds): out-of-fold AUC 0.88, Brier 0.138 vs task/behaviour baseline AUC 0.74, Brier 0.215.
RECAP labels (A = V(t+3)-V(t) > per-task 70th pct): positive rate 36% on success-episode decisions vs 22% on failures,
so the label is not just "episode succeeded" (as review required). Matched RFT: 1,977 success episodes, 42,952 decisions.
Hard-task dev (tasks 4,5,8,9 x 24): RECAP 50/96, matched RFT 49/96 (only-RECAP 12, only-RFT 11) -> no collapse; v1's
held-out hard-task rate was ~0.38. Fresh 600-start x 4-arm test started. Compute $13.05 (shared with cotrain session).
WARNING (label-flip diagnostic): flipping RECAP's label I=1 -> 0 changes executed actions by only 0.00044 mean abs
(max 0.0059) over 64 decisions. The advantage conditioning barely took: the zero-init offset hardly moved (prefix frozen [WRONG, see the 2026-12-10 correction],
400 steps). So this RECAP is close to plain BC on ALL episodes (successes + failures) + demos. The test then compares
"imitate everything" vs "imitate successes" rather than true advantage conditioning. Fix for a real RECAP: higher lr on
the offset / unfreeze the first instruction embedding / label dropout + CFG, and check flip delta before evaluating.

## 2026-12-04 18:35 — FRESH LOCKED TEST (600 unseen random starts, 60/task, 4 arms co-located, 0 mismatches)
| Arm | Success | Wilson 95% |
|---|---:|---|
| v1 | 428/600 (71.3%) | 67.6-74.8 |
| RECAP (offline, from v1) | 434/600 (72.3%) | 68.6-75.8 |
| matched RFT (offline, from v1, same pool's successes) | 448/600 (74.7%) | 71.0-78.0 |
| online RFT r2 (last night) | 440/600 (73.3%) | 69.7-76.7 |
Primary (prespecified) RECAP vs matched RFT: only-RECAP 33, only-RFT 47, exact McNemar p=0.15, diff -2.3 pts,
task-stratified 95% CI -5.3..+0.6 -> RECAP NOT better; if anything slightly worse (consistent with its label barely
being used: ~ BC on all data incl. failures, which dilutes the successes).
Secondary (CIs only, no tests): matched RFT - v1 +3.3 (-0.1..+6.8); online RFT r2 - v1 +2.0 (-1.3..+5.3);
matched RFT - online RFT r2 +1.3 (-1.9..+4.5). Hard task 4: v1 20 -> RFT arms 24-26 of 60.
Takeaways: (1) every RL/filtered-BC variant lands +1..+3 pts over v1 on fresh starts; consistent direction across
two independent test sets, still borderline. (2) Offline RFT on 2,720 pooled episodes ~= 2 rounds of online RFT.
(3) RECAP needs working conditioning (flip delta check) before it can be judged.
Compute $14.55 (incl. the cotrain session's SFT running alongside); this experiment ~ $2 real.

# Phase 2 (spec: notes/phase2_spec.md)

## 2026-12-10 — Phase 0 checks (CPU only, no Modal spend)
Workspace compute so far (`modal billing summary`, 2026-12-10, all sessions this month): Ephemeral Apps $32.07, Credits
-$32.07, Billed Cost $0.00 (Volumes $7.23 and egress $0.26 covered by free allowances).
1. Spend guard over-counting: **already fixed in phase 1** (commits b6e6c49, d7f1e19 on the old grpo branch, carried
   into this repo). A finished receipt shrinks to measured cost × 1.25 and expires after 2 h. Covered by
   tests/test_spend.py::test_completed_receipts_expire_and_audit_even_if_admission_is_refused (asserts shrink to
   .075 and expiry). The live ledger has 6 completed receipts older than 2 h and 3 legacy unnamed in-flight
   reservations ($2.04). The guard's own code expires and releases them on the next check, with no app running.
   Not hand-edited.
2. GRPO docs: `group_advantages` returns (r − mean)/(std + 1e-6). experiments/03 README said "reward minus group
   mean". Fixed.
3. RECAP diagnosis corrected. `label_offset` was trainable (verified: requires_grad=True and in the optimizer
   groups under vision+prefix; 93 frozen tensors are camera_embedding, vision.*, tokens.*, layers.*.prefix.*). The deployed checkpoint
   holds EMA weights only (slim_weights merges EMA over model); raw offsets were not kept. EMA: row norms
   0.0091/0.0079, good−bad 0.0125, max |coord| 0.0017; the offset is added to the first instruction token `pick`
   (tokens.weight[17]), scaled norm 7.368, so good−bad is 0.17% of it (review reproduced; I re-checked). [Earlier draft
   used the mean of all 2,076 embedding rows, 0.44: wrong tensor, corrected.] Hypotheses (untested): zero init, small
   lr×steps budget, EMA retaining ~67% of the zero start, frozen prefix path. The flip check does not explain the
   success difference. My phase-1 statement "prefix frozen"
   was wrong.
4. New locked final test: deferred until the PLAN's power analysis sets its size (spec order). Will be created before any
   phase-2 training (not yet created).

## 2026-12-10 — PLAN v2, decisions, Stage 1 code (no experiment spend)
- User rule: no local compute at all. Tests now run on Modal (`python -m infra.modal_tests`): first run 114 passed,
  1 skipped, $0.0134 (190 worker-seconds).
- review red-team of PLAN v1 (notes/briefs/probe_p0b_plan_review.md): 7 MUST-FIX items, all applied in PLAN v2 (pairing
  and inference scope, a withdrawn 4-point power claim, the decision rule, a real compute cap, gates on deployed
  checkpoints, costs, spec checkpoints).
- MDE (80% power, α = .01, per-seed SD 2–3 points): 5 seeds 5.3–7.9 points, 8 seeds 3.2–4.8. **User chose 8 seeds.**
  Stage 1 estimate ≈ $31.7 (superseded below: $39.05 with per-seed practice gates).
- Credits: November $94.73 used, December so far $32.10, billed $0. The remaining balance isn't visible from the
  CLI; asked the user.
- workflow S1a: fixed RECAP (label_embed in the time condition, dropout, own lr, outside the EMA, CFG, legacy loader),
  SFT-continue, matched budgets, gates, group spend reconciliation. review S1a review: 3 MUST-FIX (failed gates still
  publish checkpoints; pool not bound to its seed and to v1; β missing from one Modal identity path), sent to workflow
  (S1c) together with the S1b build.
- Round-1 sharing (Stage 2): review says it's valid for GRPO/PPO and for RFT/RECAP training if the pool is collected
  with Flow-SDE and the full likelihood fields are recorded. It is **not** valid for DSRL (Euler, initial-noise
  policy), so DSRL collects its own round 1. Awaiting the user's decision. The pool collector will support both
  samplers.
- User approved round-1 sharing (Stage 2 GRPO/PPO reuse 200 preselected groups of the Stage 1 Flow-SDE pool). DSRL:
  its own round 1 on the identical 200 starts and replica indices, with the same budgets and Euler deployment
  (PLAN §1.3a). Added the pool-sampler parity gate (v1 Euler vs v1 Flow-SDE on the practice test).

## 2026-12-10 — Review rounds S1c–S1f (no experiment spend)
- review S1c (5 MUST-FIX): pool default sampler, sampler-parity gate on the practice lock and precision, Flow-SDE
  receipt validation, final admission bound to the frozen recipe and practice gates, gate-failure tests. Modal tests
  independently confirmed the gate-test bug (2 failed, AttributeError gate_pack).
- workflow S1d fixed them → Modal: 163 passed, 1 skipped ($0.0269). review S1d: 3 still open (shard numeric validation,
  critic budget not pinned, selection path overridable) + costs missing per-seed practice gates.
- workflow S1e fixed them (critic pinned: 300 steps/fold, 5 folds, lr 1e-3, batch 256, bf16 features; one selection file
  + sha256). review S1e audit: 4 more (validate proposal[:m]; enforce the PLAN starts-per-task before spend; stop on a
  failed per-seed gate; bind locks/final run/analysis via a checkpoint-hash arm mapping) → workflow S1f in progress.
- Stage 1 cost (PLAN §4, recomputed after the audit): **$39.05** with full 200-start per-seed practice gates, $36.13
  with 100. Pending user decisions: practice gate size, keep 400 steps, keep 1,600 episodes, credit balance.
- Modal test runs so far: ≈ $0.08 total.

## 2026-12-10 — Stage 1 approved (A3–A5), build reviewed
- User decisions:
  - Stage 1 with 7 seeds, lean evaluation (100-start practice for the analysis seeds, N = 400 final).
  - RECAP sparse vs dense, plus RECAP + time-only potential (control); variant ID `recap-time-potential`, renamed
    at the user's request from my earlier ad hoc "placebo".
  - Full wandb logging.
- **User approved the Stage 1 budget.** Ledger compute at approval: $32.56 → CAP = $72.56 (≈ $40 Stage 1 estimate,
  to be replaced by the A5 power/cost output). The pilot runs first; the PLAN §0 review of the pilot gates with the
  user happens before the analysis seeds.
- Pilot cost correction: with five trained methods, the pilot is ≈ $9.6 (not the $8 I quoted; that figure was
  computed before the extra RECAP arms).
- Review rounds S1l–S1o (dense/time-potential build, wandb, gate evidence, lineage before spend, documented
  commands): review found 4 + 3 + 3 issues, all fixed. The final code review passed; the documented-command issues
  were fixed by me (CAP must be set explicitly, tests with v1 assets, `set -euo pipefail` from the first command).
- Operator mistake: two `pkill -f` calls matched their own shell and killed it (no spend impact; relaunched).

## 2026-12-10 — Pilot-a launch fixes and Φ amendment A6 (no policy outcomes seen)
- Launch failures (both $0, before any submission): modal_power imported modal directly (S1v); demo-progress asked
  for 32 GiB ephemeral disk, Modal minimum is 512 GiB (S1w, now default disk + per-file download). Guards added.
- Review 1: demo Φ missed the grasp in 2/20 demos. Diagnostic ($0.03, runs/phi-diagnostic.json): rim held between
  finger1 pad and finger2 body. User approved fix A6: robosuite whole-finger groups for grasp and A2 release.
  Φ hash 400ef16a → 72be5687. Φ-derived receipts now bound to the Φ hash (S1y2). review PASS.
- A5 cost table: Stage 1 $42.6 (0 tuned recipes) to ~$51 (2) vs $39.2 left under CAP 72.56; user to decide the
  final budget at the pilot review.
- Review 1 passed (pilot-a): locks verified — practice 200 `0a2e63f7…`, final 400 `d74f413e…`, pools 12,800 `5433aa8c…`;
  Modal tests 371 passed / 1 skipped (v3); demo Φ (hash 72be5687) shows a grasp in 20/20 demos; in task 2/6 demo_0 the
  fingers still touch the bowl at the success frame (Φ stays at hover until the terminal Φ = 0). A5 power and cost
  tables published in PLAN §3–4. Ledger $33.46.
- Review 2 passed (pilot-a): sampler parity Euler 74.5% vs Flow-SDE 70.5% (gap 4.0 pp ≤ 5, 200/200 pairs; 129/20/12/39).
  Ten highest-Φ v1 pool failures (clip digests match the manifest; peak Φ 0.67–0.69) all show genuine near-misses:
  goal bowl grasped and carried to the plate, then held/pressed at or beside the plate without a clean release, or set
  down off-centre/tilted. No exploitation pattern (no pinning or pushing without carrying). Watch item for the trained
  dense arm: "hold without release"; under PBRS γ=1 with terminal Φ = 0 it earns no extra return, and A2 persistence,
  strict-success and behaviour stats measure it.
- Review 1 re-done after the 96 px cache change (pilot-a): code changed, so the Modal tests re-ran: 396 passed /
  1 skipped (v3), after one Modal preemption restart ($0.12). Locks, power/cost tables and demo Φ (hash 72be5687)
  unchanged from review 1. Ledger $38.10. Pilot fits resumed.
- Pilot-a fits failure 5 ($0, nothing submitted): 20 concurrent fits each keep a local rollout pack (RFT 0.8 GB,
  RECAP ≈1.6 GB) in /tmp for the whole remote run; laptop disk (18 GB free) filled. The spend guard blocked every
  other submission. Relaunched with the documented `--max-parallel 6` (≤ ~10 GB local); wall time only, no
  change to any fit. Disk budget for `seeds` (7 local pools + packs) to be checked before that phase.
- The `--max-parallel 6` relaunch froze the laptop: kernel OOM (6 local fit processes ≈ 2 GB RAM each, 13 GB of
  15 GB) killed the desktop. Ledger unchanged ($38.10). Relaunched with `--max-parallel 3`. Before `seeds`: check
  local RAM and disk per fit.

## 2026-12-11 01:30 IST — User decisions for the overnight run (before any pilot outcome was seen)
- Stage 1 cumulative cap raised from $72.56 to **$85** (ledger $38.10; realistic remaining Stage 1 cost ≈ $40 with
  the measured ×1.3 billing factor, up to $49 with 2 tuned recipes). Applies from pilot-b onward.
- Pilot review stop: user authorises workflow to pass the review pauses overnight **only if every pre-registered gate
  passes**, applying PLAN rules exactly; any failed gate, error or surprise stops the run for the user.
- Correction recorded: I first called ×1.3 a "safety margin"; per PLAN §4 it is the measured phase-1 billing
  factor, so the ×1.3 totals are the realistic estimate.
- All-stage estimate given to user: remaining ≈ $121–150 (7 seeds everywhere), cumulative ≈ $160–190; Stages 2–4
  ±30%, each to be costed in detail and approved separately.

## 2026-12-11 — Pilot-a stopped at the RECAP flip gate (A1: "the stage stops")
- SFT-continue and RFT: all 8 pilot fits passed their gates (movement vs v1 0.018–0.024; zero-step bit-identical).
- RECAP sparse: flip gate (mean |a(good) − a(bad)|, deployed EMA, 64 decisions) FAILED at every lr:
  3e-5 0.0070, 1e-4 0.0079, 3e-4 0.0053 (need ≥ 0.01). Good–null 0.009–0.010. Movement vs v1 0.018–0.022.
  Critic OK: OOF AUC 0.887 (baseline 0.762).
- Dense and time-potential arms were not started. No practice success has been seen for any arm.
- Hypothesis (not verified): EMA 0.999 over 400 steps keeps only ~1 − 0.999^400 ≈ 33% of the trained change in the
  deployed weights, shrinking every delta; this would also explain why movement barely changes with lr.
- Operator note: the overnight wait loop self-matched its own pgrep pattern and never fired; the runner had already
  stopped, so nothing was lost. Ledger $38.81.
- 10:50 IST user decision (before any practice/final outcome): **Stage 1 uses 5 analysis seeds (0–4)** instead of 7
  (spec minimum). To be written as amendment A7 together with the flip-gate fix; power recomputed on Modal (df = 4).
  Pre-declared: the Stage 1 report is S = 5; if seeds 5–6 are added later they are a labelled extension, all seeds shown.

## 2026-12-11 ~12:30 IST — S2c flip diagnostic (review PASS after 3 fix rounds; tests 12/12 on Modal; ≈ $0.2)
One retrain of pilot-recap-1e-4 (same config/pool/demos/gate decisions). Step-400 EMA .999 reproduces the pilot
within ~0.3% (0.00789 vs 0.00789; 0.01019 vs 0.01017; 0.02026 vs 0.02027; GPU nondeterminism, not bit-identical).
| step | raw G−B | EMA.999 G−B | raw G−NULL | raw move vs v1 | label L2(G−B) |
| 100 | .0088 | .0083 | .0047 | .049 | .112 |
| 200 | .0070 | .0075 | .0058 | .052 | .152 |
| 300 | .0062 | .0082 | .0072 | .051 | .171 |
| 400 | .0066 | .0079 | .0117 | .057 | .191 |
- **EMA hypothesis rejected:** raw weights and EMA .99/.995 give the same GOOD−BAD (~0.007–0.008).
- GOOD−BAD does not grow with steps, although the label embeddings move apart (L2 .11 → .19) and GOOD−NULL grows
  (.005 → .012). The network learns labelled-vs-unlabelled (demos are always GOOD) but barely separates GOOD from BAD
  rollout actions. Plausible reason (hypothesis): good and bad pool actions come from the same v1 at similar states,
  so the advantage label carries little action-level information at this budget. More steps or a different EMA would
  not pass the gate. Ledger $39.02.
- review independent RECAP bug hunt (notes/briefs/probe_recap_bughunt_review.md): NO BUG FOUND (labels, delivery,
  gradients, gate sampling, replay alignment 256/256). Label-noise note: ≥243 failed terminal-bootstrap decisions get
  GOOD because the shared affine decoder allows V < 0 (≈0.5% of labels). review ran a small local CPU probe — against
  the no-local-compute rule; briefs now forbid it explicitly.
- User decision (before any practice/final outcome): **drop gate-failing RECAP arms** and continue Stage 1 (A7, S2d).
- Pilot-a resume: Modal test suite hit its 1800 s timeout (suite grew with A7; previous run 1676 s). TIMEOUT → 60 min (S2e, probe-checked). Failure archived; resumed.
- Full suite: 453 passed, 1 failed (new launcher-guard test omitted --steps; test bug, guard fine). Fixed (S2f, review PASS); tests/test_stage1_runner.py 58/58 on Modal. Resumed.
- 16:33 IST: review drafted the Stage 2 design (notes/briefs/probe_stage2_design_final.md; est. $49–60, 18–28 h serial). User: wait for Stage 1 results before Stage 2 coding.
- S2g checkpoint-compare diagnostic: review MUST-FIX items (recap kind inference, ledger env path, parent-dir race) do not apply to this invocation (tiny exports only, MICROVLA_SPEND_LEDGER unset, no concurrent writers); run as a diagnostic only, not Stage 1 evidence.

## 2026-12-11 — A8: zero-step rollout parity rule (user-approved)
- Freeze stopped on `zero-step rollout parity failed for sft-continue`: v1 vs the bit-identical 0-step export gave 147/1/1/51 on 200 pilot starts (148 vs 148 successes). S2g showed 0 differing tensors and bitwise-equal gate actions; rollout evaluation itself is not bitwise repeatable (181/200 identical action sequences on the same worker; v1 vs its own earlier run differed on 1 outcome).
- User approved A8: pass = complete pairs, equal success counts, consistent table, bit-identical weights/gate actions still required. Discordant starts are recorded in selection.json and W&B (2 per method here: sft, rft, dense).
- workflow S2h; review round 1 MUST-FIX (Modal .git stub in a test; int type checks on pair counters), round 2 PASS.

## 2026-12-12 — S3h corrections before pilot

Static review in `notes/briefs/probe_s3d_review_out.md` identified mistakes in the Euler update journal,
timing totals, edit verification, feature accounting, nonfinite selection and editor movement measurement.
The fixes separate minibatch and audit fields, derive totals from the journal, verify every recorded edit,
reuse the action prefix pass, check all critic outputs and compare editors on fixed v1 inputs.
The runner also checks the Stage 1 snapshot before paid work and schedules a guarded cross-worker replay
of actual zero-step exports before training. The fixture suite exercises real policy calls and update transactions.
No project code or Modal work ran during this edit. Independent review and Modal verification remain pending.
The registered design in `experiments/05_comparison/PLAN.md` is unchanged.

## 2026-12-12 — A9, S3g registration and billing correction

Before Stage 2 outcomes, the user requested the S3e PPO-dense design in the S3g retry.
Add PPO-dense with the same pilot sweep, budgets and gates as PPO. Publish both independent winners
and use sparse PPO's winner for both analysis arms to isolate shaping at a common rate. Add only
PPO-dense − PPO to the confirmatory Holm family. PLAN §6 specifies six tests, five analysis seeds
and one final of 46 arms on 800 shared starts. No time-only control.

The previous draft incorrectly counted earlier work from November. Per the user's S3g addendum
and notes/INTEGRITY.md, the $210 cumulative cap starts at 2026-12-08 00:00 UTC and covers only
`microvla-` apps in hourly per-app billing, with pending costs retained. Workspace totals cannot
measure this project. No execution or outcome inspection in this coding pass.

Static review also found that the spend-wave test doubles returned a digest without creating the
file hashed by the current mount path. Corrected the fixtures to supply that file. The Stage 2 usage
guide had stale pilot and final counts, now aligned with PLAN §6. Modal verification remains pending.

## 2026-12-12 — S3i merge corrections

The dense branch passed extra pytest arguments to a launcher that S3h had restricted to a sealed request.
The merged runner uses the sealed request for all suites, including PPO-dense and project billing.
Certification now accounts for the parameter cases and class-qualified billing tests. The dense recording
and admission fixtures also omitted the worker source digest required by S3h. Both now supply it and
exercise rejection of a mismatched digest. Conflicting Stage 1 and Stage 2 test report options now
record the CLI failure after the Stage 1 destination check.

Kept the A9 design in PLAN §6 and the project scope in notes/INTEGRITY.md. Smoke retains the cross-worker
replay before training and now reports the time spent writing fit journals within the existing allowance.
Static inspection only. Actual cross-worker parity, timing and memory remain unverified.

## 2026-12-12 — S3q EMA fixture correction

The DSRL, EXPO and EXPO-FT fixtures failed on the accepted update before exercising rejection
(`runs/stage2/logs/fixtures.log:83–90,157–164,231–238`). The fixture mistakenly expected the
separately rounded weighted sum to match interpolation bit for bit. The preflight upload
(`fixtures.log:7`, `../Mujuco/train.py:608–612`) uses in-place interpolation with weight
`1 - decay`. Both Stage 2 trainers now call that Stage 1 updater with the protocol decay
(`core/stage2_protocol.py:36`). Euler computes candidates on cloned shadows and commits
only on acceptance. Critic targets and RECAP's raw label embedding retain their own rules.

The fixture applies the Stage 1 updater directly to independent shadows of the deployment
modules and checks parameter identity and byte equality. Static review only. Modal verification
and independent review remain pending.

## 2026-12-12 ~04:10 IST — Stage 2 combined preflight reviewed (workflow)
- Fixtures: 182/182 passed, 0 skipped, 12 GiB worker, sealed (preflight/fixtures/pytest.json).
- Edit-noise host/worker agreement sealed; pinned CPU env identical (AVX2, 2 threads, highest fp32 precision, torch 2.15.0).
- Power (A9, 800 starts, 5 seeds, Holm 6 at α=.05 → first threshold .0083): MDE80 5.2 pp at τ=1, 7.0 pp at τ=2; power at 4 pp 0.56 (τ=1).
- Cost model (800 starts, 46 arms): $132.01 (910 L4-s/round) to $164.00 (1800 L4-s cap). Project spend before Stage 2 ≈ $24.93 (+ ~$0.1 tests/preflight). Within the $210 project cap.
- Preflight attempts 1–4 archived in ../stage2-failures/ (env pin, EMA rounding-order fixture, required-list IDs, legacy ledger) — all fixed in code (S3n–S3r) and reviewed.
- Full suite on frozen ab44762 (Modal, $0.15, 35.6 min): 601 passed, 1 skipped (legacy phase-1 checkpoint libero_tiny_v3 not mounted; unrelated), 3 failed = the EMA rounding-order fixtures later fixed in S3q (cf573d0 chain). No Stage 1 regressions.

## 2026-12-12 — A9 S3s round-one collection amendment

workflow, under user-delegated authority, amended A9 after the 2026-12-11 22:58 UTC smoke stopped before
online fitting (`runs/stage2-smoke.log`, `notes/briefs/coder_s3s.md`). Comparing the pairing rows in
`runs/stage2/imports/pool-100/index.json` and `runs/stage2/recordings/v1-euler-100/index.json` showed
800/800 matches on task, reset, replica, group, noise seed and settled pose. Observation hashes differed
on 172/800 episodes, all four replicas of 43/200 starts across all ten tasks. Rendering or preprocessing
differences between environments are possible causes. The specific cause remains unverified.

Collect one fresh v1 Flow-SDE recording per seed in Stage 2 alongside Euler on the same locked groups.
Seal the Stage 1 identity comparison and observation mismatch count, then enforce strict Stage 2 pairing.
Offline inputs and learner budgets stay fixed. The brief estimates about $0.69 per recording, roughly $4
extra. At the `stage2_power.py:costs` rate, 6 × 800 × $0.00069 × 1.3 adds $4.31 to the preflight model
(`runs/stage2/preflight/power/power.json`), projecting $136.31–168.30 for Stage 2. These are estimates.
Independent review and fresh preflight and smoke evidence remain pending.

## 2026-12-12 — A9 S3y observation pairing (workflow under delegated authority, pending user confirmation)

The NumPy dispatch probe (`runs/render-probe-npy.json`) found matching state across all 8 flag sets
after disabling the compiled AVX-512 targets. Wrist images matched throughout. The main-camera split
tracked `avx512_fp16` and persisted under the tested Mesa settings (`runs/render-probe120.json`).
Across `runs/stage2/recordings/v1-{flow-sde,euler}-100/results.jsonl`, pairing by task, reset and
replica gave 288/288 matching full observation hashes when the flag digests agreed.

Pin NumPy before import and retain every raw component hash. Apply the main-camera exception only
across distinct, documented flag sets and seal its counts. Preserve the S3s Stage 1 audit, co-location,
noise, outcome gates and budgets. Static inspection only. Independent review, tests and fresh smoke
evidence remain pending.

## 2026-12-12 ~08:15 IST — zero-step time limit 120 → 600 s (workflow)
Smoke grpo-100-1e-06-round-0 (L4) passed replay parity (ratio err 6.1e-5, KL 2.7e-10 over 512 decisions) but hit the 120 s Modal timeout while still in the "demos" loading phase (phases: setup 0 s, shard_verification 20.8 s, flow_replay 28.7 s, demos 40.5 s → killed at 120 s). The zero-step does no learning; its limit does not touch any method's update or episode budget and is identical for all methods. Raised to 600 s (worst case ≈ $0.12 per zero-step at L4 list price).
Earlier this morning (all reviewed by independent review, logged in notes/briefs): S3s Stage-2 round-1 recording; S3t lock reseal on identical jobs; S3u bounded preemption re-entry; S3v spend holds = max(3×measured, measured+$0.25) with per-app-ID fail-closed calibration (S3z: compare with allowed hold); S3w/S3y render probes ($1.8 total) → NumPy AVX-512 dispatch pinned off (state now identical on all CPU tiers), main camera differs only on Sapphire Rapids hosts → host-aware strict pairing (same host: full equality; cross-host: pose/state/wrist equal, main-image differences counted) — PENDING USER CONFIRMATION; S3x preempted GPU fits restart from scratch, outcome-blind.

## 2026-12-12 ~10:20 IST — DSRL/EXPO Euler replay: root cause and fix (workflow; probes ≈ $1.6 under standing approval)
- S4a probe (runs/euler-replay-probe-before-s4b.json): 512/512 smoke-audit decisions failed strict bitwise replay on both the L4 node and a fresh CPU collector → code path, not host.
- S4b fix (review): replay froze v1 vision params (requires_grad=False), which changes PyTorch's projection matmul decomposition vs collection; replay now mirrors collection flags during CPU inference. Verified on Modal: collector-side mismatches 512→32 (runs/euler-replay-probe.json).
- Remaining mismatches split by host: Cascade-Lake-class Intel hosts (incl. both L4 nodes) vs all others. S4d stage probe: first divergence at the first matmul (MultiheadAttention; Linear with oneDNN off) → MKL sgemm. MKL_CBWR=AVX2/AVX2,STRICT, MKL_ENABLE_INSTRUCTIONS, mkldnn off, ATEN default, glibc hwcaps masks: no effect (2 classes). MKL_CBWR=COMPATIBLE: 1 class across 48 CPU collectors + 2 L4 nodes, all stages identical (runs/torch-cpu-probe.json). SSE4_2: 2 classes.
- Decision: STAGE2_CPU_ENV pins MKL_CBWR=COMPATIBLE (all Stage 2 CPU inference: collection, replay, evaluation). No check loosened; all recordings are re-collected fresh under the new pin. Smoke measures any speed/cost change before batch.

## 2026-12-12 10:45 IST — USER DECISION: host-aware round-1 pairing approved
User (chat, 2026-12-12 ~10:45 IST): "yes i approve, do more parallel work and anyhow get me resultrs asap" — approves S3y host-aware strict pairing (same host flags: full settled-obs equality; different flags: pose, state, wrist image must be equal, main-camera differences counted and sealed). Also instructs more parallelism.

## 2026-12-12 12:40 IST — EXPO/EXPO-FT learning-rate grid amended (workflow, under user's blanket approval "fix yourself i approve of everything")
Smoke (pilot seed 100) round 1 at each method's first rate: GRPO, PPO, PPO-dense (1e-6) and DSRL (1e-5) completed 200/200 updates, final KL 0.0014–0.0019. EXPO and EXPO-FT at 1e-4 stopped after 2 updates with KL 0.0106 / 0.0105 ≥ the shared target .01 (runs/stage2/logs/expo*-100-1e-04-round-1.log) → short round fails exact-budget admission; the whole grid (3e-5–3e-4) is ≥ ~10× too large to sustain 200 updates (KL growth ⇒ admissible lr ≈ 4e-7–4e-6). Grid changed to the flow methods' (1e-6, 3e-7, 3e-6). Based only on the trust-region diagnostic; no success outcome was observed. Trust region, budgets and gates unchanged.

## 2026-12-12 12:45 IST — cap $210 → $240 (user decision); spend correction
User: "im okay with raised cap but please be very frugal in gpu usage". workflow had earlier said "about $32 spent on the project" — wrong: per-app report (through 06:00 UTC) gives project total $58.00 (Stage 1 $23.96, Stage 2 attempts+probes $32.55, other $1.49); $32 was Stage 2 alone. Stopped the chain during preflight approval (no Modal apps live) to apply the cap change before smoke spends.

## 2026-12-12 14:15 IST — smoke stopped by laptop wifi loss; S4f–S4f3 network-loss recovery
- Smoke attempt (runs archived as ../stage2-failures/attempt19-*) passed demos, v1 recordings, sampler parity, all 6 zero-steps, cross-worker replay and zero parity; all 6 round-1 L4 fits then died at 46–98/200 updates with modal ConnectionError "[Errno -3] Temporary failure in name resolution" (journalctl: wlo1 lost DHCP lease ~14:20 IST). No live Modal apps afterwards.
- Earlier the same afternoon smoke failed at demos with ENOSPC (root disk full); disk freed to ~30 GB with user approval (deleted Unity, ChipVerse, advaitic venv, smolVLA data, HF/browser caches, own failure-archive bulk). Out-of-tree janitor (../stage2-tools/janitor.py) deletes only raw shards/ after the runner's completion receipts show all consumers finished (rules: notes/briefs/probe_disk_q_out.md); every deletion logged in runs/janitor.log.
- S4f/S4f2/S4f3 (review; reviews review_s4f*_out.md, 2× MUST-FIX then PASS): transient connectivity errors only → verify app stopped → fresh attempt-scoped retry (max 3), outcome-blind, reservations kept; returned fit results persisted before teardown. Source change → fresh preflight/locks/smoke.

## 2026-12-12 18:05 IST — smoke reviewed (workflow)
- All 18 smoke fits admitted: round-0 zero-steps; round-1 and round-2 200/200 updates for GRPO, PPO, PPO-dense, DSRL (1e-5), EXPO, EXPO-FT (1e-6); worker_entries 1 each (no preemption, no host retry). All six round-2 collections 800 episodes. Cross-worker replay, zero parity (all zero-step arms identical to v1, 141/200) and sampler parity completed.
- Practice-smoke (200 pilot practice episodes per arm, not test data): no collapse; arms 140–143/200 vs v1 range. Peak local RSS 5.8 GiB; runner's no-cleanup projection 41.6 GB for 42 remaining collections vs 44 GB free, plus janitor.
- Approved; main chain (../stage2-tools/main_chain.sh): pilot max-parallel 18, seeds 24, others 10.

## 2026-12-12 18:12–20:45 IST — pilot stop, probe, free checks (workflow)
- Main chain pilot stopped 18:12: lr 3e-6 trials of GRPO, PPO, PPO-dense, EXPO, EXPO-FT hit KL target .01 at 80–142/200 updates → exact-budget gate failure (core/stage2_evidence.py:146). All 1e-6, 3e-7 and all DSRL trials admitted 200/200. No live apps. Not resumed; user decision pending.
- User-approved probe (≤$8): scripts/stage2_probe.py + infra/modal_stage2_probe.py + opt-in hooks (methods/stage2_online.py, core/stage2_evaluate.py, infra/modal_app.py; defaults intended no-op, not independently reviewed). GRPO/PPO, pilot seed, ONE round on the shared v1-flow-sde-100 recording; (a) 1e-6 KL .01/.02, (b) 3e-6 KL .05/.10, (c) 1e-5 KL .05/.10; exports raw, EMA .99, EMA .999; 200 pilot practice starts paired with v1. First eval timed out (544 s per-worker limit derived from $8 ceiling); resumed with ../stage2-tools/probe_eval_resume.py at 1800 s (copy in notes/briefs/). Results runs/stage2-probe/summary-resumed.json: v1 141/200; all 18 arms 130–146/200; near-identical arms still show ~14/14 discordance (noise floor); ppo-c (largest move) 130–138. Control .999 weights not bitwise equal to smoke round one (GPU nondeterminism, flagged by probe).
- Free checks (pilot recordings): v1 per-task success 20–95% (task 5 ~20%, task 4 ~40%); ~98/200 GRPO groups mixed in both rounds, all 10 tasks; every failure is a 220-step timeout.
- 2026-12-13: user handed orchestration to review (notes/audit_context.md) with a full audit, suspecting a fundamental bug.

### 2026-12-13 IST · Isolated A–C diagnostics

User approved the diagnostic sequence with a combined $1 incremental ceiling, then directed review alone to review the new code. Self-reviewed for this diagnostic only. No registration, gate, metric, pilot or final changes. No simulation. Host staged the original bbb9d42 packages under runs/probe-1213/source and used ../Mujuco as MICROVLA_ROOT. Verified against the a8d2f96f… preflight source inventory on host and worker. The diagnostic harness is separate in notes/briefs/probe_diagnostic.py. All numerical work on Modal. Prelaunch hourly microvla-* app report from Dec 8 summed to $90.22879070 through the latest reported 14:00 UTC bucket Dec 12. Each dispatch separately uses the project guard. Unlike the planning approximation, the deployed guard uses a 1.4 margin. Keep actual billing separate from reservations and worker estimates.

**A · ap-o13LFvxnLFpZcFu4JZWIuF.** runs/probe-1213/A.json, harness d2a2baa9…, 289.89 worker seconds, $0.01148 estimated compute, $0.071539 reserved. Checked seals, admitted first-round shard digests, per-chunk base noise, common prefixes and outcome-derived grouped advantages on the sampled indices for both seed-100 recordings. Flow had 22,805 decisions, 98 mixed groups, 2,158 positive, 3,086 negative and 4,356 zero draws. Euler had 23,113 decisions, 110 mixed groups and 2,401 / 3,558 / 3,641 draws. Both reached all 200 groups. Successful terminal draws were 225 and 218. All recorded failures lasted 220 steps. Early-stop and overshoot fixtures passed. Constant ±1/800 seed differences give p=0 in the synthetic test. No final inference performed.

All six round-two EMA gate deltas matched historical receipts exactly. In GRPO, PPO, PPO-dense, DSRL, EXPO and EXPO-FT order, command MAE vs v1 was .0001012, .0001119, .0000812, .0000435, .001249 and .001314. All 320 masked commands changed in each except EXPO (155). Zero gripper sign flips here, including the six probe-a exports. The A worker used the vision+prefix freeze for its v1 reference when inspecting frozen tensors. The deployment deltas still matched exactly. Gate results do not establish trajectory-level equivalence.

**Between-run sensitivity.** A.json and runs/stage2/{sampler-parity,practice-smoke}/results.jsonl. With matching v1 checkpoint and worker source, 20 of 200 Euler first-frame hashes differed, 20 action hashes differed, and two raw failures became successes. For task 6 reset 3689283130 and task 8 reset 2909909673, pose, state, wrist image and first noise hashes agree while main image and host CPU flag hashes differ. Both stayed strict failures. Zero-parity vs smoke had 17 differing first frames and zero raw outcome changes. These observations locate an input difference before action selection. They do not isolate the renderer or invalidate within-run pairing.

**B · ap-orbKzfJCrUPKk1DtA5OlAF.** runs/probe-1213/B.json, harness 2bb26c75…, 234.15 worker seconds, $0.06742 estimated compute, $0.350715 reserved. Restored the original seed-100 v1 and demo pack, independently instrumented eight raw updates per method on the first eight production batches, LR 1e−6. GPU source, numbers and code paths are in the receipts and notes/briefs/probe_diagnostic.py:191–340. The original A script is preserved as runs/probe-1213/A-harness.txt. Its hash matches A.json.

| B measurement | GRPO | PPO | PPO-dense |
|---|---:|---:|---:|
| First weighted RL norm vs .22084 weighted demo | 11.552 | 29.586 | 28.513 |
| Cosine of actual first step with reward-only AdamW | .9875 | .9950 | .9949 |
| With demo-only AdamW | .0140 | −.0184 | −.0189 |
| With RL sign reversed, demo unchanged | −.9742 | −.9895 | −.9893 |
| Mean A × Δlogp on 384 held decisions after eight steps, raw | .001299 | .000949 | −.000536 |
| Same, EMA .999 | .00000259 | .00000532 | −.00000151 |
| EMA displacement norm / raw norm at eight steps | .00530 | .00529 | .00530 |
| Cosine between raw SDE and Euler command changes | .0367 | .0902 | .0590 |

Every eligible tensor had a nonzero RL gradient at step one. The demo gradient hashes were identical. All 24 per-step sampled alignments were positive. The controls apply fresh AdamW to flattened gradients from the same weights. No evidence that demo imitation smothers RL in these batches. Held decisions came from 37 reset groups outside these eight actor batches. The advantage models still use the wider recording. These are noisy likelihood diagnostics, not success estimates. The eight-step EMA ratio is a short-window measurement, not the ratio after 200 steps.

On 512 audit decisions all sampled injection indices matched, maximum injection residual error 5.96e−7, ratio error 6.10e−5, KL 2.73e−10. Both PPO variants matched their original feature, fold, reward and advantage digests. Dense and sparse standardized advantages correlated .9242 and changed sign on 2,888 / 22,805 decisions. First RL gradient cosine .9755. Telescoping and exact shifted-value GAE identity held within 6.67e−16. Thus there is a real change in credit but similar initial optimization direction. No evidence of dense superiority or inferiority.

The sampler comparison subtracts each sampler's own v1 commands from its eight-step raw commands on shared observations and noise. It uses cached prefixes and five command slots on all 512 decisions including potentially unexecuted slots. Flattened cosines weight large changes heavily. Both samplers moved by comparable mean absolute amounts (.000196–.000237), yet directions aligned poorly in aggregate. This motivates paired success evaluation only if separately approved. No closed-loop transfer result. The pilot and final remain closed.

**C · ap-1fzTvF5WF3s6l1ofsCvOPh.** runs/probe-1213/C.json, harness 2bb26c75… lines 343–428, 225.29 worker seconds, $0.06487 estimated compute, $0.245904 reserved. DSRL's first weighted actor gradient norm was 7.160 vs .02082 for imitation. Advantage reversal gave cosine −1. Its round-two deployed mean absolute latent shift was .000529 with zero SD error and KL .0000291 on the fixed sample. A real but small perturbation. No success inference.

EXPO and EXPO-FT gave zero Q-to-editor gradients on steps 1 and 2, then 6.22e−8 on step 3. At step 8 the weighted Q gradient norm was only .0000822 times the norm of entropy plus demo gradients. Tested with direct gradient decomposition on eight independent diagnostic steps per method using the logged component rates. This is a short reproduction with different instrumentation and initialization path. It does not reproduce all historical bits. For instance the EXPO-FT first expert norm is .412276 here vs .412653 in runs/stage2/fits/expo-ft-100-1e-06/round-1/training.json. Cause unknown.

| Trained round-two components on 512 fixed round-one v1 decisions | EXPO | EXPO-FT |
|---|---:|---:|
| Trained Q edit wins with trained editor | 260 | 258 |
| Winner changes after restoring initial editor | 0 | 0 |
| Selected prefix MAE from recorded base | .002711 | .002687 |
| Selected prefix MAE after swapping editors vs trained selection | .00000391 | .00000390 |
| Critic agreement on which action scores higher | 50.98% | 51.37% |
| Winner changes on FP64 Q rescore | 0 | 0 |

With v1 bases, features, edit noise and trained Q fixed, almost all measured displacement survives removing editor learning. The initial editor already samples random edits. These data point to selection as the main source of movement. They neither prove that selection is random nor measure its value. This isolates the editor and excludes FT base adaptation. The ratio above is a gradient norm ratio, not a percentage of the final action.

**Closeout.** All three apps returned. W&B SDK uploads of B/C curves completed via ap-uxDiCBeNvOk8clcwhD9sc3 and ap-ab0uTCV3MceGfzhXhFsMM5 (both .online markers in runs/probe-1213). Five complete guard entries, approximate worker estimates totaling $0.144 including telemetry. The five diagnostic .reserve files earmarked $0.678158 including extra telemetry buffers. Actual hourly app charges pending at closeout, project complete-hour report still $90.22879070. Do not add estimates to the ledger manually. A/B/C JSON SHA256 prefixes 65fe1a52, 2d6172e4, 5a9ee820. No retries or production fits. A sandboxed billing lookup stalled and was cancelled after network-enabled reporting succeeded.

**Limits.** These checks targeted the core learning path. No full historical offline reconstruction, recovery or cleanup fixture suite, exhaustive singleton replay, independent FP64 likelihood/finite-difference check, probe shadow divergence isolation or new simulator comparison. Do not infer that every proposed check passed. No fixes were applied to training. Preserve the stopped grid. The most informative future comparison is paired v1 vs trained checkpoints under each sampler on the same worker and starting observations. For a future EXPO study first require evidence that Q ranks candidates usefully and that training the editor changes behavior beyond frozen random edits. No new spending authorized here.

### 2026-12-13 IST · D · Paired sampler transfer

User authorized the $3 transfer diagnostic only. Existing EMA evidence retained, no EMA sweep. The prior report and local handoff supplied context. No direct conversation with workflow. Self-review per user direction. Source bbb9d42 packages from the A–C staging directory, verified a8d2f96f… inventory. Practice copy c132de01… and smoke summary 5b52faf6… identify the 200 starts, v1 and the three seed-100 round-two 1e−6 deployments. No training, pilot admission or final access. Diagnostic code in notes/briefs/probe_transfer.py. Initial harness SHA256 2e07bc20…, app ap-qJsxFP6adb5eXRmrzQeaXH. Prior complete-hour billing $90.36909170, project guard reserved $2.99 with $0.01 separately earmarked for telemetry. See runs/probe-transfer-1213/plan.json. The dispatcher checks the cumulative duration with a 1.4 margin, start allowance, per-episode floor, full timeouts for outstanding starts and analysis before every new submission. First start is the co-located smoke and stays in the study. No retry or outcome-based selection.

All eight arms share each worker and are reloaded sequentially with rotated order. Fixed ten solver steps, five actions per decision, 220-step cap, ordinary raw success and secondary strict and hold measures. Verify each base draw and, on SDE, the actual injection index and Gaussian perturbation. Reuse the common pairing checks. For each trained arm subtract its same-sampler v1 score. Positive interaction means a larger relative improvement under SDE than Euler. Also compare dense and sparse PPO. Report percentage points and 95% percentile intervals with 10,000 bootstrap samples of whole paired starts stratified by task, seed 12132026. These are exploratory intervals conditional on these trained weights. No seed-level inference, ranking or family-wise claims.

**Interruption and outcome-blind recovery.** First start passed, including pairing. The original app stopped dispatch on a blocked platform re-entry at index 157. It returned 198 starts, leaving 199 unsent. No inference was run on the incomplete set. After verifying the original app had stopped, notes/briefs/probe_transfer_resume.py (095f488e…) identified the two missing indices by journal, hashed all 198 returns and reused the exact original run_start function in a separate app ap-oIRCtWiPNif6ijGrWFMpA3. Only indices 157 and 199 were run, each with all eight arms. No returned start was replaced. The combined analysis verifies both run identities. See runs/probe-transfer-1213/{errors.json,recovery/plan.json,summary.json,cost.json,online.json}. Summary seal 6ae83dfc… has 200 valid starts and zero voids.

| Method | Euler raw / hold / strict | SDE raw / hold / strict | Euler raw gain vs v1 [95%] | SDE raw gain vs v1 [95%] | Interaction [95%] |
|---|---:|---:|---:|---:|---:|
| v1 | 139 / 111 / 19 | 143 / 110 / 23 | — | — | — |
| GRPO | 144 / 112 / 18 | 148 / 120 / 25 | +2.5 [−2, 7] | +2.5 [−2, 7] | 0 [−6.5, 6.5] |
| PPO | 142 / 109 / 15 | 151 / 117 / 21 | +1.5 [−3, 6] | +4 [0, 8.5] | +2.5 [−4, 9] |
| PPO-dense | 141 / 114 / 20 | 145 / 113 / 20 | +1 [−4, 5.5] | +1 [−4, 6] | 0 [−6.5, 7] |

PPO under SDE gained 14 and lost 6 starts vs v1. Under Euler it gained 13 and lost 10. The apparent 4.5-point PPO increase from switching sampler includes 2 points observed for v1. The 2.5-point residual is inconclusive. GRPO and PPO-dense have identical estimated raw gains under both samplers. Low command cosine in B did not establish a general success transfer loss. Dense minus sparse PPO is −0.5 [−6, 5] on Euler and −3 [−7.5, 1.5] on SDE. No reliable advantage for either reward.

**Secondary concern.** All arms lose 13.5–17 percentage points between raw success and the endpoint of the ten-step hold. This exceeds the three-point A2 warning level even for v1 in this diagnostic. Holding keeps the last gripper command. The strict check additionally requires no contact, upright bowl, low speed and limited plate motion (methods/progress.py:63–66). This could reflect transient placements, hold behavior or sensitivity of the checker. The counts alone do not establish exploitation. Inspect available traces before making physical robustness claims. Keep raw success primary.

**Spend.** The original app billed $1.55916578 in the complete-hour report at closeout. The guard retained the full original $2.99 hold after interruption. For the incremental ceiling the recovery check included $2.11429 for returned starts with margin, $0.11063 for three full failed-delivery allowances, $0.08457 reserved for recovery and analysis, and $0.01 for telemetry. Total conservative estimate $2.31950. Original hold remained in the project guard. Estimated recovery compute $0.01375 and W&B $0.000055 (ap-H55XtcQP4PmR9lTFQlwXIk), invoices pending. Project complete-hour total $91.92825748. Telemetry uploaded. No EMA repeat, pilot restart or final access.

## 2026-12-13 — Exploratory SFT freeze diagnostic

User approved Modal for the proposed $2 one-seed practice comparison. No change to registered runs or final. Seed 0 v1, saved SFT-continue-0 (vision+prefix frozen), train prefix with vision frozen, train all. Same demo pack 4892c01e…, 96px, 400 updates × 64, AdamW 1e-4, EMA .999. The new fits each start with an independent one-step smoke and use the Stage 2 practice action gate for diagnostics, distinct from the historical Stage 1 gate. Primary exploratory contrast full minus prefix on raw success. All six pairwise comparisons, task-stratified paired percentile intervals, persistent and strict secondary metrics. Identical 200 practice starts from c132de01…, Euler only. No partial inference. No registered method selection. See notes/briefs/probe_sft.py and runs/probe-sft-1213.

### 2026-12-13 — SFT freeze diagnostic results

Both fresh one-step checks and both 400-update fits passed. First loss 0.21398302912712097 matches the reference. See runs/probe-sft-1213/{prefix,full}.json and ../stage1-snapshot/runs/stage1/sft-continue-0/train.log. The harness was self-reviewed only. The two new workers used the historical diagnostic source and a separate practice gate. The expert baseline is a saved Stage 1 checkpoint. No claim of identical worker environments.

runs/probe-sft-1213/summary.json (87512429…) has 200 valid pairs per contrast, zero voids, 800 episodes. In order v1, expert, prefix, full, raw successes were 142, 146, 147, 149. Persistent successes were 112, 109, 121, 118. Strict successes were 20, 20, 21, 25. For raw success the paired results below use percentage points with task-stratified 95% intervals. All cover zero.

| Contrast | Gained | Lost | Difference [95% interval] |
|---|---:|---:|---:|
| Full − prefix (primary) | 15 | 13 | +1 [−4, 6] |
| Prefix − expert | 12 | 11 | +0.5 [−4, 5] |
| Full − expert | 13 | 10 | +1.5 [−3, 6] |
| Expert − v1 | 16 | 12 | +2 [−3, 7] |
| Prefix − v1 | 12 | 7 | +2.5 [−1.5, 7] |
| Full − v1 | 17 | 10 | +3.5 [−1.5, 8.5] |

Single seed and reused practice starts. The earlier transfer v1 Euler had 139 successes on these starts (runs/probe-transfer-1213/summary.json), so do not subtract across runs. Unfreezing vision and camera embeddings did not establish a reliable advantage. This does not diagnose the origin of failures.

Training app ap-zdOG1rxAa0XgQAvFdaemEr estimated $0.097569 and eval app ap-njIcmxFp54gTqFvfu3TVze estimated $0.805311 from training-cost.json and cost.json. Worker estimate $0.90288. Reservations $0.374901 + $1.59 per train.json and plan.json. Complete-hour project report at launch $91.94396581. Invoices for these apps pending at closeout. No failed fits or interrupted evaluations. No final access.
