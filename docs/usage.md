# microVLA-RL: detailed usage

Pure PyTorch post-training for robot vision-language-action policies. The experiments collect microVLA rollouts on LIBERO-Spatial and fit the original flow-matching objective with optional demo replay. RFT uses successful proposals. Advantage-weighted regression (AWR) uses proposals from all recorded episodes. The `all` and `demo` modes are matched-step controls.

## Setup

Use microVLA's Python 3.12 environment and LIBERO setup. Set `MICROVLA_ROOT` to a different checkout if needed. Clear `PYTHONPATH` to keep ROS packages out of the runtime.

```bash
export PYTHONPATH=
export MICROVLA_ROOT=$PWD/../microVLA
PY="$MICROVLA_ROOT/.venv/bin/python"
V1="$MICROVLA_ROOT/runs/libero_tiny/latest.pt"
DEMOS="$MICROVLA_ROOT/runs/libero_cache_128"
```

Use `MUJOCO_GL=egl` with the Intel Mesa device settings from microVLA's README on the laptop. CPU Linux can use `MUJOCO_GL=osmesa` with OSMesa installed, or `MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1` with Mesa EGL/llvmpipe. Set `NUMBA_CACHE_DIR` to a writable directory when running from a read-only environment. Modal defaults to software EGL and accepts either renderer through `MUJOCO_GL`.

## Running the tests (on Modal)

From the repository root with Modal access and the setup above, run the current working tree on one CPU worker. `--spend-cap` is the required cumulative Modal compute cap in USD. The worker streams pytest output, prints the measured runtime and estimated compute cost, and returns pytest's exit code.

```bash
MICROVLA_V1="$V1" MICROVLA_DEMO_CACHE="$DEMOS" "$PY" -B -m infra.modal_tests --spend-cap 25.50
"$PY" -B -m infra.modal_tests --spend-cap 25.50 -q tests/test_spend.py
```

Pytest defaults to `-q` when you omit its arguments. You can use `--` before pytest arguments, for example to pass `--help` to pytest. Set `MICROVLA_V1` to the v1 checkpoint file and `MICROVLA_DEMO_CACHE` to the demo cache directory when available. Modal mounts these assets only when you explicitly set their paths and the paths exist.

## Commands

```bash
# (a) One full bench episode on Modal
"$PY" -m infra.modal_app --smoke --policy "tiny:$V1" --out runs/modal-smoke-v1

# (b) 200 paired-protocol benchmark jobs for v1 on Modal
"$PY" -m core.evaluate --backend modal --policy "tiny:$V1" --suite libero_spatial \
  --tasks 0-9 --inits bench:0-19 --wandb disabled --out runs/eval/v1-modal

# (c) Collect 10 random resets per task with two local CPU workers
"$PY" -m core.rollout --policy "tiny:$V1" --suite libero_spatial --tasks 0-9 \
  --inits random:10 --noise-seed 0 --workers 2 --device cpu --record \
  --out runs/rollouts/v1-random

# (d) Fit successful proposals and mix in about 25% demo frames
"$PY" -m scripts.posttrain --base "tiny:$V1" --rollouts runs/rollouts/v1-random --mode rft \
  --demo-cache "$DEMOS" --demo-frac 0.25 --steps 500 --batch-size 8 --lr 1e-4 \
  --ema 0.999 --freeze vision+prefix --seed 0 --device cuda --wandb disabled \
  --out runs/posttrain/v1-rft
```

Use `--demo-episodes-from-base` with a few-demo base to replay only its selected episodes. Omitting the demo cache in `rft`, `awr`, or `all` gives rollout-only training. Resume with the same inputs, `--resume`, and the new total `--steps`. Tiny checkpoints are saved to `latest.pt` and can be passed to microVLA's evaluator. Demo replay uses the base's tokenizer and normalization. A cache at another image size is resized from the cached pixels.

Use `--mode awr` with `scripts/posttrain.py`, `infra/modal_posttrain.py`, or `scripts/rl_loop.py`. AWR (Peng et al. 2019) uses the difference between each decision's discounted return and a fitted state value to weight its flow-matching loss. The value head uses frozen base-policy features and task IDs, holding out 20% of episodes. Brier and AUC use the eventual episode outcome at each held-out decision, with a training-only per-task success rate for the baseline Brier. Rollout weights are capped before normalization to mean one. Demo weights stay at one. With `scripts/rl_loop.py --include-previous`, AWR re-scores previous rounds' recorded decisions with the current round's base and value head.

Pass multiple specs after `core/evaluate.py --policy` to get paired exact McNemar tests. `--videos N` saves clips for the first N jobs per arm. `--wandb online --group NAME` logs to `microvla-rl`. Keep the same output directory to resume missing episodes. The benchmark defaults to the original seed-7 reset, ten settling steps, 256-pixel rendering, and the historical chunk noise stream when `--noise-seed 0` is used.

With `--protocol dev` or `--protocol test`, `--noise-replicates K` runs each start with noise seeds `0` through `K-1` and defaults to one seed. Replicate zero uses the historical noise stream. For each additional replicate, the per-chunk seed is the first eight bytes of SHA-256 of `suite:task:init_kind:init_index:replicate:chunk`, interpreted as a little-endian integer. Each replicate runs all requested arms together. New evaluation rows include `replicate`, and earlier rows imply replicate zero.

`summary.json` contains arm counts and paired tables in `per_replicate`. Each pair's `seed_averaged` entry averages the paired success differences over seeds at each complete start and then over starts. Its normal 95% interval uses the sample variance of the start means within each task and weights each task by its start count. The interval is null when a represented task has only one complete start. For multiple seeds, use this interval with the pooled counts and the per-replicate tests. To add prespecified seeds to a completed evaluation, reuse the output directory and worker settings. The additional jobs are recorded in `noise-replicates.json`. Save a copy of the original summary if you want to keep it alongside the new summary.

## Policy and data

Implement `observe` and `collate` for model inputs, and `act` for the normalized chunk and postprocessed environment commands, both shaped `[B,H,A]` along the batch and horizon axes. Rollout replans every `n_exec` commands (five by default). Implement `loss`, `trainable`, `save`, and `load` to support updates. A LeRobot checkpoint uses `lerobot:REPO_OR_PATH[@REVISION][#nf4]` and its native processors. Models with scalar-only losses use the batch-mean objective. Modal, microVLA demo replay, EMA, and named freezes currently support Tiny. LeRobot diffusion exposes the executable slice for rollout and needs full denoising windows for training. The NF4 option uses microVLA's CUDA inference loader for its pinned pi0.5 checkpoint.

AWR also requires per-sample loss and `features(batch)` returning detached `[B,D]` features. TinyVLA mean-pools the final prefix hidden states for image, instruction, and state tokens, excluding instruction padding. LeRobot adapters currently lack this feature interface.

Each output directory has `results.jsonl` and one compressed NPZ per recorded episode in `shards/`. Each decision stores the policy observation, task ID, float16 normalized proposal, padded environment commands, actual command count `m`, binary success reward, and terminal flag. Read `executed_actions[:m]` for the commands actually sent. `--success-only-record` keeps every result row and saves NPZs for successes. Modal mounts an inference-only checkpoint and streams shard results back to the caller.

## Offline RECAP and matched RFT

The four recorded pools contain 2,720 episodes across 480 task/reset starts. Both arms start from v1 and sample tasks uniformly, then episodes and decisions uniformly within task. Matched RFT samples successful episodes only. Both use the normalized proposal over the executed prefix, with up to five supervised actions per decision. Demo replay supplies 16 of each 64 examples. Both arms run 400 updates on L4 with the vision and prefix parameters frozen, learning rate `1e-4`, and EMA `.999`.

RECAP fits a five-fold success critic on frozen v1 features, task, behavior checkpoint and remaining decision budget. The folds keep every replica and behavior for each task/reset together. The critic report in `recap/training.json` includes out-of-fold AUC and Brier for the critic and a training-fold task/behavior success-rate baseline. Each decision gets a positive label when its three-decision value change exceeds its task's 70th percentile. The report includes label rates by outcome and phase, and the change in the EMA policy's executed action prefix when the label flips under the same noise. Demos and deployment use label 1.

Run these commands from the repository on a machine with Modal access. Set the cumulative workspace cap once for the experiment and keep it for any retries. The example allows up to $5 above the starting metered compute spend, including other compute activity on the same workspace.

```bash
export PYTHONPATH= MICROVLA_ROOT=$PWD/../microVLA MUJOCO_GL=egl
PY="$MICROVLA_ROOT/.venv/bin/python"
V1="$MICROVLA_ROOT/runs/libero_tiny/latest.pt"
DEMO="$MICROVLA_ROOT/runs/libero_cache_128"
RECORDED=$PWD/runs/v1-grpo-rft-night1
OUT="$PWD/runs/v1-offline-recap"
CAP=$("$PY" -c 'from infra.spend import metered_cost; print(metered_cost() + 5)')

"$PY" -m core.protocols --recap-run "$RECORDED" --out "$OUT/fresh-lock.json"

TRAIN=(--base "tiny:$V1" --recap-run "$RECORDED" --demo-cache "$DEMO" --gpu L4
       --steps 400 --batch-size 64 --demo-frac .25 --freeze vision+prefix
       --lr .0001 --ema .999 --seed 0 --wandb disabled --spend-cap "$CAP")
"$PY" -m infra.modal_posttrain "${TRAIN[@]}" --mode recap --out "$OUT/recap"
"$PY" -m infra.modal_posttrain "${TRAIN[@]}" --mode matched-rft --out "$OUT/matched-rft"

ARMS=("recap:$OUT/recap/latest.pt" "tiny:$OUT/matched-rft/latest.pt")
EVAL=(--backend modal --wandb disabled --spend-cap "$CAP" --max-containers 8
      --shard-size 8 --rollout-cpu 2 --rollout-memory 3072 --rollout-num-envs 1 --rollout-lp-threads 2)
"$PY" -m core.evaluate "${EVAL[@]}" --protocol recap-dev --policy "${ARMS[@]}" --out "$OUT/dev"
"$PY" -m core.evaluate "${EVAL[@]}" --protocol recap-test --recap-run "$RECORDED" \
  --fresh-lock "$OUT/fresh-lock.json" --policy "${ARMS[@]}" --out "$OUT/test"
```

Dev runs 24 starts on each of tasks 4, 5, 8 and 9 and serves as a collapse check. The locked test uses 75 fresh random resets for each of the ten tasks and adds recorded RFT r2 as the third arm. The lock records the exclusion manifests and their hashes. Evaluation uses Euler, runs all arms of a start in the same worker, and checks settled observations, poses and the shared per-decision noise. In `test/summary.json`, the prespecified test is the two-sided exact McNemar test for RECAP versus matched RFT. Every pair includes a task-stratified paired 95% confidence interval for the success-rate difference.

The spend guard counts workspace compute before credits and excludes volume storage and network egress. The locked ledger initializes `compute` from the first compute reading, retains the historical `metered` total, and keeps the highest observed compute value.

The guard reserves before submission and records the app name and local PID. After successful completion it keeps the reported container cost until billing reconciles it or the receipt passes two hours. With a successful app listing, the guard releases an unfinished reservation after ten minutes if its named app is absent from the running and ephemeral apps. For unnamed reservations, any running or ephemeral app with tasks keeps the reservation in place. An exited PID allows immediate release once the app listing succeeds. Legacy reservations use the ledger's last write time as their starting age. Reconciliation, expiry, and `released_no_app` releases are recorded under `receipt_audit`.

## Stage 1 comparison

Use the preregistered v1 checkpoint, its 128 px demo cache and the approved cumulative Modal spend cap. Run these commands from the repository root. `PY` is the Python interpreter for the project environment. Verify the locks from the frozen commit before collection and log the printed counts and SHA-256 values with that commit. Lock generation and verification require the historical phase-1 files. Use `--recap-run`, `--fresh-600` and `--fresh-75` to locate those files when working outside the original worktree layout.

```bash
LOCKS=experiments/05_comparison/stage1/locks
SELECTION=experiments/05_comparison/stage1/selection.json
RUN=runs/stage1
"$PY" -m core.protocols stage-lock --stage 1 --out "$LOCKS"
"$PY" -m core.protocols verify --stage 1 --locks "$LOCKS"
```

Stage 1 draws 20 locked practice starts and requires 60 final starts per task. The RNG seeds are `2026121001` for practice, `2026121002` for final and `2026121003` for the pools. Each seed's pool has 40 starts per task with four replicas each. The lock records the 20 intact groups per task selected for potential online round-one reuse. Each lock's `sha256` field hashes its canonical JSON with that field omitted. Lock creation writes `locks.sha256` with the exact file digests of `practice.json`, `final.json` and `pools.json`. Verification checks all three files against the pin and regenerates the locks with the PLAN counts.

After drawing the final jobs, the final lock RNG samples four starts per task from those jobs. The 40 `[task_id, reset_seed]` pairs in `final.json` are stored as `audit_starts` and covered by both digests. Lock creation and verification reject final locks created without this field.

Run the pool-sampler gate on the 200 locked practice starts. Each start runs v1 Euler and v1 Flow-SDE together with the same decision noise. Rollouts use CPU FP32 with autocast disabled. The unselected Flow-SDE steps use the same Euler update `x - v / 10`, timestep and dtype as the Euler arm. `summary.json` records both success rates, the paired table, and the gate verdict. An absolute gap above five percentage points, or a missing valid pair, exits nonzero.

```bash
EVAL=(--protocol stage --wandb disabled --spend-cap "$CAP")
SAMPLER_SUMMARY="$RUN/pool-sampler-parity/summary.json"
PILOT_SUMMARY="$RUN/pilot-practice/summary.json"
"$PY" -m core.evaluate "${EVAL[@]}" --lock "$LOCKS/practice.json" --compare-sde \
  --policy "tiny:$V1" --out "$RUN/pool-sampler-parity"
```

After the sampler gate passes, collect seed `100` for the pilot and record the Euler practice gate decisions. Seed pools default to Flow-SDE at CPU FP32. Receipt validation checks the CPU device and worker configuration, the executed action and training-target proposal prefixes, locked transition variances, likelihood fields, decision counts, shard identity and lock-derived chunk seeds. Explicit `--sampler euler` remains available for seed-pool diagnostics. Qualifying SFT-continue, RFT, and RECAP runs require a Flow-SDE pool. Reuse the same command and output directory to resume an interrupted collection.

```bash
"$PY" -m scripts.collect_pool --seed 100 --sampler flow-sde --locks "$LOCKS" --base "tiny:$V1" \
  --out "$RUN/pool-100" --spend-cap "$CAP"
"$PY" -m scripts.collect_pool --practice --locks "$LOCKS" --base "tiny:$V1" \
  --out "$RUN/gate-decisions" --spend-cap "$CAP"
```

Run the three learning-rate trials and export a zero-step checkpoint for each method. The pilot practice summary includes v1, the zero-step checkpoints, the trained trials, and the RECAP bad-label trials at β = 1. Stage 1 RECAP receipts record the pinned critic recipe from PLAN. A failed zero-update action gate or trained RECAP flip gate writes `training.json` and exits nonzero before checkpoint publication. `--smoke-gates` marks a diagnostic run as non-qualifying.

```bash
fit_stage_arm() {
  local seed="$1" mode="$2" lr="$3" steps="$4" out="$5"
  "$PY" -m infra.modal_posttrain --mode "$mode" --seed "$seed" --base "tiny:$V1" --gpu L4 \
    --pool "$RUN/pool-$seed" --locks "$LOCKS" \
    --gate-decisions "$RUN/gate-decisions" --demo-cache "$DEMOS" --steps "$steps" \
    --batch-size 64 --lr "$lr" --freeze vision+prefix --ema .999 --out "$out" --spend-cap "$CAP"
}

PILOT_ARMS=("tiny:$V1")
for mode in sft-continue rft recap; do
  kind=tiny
  if [[ "$mode" == recap ]]; then kind=recap; fi
  trial="$RUN/pilot-$mode-zero"
  fit_stage_arm 100 "$mode" 1e-4 0 "$trial" || exit 1
  PILOT_ARMS+=("$kind:$trial/latest.pt")
  for lr in 3e-5 1e-4 3e-4; do
    trial="$RUN/pilot-$mode-$lr"
    fit_stage_arm 100 "$mode" "$lr" 400 "$trial" || exit 1
    PILOT_ARMS+=("$kind:$trial/latest.pt")
    if [[ "$mode" == recap ]]; then PILOT_ARMS+=("recap-bad:$trial/latest.pt"); fi
  done
done
"$PY" -m core.evaluate "${EVAL[@]}" --lock "$LOCKS/practice.json" \
  --policy "${PILOT_ARMS[@]}" --out "$RUN/pilot-practice"
```

After pilot review, freeze the learning rates. `freeze-selection` selects the highest practice success for each method and breaks ties at the lower rate. It records the three verified lock file digests and the rates in `experiments/05_comparison/stage1/selection.json` and writes the SHA-256 of its exact bytes to `experiments/05_comparison/stage1/selection.sha256`. A second freeze is refused. The pilot must pass sampler parity and zero-step paired outcome parity for all methods. The chosen trial for each method needs practice success of at least v1 minus ten percentage points, and the chosen RECAP trial needs higher success with the good label than with the bad label. Use the frozen rates for seeds `0` through `7`.

```bash
PILOT_EVIDENCE=(--pilot-summary "$PILOT_SUMMARY" --sampler-summary "$SAMPLER_SUMMARY")
"$PY" -m core.evaluate freeze-selection --locks "$LOCKS" "${PILOT_EVIDENCE[@]}"
```

Record one practice summary per analysis seed, with all three trained arms and the corresponding RECAP bad-label arm paired against v1. Evaluation reads `practice-starts-per-task` from PLAN before submitting to Modal and defaults to the documented 20 starts per task. A PLAN amendment can set it to 10, which selects the first ten locked starts per task. If supplied, `--practice-starts-per-task` must match the required count. Pilot practice and sampler parity always use the full 200 starts. Each seed's evaluation writes the outcomes and the gate verdict to `results.jsonl` and `summary.json`. A failed gate exits nonzero, and `set -e` stops this loop before collection or training for another seed.

```bash
set -e
FINAL_ARMS=("tiny:$V1")
PRACTICE_SUMMARIES=()
for seed in {0..7}; do
  "$PY" -m scripts.collect_pool --seed "$seed" --sampler flow-sde --locks "$LOCKS" --base "tiny:$V1" \
    --out "$RUN/pool-$seed" --spend-cap "$CAP"
  for mode in sft-continue rft recap; do
    lr=$(jq -er --arg mode "$mode" '.learning_rates[$mode]' "$SELECTION")
    fit_stage_arm "$seed" "$mode" "$lr" 400 "$RUN/$mode-$seed"
  done
  trained=("tiny:$RUN/sft-continue-$seed/latest.pt" "tiny:$RUN/rft-$seed/latest.pt"
           "recap:$RUN/recap-$seed/latest.pt@beta=1.0")
  "$PY" -m core.evaluate "${EVAL[@]}" --lock "$LOCKS/practice.json" \
    --policy "tiny:$V1" "${trained[@]}" "recap-bad:$RUN/recap-$seed/latest.pt@beta=1.0" \
    --out "$RUN/practice-$seed"
  FINAL_ARMS+=("${trained[@]}")
  PRACTICE_SUMMARIES+=("$RUN/practice-$seed/summary.json")
done
```

Review the practice summaries against PLAN §1.4. Final admission checks all 24 training receipts and their locked pools, the shared demo and gate-decision digests, the frozen recipe, and the practice evidence before reserving any Modal spend. Every trained arm must clear the collapse bound, and each RECAP arm must clear good-versus-bad success. All arms use the zero-step rollout parity evidence for their method from the frozen pilot.

```bash
"$PY" -m core.evaluate "${EVAL[@]}" --lock "$LOCKS/final.json" "${PILOT_EVIDENCE[@]}" \
  --practice-summary "${PRACTICE_SUMMARIES[@]}" --policy "${FINAL_ARMS[@]}" --out "$RUN/final"
"$PY" -m experiments.05_comparison.analysis --results "$RUN/final/results.jsonl" --out "$RUN/final/analysis.json"
```

Final evaluation uses Euler at CPU FP32, one start per Modal container, and a 3,600-second timeout. All 25 arms share decision noise and settle on the same worker. A state, first-frame or noise mismatch voids the start for every arm. The sole final run uses `runs/stage1/final`. Its `run-id.json` pins the final lock, frozen selection, admitted `arms.json` and worker settings before submission. Resume with the same command and output directory. `results.jsonl` preserves the individual outcomes and void flags. Analysis checks the run ID and the admitted checkpoint for every result row, then reports the five Holm-adjusted contrasts, seed-t and two-way bootstrap intervals, exact within-seed McNemar tests, and the descriptive seed SD. The preregistered verdicts are win, loss or inconclusive.

Practice and final results record the goal predicate for ten hold steps after each LIBERO success. The policy episode length and action hash cover the executed policy actions. On the 40 locked audit starts, every final arm records the 256 × 256 agent view at the settled start and after each policy and persistence step. The recorder reads the offscreen framebuffer directly while the policy's observation schedule and noise stream continue as usual. The final evaluation saves these MP4s under `commits/videos/` and records their paths and SHA-256 digests in `results.jsonl`. The spend guard adds a planning allowance of ten seconds per recorded episode to the affected waves. Measured container time determines the final receipt.

After `summary.json` marks the final complete, the evaluator samples up to ten non-voided successes per trained method across seeds from the audit-start result rows. The default sampling seed is zero. Use `--audit-videos K` (1–10) and `--audit-seed S` on the final command to set the initial parameters. `audit-videos/selection.json` pins the run ID, results digest, parameters, selected seed/start pairs, and clip digests before any clips are published to `audit-videos/`. The sample covers RFT, RECAP, and SFT-continue. The v1 recordings are available under `commits/videos/` as a reference. If publication is interrupted, rerun the same final command to restore the missing or damaged published copies from the in-run MP4s. Publication uses no Modal compute, and the evaluator refuses changes to the frozen selection parameters.

Final analysis verifies the audit selection and published clip digests, then reports the selection path and clip counts alongside the per-arm A2 descriptives. For practice, use the same analysis command with `--practice` and the practice run's results and output paths. The action statistic averages absolute values across executed action components. The flip rate counts consecutive opposite-sign gripper commands per within-episode transition. The A2 flag indicates a persistence drop above three percentage points.

## GRPO and online RFT

GRPO defaults to `--lr 3e-6`, `--grpo-rollout-batch 384`, and `--grpo-demo-batch 64`. `--grpo-passes` defaults to 1 and accepts up to 5. Each pass reshuffles the rollout decisions without replacement and uses a final partial batch. Both `--steps` and `--max-minibatches` cap the total attempted optimizer steps across passes. Likelihood ratios use the recorded behavior log-probabilities throughout. The fixed audit logs raw KL and `mean_displacement_sq_by_time`. The first accepted step with KL at least `0.01` ends training. A candidate above the default ceiling of `0.02` rolls back and ends training. The receipt counts fully accepted passes, total decision draws, and unique decisions drawn. The update gate also checks for nonfinite diagnostics and sustained high clipping and requires at least one accepted step.

`--online-rft-from-grpo-data GRPO_OUT` uses the first complete GRPO collection after the reset and mixed-group checks, even if GRPO training is pending or its update failed. Subsequent rounds collect with the online RFT checkpoint.

You can change `--grpo-passes` when extending a completed run to a new round. To train again on the latest collected GRPO round, use `--retrain-round N --rounds N+1` with the original run settings and any new GRPO learning rate, batch sizes, or pass count. The loop starts from the checkpoint that collected the round. It moves the old `train/` into `round-NNN/train-before-retry-*/train/` and saves the old state alongside it. The retry budget includes earlier attempts. To resume an interrupted retry after the archive is made and the new state is saved, run the same command without `--retrain-round`.

Run this command to retry round zero of `v1-grpo-rft-night1` on Modal.

```bash
export PYTHONPATH= MICROVLA_ROOT=$PWD/../microVLA MUJOCO_GL=egl
PY="$MICROVLA_ROOT/.venv/bin/python"
RUN=$PWD/runs/v1-grpo-rft-night1
GRPO="$RUN/grpo"
RATE=$(jq -er '.estimated_cost_per_episode' "$RUN/pilot/pilot.json")
SPEND_CAP=$(jq -nr --argjson rate "$RATE" '25.50 - ([1, 900 * 1.4 * ([0.00072, $rate] | max)] | max)')

"$PY" -m scripts.rl_loop --mode grpo --rounds 1 --retrain-round 0 --out "$GRPO" \
  --base "$(jq -er '.config.base' "$GRPO/state.json")" \
  --demo-cache "$(jq -er '.config.demo_cache' "$GRPO/state.json")" \
  --wandb "$(jq -er '.config.wandb' "$GRPO/state.json")" \
  --group "$(jq -er '.config.group' "$GRPO/state.json")" \
  --seed 0 --groups-per-task 20 --hard-groups-per-task 20 --replay-demos-per-task 5 \
  --demo-weight .25 --gpu L4 --rollout-cpu 2 --rollout-memory 3072 --rollout-num-envs 1 \
  --rollout-lp-threads 2 --shard-size 8 --sde-sigma-scale .3 --sde-times .1 .2 .3 .4 .5 .6 .7 .8 .9 \
  --steps 400 --max-minibatches 400 --grpo-clip .1 --grpo-kl-max .02 --min-mixed-groups 50 \
  --lr 3e-6 --grpo-rollout-batch 384 --grpo-demo-batch 64 \
  --budget 5.5 --spend-cap "$SPEND_CAP" --max-containers 40
```

## DSRL ablation

DSRL (Wagenmaker et al., 2025) learns a diagonal Gaussian over the initial 16 × 7 noise chunk while TinyVLA stays frozen. The head uses detached, pooled prefix features and a task one-hot vector. Its initial mean is zero and its initial standard deviation is one, so a fixed seed gives the exact base noise draw. Deployment samples the Gaussian at every replan using the same fixed per-chunk seed schedule as the base and passes the sampled noise through the original ten Euler steps.

`scripts/rl_loop.py --mode dsrl --base "tiny:$V1"` saves the same group manifests as GRPO. Match `--seed` and rollout worker flags across arms. Each default round collects 192 resets × 4 replicas. The CPU update reuses the GRPO episode advantages and fits only the noise head with Adam at `3e-4`, four shuffled epochs of 256-decision minibatches, and the loop's 500-step cap. PPO uses its conventional 0.2 clip on the joint likelihood ratio. The update checks joint old-to-new KL against 0.05 and adds `0.01 × KL(policy || N(0,I))` to keep the sampled noise near the denoiser's training prior. The loop keeps a checkpoint and cost receipt per round and initializes a fresh Adam optimizer for each new rollout batch.

Use `dsrl:tiny:BASE@NOISE_POLICY.pt` with the rollout and evaluation commands. Recorded DSRL shards keep FP16 features, FP32 Gaussian samples and statistics, rewards, and the group IDs. Use `--record-images` to retain the TinyVLA inputs as well. The update pack uses the same compact fields with or without that flag.

```bash
"$PY" -m methods.dsrl --base "tiny:$V1" --out /tmp/dsrl-init.pt
"$PY" -m core.evaluate --backend modal --protocol dev --dev-limit 1 --wandb disabled \
  --policy "tiny:$V1" "dsrl:tiny:$V1@/tmp/dsrl-init.pt" --out /tmp/dsrl-sanity
```

This runs one bench and one reserved random dev job for each arm. Check that the paired summary reports two identical trajectories, then use the full `--protocol dev` or `--protocol test` with the trained head for the experiment.

```bash
"$PY" -m pytest -q tests/test_policies.py tests/test_rollout.py tests/test_posttrain.py
```
