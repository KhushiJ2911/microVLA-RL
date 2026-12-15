# microVLA-RL: detailed usage

Pure PyTorch post-training for robot vision-language-action policies. The experiments collect microVLA rollouts on LIBERO-Spatial and fit the original flow-matching objective with optional demo replay. RFT uses successful proposals. Advantage-weighted regression (AWR) uses proposals from all recorded episodes. The `all` and `demo` modes are matched-step controls.

## Setup

Use microVLA's Python 3.12 environment and LIBERO setup. Set `MICROVLA_ROOT` to a different checkout if needed. Clear `PYTHONPATH` to keep ROS packages out of the runtime.

```bash
export PYTHONPATH=
export MICROVLA_ROOT=$PWD/../microVLA
PY="$MICROVLA_ROOT/.venv/bin/python"
V1="$MICROVLA_ROOT/runs/libero_tiny/latest.pt"
DEMOS="$MICROVLA_ROOT/runs/libero_cache_96"
```

Use `MUJOCO_GL=egl` with the Intel Mesa device settings from microVLA's README on the laptop. CPU Linux can use `MUJOCO_GL=osmesa` with OSMesa installed, or `MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1` with Mesa EGL/llvmpipe. Set `NUMBA_CACHE_DIR` to a writable directory when running from a read-only environment. Modal defaults to software EGL and accepts either renderer through `MUJOCO_GL`.

**Demo cache.** From the phase-2 repository root, rebuild the 96 px v1 cache from the pinned Spatial data. Set `CAP` to the approved cumulative Modal compute cap. The launcher uses the existing 128 px cache to identify source shards and check reference pixels, rebuilds from the original images, and verifies each downloaded file before publishing `../Mujuco/.worktrees/infer/runs/libero_cache_96`. Set `DEMOS` to that directory for this layout.

```bash
PY=../Mujuco/.venv/bin/python
"$PY" -m infra.modal_demo_cache --spend-cap "$CAP"
```

The builder compares both cameras byte-for-byte at 128 px against the existing cache and at 96 px against the rebuild. The fixed `(episode_index, frame_index)` samples are `(1261, 0)`, `(1315, 26)`, `(1370, 76)`, `(1425, 64)`, `(1484, 90)`, `(1535, 23)`, `(1590, 123)`, and `(1692, 108)`. It records a passing result in `pixel_check.json`.

Stage 1 requires v1's image size in both admission paths. Fingerprint admission verifies the manifest digest against v1. Content admission requires v1's normalization and tokenizer, ordered episode records and validation IDs from the pinned 128 px manifest, and a valid passing `pixel_check.json` for the rebuilt manifest. Fresh and reused fits require a valid `demo_cache_admission` value in `training.json`.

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

Set the cumulative project cap once for the experiment and keep it for retries. This example allows $5 above the starting reported cost of `microvla-` apps.

```bash
export PYTHONPATH= MICROVLA_ROOT=$PWD/../microVLA MUJOCO_GL=egl
PY="$MICROVLA_ROOT/.venv/bin/python"
V1="$MICROVLA_ROOT/runs/libero_tiny/latest.pt"
DEMO="$MICROVLA_ROOT/runs/libero_cache_96"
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

The spend guard sums complete UTC hours from `modal billing report --json` for apps whose descriptions start with `microvla-`, from 2026-12-08 00:00 UTC in seven-day pages. A failed or malformed report or a missing Stage 1 billing baseline blocks submission. The guard stores the largest verified cumulative project total under the lock on `$XDG_STATE_HOME/microvla-rl/modal-spend-project.json` (by default under `~/.local/state`). A downward revision cannot reopen capacity, even after restart.

Use the same state directory for all submitters and keep older checkouts stopped. The guard creates an empty project ledger if needed. Before each submission it reads the sibling `modal-spend.json` read-only if present. Any incomplete reservation or one completed less than three hours ago blocks submission, regardless of app or amount. Those charges may still be missing from complete billing hours. A busy or unreadable old ledger also blocks submission. Once all reservations have been complete for at least three hours, the guard ignores the old ledger. It never imports balances or receipts and ignores the old `MICROVLA_SPEND_LEDGER` override.

Each submission adds its estimate to the billing high-water mark and all outstanding holds. A running job keeps its full reservation, increased immediately for any measured overrun. After a clean exit with measured cost `m`, the hold becomes `min(reservation, max(3 × m, m + $0.25))`. Unmeasured and interrupted jobs keep the full reservation. After the ten-minute grace period, an exited client's interrupted job counts as complete when a successful Modal app listing shows the app is gone.

Holds expire after two full UTC hours following completion or observed stop. For example, a job finishing at 10:15 UTC remains covered until 13:00 UTC. Billing increases never reduce holds, so some costs count twice temporarily. The stage runners wait and retry if dropping the completed holds alone would let the next submission fit.

The guard records the Modal app ID when the app starts, before submitting work. For each ID it compares complete-hour billing (`object_id`) with three times the sum of completed measurements for that ID. It retains those measurements after hold expiry. Receipts without an ID follow the same hold rules and are excluded from calibration. All project charges still count toward the cap, including earlier runs with the same name. If any app exceeds the threshold, the guard records a stage failure and refuses submission. The $0.25 allowance applies only to holds.

## Stage 1 comparison

Use the preregistered v1 checkpoint, the 96 px demo cache and the approved cumulative Modal spend cap. Run these commands from the repository root. `PY` is the Python interpreter for the project environment. Verify the locks from the frozen commit before collection and log the printed counts and SHA-256 values with that commit. Lock generation and verification require the historical phase-1 files. Use `--recap-run`, `--fresh-600` and `--fresh-75` to locate those files when working outside the original worktree layout.

### Parallel runner

Stage 1 is run only through `scripts/stage1_runner.py` (`scripts/stage1_run.sh`); standalone launchers (`infra.modal_posttrain`, `infra.modal_sft`, `core.evaluate` CLIs) are not used for Stage 1 trials, and committed evidence files are never edited by hand.

Export `CAP`, `PY`, `V1` and `DEMOS`, then invoke each phase separately from the repository root. The demo audit downloads the pinned HDF5 files in Modal by default. To use local copies, set and export `RAW_SPATIAL_DEMOS` with the directory containing all ten original HDF5 files.

```bash
export CAP PY V1 DEMOS
bash scripts/stage1_run.sh pilot-a
bash scripts/stage1_run.sh pilot-b
bash scripts/stage1_run.sh freeze
bash scripts/stage1_run.sh seeds
bash scripts/stage1_run.sh final
```

- `pilot-a` verifies the locks, writes the A7 Modal CPU power and cost report to `runs/stage1/power-cost-a7.json`, certifies the source with the Modal tests and reviews demo progress. At the first pause, record the lock hashes, publish the A7 tables, and review the test log and demo traces. After sampler parity, the runner collects `pool-100` and `gate-decisions` as needed. At the second pause, review the ten highest-Φ failure clips. Type `reviewed` at each pending review. On the A7 resume, the only new training jobs are the eight dense and time-only pilot fits, including both zero-step exports. Use the three historical lock-source flags on this invocation when needed.
- `pilot-b` evaluates passed pilot trials and the zero-step checkpoints for variants with at least one passed trial. With sparse RECAP excluded, there are up to 23 arms on 200 starts. `freeze` applies collapse and good > bad checks at the selected rates and writes the frozen deployment rates. Ties go to the lower passing lr.
- `seeds` collects the pools, fits one recipe per eligible method, and evaluates the practice arms on 100 starts for each seed. Review the five practice summaries for seeds 0–4 before starting `final`. The original locks retain pools for seeds 5–6.
- `final` evaluates v1 and the surviving methods across all five seeds on the locked 400 starts, then runs analysis under `runs/stage1/final`. The main Holm family contains the original contrasts whose arms are admitted. Surviving shaped RECAP variants get descriptive estimates and intervals against v1 and RFT.

The runner defaults to at most 20 active fits and five active seed workflows. `--max-parallel N` sets the fit limit and caps active seed workflows at the smaller of `N` and five. With `N=1`, the two pilot collections run sequentially. The approved cumulative spend cap still applies. Submissions can wait for active reservations to release capacity. Modal handles GPU queueing.

Each step logs to `runs/stage1/logs/<step>.log`. Rerun the same phase with the same inputs to reuse validated receipts and resume incomplete work in its original directories. The runner records which steps and reviews completed under `runs/stage1/.stage1-runner`. At a review pause, EOF returns control without creating a failure record.

The runner records RECAP flip and good > bad failures in `experiments/05_comparison/stage1/exclusions.json` with a SHA-256 sidecar. Three pilot flip failures or a selected pilot rate that fails good > bad drop the variant before the seed workflows. A flip or good > bad failure on any analysis seed drops the variant from final evaluation across all seeds. On the A7 resume, the runner validates and registers all three original sparse RECAP failures before archiving the old stop marker.

Other failures still write `runs/stage1/failure.json`, including collapse failures and parity failures. In-flight Modal work can finish and preserve its outputs. The runner drains active steps and returns nonzero. After resolving the cause, archive the marker outside that path and keep the outputs and receipts for the retry.

### Sequential commands used before A7

These commands document the original Stage 1 procedure. Use the parallel runner above for A7 exclusions and five-seed admission.

```bash
set -euo pipefail  # any failed gate or prerequisite stops the whole sequence before more spend
# CAP is the cumulative project cap in USD, equal to the project spend at the time of the user's
# approval plus the approved Stage 1 budget (PLAN §4). Set it explicitly; never reuse another experiment's value.
CAP="${CAP:?set CAP to the approved Stage 1 cumulative cap}"
LOCKS=experiments/05_comparison/stage1/locks
SELECTION=experiments/05_comparison/stage1/selection.json
RUN=runs/stage1
"$PY" -m core.protocols stage-lock --stage 1 --out "$LOCKS"
"$PY" -m core.protocols verify --stage 1 --locks "$LOCKS"
```

Stage 1 draws 20 locked practice starts and 40 final starts per task. The RNG seeds are `2026121001` for practice, `2026121002` for final and `2026121003` for the pools. The pilot uses seed `100` and analysis uses seeds `0` through `6`. Each seed's pool has 40 starts per task with four replicas each. The lock records the 20 intact groups per task selected for potential online round-one reuse. Each lock's `sha256` field hashes its canonical JSON with that field omitted. Lock creation writes `locks.sha256` with the exact file digests of `practice.json`, `final.json` and `pools.json`. Verification checks all three files against the pin and regenerates the locks with the PLAN counts. The expected totals are 200 practice starts, 400 final starts and 12,800 pool episodes.

Stage 1 publishes to W&B entity `jaiswalkhushi2911-coep-technological-university-` and project `microvla-rl-phase2`. Online is the default. The uploader uses the `api.wandb.ai` entry in `~/.netrc` through a Modal secret and runs on a separate CPU worker under the same spend cap. Use `--wandb offline` to write a syncable run directly under the output's `wandb/` directory, or `--wandb disabled` to skip publication. If an online upload raises, the launcher replays the metric stream offline and writes `wandb/<run-name>.receipt.json` with the warning. If the offline SDK also raises, the launcher saves the metric stream as JSON with paths to the retained clips. These files are separate from the experiment receipts and lock hashes.

The pilot uses `stage1/pilot`, and each analysis seed uses `stage1/seed{s}`. Names follow `{method}-{variant}-lr{lr}-seed{s}`. Fits use the Stage 1 method and one of `zero`, `pilot`, `primary`, `tuned`, or `smoke`. Collection and evaluation use `lrna` because they have no single learning rate. W&B config records the git commit, lock file SHA-256s, v1 and Φ source hashes, pool and demo hashes when applicable, and the full CLI arguments. Each fit measures flow-matching loss by batch source, learning rate, gradient norm, EMA decay and cumulative GPU seconds against the cap. RECAP records the label embedding norm, per-step critic training loss and final held-out loss for each fold, out-of-fold scores and baseline, task label thresholds and positive rates, Φ and time-only control histograms, and action-gate metrics. The held-out loss reuses each fold's final scoring pass in every W&B mode, within the 3,600-second GPU cap. Demo or rollout loss is empty when that source contributes no examples to the batch. `compute.json` records measured GPU and rollout packing time and the estimated Modal cost. Admission hashes `training.json`.

After drawing the final jobs, the final lock RNG samples four starts per task from those jobs. The 40 `[task_id, reset_seed]` pairs in `final.json` are stored as `audit_starts` and covered by both digests. Lock creation and verification reject final locks created without this field.

Before the pilot, compute and publish the A5 power and cost tables in PLAN §3–4. The CPU preflight requires a successful pytest exit and `PASSED` results for the drawer simulator test, the v1 checkpoint case of policy parity, and the shared Modal SDK import check. The report records a SHA-256 over the project's Python sources, runner shell scripts and `pyproject.toml` from the tree mounted on the worker. The runner checks the report against the current source before accepting preflight evidence. Rerun `pilot-a` to refresh the certificate after source changes.

The demo audit downloads the ten original HDF5 files (about 6.2 GB) from `libero_spatial/` in `yifengzhu-hf/LIBERO-datasets` at revision `f13aa24a3da8c43c7225569f28c562979fa0e35a`. The Modal CPU worker uses the default container disk. It checks that free space covers the file’s recorded size plus 128 MiB before each download, then verifies, replays and deletes that file before downloading the next. The spend guard reserves about $0.083 for up to 30 minutes of download, verification and replay, including its margin. Pass `--demos DIR` to use local copies in the sequential command. Both paths verify each file’s size and SHA-256 digest against `experiments/05_comparison/libero_spatial_hdf5.sha256.txt` before opening it. `demo-progress.json` records the repository, revision, source and verified file sizes and digests under `dataset`. Review the reported Φ traces for progress through grasp, lift and hover, followed by the expected drop on release.

```bash
"$PY" -m infra.modal_power --out "$RUN/power-cost.json" --spend-cap "$CAP"
mkdir -p "$RUN/logs"
MICROVLA_V1="$V1" MICROVLA_DEMO_CACHE="$DEMOS" "$PY" -m infra.modal_tests --spend-cap "$CAP" \
  --stage1-report "$RUN/logs/tests.json" -- -q 2>&1 | tee "$RUN/logs/tests.log"
"$PY" -m infra.modal_progress --out "$RUN/demo-progress.json" --spend-cap "$CAP"
```

**Φ diagnostic** replays every stored state in demos 0 and 1 of tasks 2 and 6. It counts states with finger contact but no Φ grasp, including single-finger contact, and breaks them down by geom pair. Set `PHI_CAP` to the approved cumulative Modal compute cap in USD.\
`"$PY" -m infra.modal_phi_diagnostic --out runs/phi-diagnostic.json --spend-cap "$PHI_CAP"`

Run the pool-sampler gate on the 200 locked practice starts. Each start runs v1 Euler and v1 Flow-SDE together with the same decision noise. Rollouts use CPU FP32 with autocast disabled. The unselected Flow-SDE steps use the same Euler update `x - v / 10`, timestep and dtype as the Euler arm. `summary.json` records both success rates, the paired table, and the gate verdict. An absolute gap above five percentage points, or a missing valid pair, exits nonzero.

```bash
EVAL=(--protocol stage --wandb online --spend-cap "$CAP")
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

Before fitting the pilot, view the ten highest-Φ failures and record whether their clips show near-misses or evidence of exploitation. Pool shards store the pre-action end-effector position, goal bowl and plate poses, and both settled heights. The `bowl_pad_contacts` field stores one flag per whole finger group, left then right. Each group includes its pad and finger body, and Φ requires both groups to touch the goal bowl to register a grasp. The collection receipt pins the shard and Φ source hashes and lists the ranked pilot failures with the clip paths, hashes and peak decisions. The videos are recorded during collection.

Pool runs log per-task success rates, episode-length histograms and replica counts. The Φ curves show the mean and sample SD at each decision index for successful and failed episodes separately, with the number of episodes still present at each index. An index with one episode shows an SD of zero. The pilot pool run includes the ranked failure clips for pre-flight review.

```bash
jq -r '.top_phi_failures[] | [.peak_phi, .decision, .video] | @tsv' "$RUN/pool-100/collection-manifest.json"
```

Run the three learning-rate trials and export a zero-step checkpoint for each of the five trained methods. The pilot practice summary includes 30 arms over the full 200 starts, including each RECAP variant's good- and bad-label trials at β = 1. RECAP + time-only progress (control) uses the variant ID `recap-time-potential`. RECAP training receipts record the pinned critic recipe, Φ version, and the potential distributions used for the shaping audit. A failed zero-update action gate or trained RECAP flip gate writes `training.json` and exits nonzero before checkpoint publication. `--smoke-gates` marks a diagnostic run as non-qualifying.

```bash
fit_stage_arm() {
  local seed="$1" mode="$2" lr="$3" steps="$4" out="$5"
  shift 5
  "$PY" -m infra.modal_posttrain --mode "$mode" --seed "$seed" --base "tiny:$V1" --gpu L4 \
    --pool "$RUN/pool-$seed" --locks "$LOCKS" \
    --gate-decisions "$RUN/gate-decisions" --demo-cache "$DEMOS" --steps "$steps" \
    --batch-size 64 --lr "$lr" --freeze vision+prefix --ema .999 --out "$out" --spend-cap "$CAP" "$@"
}

STAGE_METHODS=(sft-continue rft recap recap-dense recap-time-potential)
PILOT_ARMS=("tiny:$V1")
for mode in "${STAGE_METHODS[@]}"; do
  kind=tiny
  if [[ "$mode" == recap* ]]; then kind=recap; fi
  trial="$RUN/pilot-$mode-zero"
  fit_stage_arm 100 "$mode" 1e-4 0 "$trial" || exit 1
  PILOT_ARMS+=("$kind:$trial/latest.pt")
  for lr in 3e-5 1e-4 3e-4; do
    trial="$RUN/pilot-$mode-$lr"
    fit_stage_arm 100 "$mode" "$lr" 400 "$trial" || exit 1
    PILOT_ARMS+=("$kind:$trial/latest.pt")
    if [[ "$kind" == recap ]]; then PILOT_ARMS+=("recap-bad:$trial/latest.pt"); fi
  done
done
"$PY" -m core.evaluate "${EVAL[@]}" --lock "$LOCKS/practice.json" \
  --policy "${PILOT_ARMS[@]}" --out "$RUN/pilot-practice"
```

After pilot review, freeze the learning rates. `freeze-selection` selects the highest practice success for each method and breaks ties at the lower rate. It pins the three verified locks and writes `selection.json` and `selection.sha256`. The pilot must pass sampler parity and the A8 zero-step rollout gate for all methods. Each method has one zero-step arm paired with v1 on every locked practice start with shared noise. The two arms must have equal success counts, with no incomplete pairs. The paired table must reproduce each arm's success count in key order, and all four cells must sum to the number of planned starts. The sealed selection reports the parity verdict and discordant starts (`only_a + only_b`) for each zero-step arm. Bit-identical weights and gate actions remain required.

Every trial selected for deployment needs practice success of at least v1 minus ten percentage points. Every RECAP recipe also needs higher success with the good label than with the bad label. The three primary RECAP arms use the sparse-selected rate. If the dense arm or time-only control selects a different rate, fit and gate that variant's tuned recipe as well.

```bash
PILOT_EVIDENCE=(--pilot-summary "$PILOT_SUMMARY" --sampler-summary "$SAMPLER_SUMMARY")
"$PY" -m core.evaluate freeze-selection --locks "$LOCKS" "${PILOT_EVIDENCE[@]}" --spend-cap "$CAP"
```

Record one practice summary per analysis seed. Pair v1, the five primary checkpoints and the three RECAP bad-label checks on the first ten locked starts per task, for 100 starts and nine rollouts per start. Each tuned recipe adds its good and bad deployments. Evaluation reads the last `practice-starts-per-task` marker in PLAN before submission. Each seed writes outcomes and the gate verdict to `results.jsonl` and `summary.json`. A failed gate exits nonzero, and `set -e` stops this loop before collection or training for another seed.

Practice W&B runs include success tables by arm and task, action and rollout gate flags, and the Euler-minus-Flow-SDE success difference for sampler parity. With publication enabled, failed practice gates save their telemetry locally after recording the shared failure marker.

```bash
set -e
FINAL_ARMS=("tiny:$V1")
PRACTICE_SUMMARIES=()
common_lr=$(jq -er '.learning_rates.recap' "$SELECTION")
for seed in {0..6}; do
  "$PY" -m scripts.collect_pool --seed "$seed" --sampler flow-sde --locks "$LOCKS" --base "tiny:$V1" \
    --out "$RUN/pool-$seed" --spend-cap "$CAP"
  trained=()
  bad_labels=()
  for mode in "${STAGE_METHODS[@]}"; do
    selected_lr=$(jq -er --arg mode "$mode" '.learning_rates[$mode]' "$SELECTION")
    kind=tiny
    lr=$selected_lr
    if [[ "$mode" == recap* ]]; then kind=recap; lr=$common_lr; fi
    out="$RUN/$mode-$seed"
    fit_stage_arm "$seed" "$mode" "$lr" 400 "$out"
    trained+=("$kind:$out/latest.pt")
    if [[ "$kind" == recap ]]; then bad_labels+=("recap-bad:$out/latest.pt"); fi
    if [[ "$kind" == recap && "$selected_lr" != "$lr" ]]; then
      out="$RUN/$mode-tuned-$seed"
      fit_stage_arm "$seed" "$mode" "$selected_lr" 400 "$out" --tuned-recipe
      trained+=("recap:$out/latest.pt")
      bad_labels+=("recap-bad:$out/latest.pt")
    fi
  done
  "$PY" -m core.evaluate "${EVAL[@]}" --lock "$LOCKS/practice.json" --practice-starts-per-task 10 \
    --policy "tiny:$V1" "${trained[@]}" "${bad_labels[@]}" \
    --out "$RUN/practice-$seed"
  FINAL_ARMS+=("${trained[@]}")
  PRACTICE_SUMMARIES+=("$RUN/practice-$seed/summary.json")
done
```

Each analysis-seed practice submission checks that all trained arms use the same recorded pool and the pilot's demo and gate-decision digests, and that the reference and training bases match v1. Practice and final admission require zero-update action parity and a finite movement measurement. Each trained RECAP deployment also needs a passed label flip and a finite good–bad action delta of at least 0.01 at both common and tuned rates.

Review the practice summaries against PLAN §1.4. Final admission rechecks the 35 primary training receipts and any required tuned receipts against the locks, frozen selection and practice evidence. Every trained arm must clear the collapse bound, and each RECAP arm must clear good-versus-bad success. Final admission rechecks the pilot's A8 zero-step rollout gate when it reconstructs the frozen selection.

```bash
"$PY" -m core.evaluate "${EVAL[@]}" --lock "$LOCKS/final.json" "${PILOT_EVIDENCE[@]}" \
  --practice-summary "${PRACTICE_SUMMARIES[@]}" --policy "${FINAL_ARMS[@]}" --out "$RUN/final"
"$PY" -m experiments.05_comparison.analysis --results "$RUN/final/results.jsonl" \
  --out "$RUN/final/analysis.json" --spend-cap "$CAP"
```

Final evaluation uses Euler at CPU FP32, one start per Modal container, and a 4,800-second timeout. The 36 primary arms and up to 14 tuned arms share decision noise and settle on the same worker. A state, first-frame or noise mismatch voids the start for every arm. The sole final run uses `runs/stage1/final`. Its `run-id.json` pins the final lock, frozen selection, admitted `arms.json` and worker settings before submission. Resume with the same command and output directory. Analysis verifies the run ID and admitted checkpoint for every row. It reports Holm-adjusted contrasts for the main family of five and family D of two, along with seed-t and two-way bootstrap intervals, exact within-seed McNemar tests and the descriptive seed SD. D1 compares dense with sparse. D2 compares RECAP-dense with RECAP + time-only progress (control). Tuned recipes contribute descriptive results.

Practice and final results record the goal predicate for ten hold steps after each LIBERO success. The policy episode length and action hash cover the executed policy actions. On the 40 locked audit starts, every final arm records the 256 × 256 agent view at the settled start and after each policy and persistence step. The recorder reads the offscreen framebuffer directly while the policy's observation schedule and noise stream continue as usual. The final evaluation saves these MP4s under `commits/videos/` and records their paths and SHA-256 digests in `results.jsonl`. The spend guard adds a planning allowance of ten seconds per recorded episode to the affected waves. Measured container time determines the compute estimate used for the completed wave's hold.

After `summary.json` marks the final complete, the evaluator samples up to ten non-voided successes per trained recipe across seeds from the audit-start result rows. The default sampling seed is zero. Use `--audit-videos K` (1–10) and `--audit-seed S` on the final command to set the initial parameters. `audit-videos/selection.json` pins the run ID, results digest, parameters, selected seed/start pairs, and clip digests before any clips are published to `audit-videos/`. The v1 recordings are available under `commits/videos/` as a reference. If publication is interrupted, rerun the same final command to restore the missing or damaged published copies from the in-run MP4s. Publication uses no Modal compute, and the evaluator refuses changes to the frozen selection parameters.

Final analysis verifies the audit selection and published clip digests, then reports the selection path, clip counts and per-arm descriptives. Strict success requires LIBERO On at the end of the tenth hold step, no contact between either whole finger group and the goal bowl, bowl tilt below 15°, bowl speed below 0.01 m/s and plate displacement below 0.02 m from its settled position. For practice, use the same analysis command with `--practice` and the practice run's results and output paths. The action statistic averages absolute values across executed action components. The flip rate counts consecutive opposite-sign gripper commands per within-episode transition. The A2 flag indicates a persistence drop above three percentage points.

The analysis command publishes the final W&B metrics after verifying admission, the completed evaluation and the selected clips. It records each seed's successful online upload, offline fallback or local journal under `final/wandb/stage1-publications/`, keyed by the final results hash. With publication enabled, analysis exits successfully only after verifying all seven receipts. A retry publishes only seeds that lack a valid receipt. Each seed's run includes success, persistence, strict success and behaviour by arm, the selected clips for that seed, and paired differences for both Holm families. The tables include a 95% task-stratified paired-start bootstrap interval within each seed alongside the preregistered seed-t and two-way bootstrap intervals across seeds. The within-seed intervals are descriptive and leave the Holm decisions as reported by the analysis.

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

## Stage 2 comparison

Run from the root of the `phase2-stage2` worktree. Supply a read-only Stage 1 artifact snapshot with these directories.

- Include `pool-100` and `pool-0` through `pool-4`. Each needs `manifest.json`, `collection.json`,
  `collection-manifest.json`, `results.jsonl` and its original `shards/`. Keep the pilot failure videos in `pool-100/videos/`.
- Include `latest.pt` and `training.json` in `rft-0` through `rft-4` and `summary.json` in `practice-0` through `practice-4`.
- Include both `latest.pt` and `training.json` in each of `sft-continue-0`, `sft-continue-1`,
  `sft-continue-2`, `sft-continue-3` and `sft-continue-4`.
- Include the Stage 1 `gate-decisions/` recording with `manifest.json`, `collection.json`, `results.jsonl`,
  `collection-manifest.json` and every `shards/*.npz` file listed in the collection manifest.

The Stage 1 registry must contain `selection.json`, `selection.sha256`, and a `locks/` directory containing
`practice.json`, `pools.json`, `final.json` and `locks.sha256`. The runner uses this worktree's registry by default.
Use `--stage1-registry` for an independent snapshot of those files. Set
`--recap-run`, `--fresh-600` and `--fresh-75` to the original phase-1 source manifests and locks if the
defaults are unavailable. Paths into the live Stage 1 checkout are refused.

```bash
export PY=/absolute/path/to/project/.venv/bin/python
export V1=/absolute/path/to/preregistered/v1.pt
export DEMOS=/absolute/path/to/libero_cache_96
export CAP=210
bash scripts/stage2_run.sh all --max-parallel 3 --max-containers 64 \
  --stage1-run /absolute/path/to/stage1-snapshot/runs/stage1 \
  --recap-run /absolute/path/to/phase1-run \
  --fresh-600 /absolute/path/to/fresh_lock_600.json \
  --fresh-75 /absolute/path/to/fresh-lock-75-unused.json
```

The A9 project ceiling is $210 including Stage 1. It counts only `microvla-*` apps from
2026-12-08 00:00 UTC onward, plus outstanding project reservations. A smaller `CAP` further limits submissions.
Each submission prints its reservation and the projected project total. Large waves reserve against the full
per-container timeout, so projected spend may temporarily exceed the run's expected measured cost. Lower
`--max-containers` if a smaller rollout wave fits under the approved cap. This does not affect start assignment.
W&B uses the same credentials and Modal CPU uploader as Stage 1.

Use `all` in an interactive terminal, or run each phase in order with the same input paths.

1. `preflight` validates prior locks and exclusions, selection, pools, both anchor recipes, practice summaries
   and the gate recording. It seals the Stage 1 inventory in `.stage2-runner/stage1.json` and rechecks it
   on resume, import and final admission. A pinned Modal collector and the submitting host compare edit-noise
   vectors in `preflight/edit-noise/agreement.json`. The launcher and worker images set the CPU environment
   before NumPy or Torch loads. Each worker filters the A9 S3y AVX-512 list against the installed NumPy
   wheel's `__cpu_dispatch__` in a separate interpreter. Check `cpu_inference.env.NPY_DISABLE_CPU_FEATURES`
   on rollout rows and `runtime.env` in the edit-noise vectors. Preflight requires matching environments.
   Collection, evaluation and analysis recheck the agreement. Preflight also runs the Modal CPU power and cost calculation
   and the sealed fixtures in `tests/test_stage2.py`, `tests/test_dsrl.py`, `tests/test_expo.py`,
   `tests/test_ppo_dense_rewards.py`, `tests/test_project_billing.py` and `tests/test_spend.py`. Review the reports in
   `runs/stage2/preflight/` and enter `reviewed`.
2. `locks` verifies the phase-1 and Stage 1 reset exclusions, then seals the new practice, round-2 and final jobs.
3. `smoke` verifies the pilot pool and demos, records the Euler action-gate inputs and evaluates sampler parity.
   It records v1 Flow-SDE and Euler in the pinned Stage 2 environment on the Stage 1 lock's
   `round_one_group_ids`. Check both receipts under `runs/stage2/recordings/` before releasing the pilot.
   - `v1-flow-sde-<seed>/stage1-identity.json` requires exact task, reset, replica, group, noise seed and
     settled pose agreement with the selected Stage 1 Flow-SDE episodes. The per-episode count
     `settled_obs_mismatches` across environments is informational.
   - `v1-euler-<seed>/round1-pairing.json` links the identity receipt and checks both Stage 2 recordings.
     Each replica must satisfy the S3y observation checks below and agree on all common chunk keys. Each recording must also
     match the lock-derived keys through its last decision. Zero-step and round-one fits use these verified
     Stage 2 shards and reference the pairing receipt.

   Each verified reset records `settled_obs_components` before policy preprocessing. The full
   `settled_obs_sha256` still covers prepared inputs for collection and raw inputs for evaluation.
   Cross-worker pairs must match on pose, raw keys, state, wrist image and all other inputs except the
   main camera. Matching `host_cpu.flags_sha256` requires exact agreement throughout. Only a raw
   `observation.images.image` difference across distinct flag sets permits a different full hash or
   first frame. Missing evidence fails validation. Replicas and all arms of a single evaluation start
   still share one shard and must match exactly, including at sampler parity.

   Inspect `cross_host_render_differences` and `cross_host_render_pairs` in the round-one pairing receipt,
   `recordings/round2-pairing-<seed>-<trial-count>.json` and the frozen selection's `repeated_v1`.
   Each entry lists the two sorted flag digests and a count. Round two counts every unordered trial
   pair per replica. Repeated v1 counts one comparison per practice start across the two pilot waves.
   Earlier Stage 2 rows lack component evidence and cannot be reused for these comparisons.

   Smoke exports the six zero-step checkpoints one at a time. Before training, a collector and an L4 worker independently replay
   the three Euler exports on CPU with the same pinned image. They compare exact hashes of all 64 singleton
   decisions, including features, proposals, commands, candidate scores and winners. Inspect both worker
   receipts and `replay.json` under `runs/stage2/cross-worker-replay/`. A mismatch stops smoke.
   After A8 parity, smoke runs each method's first learning rate through its own
   round-2 collection, L4 fit and 200-start paired practice gate. Review `practice-smoke/summary.json`,
   `zero-parity/summary.json`, the six trial directories under `fits/` and their `training.json` and
   `operation.json` receipts. Review `zero-timings.json` for measured L4 time against the 120-second allowance,
   including the replay, demo and reload breakdown. Each zero-step phase boundary is committed to the fit
   journal within the allowance. On a lost worker return, inspect `round-0/zero-interruption.json` for the
   last acknowledged phase and completed durations. Recovery needs at least one journal commit.
   Partial timings cannot release a batch. Pilot batching requires the complete reviewed L4 measurements.
   Each fit includes `journal_seconds` and `journal_commits` in its metrics. The worker clock includes
   that time. `smoke-resources.json` gives sampled aggregate runner process-tree RSS,
   minimum free space on the run and temporary filesystems, bytes retained per collection and the disk
   projection for the remaining collections. Enter `reviewed` to release the rest of the pilot.
4. `pilot` runs the twelve remaining trials and pairs them with v1 on the same practice lock.
5. `freeze` checks the 200 paired v1 outcomes for equal totals and seals all 18 trials, the paired v1 table,
   independent winners and analysis rates. Both PPO variants run 1e-6 first, then 3e-7 and 3e-6. For analysis,
   both use the learning rate with the most sparse PPO successes on seed 100, breaking ties toward the smaller rate.
   Report any different dense winner alongside this common-rate comparison. W&B receives the full grid.
6. `seeds` repeats both round-one recordings and checks for each seed 0–4. It imports the RFT and
   SFT-continue anchors and trains `recap-dense (failed pre-registered gates)` on the original Stage 1 pools
   through the Stage 1 trainer at 1e-4 in `runs/stage2/recap-dense/` and records v1, good and bad deployment
   results on the Stage 1 seed practice starts. Seed 0 completes its fit and practice first. The runner verifies
   `recap-dense/smoke.json` before releasing the other seeds and reuses the seed-0 deployment.
   Then it runs the online recipes and evaluates all ten arms
   per seed on 100 Stage 2 practice starts. `--max-parallel` bounds concurrent seed workflows.
7. `admission` rechecks exact-budget receipts, anchors, practice and frozen selection for all 46 final arms.
   It runs those checkpoints together on the first locked Stage 2 practice start using the final worker
   configuration, strict scoring and audit recording for every arm. The sealed receipt in
   `runs/stage2/evaluation-smoke/summary.json` records completion, worker peak RSS in KiB, elapsed seconds
   and estimated compute cost from worker time. The check requires complete pairing, intact audit clips
   and execution within the worker memory and time limits. The smoke appends the first arm, restores the
   remaining rows from the sealed worker return and verifies the published audit sample. It checks the full
   hold trace for each success and reports the number of holds. Success rates do not affect this check.
   The same worker also runs a deterministic synthetic hold through the strict scorer and video encoder.
   It checks that finger contact prevents strict success. The separate `strict-diagnostic/audit-videos/`
   sample must contain the published diagnostic clip even when no policy succeeds. The synthetic inputs
   contribute no scientific starts or outcomes. Final evaluation requires the same passing receipt, source,
   checkpoints and verified recordings.
8. `final` evaluates all 46 arms on each of 800 locked starts using one 12 GiB Modal CPU worker per start.
   It verifies pairing across all arms and publishes the 36,800 results, void counts and preselected video
   audit under `runs/stage2/final/`. Completed-phase verification and analysis independently check the
   single-touch returns against the commits and `returns_sha256`. Damaged returns block analysis without replay.
9. `analysis` writes `runs/stage2/analysis/analysis.json` and publishes the six-contrast Holm family including
   PPO-dense − PPO, descriptive comparisons for the offline anchors, `recap-dense (failed pre-registered gates)`,
   Euler learners and online methods versus SFT, and A2 metrics to W&B.
   The `fit_appendix` records `worker_entries` for every Stage 2 zero-step export, pilot round, analysis
   round and flagged dense fit. It counts redelivered fits and total redeliveries separately.

GRPO, PPO and PPO-dense share one fresh 800-episode v1 Flow-SDE recording per seed across all rates.
This recording and PPO-dense's own round-two collection record pre-action geometry.
Each round's `training.json` for PPO-dense includes the pinned Φ digest, increments by
task and decision, terminal decrements, held-out MSE against the training-fold mean and advantage dispersion.
Only the training targets and rewards use geometry. Both variants deploy ordinary Euler EMA actors.
Practice and final score raw LIBERO success and record A2 strict success separately.

The laptop keeps compressed rollout shards, recoverable group receipts and canonical evidence. Online
fit clients mount the selected shards directly. Demo admission reproduces and verifies the frozen Stage 1 pack
digest. Online L4 workers build and verify the same pack from mounted cache files and remove it after unpacking.
The shared v1 Euler recording pools features during the action prefix pass. Each Euler fit reports
`fit_feature_rows` for CPU and CUDA extractions within its worker clock. The raw and EMA `actor_delta`
for each EXPO variant uses fixed v1 features, base prefixes and edit draws. `parent_delta` measures the
full deployed action change from the round's starting policy.
`recap-dense (failed pre-registered gates)` uses the Stage 1 packer and trainer with temporary packs and Stage 2 output paths.

If a phase fails, wait for its active jobs to drain, then inspect `runs/stage2/failure.json`, its cited source
receipt and `runs/stage2/logs/`. A source change such as A9 S3s requires a fresh preflight. Preserve the
previous run and its receipts separately. For a recoverable problem with unchanged source, archive the failure record under the
same run directory and rerun that phase with the same input paths. You can lower concurrency or increase
a smaller `CAP` up to the $210 ceiling. The runner reuses only hash-verified receipts and resumes incomplete
final bundles under their original admission. Each final start has a submission under `final/start-attempts/`.
The host stores its clips and seals all arm rows and video digests under `returned/` before appending rows.
Resume only fills missing rows from that return. Duplicate or conflicting outcomes and submissions without
a sealed return block further work pending reconciliation. Never resubmit an ambiguous start.
Both rounds commit returned four-episode groups from
durable receipts that bind the four shard hashes. A wave refused by the final stop check is archived under
`group-attempts/unsent/` and can be submitted on resume. Fits refused before the SDK call archive
`started.json` under the fit's `unsent/` directory. Submitted groups with no return evidence block admission.
An unreconciled fit or collection retains its spend reservation.

Stage 2 L4 fits allow up to three deliveries of the same Modal call, including the first. The host submits
once with application retries disabled. Only platform redelivery can claim another entry. A returned gate
failure ends the fit. Each delivery starts a fresh worker clock and temporary workspace with the same
starting checkpoint, seeds, hyperparameters and data order. GPU operations can still produce different
results. Only the single returned delivery can supply a checkpoint. Its online journal must match the
entry number, digest, updates and phase boundaries in that return, even if an earlier journal looks complete.

The spend guard reserves three full timeouts plus the usual margin before submission. The fit receipt's
`charged_seconds` includes one full timeout per lost delivery plus the returning worker's measured time.
This is a conservative estimate pending project billing. Only the returning time counts against the round's
compute cap. The online receipt stores `worker_entries` in `metrics`. The flagged
`recap-dense (failed pre-registered gates)` receipt stores it at the top level.

W&B payloads are saved independently of upload status. With W&B credentials available to the local SDK, run
`bash scripts/stage2_run.sh telemetry` to upload offline or journaled payloads and any available update events
from interrupted online fits under their existing run IDs. Workers commit each update to
`<fit-id>/entry-<number>.json` on the `microvla-stage2-fit-journals` Modal Volume. Without a training receipt,
only diagnostic telemetry can use the highest numbered committed journal. Its `journal_entry` identifies
the last delivery with durable evidence. Recovery warns when only a prefix is available and reports
missing or invalid journals as errors. This command can run while a Stage 2 failure record
is present. It submits no training or evaluation jobs.

```bash
mv runs/stage2/failure.json "runs/stage2/failure-$(date -u +%Y%m%dT%H%M%SZ).json"
bash scripts/stage2_run.sh <failed-phase> --max-parallel 3 --max-containers 64 <same-input-flags>
```
