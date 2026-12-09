# Sol S1b: stage-1 start sets, pool collection, many-arm final evaluation, pre-registered analysis

Repo: this directory, branch phase2-comparison. **Run NOTHING locally.** Read and edit only. Claude runs the tests
on Modal. Read notes/phase2_spec.md, experiments/05_comparison/PLAN.md (§1, §3; the "Amendments" section
overrides the draft), core/protocols.py, core/evaluate.py, scripts/rl_loop.py, infra/modal_app.py. Repo-relative
paths in the report.

## 1. Start sets (core/protocols.py, new `stage` protocols)
- `python -m core.protocols stage-lock --stage 1 --out experiments/05_comparison/stage1/locks/` writes, from fixed
  documented RNG seeds:
  - `practice.json`: 20 random starts per task (200);
  - `final.json`: N_FINAL per task, a flag, with a default from PLAN;
  - `pools.json`: for each seed in {100 (pilot), 0..7}, 40 starts per task × 4 replicas (1,600 episodes), each with
    its collection noise seed.
- All sets are mutually disjoint and exclude every phase-1 start: bench 0-49, phase-1 dev, the fresh-600 and
  fresh-75 locks, and the phase-1 training resets. Use the same exclusion sources as fresh_test_lock. If a source
  file is missing, fail; never silently shrink the exclusion list.
- Each file records its generator seed, its parameters, its exclusion-list hash and its own sha256. A `verify`
  subcommand recomputes and checks them.
- `final.json` must be producible **without** anyone viewing its contents. Print only counts and the sha256.

## 2. Pool collection (one seed per call)
`python -m scripts.collect_pool --seed S --locks DIR --base tiny:V1 --out runs/stage1/pool-S --spend-cap X`
collects that seed's 1,600 v1 episodes on Modal: Euler sampler, the jobs from pools.json, recorded shards as the
offline methods expect. Reuse the existing rollout machinery (rl_loop/modal_app collection). It must resume, and
it writes a manifest with the shard sha256s and the success counts per task.

## 3. Many-arm evaluation
`python -m core.evaluate --protocol stage --lock FILE --policy ARM...`
- Supports at least 25 arms co-located per start (v1 + 3 methods × 8 seeds) in one container (v1 once, plus method × seed checkpoints).
- Every arm of a start gets the same per-decision noise.
- The settled-state hash and the first-frame image hash are compared across arms. A mismatch voids that start for
  every arm and is counted.
- The arm spec includes the RECAP β.
- Output: results.jsonl rows (arm, task, start, success, hashes) plus summary.json.
- The practice protocol uses the same code with practice.json.
- Confirm the per-container time stays well under the Modal timeout, or shard arms across containers *only* if all
  arms of a start stay together.

## 4. Pre-registered analysis (experiments/05_comparison/analysis.py)
Implements PLAN §1.6 exactly, reading results.jsonl:
- per seed, the task-stratified difference d_s for each comparison in the family; d̄; the paired t 95% CI
  (df = S − 1); the two-sided t-test;
- Holm across the family; within-seed exact McNemar; τ̂;
- the win / no-difference / equivalence(±4) verdict per comparison.
Tests on synthetic data with known answers: hand-computed d_s, t, CI and Holm ordering; a mismatch-voided start is
excluded from every arm; ties.

## Done means
Code and tests written; report files, commands and anything uncertain. Run nothing.
