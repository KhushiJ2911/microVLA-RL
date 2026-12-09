# Sol S1a: fixed RECAP, SFT-continue, and the method gates (Stage 1)

Repo: this directory, branch phase2-comparison. **Run NOTHING locally** (no python, pytest, compileall, imports).
Read and edit only. Claude runs the tests on Modal (`python -m infra.modal_tests`). Claude commits.
Read first: notes/phase2_spec.md (the "RECAP fix: specification" section is binding),
experiments/05_comparison/PLAN.md (draft; budgets in §1.3, gates in §1.4), methods/recap.py,
methods/recap_policy.py, scripts/posttrain.py, infra/modal_posttrain.py, core/policies.py, and microVLA's
../Mujuco/train.py (MicroVLA.time_condition, forward, cached_velocity, update_ema). Use repo-relative paths in
your report.

## 0. Spend guard: concurrent double count (Astra MUST-FIX, notes/briefs/astra_p0b_plan_review.md §A)
Your billed_while_running change fixes isolated jobs but not overlapping ones. Example: A and B each reserve $5;
B's $5 is billed first and credited FIFO to A; A finishes at $1 and drops $4 of excess credit; B finishes at $5 and
records another $5. The projection ends up $10 above baseline for $6 of work. Reconcile overlapping jobs **as a
group**: pool the billing credited to in-flight reservations, carry any excess credit through shrinkage and late
completion, and compute the unbilled remainder as max(0, Σ measured receipts in the group − Σ billing credited to the
group). Add tests for this exact ordering, for a billing increment between a release and a late receipt, and assert
the invariants: never double-count, never project below actual. Also, from the Astra notes: modal_tests prints
the skip count and reasons alongside the exit code.

## 1. RECAP fix (spec items 1-8, exactly)
- `label_embed`: nn.Embedding(3, expert_width), rows 0 bad, 1 good, 2 null, **zero-initialised**, added to the output
  of `time_condition(t)` (so it feeds every expert layer's adaptive norm and the final norm). Do it with a model
  subclass or a wrapper in methods/recap_policy.py, the same pattern as today's RecapModel, without editing microVLA.
  The labels go to both `forward` (training) and `cached_velocity` (inference). The prefix cache must not depend on
  the label.
- Label dropout p (flag `--label-dropout`, default 0.2): during training, replace the label with null at rate p
  using the training RNG. Demos are labelled good before dropout.
- Its own param group: label_embed lr from a flag `--label-lr` (default 1e-3). The other params use the normal lr.
- Kept out of the EMA: after every EMA update, copy the raw label_embed into the EMA weights.
- CFG at inference: v = v_null + β (v_good − v_null). β comes from the policy spec, e.g. `recap:PATH@beta=1.0`
  (default 1). The spec string must record β. β = 1 must give **exactly** the good-label output: special-case it to a
  single pass. Otherwise use two expert passes on the shared prefix cache.
- Legacy: experiment-04 checkpoints (`label_offset` on the first instruction token) still load, as a variant
  `recap-legacy:PATH` that keeps today's behaviour.
- Flip gate: report the mean |action(good) − action(bad)| over the first executed actions (same as today's
  label_flip), on 64 fixed decisions with shared noise, in normalised action units. Record it in training.json.
- The critic, advantage and threshold are unchanged (3-decision bootstrap, per-task 70th percentile, demos good,
  cross-fit by start), except that the pool now comes from a **stage-1 pool directory** (one seed's 1,600 v1
  episodes; see 3) instead of phase-1's four sub-pools. Keep read_pool working for phase-1 runs.
- Tests (CPU, tiny random config, no checkpoint or simulator needed):
  - at initialisation, the output is bit-identical to the base MicroVLA (forward and cached path, all three labels);
  - dropout gives null at the expected rate (binomial check with a fixed seed);
  - param groups: label_embed is in its own group at label_lr, and every other trainable param is at lr;
  - after an EMA update, the EMA label_embed equals the raw one;
  - CFG with β = 1 equals the good-label output exactly; β = 0 equals null;
  - the legacy checkpoint layout loads (synthesise a tiny state dict with label_offset).

## 2. SFT-continue (control)
`--mode demo` already trains on demos only. Make it a first-class offline arm in infra/modal_posttrain.py with
**exactly** the same budget as RFT and RECAP (PLAN §1.3: 400 steps, batch 64, freeze vision+prefix, EMA .999, same lr
grid, same demo set), with demo fraction 1 by definition. Name it `sft-continue` in outputs. Add a test that the
offline settings for sft-continue, rft and recap are identical apart from data selection and the RECAP-only knobs.

## 3. Stage-1 offline training entry point
infra/modal_posttrain.py: `--pool DIR` (a stage-1 pool: recorded v1 episodes for one seed) as an alternative to
`--recap-run`. RFT uses the successful episodes, RECAP uses all of them. `--seed` drives the training RNG.
training.json records:
- the pool sha256 and episode count, the demo set id and count,
- every budget field (steps, batch, lr, label_lr, dropout, EMA, freeze),
- the GPU-seconds,
- the gate metrics from 4.

## 4. Gates (PLAN §1.4), computed inside the training job (no extra containers)
- **zero-update:** for every mode, also run 0 steps and check that the actions on 64 fixed decisions (shared noise)
  are bit-identical to v1. Record true/false. This needs no extra GPU time if it's done before step 1.
- **"does it move":** the mean |action − v1 action| on the same 64 decisions after training, for every mode.
- RECAP: the flip gate from 1, and also the mean |action(good) − action(null)|.
Store all of these under `gates` in training.json.

## Done means
Code and tests written. Report: the files changed, the new flags, the tests added, the exact Modal test command, and
anything you could not make exact. Remember: run nothing.
