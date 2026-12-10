# Sol S1l: implement PLAN amendments A3, A4 and A5 (Stage 1: 7 seeds, lean evaluation, RECAP dense/placebo)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read experiments/05_comparison/PLAN.md amendments
A3–A5 (they are authoritative) and notes/briefs/astra_a3a4_review.md. Each requirement needs a test that fails without it.

1. **A3:** analysis seeds 0..6; `FINAL_PER_TASK` = 40; 10 practice starts per task for the analysis seeds
   (PLAN now has the marker at its last entry), with 200 for the pilot and sampler parity. Regenerate the
   fixtures and hashes. Regression test: 100 analysis practice starts vs 200 pilot/parity.
2. **Collection logging (before each decision's actions):** eef position; goal-bowl (`akita_black_bowl_1`) and
   `plate_1` pose; the left/right fingerpad ↔ goal-bowl contact flags (from the collision geoms); the settled
   initial z of the bowl and the plate. Store these in the pool shards. They are covered by receipts and
   validated finite. They must not change the actions, hashes or pairing (test).
3. **Φ module** (`methods/progress.py`), exactly per A4/A5:
   - stateless hover rule;
   - z_target;
   - release fallback;
   - version hash in receipts.

   Unit tests:
   - Φ is monotone on a synthetic pick-place trace;
   - wrong bowl → no grasp;
   - one pad → no grasp;
   - drawer wall → no grasp;
   - drawer-start z_target clearance;
   - lowering within 0.03 m keeps hover;
   - Φ ≤ 0.7.

   Make sure the LIBERO geom and body names exist; check them in the env code, and if unsure, add a Modal-run test
   that loads one env and asserts the names.
4. **RECAP variants** `recap` (Φ ≡ 0), `recap-dense` and `recap-placebo`:
   - All use the shared affine soft-target BCE: q = (success − Φ(s_t) + 0.7)/1.7.
   - Decode V' = 1.7q − 0.7, then pass V' + Φ to the existing `advantage_labels`.
   - The placebo uses a per-fold task × elapsed-decision mean table (start-grouped folds, training episodes only).
     The same table is used for targets and held-out labels.
   - Report the Φ/Φ_p distributions (bin counts, start values, increments including terminal jumps) in
     training.json.
   - Binary-outcome diagnostics are unchanged.
5. **Pipeline:**
   - variant IDs through posttrain, receipts, selection (a 3-lr sweep per variant), gates, practice validation
     (now 7 arms per seed: v1, SFT, RFT, recap, recap-dense, recap-placebo, plus the RECAP bad-label checks);
   - common-lr rule: the primary arms use the sparse arm's lr; tuned-recipe arms only if a variant selects a
     different lr; tuned arms are descriptive;
   - final admission for 1 + 7 × 5 = 36 primary arms (raise the cap; up to 50 with tuned arms);
   - analysis with Holm families main (5) and D (D1 dense − recap, D2 dense − placebo).
6. **Strict success** (descriptive, all arms) at the end of the 10-step hold, per A5. Add it to the analysis stats.
7. **Power and cost:**
   - Add `experiments/05_comparison/power.py`, which computes the A5 power table (noncentral t, df = 6, N = 400,
     per-seed SD scenarios 2/3/4/5, Holm .010/.025) and the Stage 1 cost estimate from the PLAN rates.
   - Add a Modal entry point that runs it on CPU (cheap) and writes the output.
   - Do not run it.
8. Update docs/usage.md (the Stage 1 commands, the pre-flight checks: Φ on demos, top-Φ failure videos).

Report the changes, tests and commands. Run nothing.
