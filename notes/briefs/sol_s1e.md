# Sol S1e: close Astra's remaining MUST-FIXes (notes/briefs/astra_s1d_review.md)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Each fix needs a test that fails without it.
1. **Shard validation before sealing** (item 3):
   - the executed action prefixes are finite;
   - each decision's recorded `s2` equals the variance implied by its `t_index` and the locked SDE scale
     (σ_t² = 0.09·t/(1−t), s² = h·σ_t² with the locked h). Use the exact formula from core/policies.py; don't
     re-derive it;
   - `mu_old` and `logp_old` are finite;
   - on receipt reuse, the recorded device and worker configuration match the CPU protocol. An existing receipt
     must not bypass these checks.
2. **Pinned critic budget** (item 4): RECAP `--value-steps` (and any other critic knob: folds, critic lr, feature
   precision) is pinned to the PLAN default, recorded in the receipt, and checked at final admission. Fix the
   synthetic valid receipt so that it includes the critic fields, and add a negative test with different value
   steps.
3. **One authoritative selection.** Remove the `--selection` override from the qualifying paths (freeze, qualifying
   training, final evaluation). The selection lives at exactly experiments/05_comparison/stage1/selection.json.
   Its sha256 is recorded in experiments/05_comparison/stage1/selection.sha256 at freeze time, and every qualifying
   path checks both. A test shows that a second freeze is refused.
4. **Practice-gate cost knob:** add `--practice-starts-per-task` to the per-seed practice-gate evaluation (default
   20 = the full 200-start practice lock; allow 10 = the first 10 per task by lock order, a deterministic
   subset). The pilot always uses the full 200. Record the value in the evidence, and have admission accept the
   value written in PLAN (Claude sets it in an amendment).
Report: changes, tests, commands. Run nothing.
