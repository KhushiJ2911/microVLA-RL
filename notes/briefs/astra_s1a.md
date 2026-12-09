# Astra: review Sol S1a diff (read-only, run NOTHING)

Reviewer/red team per notes/phase2_spec.md. Read only; do not execute anything. Repo-relative paths, file:line,
MUST-FIX or NOTE, <= 700 words. Tests are running on Modal; Claude reports them separately.

Brief that Sol implemented: notes/briefs/sol_s1a_recap_sft.md. Sol's report: notes/briefs/sol_s1a_report.md.
Review `git diff` (working tree) against the spec's "RECAP fix: specification" (8 items), PLAN §1.3-1.4, and your
earlier findings (notes/briefs/astra_p0b_plan_review.md §A concurrent billing).

Check especially:
1. Spend: group reconciliation of overlapping jobs. Is there any double count, or any projection below actual, in
   every ordering? Are the tests real (asserting the invariants), not tautological?
2. RECAP:
   - the label is added to the time_condition output in BOTH forward and cached_velocity;
   - the prefix cache is label-independent;
   - zero-init parity is exact;
   - dropout uses the training RNG;
   - param groups;
   - the EMA copy happens after every EMA update, and the export path (slim_weights merges EMA over model) keeps
     label_embed correct;
   - CFG with β = 1 is exactly the good label, and β is recorded in the spec string;
   - the legacy loader.
3. Matched budgets: are sft-continue / rft / recap identical except data selection and the RECAP-only knobs? Is
   the batch composition 64 demos vs 16+48? Does the GPU-second cap include critic/features? Do the pool and demo
   hashes get recorded?
4. Gates: zero-update is checked before step 1 for every mode; the move/flip metrics are computed on the
   **deployed** (EMA) weights with the deployed β; with the shared noise.
5. Anything that would silently change v1 behaviour for other modes or methods (core/policies.py, rollout,
   evaluate).
6. Also answer this design question: if the Stage 1 v1 pool is collected with the Flow-SDE sampler (so 800 of its
   episodes can be round 1 for GRPO/PPO in Stage 2), is that valid (a) as RFT/RECAP training data and (b) as DSRL's
   round 1, given DSRL's policy is over the initial noise (methods/dsrl.py)? What exactly would need recording?
End with a verdict: PASS or MUST-FIX list.
