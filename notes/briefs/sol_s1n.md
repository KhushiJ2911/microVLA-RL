# Sol S1n: Astra S1l+S1m review (4 MUST-FIX)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read notes/briefs/astra_s1lm_review.md (file:line
refs). Each fix needs a test that fails without it and that exercises the real code path (no masked substitutions).
1. **wandb must not change training.**
   - The held-out critic metrics are computed identically whether wandb is on or off: always computed, or
     computed only at the end. Choose the option that keeps the critic budget pinned, and count that pass inside
     the cap in both modes.
   - Variable timing and billing (gpu_seconds, cost) move out of the hashed `training.json` into a separate
     non-admission receipt. The GPU cap check still uses them.
   - Test the actual launcher evidence path: logging on vs off gives byte-identical `training.json` and checkpoint.
2. **Final admission and practice require complete gate evidence:**
   - zero-update parity true;
   - a finite movement measurement;
   - for every trained RECAP deployment (all three variants, common and tuned), a finite good–bad delta ≥ 0.01
     and `label_flip_passed` true.

   An aggregate `passed` flag alone is rejected. Update the 36/50-arm fixtures to carry full evidence.
3. **Before submitting each practice evaluation,** apply the same lineage checks as final admission across all
   arms of that seed:
   - an identical pool digest;
   - demo digest and gate-decision digest equal to the pilot's;
   - v1 hash.

   A mismatch means zero submissions.
4. **Fix the telemetry test** to use the same pool-lock lookup as `scripts/collect_pool.py:42`.

Also rename the arm label for humans: in docs and reports, `recap-placebo` is described as "RECAP + time-only
progress (control)". The variant ID can stay. Report changes and tests. Run nothing.
