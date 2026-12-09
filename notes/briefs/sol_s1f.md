# Sol S1f: close Astra's pre-spend audit (notes/briefs/astra_s1e_review.md items 1, 3, 4, 5)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Each fix needs a test that fails without it.
1. **Validate `proposal[:m]`** (the training target): it must be finite and correctly shaped, checked before the
   receipt is created. Add a corruption case that changes only `proposal`.
2. **Enforce the PLAN before practice spend:** the per-seed practice evaluation refuses, before submitting anything
   to Modal, any starts-per-task value other than the PLAN value. Read it from one constant/config that PLAN
   documents; the default is 20, and the pilot and sampler gates are always 200. Update the test that currently
   expects 100 submissions.
3. **Stop on a failed per-seed gate:** right after each seed's practice evaluation, check the complete arm summary
   (collapse for every method, RECAP good > bad, completeness). Write the failure evidence and exit non-zero. The
   documented loop (docs/usage.md) must stop there: use `set -e`, or have the next step refuse while a failure
   record exists. Nothing collects or fits the next seed after a failure.
4. **Bind locks, the final run and the analysis:**
   - pin all lock digests (practice, final, pools) in a `locks.sha256` written at lock creation and recorded at
     freeze;
   - lock verification checks the final size against the PLAN value (60 per task), not against the lock itself;
   - only one final run is allowed (a fixed output path under runs/stage1/final with a run-id marker). Resume of that
     same run is allowed; a second `--out` is refused;
   - the analysis checks every result row's checkpoint sha256 against the admitted arm mapping (method, seed →
     checkpoint hash) that was recorded at admission. A label swap is refused. Test: swap two seed labels and
     expect refusal.
Report changes, tests, commands. Run nothing.
