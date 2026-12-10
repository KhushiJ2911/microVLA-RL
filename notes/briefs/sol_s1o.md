# Sol S1o: Astra S1n re-check (3 MUST-FIX)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read notes/briefs/astra_s1n_review.md. Each fix
needs a test on the real code path that fails without it.
1. **Pilot preflight:** before submitting the pilot practice evaluation, compare pool, demo and gate-recording
   digests across **all** pilot arms. A mismatch means zero worker calls (test).
2. **Action-gate evidence** must carry the registered decision count (64) and noise seed. Practice and final
   admission reject any other count or seed. Update the fixtures.
3. **Final admission:** exactly one practice-summary digest per seed. Every final checkpoint and training receipt
   for that seed must match that summary. Mixing passing runs is refused (test with two passing runs that have
   different checkpoints).

Report changes and tests. Run nothing.
