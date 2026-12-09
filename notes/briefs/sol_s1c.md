# Sol S1c: fix Astra's S1a MUST-FIXes, then build S1b (locks, pools, many-arm eval, analysis)

Repo: this directory, branch phase2-comparison. **Run NOTHING locally** (no python, pytest, compileall, imports).
Read and edit only. Claude runs the tests on Modal and commits. Repo-relative paths in your report.

## Part A: MUST-FIXes from notes/briefs/astra_s1a_review.md (read it; file:line refs are there)
1. **Failed gates must not publish a checkpoint.**
   - A failed zero-update gate or flip gate writes a failure receipt (training.json with `gates.passed=false` and the
     reason) and **no latest.pt**.
   - The launcher exits non-zero.
   - Qualifying runs **require** `--gate-decisions` pointing to the locked practice decisions, verified by its
     manifest sha256 against the stage locks.
   - There is no silent fallback to training-pool decisions. A smoke mode may exist only behind an explicit
     `--smoke-gates` flag, and its receipt is marked non-qualifying.
2. **Bind the pool to its seed and to v1.**
   - The pool manifest must be the locked one for that seed: its seed, its sha256 and its job list must match
     `pools.json`.
   - Every rollout row's behaviour checkpoint digest must equal the **pre-registered v1 sha256**
     (dc4a45c6585a0054e0938edd52fd440a277503e164ad6aaa64a587f315e14be0, PLAN §header), not just the caller's
     `--base`.
   - The `--base` digest must equal it too.
   - Reject list manifests, a missing seed, or any mismatch.
3. **Canonicalise the policy spec** (β included) before the cache lookup and the persisted identity in
   `infra/modal_app.py: collect_modal`, as the rollout and evaluate CLIs already do.
Add a test for each fix.

## Part B: S1b (brief notes/briefs/sol_s1b_protocol_analysis.md; implement it in full), plus:
- **Pool sampler flag** `--sampler euler|flow-sde` (default per PLAN amendment; leave the default as `euler` for now).
  With flow-sde, record everything Astra listed in the S1a review "Flow-SDE reuse" note:
  - observations, normalised proposals, executed counts and actions, rewards and dones;
  - sampler settings and the checkpoint hash;
  - task, reset, group and replica IDs; settled hashes; chunk seeds;
  - `x, y, mu_old, s2, t_index, logp_old`.
  The RFT/RECAP pool reader must accept both samplers.
- `pools.json` preselects, per seed, the 200 intact four-replica groups (20 per task) that would form round 1 of
  any online method. The choice is fixed by the lock RNG, before any outcome is seen, and recorded in the lock.
- The many-arm evaluation must support **25 arms** per start in one container: v1 + 3 methods × 8 seeds. Check
  the container timeout: 25 episodes × up to ~70 s each. If that's risky, split arms across containers **only**
  with a proven identical settled state and noise (hash-checked), or raise the timeout. Say which you did.
- Seeds: pilot 100 plus 0..7 (PLAN §1.2).

## Done means
Code and tests for A and B. Report: files, new commands (lock creation, pool collection, practice and final
evaluation, analysis), tests added, and anything you could not make exact. Run nothing.
