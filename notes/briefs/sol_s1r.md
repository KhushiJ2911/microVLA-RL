# Sol S1r: Astra S1q re-check (4 MUST-FIX)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read notes/briefs/astra_s1q_review.md. Each fix
needs a test on the real code path that fails without it.
1. **A failed action gate:** write `failure.json` (or signal the runner) **before** any telemetry. That run's
   telemetry uses the local/offline fallback only, with no network upload that could hold the runner open.
2. **Check `failure.json` again immediately before** every GPU fit call and every rollout wave submission (after
   cold setup). Test: a marker created during setup → zero submissions.
3. **W&B identity:** a deterministic run ID from (results digest, seed) with resume=allow, so a retry continues the
   same run. `final.done` is written only after all 7 seed receipts verify. A publication error leaves the step
   incomplete, never done.
4. **Preflight v1:** the parity test verifies the supplied checkpoint's sha256 equals `V1_SHA256` before labelling
   it v1. The certificate's source hash includes the mounted reference `train.py` (and any other mounted
   reference source).
Report changes and tests. Run nothing.
