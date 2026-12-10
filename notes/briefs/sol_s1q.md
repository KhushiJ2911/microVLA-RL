# Sol S1q: Astra S1p runner review (5 MUST-FIX), with a graceful-stop redesign

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read notes/briefs/astra_s1p_review.md.
1+2. **Replace kill-on-failure with a graceful stop.**
   - On the first failure, write `failure.json` immediately. No step starts once it exists: check right before each
     paid submission.
   - Steps already running are **not** killed. They finish, publish their checkpoint and receipt normally, and keep
     their spend-guard reservations until normal completion or reconciliation.
   - The runner waits for them, then exits non-zero.
   - Remove all SIGKILL / app-stop logic, and the code paths that release a reservation because of it.
   - Tests:
     - a failure while siblings run → no new submissions, siblings complete and publish, exit non-zero;
     - rerun is blocked while `failure.json` exists.
3. **Power job:** reserve with the spend guard before entering any Modal app context (no `modal run` before the
   reservation). Use the same pattern as the other launchers.
4. **W&B publication** is checked per seed run. An interrupted analysis upload resumes the missing seeds only.
5. **Preflight certifies explicit passes:** the drawer simulator test and the v1 parity test must appear as
   PASSED (not skipped) in the pytest result, bound to the tested source tree hash. Otherwise stop.
Report changes and tests. Run nothing.
