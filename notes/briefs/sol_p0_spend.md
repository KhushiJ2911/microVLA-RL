# Sol P0-spend: stop the spend guard double-counting (Phase 0, item 1)

Repo: this directory, branch phase2-comparison. You cannot write git metadata; Claude commits. Use repo-relative
paths in your report. Read notes/phase2_spec.md item 1 and notes/briefs/astra_p0_review.md (first two bullets).

## Problem (found by Astra, reproduced)
`infra/spend.py: check` credits a billing increase only against *completed* receipts, but then moves the billing
baseline (`state["compute"] = actual`) even while reservations are still in flight. If Modal bills part or all of a
running job before it completes, that billed amount enters `actual`. When the job completes, its receipt is added on
top, so the same dollars are counted twice until the receipt expires (2 h). Example: $11 metered, a $6 job billed
before completion, then a $7.50 receipt → projected $18.50 instead of ~$12.50.

Spec item 1 also says finished receipts must shrink to the **measured** cost. The code uses measured × 1.25
(`RECEIPT_MARGIN`).

## What to do
1. Make billing that arrives while a reservation is in flight count against that reservation, so it isn't counted
   again at completion. A simple rule that is conservative but never double-counts:
   - each check applies the billing increase (delta) to completed receipts first, oldest first (as now);
   - whatever delta is left is then applied to in-flight reservations, oldest first. Each in-flight entry records
     `billed_while_running` and its remaining reservation shrinks by the same amount (never below 0);
   - at completion, the receipt becomes `max(0, measured − billed_while_running)`.
   If you see a cleaner rule with the same guarantees, use it and explain why. With several concurrent sessions the
   attribution is ambiguous. That's acceptable as long as the total projected spend never counts the same billed
   dollar twice and never goes below actual billing.
2. Set `RECEIPT_MARGIN` to 1 (spec: shrink to the measured cost). Keep the 2 h expiry. Note in a code comment that
   container-measured cost can be below billed cost (image builds, startup); billing catches up through `actual`.
3. Tests in tests/test_spend.py (fast, mocked billing, temp ledger):
   - the double-count ordering above: billed before completion → the projection equals actual plus the remaining
     reservations, with no double count;
   - a job that completes without calling `receipt` keeps its estimate until expiry (document the current
     behaviour);
   - a measured cost above the estimate increases the receipt (audited as "increased");
   - concurrent reservations: two in flight and billing arrives → no projected dollar counted twice, and the
     projection is never below actual;
   - all existing spend tests still pass (update an assertion only where the 1.25 → 1 change requires it, and say
     which ones).
4. Ledger compatibility: the live ledger (~/.local/state/microvla-rl/modal-spend.json, shared with another session)
   has entries without `billed_while_running`. Treat missing as 0. **Do not read or write the live ledger.** Tests use
   MICROVLA_SPEND_LEDGER in a temp dir.

## Done means
Only infra/spend.py and tests/test_spend.py change. Full suite green:
`env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MICROVLA_ROOT=../Mujuco python -m pytest -q`
with `../Mujuco/.venv/bin` first on PATH (it was 101 passed, 7 skipped). Write a short report: the rule, the tests
added, and any assertion changed.
