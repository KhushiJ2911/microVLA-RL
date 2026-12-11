**Two must-fix spend defects remain in `a773519`.**

### P0 — Migration discards an existing project billing high-water mark

`infra/spend.py:244–283,378–380`

The legacy implementation at `f45ecac:infra/spend.py:333–343` explicitly distinguishes project-scoped billing from workspace billing. The migration ignores `compute` even when `billing_scope` identifies the same project and start date.

A lower first billing report can therefore reopen previously consumed capacity.

**Fix:** Preserve the higher verified project-scoped total during migration. Add a restart regression covering a lower initial report, while retaining the existing workspace-isolation test.

### P1 — Closed legacy groups can silently lose outstanding charges

`infra/spend.py:244–282`

The legacy writer (`f45ecac:infra/spend.py:309–323,447–450`) closes groups using their net balance after billing credits. When the charge equals the estimate, it records no adjustment event.

The migration cannot reconstruct that original reservation from the reduced balance. This behavior is demonstrated by `f45ecac:tests/test_spend.py:214–228`.

**Fix:** Refuse ambiguous recent closed groups until reconciled, or require independently verified carryover amounts. Add a delayed-billing migration test using that legacy fixture’s actual ledger shape.

The remaining must-fix and P2 items have meaningful regression coverage under static inspection, including completed-final-return corruption. No other blocking regression identified.

Read-only review completed. No project code, tests, simulator or Modal jobs executed. Runtime feasibility remains unverified.

VERDICT: MUST-FIX