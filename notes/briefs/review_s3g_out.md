## Ranked must-fix findings

**1. Critical — Billing reconciliation can undercount current-hour spend.**  
`infra/spend.py:141–168,343–382`

The parser discards app and hour identity after summing costs. Reconciliation then credits any billing increase against outstanding receipts and running reservations, including work that the hourly report cannot yet contain.

For example, with a hypothetical $200 baseline, a $4 current-hour receipt and a delayed $5 charge from an earlier app, a subsequent $2 submission projects $207 despite $211 of exposure.

**Fix:** Retain billing buckets and associate credits with eligible reservations by app and time. Never credit an earlier billing interval against work begun after that interval. Add delayed-report, overlapping-job and hour-boundary fixtures. The current test at `tests/test_project_billing.py:92–104` misses this case.

**2. High — Ledger migration cannot recover previously consumed workspace credits.**  
`infra/spend.py:299–306,320–337,356–376`

Migration resets the workspace baseline and active group's billed amount, but completed receipts may already have been reduced or deleted by unrelated workspace charges. Their original measurements are no longer represented in `pending`. A recent project job can therefore disappear from the projection before its project billing arrives.

**Fix:** Reconstruct outstanding measurements from available receipt history during migration. Where reconstruction is ambiguous, fail closed until the relevant billing intervals can be reconciled automatically. Test partially credited and fully consumed legacy receipts. Preserve the audit history and avoid manual ledger edits.

**3. High — Mandatory Modal preflight contains a deterministic fixture failure.**  
`tests/test_stage2.py:573,584,595` and `scripts/stage2_jobs.py:172–174`

The dispatcher test passes `[obj.locks()]` as its evaluation arms. That dictionary contains `practice` and lacks `arm`. The dispatcher evaluates `arm["arm"]` before invoking the mocked publisher, raising `KeyError`. This defect predates S3g but remains in the mandatory preflight suite.

**Fix:** Supply realistic `v1-euler` and `v1-flow-sde` arm dictionaries and verify their labels reach the publisher.

**4. High — The required 46-arm worker smoke does not exercise production evaluation.**  
`tests/test_expo.py:25–41,215–244`, `infra/modal_tests.py:148–153`, `core/stage_test_evidence.py:52–56`

The fixture uses miniature checkpoints and replaces `Runner.run_policy` with a stub. It verifies sequential loading order, but bypasses actual inference, simulation, strict scoring, video handling and production memory pressure. The preflight receipt checks the configured memory allocation without establishing that the full evaluation workload fits.

**Fix:** Add a production-sized 46-arm smoke using a non-final practice start, the actual evaluation worker and audit-video path. Record completion, peak memory and elapsed time before authorizing final evaluation.

## Checks that look correct

| Area | Static assessment |
|---|---|
| PBRS | Correct per-episode telescoping, γ=1 per decision, zero terminal potential and direct \(Y-\Phi_t\) critic targets. `methods/ppo_dense.py:11–33` |
| Φ provenance | Verified the actual SHA-256 of `methods/progress.py` matches the full literal in `core/stage2_protocol.py:14`. |
| Collection and deployment | Dense round-two geometry is requested and validated. Euler evaluation excludes progress snapshots and retains separate strict scoring. |
| Equal treatment | Shared PPO actor path, episode and update budgets, learning-rate grid, compute limits and admission gates. |
| Selection and statistics | Sparse PPO's winner governs both analysis arms. Independent winners are retained. The six-contrast Holm family and same-seed comparison are correctly registered. |
| Cost model | The 46-arm × 800-start design and zero incremental Flow-SDE round-one collection are represented in `stage2_power.py:10–65`. |
| Billing scope | Correct December 8 UTC cutoff, prefix filtering, seven-day pagination, smaller caller caps and refusal on unreadable reports. |

One interpretation caveat remains. The prescribed dense critic clipping interval differs from sparse PPO's. The zero-potential equivalence test at `tests/test_ppo_dense_rewards.py:171–188` deliberately restricts predictions to their common support. General zero-potential equivalence is therefore unproven. The registered full-recipe interpretation remains appropriate.

Read-only review of `bd006be..64db154`. No project code, tests, simulations or Modal jobs executed. No final outcomes inspected.

VERDICT: MUST-FIX