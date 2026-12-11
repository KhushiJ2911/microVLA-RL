Implemented S3j against `f45ecac`.

| Item | Changes | Test coverage |
|---|---|---|
| 1. Conservative spend guard | `infra/spend.py:141,288,342` — complete-hour billing plus full outstanding reservations and receipts. No billing credits. | `tests/test_project_billing.py:80,93,105` and `tests/test_spend.py:159,184,201,332` |
| 2. Separate ledger | `infra/spend.py:229` — fresh `modal-spend-project.json`. Ignores the legacy ledger and its environment override. | `tests/test_project_billing.py:115` |
| 3. Dispatcher fixture | `tests/test_stage2.py:712–752` — realistic Euler and Flow-SDE arms, with assertions on published labels. | `test_runner_generated_practice_request_reaches_dispatcher` |
| 4. Production evaluation smoke | `scripts/stage2_runner.py:653–670`, `core/stage2_evaluate.py:55–124,141–175,207–243`, `infra/modal_app.py:321–345` — actual evaluation worker, admitted checkpoints, audit videos and sealed receipt required before final evaluation. | `tests/test_stage2.py:374,466` |

**Decisions:** The smoke runs during admission on the first locked practice start, with all 46 arms and the final worker configuration. It records completion, worker peak RSS, elapsed seconds and estimated compute cost. Final admission binds the receipt digest and rechecks recordings. Analysis verifies that binding at `experiments/05_comparison/stage2_analysis.py:55`.

Updated `docs/usage.md:116,435` accordingly.

**Verification:** Static inspection and `git diff --check` only. No project code, tests, simulations or Modal jobs executed. Runtime verification remains with Claude.