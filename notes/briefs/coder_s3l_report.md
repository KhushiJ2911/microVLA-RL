Implemented S3l against HEAD `9c6f452`, including the additional final-return audit hardening.

| Review item | Implementation | Regression tests |
|---|---|---|
| P0 — PPO-dense fixture | `tests/test_ppo_dense_rewards.py:145–156` populates realistic pairing data and verifies exact selection order and digest. | `tests/test_ppo_dense_rewards.py:128` |
| P0 — Decreasing billing | `infra/spend.py:196,375–380` rejects empty historical baselines and persists the maximum observed project billing total. | `tests/test_project_billing.py:125,134` |
| P1 — Ledger transition | `infra/spend.py:244–314` imports outstanding legacy charges read-only, restores documented reductions and refuses subsequent ledger drift. | `tests/test_project_billing.py:157,177,208,220` |
| P1 — Successful scoring and publication | `core/stage2_diagnostic.py:16,60`, `infra/modal_app.py:351`, `core/stage2_evaluate.py:56,87` require same-worker strict scoring and verified diagnostic clip publication. | `tests/test_stage2.py:398,647` |
| P2 — Zero-step timeout | `infra/modal_stage2.py:91,167`, `scripts/stage2_runner.py:489,573` persist phase boundaries and require complete measurements before batching. | `tests/test_stage2.py:804,1043,1554` |
| P2 — Failed dense telemetry | Existing fix retained in `scripts/stage2_jobs.py:66–93`. | `tests/test_stage2.py:1933` |
| P2 — Stage 1 parsing | Existing guards retained in `core/protocols.py:392`, `core/evaluate.py:590`, `infra/modal_posttrain.py:727`. | `tests/test_stage2.py:867,917,934` |
| P2 — Flag consistency | Existing labels retained in `core/stage_audit.py:62,120`. | `tests/test_stage2.py:398,1933` |
| Additional — Completed final returns | `core/stage2_evaluate.py:126`, `scripts/stage2_runner.py:779,807`, `experiments/05_comparison/stage2_analysis.py:67` revalidate sealed returns before analysis. | `tests/test_stage2.py:595` |

**Decisions**

- Legacy submitters must remain stopped after handoff. Legacy files are read-only, and outstanding receipts remain fully additive.
- The deterministic scoring diagnostic uses synthetic terminal geometry and a separate published clip. Scientific starts, success thresholds and retry rules remain unchanged.
- The registered 120-second zero-step allowance remains unchanged. Interrupted timing evidence cannot authorize batching.

Updated `docs/usage.md:116–120,429–432,456–464` accordingly.

**Verification:** Static inspection and `git diff --check` only. No project code, tests, simulator or Modal jobs were executed. Actual fixture results, worker memory and timing feasibility remain unverified. No experiment was launched.