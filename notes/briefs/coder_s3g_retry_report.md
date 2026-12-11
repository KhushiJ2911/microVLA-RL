Implemented the S3g retry in the dense worktree, including the corrected project-only billing cutoff of **2026-12-08 00:00 UTC**.

[Full implementation report with changed files, requirement-by-requirement line references, and tests](notes/briefs/astra_s3g_out.md)

| Requirement | Main implementation |
|---|---|
| PPO-dense registration and matched budgets | `core/stage2_protocol.py:13–39,174–179` |
| Round-two Φ geometry and validation | `core/protocols.py:308–322`, `core/stage2_data.py:98–132`, `methods/recap.py:179–230` |
| Potential shaping, critic and training | `methods/ppo_dense.py:11–53`, `methods/ppo.py:91–138`, `methods/stage2_online.py:134–188` |
| Pilot selection and common PPO learning rate | `scripts/stage2_runner.py:409–520`, `core/stage2_evidence.py:328–353` |
| Sixth Holm contrast and 46 × 800 final | `experiments/05_comparison/stage2_analysis.py:11–45`, `stage2_power.py:10–69` |
| Project-only $210 ceiling, paging and reservations | `infra/spend.py:25–28,141–199,326–393` |
| Registration and corrections | `experiments/05_comparison/PLAN.md:547–564`, `notes/research_log.md:533–548` |

Billing uses seven-day UTC pages, preserves smaller caller limits, and refuses submissions when billing cannot be verified. The existing billing implementation was in `infra/spend.py`.

**Tests written or updated:** `test_ppo_dense_rewards.py`, `test_project_billing.py`, `test_stage2.py`, `test_expo.py`, and `test_spend.py`.

**Merge note:** Include the untracked `methods/ppo_dense.py` and both new test files. Shared runner, protocol and analysis changes are localized.

**Verification:** Static inspection only. No project code, tests, simulations, or Modal calls were executed. Independent review and Modal verification remain pending, including dense recording overhead and final-worker memory capacity.