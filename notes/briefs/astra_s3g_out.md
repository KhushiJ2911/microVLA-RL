# S3g retry implementation report · 2026-12-12

This replaces the partial S3g report. The earlier access diagnosis and November billing cutoff were mistakes. I reviewed the local edits and the S3e design. The corrected scope is recorded in PLAN A9 and the research log. The previous billing implementation was in `infra/spend.py`. There was no separate `infra/project_billing.py` in this worktree.

All counts, limits and thresholds below are protocol settings or planning inputs from the cited files. I ran no project code, tests, simulations, or Modal calls and inspected no final outcomes or live billing. Independent review and Modal verification remain pending, including the required smoke review before batching. Dense recording overhead and final worker memory fit are unmeasured.

## Files changed and requirement map

Line references are for the dense worktree before merging. The new source file `methods/ppo_dense.py` and new tests `tests/test_ppo_dense_rewards.py` and `tests/test_project_billing.py` are untracked and need inclusion in the merge. This report is `notes/briefs/astra_s3g_out.md`.

| Requirement | Source locations | Implementation |
|---|---|---|
| Register PPO-dense | `core/stage2_protocol.py:13–39,170–179` | Registers PPO-dense as the sixth online method, using Flow-SDE. Uses the same rate grid and budgets, explicit reward mode and full progress SHA-256. Keeps the flagged RECAP-dense recipe separate. |
| Reuse the Stage 1 pool | `core/stage2_data.py:19–40,48–64` | Validate the full pool first, select the same 800 episodes by group ID, and carry the Φ digest into the index. No new dense round-one collection. |
| Record and validate round two | `core/protocols.py:308–322`, `core/stage2_data.py:98–132`, `methods/recap.py:123,179–230,267–282,310–311` | Pass the producer through job creation and reconstruction. Request pre-action geometry for dense Flow-SDE in round two. Check all five fields, settled heights, producer, behavior checkpoint, raw terminal reward, ordering and source pin. Reuse the unchanged recorders in `core/rollout.py:253,390,649` and unchanged `methods/progress.py`. |
| Shape labels and report increments | `methods/ppo_dense.py:11–37,40–53`, `scripts/stage2_jobs.py:51–57` | Verify the full source and recording digests. Compute reward plus Φ(next) minus Φ(current) once per decision per shard with γ = 1, terminal Φ = 0 for every endpoint, and target Y − Φ. Preserve the binary reward. Report increments and terminal drops by task and decision. |
| Train the observation-only critic | `methods/ppo.py:20,39,91–138` | Use one frozen feature pass and five sibling-safe folds with training-fold standardization and ridge fitting. Clip dense predictions to [−0.7, 1], compute held-out and baseline MSE, and retain sparse Brier checks. Use λ = .95 GAE. Seal reward, Φ, targets, folds, predictions and advantages and report dispersion. |
| Match training and accounting | `methods/stage2_online.py:49,77,119,134,171–188,207`, `infra/modal_stage2.py:24,37,71`, `core/stage2_evidence.py:40,77,107,137,184,268,301` | Both PPO modes share actor, replay, zero-step and EMA paths. Verify provenance, critic coverage, timing, 800 episodes and 200 accepted updates within 200 attempts per round, 48 rollout and 16 demo draws per update, and the 1,800-second round and 3,600-second fit caps. Include shaping in charged time. |
| Pilot, gates and analysis rate | `scripts/stage2_runner.py:295,338,366,409–520,587,602–613`, `core/stage2_evidence.py:328–353,362`, `scripts/stage2_jobs.py:177–191` | Require review of six first trials before the remaining twelve. Preserve zero-step, sampler, replay, KL and collapse gates. Require complete zero-step pairs. Seal all pilot trials and both independent winners on seed 100. Break raw-success ties toward the lower rate. Use sparse PPO’s choice for both arms on seeds 0–4 and disclose any disagreement. |
| Deployment and final | `core/stage2_evaluate.py:37–49,53–85,115–120`, `core/stage2_protocol.py:13–39` | Deploy ordinary PPO TinyVLA EMA with Euler. Forbid progress snapshots on evaluation. Apply A2 strict scoring in practice and final across arms, keeping raw LIBERO success primary. One v1 and nine recipes with five seeds give 46 arms on 800 shared starts. |
| Confirmatory analysis | `experiments/05_comparison/stage2_analysis.py:11–21,30–45,87` | Add PPO-dense − PPO as the sixth two-sided Holm contrast. Reuse global start voiding, equal task and seed weighting, paired seed differences, df = 4 interval, McNemar tables and two-way bootstrap. Include the common rate and independent winner disclosure. |
| Power and cost | `experiments/05_comparison/stage2_power.py:10–12,32–69,80–84`, `infra/modal_stage2_power.py:16–21` | First threshold .05/6, shared-error sensitivity and updated planning costs for six online methods, zero marginal dense round-one cost, 46 × 800 = 36,800 planned final evaluations, holds and video. No time-only arm. |
| Project meter and refusal | `infra/spend.py:25–28,141–199` | Use hourly JSON from 2026-12-08 00:00 UTC. Sum decimal costs for app IDs with descriptions beginning exactly `microvla-`. Use seven-day UTC pages with exclusive ends and the final page through now. Refuse submissions if any page cannot be read or validated. |
| Reservations and cap | `infra/spend.py:295,326–393,397` | Enforce the A9 $210 ceiling and honor smaller caller limits. Automatically replace the workspace baseline and clear old workspace credits while preserving pending estimates, measured costs and history. Retain overlap handling and high-water accounting for unreported work. No ledger was changed during this edit. |
| Registration, correction and instructions | `experiments/05_comparison/PLAN.md:547–564,606,616,652,665,677`, `notes/research_log.md:533–548`, `README.md:28`, `docs/usage.md:116,368,390,424` | Dated A9 amendment, rationale for the common rate, limits on attribution, updated pilot and final counts, project billing scope, corrections and verification caveats. |

## Test coverage added or updated, unexecuted

The Modal preflight list in `scripts/stage2_runner.py:164–165` includes the following suites and the unchanged `tests/test_dsrl.py`.

| Test locations | Cases |
|---|---|
| `tests/test_ppo_dense_rewards.py:25,46,58,65,84,116,128,156,171` | Every suffix, success, failure, timeout, one decision, negative increment, short chunk, adjacent shards, zero Φ, oracle GAE cancellation, raw reward integrity, critic inputs, five solves, MSE above one, pool selection and provenance. |
| `tests/test_expo.py:215,261,297,359` | Synthetic 46-arm loader, serial and vector pre-action alignment, malformed or missing geometry, changed heights, producer, reward, terminal and digest rejection, ordinary Euler reload with Φ and snapshots forbidden, strict practice and final scoring. |
| `tests/test_stage2.py:138,351,372,385,448,742,859,1023,1065,1083` | Dense receipt and budget failures, pilot review order, different winners and common rate, zero-step path, synthetic full final with a globally voided start, paired contrast, Holm family, cost and power validation. |
| `tests/test_project_billing.py:45,50,60,79,92,106` | Mixed applications, cutoff, cap, page boundaries, failed reports, partial-hour estimates and measurements, migration and reconciliation. |
| `tests/test_spend.py:47,125,143,153,173,199,489,494,525` | Project reports, refusals, high-water and reservation accounting. Corrected checkpoint mocks to create the file the mount path hashes. |

Only static file and diff inspection was performed. The smoke and fixture cases describe intended checks, with no runtime results claimed.
