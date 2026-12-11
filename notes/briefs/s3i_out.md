# S3i merge and S3f review

I compared the working files with `9801957` and `64db154` and checked the seven ranked findings in
`notes/briefs/review_s3f_out.md`. The references below point to the merged working files.
All verification was static. I ran no project code, tests, simulations or Modal jobs.
No Git state was changed. The index retains the unmerged entries until Claude stages the resolutions.

## Conflict resolutions

| File | Resolution |
|---|---|
| `docs/usage.md:368–455` | Kept the detailed Stage 1 snapshot inventory, preflight validation, cross-worker replay, resource review and Euler accounting. Added the project ceiling, sealed dense and billing suites, six first trials, twelve remaining trials, common PPO rate and 46-arm final. |
| `notes/research_log.md:533,544,561` | Retained the S3h corrections and A9 registration and billing correction as separate dated entries. Logged the integration mistakes and fixes. |
| `scripts/stage2_runner.py:162–163,253,456–458,486–498` | Kept S3h's sealed invocation. Extra CLI pytest arguments would be rejected at `infra/modal_tests.py:127`, so the dense and billing suites enter through `core/stage_test_evidence.py:12,77`. Kept the replay receipt and derived the smoke review count from the trial list. |
| `tests/test_expo.py:5,265,330,443,511` | Kept timed Euler transactions and real sequential dispatch on fixture observations for all 46 arms, including pairing, shared v1, checkpoint and deployment checks. Kept dense geometry and strict-scoring fixtures. Supplied and challenged the worker digest required by `methods/recap.py:223`. |
| `tests/test_spend.py:491–528` | Kept the mounted bytes matching the SHA-256 assertion, bounded-wave cap refusal and stop checks. Preserved the project billing cases and gave complex parameters stable IDs for certification. |

## Ranked S3f findings

| Rank | Disposition and implementation | Regression coverage |
|---|---|---|
| 1 | **Already fixed in S3h.** `methods/stage2_euler_train.py:473–479` nests minibatch diagnostics under `minibatch`. Audit values keep their own keys. | `tests/test_expo.py:265` exercises accepted and rejected `run_updates` transactions for DSRL, EXPO and EXPO-FT, JSON journaling, rollback, EMA and targets. |
| 2 | **Already fixed in S3h.** `core/stage2_euler_data.py:17,71–77` reconstructs each edit from locked chunk keys. `methods/recap.py:280–282,317–322` retains the full stream. `core/stage2_data.py:133–164` checks every edit and the longest shared base prefix across trials. | `tests/test_expo.py:534` corrupts the second decision outside the singleton replay sample. `tests/test_stage2.py:956` covers unequal lengths and later corruptions in EXPO receipts. |
| 3 | **Already fixed in S3h.** The worker at `methods/stage2_euler_train.py:486` and admission at `core/stage2_evidence.py:238–245` use the same `fsum` helper on journal entries. | `tests/test_stage2.py:1388` round-trips fractional timings through admission and rejects a one-ULP change. |
| 4 | **Already fixed in S3h.** `methods/expo.py:64–71` checks both candidates and all scores before choosing. `methods/stage2_euler_train.py:233–251,392–398` checks online and target heads before reduction and rolls back nonfinite candidates. | `tests/test_expo.py:145,238` covers a losing NaN score, corrupt edit, either infinite target head and atomic rollback. |
| 5 | **Already fixed in S3h.** `core/rollout.py:318–342` times the shared feature capture. `core/policies.py:269–273,348–367` pools from the action prefix pass. `methods/stage2_online.py:138–144` counts extra learner feature rows within the worker clock at `infra/modal_stage2.py:55–101`. | `tests/test_expo.py:572` checks one prefix pass, exact native proposals and commands, and fit-scoped counts. |
| 6 | **S3h implementation retained. Modal verification pending.** `infra/modal_app.py:44–60,147–150,293` and `infra/modal_stage2.py:88,107–108` share pinned inference settings and Torch build. `infra/modal_stage2_replay.py:18,69,80` compares the real zero-step exports across collector and L4 workers. `scripts/stage2_runner.py:458,486` requires replay before training and includes the receipt in review. | `tests/test_expo.py:603` exercises singleton hashes and mismatch rejection. `tests/test_stage2.py:450` checks ordering and review evidence. Only the actual smoke can establish cross-container parity. |
| 7 | **S3h fixed parsing. S3i fixed a remaining argument error.** `core/protocols.py:392–399`, `infra/modal_power.py:34,57`, `infra/modal_progress.py:133–138` and `infra/modal_tests.py:108–119` record argument errors. The conflicting report options now record failure after checking the Stage 1 destination. Protected-destination rejection remains outside failure recording. | `tests/test_stage2.py:529,569,579` covers protected paths, operational errors, malformed arguments including verify, and conflicting report options. |

## Other integration checks

- **Protocol and analysis.** `core/stage2_protocol.py:13–39`, `core/stage2_evidence.py:336–375` and
  `experiments/05_comparison/PLAN.md:547–562,657–668` specify 18 pilot trials, independent winners,
  sparse PPO's analysis rate for both PPO variants, and v1 plus nine seeded recipes on five seeds.
  `experiments/05_comparison/stage2_analysis.py:11–23` includes PPO-dense − PPO in the six-test Holm family.
  `experiments/05_comparison/stage2_power.py:10–12,32–68` models six online methods, shared round one,
  48 round-two collections, 96 online training rounds and 46 × 800 = 36,800 planned final rows.
  See `tests/test_stage2.py:353,374,387,1346,1427,1449` and `tests/test_ppo_dense_rewards.py:25,84,128,156`.
- **Spend.** `infra/spend.py:25–28,141–199,326–393` applies the A9 $210 ceiling or a smaller caller cap.
  It counts hourly `microvla-*` app costs from 2026-12-08 00:00 UTC, with pending reservations and unbilled
  measurements. See `tests/test_project_billing.py:45–119` and `tests/test_spend.py:48,126,154,174,496`.
- **Source and fixture certification.** `core/stage_test_evidence.py:60,77–123` and `infra/modal_tests.py:77–87`
  cover the full sealed suite including parameterized cases and class-qualified unittest methods.
  Both dense fixtures now supply the S3h source evidence and reject mismatches. See
  `tests/test_stage2.py:138,896,927,1053,1077,1111` and `tests/test_expo.py:443`.
- **Earlier S3b safeguards.** Retained the last submission check and unsent archive at
  `infra/modal_app.py:428–447` and `core/stage2_collection.py:24`, slim mounts at `infra/modal_app.py:371`,
  and snapshot checks at `core/stage2_data.py:20,47` and `scripts/stage2_runner.py:242`.
  See `tests/test_stage2.py:740,772,836,847,874`, `tests/test_evaluate.py:25` and `tests/test_spend.py:496,528`.
- **Smoke measurements.** `infra/modal_stage2.py:68–101` now reports journal write and commit time plus the
  acknowledged commit count inside the original worker allowance. Recovery remains at
  `infra/modal_stage2.py:129` and `scripts/stage2_jobs.py:64`. See `tests/test_stage2.py:643,683,1181`.
  Actual journal overhead, the 120-second zero-step allowance, dense recording cost and final-worker memory
  still need Modal evidence. No gate, budget, seed or start changed beyond the registered A9 merge.
