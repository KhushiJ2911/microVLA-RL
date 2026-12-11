Implemented S3h on `phase2-stage2`, retaining the applicable S3f fixes and the registered comparison design.

| # | Change | Test coverage |
|---|---|---|
| 1 | Separate minibatch diagnostics from candidate audits to prevent duplicate-key crashes. `methods/stage2_euler_train.py:475` | `tests/test_expo.py:265` — actual updates, serialization, EMA, targets and rejection for all three learners |
| 2 | Preserve protected-destination checks outside failure recording and restore genuine CLI error recording. `infra/modal_power.py:34`, `infra/modal_progress.py:137`, `core/protocols.py:394`, `infra/modal_tests.py:105` | `tests/test_stage2.py:465,505,515` |
| 3 | Derive component timings from identical `math.fsum` calculations. `methods/stage2_euler_train.py:486`, `core/stage2_evidence.py:206` | `tests/test_stage2.py:1297` — fractional timings through admission |
| 4 | Retain complete edit streams and reconstruct every registered edit hash alongside S3f’s longest-prefix base pairing. `methods/recap.py:309`, `core/stage2_euler_data.py:74`, `core/stage2_data.py:129` | `tests/test_expo.py:406`, `tests/test_stage2.py:889` |
| 5 | Share the pinned inference image and CPU settings. Add guarded cross-worker replay of production zero-step exports before training. `infra/modal_app.py:44`, `infra/modal_stage2.py:97`, `infra/modal_stage2_replay.py:18`, `scripts/stage2_runner.py:458` | `tests/test_expo.py:475`, `tests/test_stage2.py:392` |
| 6 | Capture rollout features during the existing prefix computation and count learner-side extractions inside the fit clock. `core/policies.py:269`, `core/rollout.py:337`, `methods/stage2_online.py:143` | `tests/test_expo.py:444` |
| 7 | Reject nonfinite candidates and individual online and target critic outputs before reduction. `methods/expo.py:64`, `methods/stage2_euler_train.py:236,244,251` | `tests/test_expo.py:145` |
| 8 | Retain S3f’s rollout and dense source verification and extend full-manifest verification to online workers and admission. `infra/modal_app.py:280,325`, `infra/modal_posttrain.py:179`, `infra/modal_stage2.py:62`, `core/stage2_evidence.py:105` | `tests/test_stage2.py:577,829,860,1297` |
| 9 | Retain the immediate submission guard and archive partially journaled unsent groups. `infra/modal_app.py:431–448` | `tests/test_stage2.py:673,705` |
| 10 | Extend sealed fixture IDs and exercise real policy dispatch, episode recording, pairing and deployment metrics across all registered arms. `core/stage_test_evidence.py:76`, `tests/test_expo.py:330` | `tests/test_stage2.py:983,1007,1035`, `tests/test_expo.py:330` |
| 11 | Measure editor movement using fixed v1 features, prefixes and edit noise separately from deployment movement. `methods/stage2_euler_train.py:142,172` | `tests/test_expo.py:172` |
| 12 | Document the snapshot inventory and experiment sequence, and validate Stage 1 recordings and anchor lineage before paid submissions. `docs/usage.md:368`, `core/stage2_data.py:20,47`, `scripts/stage2_runner.py:248` | `tests/test_stage2.py:780,807` |

The deterministic slim-checkpoint stubs already supplied by S3f remain intact at `tests/test_evaluate.py:25` and `tests/test_spend.py:495`.

Logged the corrections in `notes/research_log.md:533`. The registered algorithms, thresholds, seeds, budgets and final design remain unchanged. All three files assigned to the concurrent coder were left untouched.

**Verification:** Static inspection only. `git diff --check` produced no diagnostics. No project code, tests, simulations or Modal jobs were executed. The new cross-worker fixture, runtime budgets and memory requirements remain unverified pending Claude’s Modal runs and independent review.