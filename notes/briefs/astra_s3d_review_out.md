# Astra S3d review — `bd006be`

**Block launch.** All three new learners have a first-update crash, the existing preflight blocker remains, and the training pairing evidence is insufficient to establish the registered comparison.

I reviewed the committed files, supplied `s3d.diff`, design, build brief and report by static inspection. I ran no project code, tests, simulations or Modal jobs and changed no files. All line references below are to `bd006be`.

## Ranked must-fixes

| Rank | Severity | Finding and concrete fix |
|---|---|---|
| 1 | **P0** | **Every new learner crashes while constructing its first successful update event.** DSRL supplies `prior_kl` through both the minibatch diagnostics and candidate audit. Both EXPO variants similarly supply `edit_saturation` twice. The two `**` expansions in `dict()` raise `TypeError` after the optimizer step and before journaling. `methods/stage2_euler_train.py:210–212,271–272,340–354,469–474`. Give minibatch and audit measurements distinct names. Exercise the actual `run_updates` path for all three methods through acceptance, event serialization and rejection. |
| 2 | **P0** | **The canonical fixture still blocks itself.** `modal_power.write_report` rejects the protected destination inside a Stage 1 failure-recording decorator. The fixture then requires that no failure marker exists. `infra/modal_power.py:31–35,49–55`, `infra/spend.py:98–116`, `tests/test_stage2.py:458–483`. Move destination validation outside both failure-recording scopes. Apply the same correction to `infra/modal_progress.py:127–137` and `core/protocols.py:406–412`. |
| 3 | **P1** | **Completed Euler fits can fail admission over floating-point summation.** The worker accumulates component seconds using repeated `+=`, while admission recomputes them with `sum()` and requires exact equality. Python 3.12 uses improved floating-point summation, so legitimate 200-step totals can differ in the last bits. `methods/stage2_euler_train.py:467–468`, `core/stage2_evidence.py:199–201`, `pyproject.toml:6`. Use the same `math.fsum` calculation on both sides or integer timing units. Test realistic fractional timings through admission. |
| 4 | **P1** | **Round-2 pairing still verifies only the first actual base draw.** The recorder checks fingerprint-list length, then discards every hash after decision zero from the pairing evidence. There is also no exhaustive cross-trial verification of realized EXPO edit draws. `methods/recap.py:235–239,299–306`, `core/stage2_data.py:88–91`, `core/stage2_euler_data.py:65–67`. Retain streams by task, reset and replica. Compare every shared decision against the longest stream, allowing different termination lengths. Reconstruct and verify every edit hash from its registered key. |
| 5 | **P1** | **Cross-container exact replay is a material Modal failure risk.** The Euler learner re-executes 512 singleton decisions on the L4 worker's CPU and requires bit-identical features, prefixes, commands and EXPO scores from separate CPU collection workers. The images and CPU execution environments differ. The repository already records failed cross-container reset reproducibility despite BLAS and renderer pinning. `methods/stage2_euler_train.py:64–96,534–542`, `infra/modal_app.py:139–156`, `infra/modal_stage2.py:71–80`, `notes/research_log.md:232–243`. Establish a common, pinned CPU inference environment and add a cross-worker replay fixture using actual production artifacts before paid pilot fits. Preserve the registered exact gates. |
| 6 | **P1** | **Round-1 feature computation escapes the per-learner compute accounting.** Native v1 completes its Euler action, then separately computes the features consumed by every Euler learner. That second prefix pass is outside the recorded decision latency and the learners' L4 clocks. PPO pays for its feature extraction inside its fit. `core/rollout.py:337–349`, `methods/stage2_euler_train.py:42–50,246`, `methods/stage2_online.py:171–177`. Capture the v1 features from its existing prefix pass and account explicitly for any additional training-side extraction against each learner's allowance. |
| 7 | **P1** | **Nonfinite EXPO scores can disappear through selection.** A NaN edit score makes the strict comparison false and can silently select a finite base action. The production rollout checks the resulting proposal and commands only. TD evaluation likewise reduces target twins before checking their individual outputs. `methods/expo.py:54–61`, `methods/stage2_euler_policy.py:99–106`, `core/rollout.py:360–364`, `methods/stage2_euler_train.py:235–241`. Reject nonfinite candidates and both online and target critic outputs before comparison or reduction. Test a corrupt losing candidate and one corrupt target head. |
| 8 | **P1** | **The approved source identity still does not reach rollout and dense workers.** The online fit verifies mounted modules, while rollout workers accept the client's source identity and dense training verifies assets only. The upstream dependency lock is absent from preflight source certification. `infra/modal_app.py:99–156,287–297`, `infra/modal_posttrain.py:185–192,459–468`, `core/stage_test_evidence.py:17–29`. Verify approved module and dependency-lock digests on every worker and bind them to the returned evidence. |
| 9 | **P1** | **A rollout wave can launch after a sibling records failure.** The stop check precedes potentially lengthy group journaling. `infra/modal_app.py:383–389`, `tests/test_modal_submission_guards.py:81–96,116–132`. Recheck immediately before `starmap` and distinguish journaled-but-unsent groups from unresolved submissions. |
| 10 | **P1** | **Fixture certification does not establish execution of the required suite.** The sealed request omits pytest arguments and adoption accepts any successful, zero-skip report with matching source and memory. The 41-arm fixture also replaces `Runner.run_policy`, bypassing actual decisions, recording and deployment metrics. `scripts/stage2_runner.py:137,162–164,241–253`, `infra/modal_tests.py:122–135,186–192`, `core/stage_test_evidence.py:52–56`, `tests/test_expo.py:213–247`. Seal the invocation and required test IDs, validate executed outcomes, and exercise all 41 real policy dispatches with fixture observations. |
| 11 | **P2** | **EXPO-FT's editor movement measurement conflates editor and base changes.** `actor_delta` compares sampled edits evaluated on each policy's own base proposal. A changed expert can move that statistic with an unchanged editor. `methods/stage2_euler_train.py:148–149,166–177,596–603`. Evaluate both editors on identical frozen features, base prefixes and edit noise. Report this separately from end-to-end deployment movement. |
| 12 | **P2** | **The operational instructions still describe the previous experiment.** They omit required SFT and gate-recording inputs and specify two smoke fits, six trials, 26 arms and 41,600 results. `docs/usage.md:370–375,397–419`. Document the actual snapshot requirements, five smoke trials, ten remaining trials, nine analysis-practice arms per seed, and 41 × 800 final. Validate required snapshot inputs before paid work. |

## Algorithm and fairness assessment

| Area | Static assessment |
|---|---|
| **DSRL** | The fixed unit variance, zero-initialized 64-unit head, joint 112-dimensional likelihood, group advantage, prior KL, `.2` clipping and differentiable masked demo loss match the design. The one-pass schedule enforces 9,600 distinct decisions. `methods/dsrl.py:28–100`, `methods/stage2_euler_train.py:199–212,366–369,529–532` |
| **EXPO** | The bounded Gaussian edit, corrected tanh density, independent twin critics, conservative selection, base tie rule and online-selection/target-evaluation backup are correctly formulated. Terminal masking and `.99^m` discount are present. `methods/expo.py:20–71`, `methods/stage2_euler_train.py:215–263` |
| **EXPO-FT** | The additional supervised flow loss uses the selected prefix, executed masks and noisy tails. The expert receives one-third LR. Gradients are separated, with one Adam transaction and deferred EMA/target publication. `methods/stage2_euler_train.py:244–270,372–400,443–464`, `core/policies.py:359–391` |
| **Data and RNG** | The selected Stage 1 group keys, shared Euler producer, separate round-2 collections, admitted demo subset and common rollout/demo RNG seeds are present. Historical singleton base draws and separately derived edit keys are preserved. The pairing and accounting deficiencies above remain. |
| **Budgets and selection** | The five three-rate grids, smaller-rate tie break, five first trials, repeated-v1 comparison, selection freeze and 200/200 acceptance requirement match the brief. The L4 clock starts at worker entry and includes checkpoint serialization. `core/stage2_protocol.py:21–34,166–187`, `core/stage2_evidence.py:71–84,275–299`, `infra/modal_stage2.py:37–68`, `scripts/stage2_runner.py:425–526` |
| **Final inference** | Correct 800-start lock, 80 starts per task, 41 arms, 32,800 planned rows, five confirmatory Holm inputs and 17 descriptive contrasts. The analysis uses common valid starts, same-seed comparisons and the paired two-way bootstrap. `core/stage2_protocol.py:24–35,131–138`, `experiments/05_comparison/stage2_analysis.py:11–44` |

## Test validity and cost

The new fixtures provide useful isolated coverage of Gaussian mathematics, selector behavior, terminal backups, masked supervision, component ownership and synthetic final inference. They miss the production transaction failure in finding 1. The rollback fixture uses artificial parameter-sum losses and directly calls `candidate_update`, bypassing the pending EMA and target publication path. `tests/test_expo.py:187–210`.

The earlier slim-checkpoint fixture regression also remains. `infra/modal_app.py:345–346` hashes a file that the stubs in `tests/test_evaluate.py:75` and `tests/test_spend.py:502,550` never create. Have those stubs write deterministic mounted bytes.

**The cost arithmetic is internally consistent** with the specified planning assumptions.

| Item | Estimate |
|---|---:|
| Shared Euler round 1, six recordings | $4.31 |
| All 40 round-2 recordings | $28.70 |
| All 80 online training rounds | $27.26–53.91 |
| Final evaluation before hold and video allowances | $31.92 |
| Final including allowances | $37.56 |
| Combined experiment | **$115.11–141.77** |

`experiments/05_comparison/stage2_power.py:32–63` counts the shared recording once and preserves the intended fit scenarios. The 800-start planning MDE and five-test threshold are consistent with the registered assumptions.

The estimate remains sensitive to startup, sequential checkpoint loading, feature extraction and CPU replay throughput. The 120-second zero-export timeout is particularly exposed because it includes replay validation, 512 full singleton CPU decodes for Euler learners, demo preparation and multiple checkpoint reloads. The real 12 GiB peak with videos remains unverified. `CAP` continues through the existing cumulative spend guard.

**Disposition:** retain the registered algorithms, grids, seeds, budgets and final design. Resolve the implementation and evidence blockers before authorizing the pilot.

VERDICT: MUST-FIX