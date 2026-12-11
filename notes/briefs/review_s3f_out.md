# S3f review — `1efe34d`

**Block launch.** S3f addresses the original S3b findings substantially, but the committed tree retains a deterministic training crash, incomplete noise verification and fairness risks.

I reviewed `git diff bd006be..1efe34d` and the committed files using static inspection only. I followed `notes/INTEGRITY.md`. No project code, tests, simulations or Modal jobs were executed. No files were changed.

## Ranked must-fixes

| Rank | Severity | Finding and concrete fix |
|---|---|---|
| 1 | **P0** | **DSRL, EXPO and EXPO-FT still crash on their first successful update.** Minibatch and candidate-audit diagnostics both supply `prior_kl` for DSRL and `edit_saturation` for EXPO. Expanding both dictionaries into `dict()` raises `TypeError` before journaling. `methods/stage2_euler_train.py:210–212,271–272,340–354,469–474`. Give the measurements distinct names. Test the real `run_updates` path through accepted and rejected transactions for every Euler learner. |
| 2 | **P1** | **EXPO training edit draws remain incompletely verified.** S3f correctly compares every shared base-noise draw. The Euler shard validator checks edit seeds but never reconstructs every realized edit fingerprint. Replay checks only sampled decisions. `core/stage2_data.py:110–133`, `core/stage2_euler_data.py:65–67`, `methods/stage2_euler_train.py:72–76,534–536`. Reconstruct and verify every edit hash from its registered key. Add an unsampled second-decision corruption fixture. |
| 3 | **P1** | **Valid completed Euler fits can fail admission because of floating-point summation.** The worker repeatedly accumulates component seconds with `+=`, while admission recomputes them using `sum()` and requires exact equality. `methods/stage2_euler_train.py:467–468`, `core/stage2_evidence.py:199–201`. Derive both totals using identical `math.fsum` calculations or integer timing units. Test fractional timings through admission. |
| 4 | **P1** | **Nonfinite EXPO values can disappear during selection.** A NaN losing edit score can leave a finite selected base action. A positive-infinite target head can disappear through the minimum reduction. `methods/expo.py:54–61`, `methods/stage2_euler_train.py:235–241`, `core/rollout.py:360–364`. Check both candidates and every online and target score before selection or reduction. Test corrupt losing candidates and individual target heads. |
| 5 | **P1** | **Shared Euler feature extraction receives unaccounted compute.** Native v1 completes its proposal before a second prefix computation supplies training features. That computation falls outside recorded decision latency and individual learner clocks. PPO performs its feature extraction inside its fit. `core/rollout.py:337–349`, `core/policies.py:324–343`, `methods/stage2_online.py:171–177`. Capture the features during the existing prefix pass and account for any additional learner-specific extraction within the registered allowance. |
| 6 | **P1** | **Cross-container exact replay remains a material Modal risk.** Collection and L4 replay use different Torch installations and CPU environments, while compatibility requires bit-identical features, prefixes and commands. `infra/modal_app.py:131–150`, `infra/modal_stage2.py:93–101`, `methods/stage2_euler_train.py:64–96`. Establish matching CPU inference settings and verify production artifacts across actual worker images before batching. Preserve the exact gates. |
| 7 | **P2** | **Stage 1 CLI failure recording has narrowed.** Moving the decorators also moved argument parsing outside failure-recording scopes. Invalid Stage 1 CLI arguments can now escape without the marker previously written by the command itself. Even `verify`, which has no output destination, lost that protection. `core/protocols.py:374–395`, `infra/modal_power.py:53–58`, `infra/modal_progress.py:127–141`, `infra/modal_tests.py:98–112`. Preserve protected-destination rejection without recording it, and restore failure recording for genuine Stage 1 argument errors. Add malformed-argument regression tests. |

Findings 1 and 3–6 are inherited from `bd006be`. Finding 2 concerns the completeness of S3f's pairing repair under the combined experiment. Finding 7 is a consequence of S3f's launcher changes.

## Disposition of the eight S3b must-fixes

| S3b item | Assessment | Committed implementation and tests |
|---|---|---|
| Protected destinations | **Partial** | Destination checks now precede failure recording, including public `protocols.main`. The original self-blocking fixture is repaired on inspection. CLI regression remains above. `infra/modal_power.py:31–39`, `infra/modal_progress.py:136–141`, `core/protocols.py:387–395`, `tests/test_stage2.py:458,498`. |
| Stop immediately before submission | **Fixed on inspection** | Adjacent guard and durable unsent archive are present. `infra/modal_app.py:401–412`, `core/stage2_collection.py:24–36`, `tests/test_stage2.py:647`, `tests/test_modal_submission_guards.py:116`. |
| Stage 1 slim-checkpoint fixtures | **Fixed on inspection** | Stubs create mounted bytes and supply matching digests. Existing rollout and spend assertions remain. `tests/test_evaluate.py:25–36`, `tests/test_spend.py:495–520`. |
| Full decision-noise pairing | **Partial** | Longest-prefix comparison handles later base draws and unequal termination lengths. Edit-draw verification remains incomplete. `methods/recap.py:303–309`, `scripts/stage2_runner.py:350–363`, `tests/test_stage2.py:799`. |
| Approved worker source and dependency lock | **Fixed on inspection** | Dense and rollout workers verify mounted packages and upstream inputs. Receipts and cached rows carry source identity. `core/common.py:18–28`, `core/stage_test_evidence.py:55–73`, `infra/modal_posttrain.py:176–179,532–533,605–606`, `infra/modal_app.py:254–265,297–310,422–423`, `tests/test_stage2.py:739,770`. |
| Complete fixture certification | **Fixed on inspection** | Sealed arguments, required parameterized IDs, JUnit outcomes and adoption checks are present. `core/stage_test_evidence.py:76–105`, `infra/modal_tests.py:115–145,195–203`, `tests/test_stage2.py:878,902,928`. |
| Durable interrupted-fit telemetry | **Fixed on inspection, runtime unverified** | Volume commits preserve acknowledged prefixes. Missing or corrupt journals raise errors. Recovery retains the W&B identity. `infra/modal_stage2.py:41–50,66–77,122–138`, `scripts/stage2_jobs.py:60–100`, `tests/test_stage2.py:555,590,995`. |
| Stage 1 snapshot documentation and preflight | **Fixed on inspection** | SFT checkpoint/receipt pairs and gate recording files, including referenced shards, are required before submission. `docs/usage.md:370–382`, `core/stage2_data.py:19–38`, `scripts/stage2_runner.py:240–250`, `tests/test_stage2.py:715`. |

## Fairness and launch readiness

- **Registered comparison preserved.** S3f leaves the 41 arms, 800 final starts, five analysis seeds, three LR trials per online method, training budgets and confirmatory family unchanged. `core/stage2_protocol.py:12–35,166–187`, `experiments/05_comparison/PLAN.md:689–765`.
- **Stage 1** retains its substantive rollout assertions, mounted-checkpoint verification and training gates. The CLI regression above prevents an unconditional unchanged-behaviour assessment.
- **Fixture coverage remains insufficient for launch.** The sequential 41-arm fixture replaces `Runner.run_policy`, bypassing real decisions and deployment recording. `tests/test_expo.py:235–247`. Add production dispatch coverage with fixture observations.
- **Modal readiness remains unverified.** The zero-step timeout is 120 seconds under `core/stage2_protocol.py:26`. It includes substantial replay and initialization work. The new synchronous Volume commits also consume the fit allowance. Measure both during smoke without loosening budgets.
- **Separate spend prerequisite.** This commit still reads workspace-wide billing in `infra/spend.py:180–194`. The project-only accounting decision in `notes/INTEGRITY.md:14` requires the separately assigned spend-guard change before launch.

S3f repairs the original protected-destination blocker and substantially improves evidence integrity. It does not yet establish a runnable, fair combined experiment.

VERDICT: MUST-FIX