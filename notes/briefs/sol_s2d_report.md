# S2d implementation report

A7 uses seed 100 for the pilot and seeds 0–4 for analysis. The three existing sparse RECAP receipts report flip deltas of **0.0070** at 3e-5, **0.0079** at 1e-4 and **0.0053** at 3e-4 against the **0.01** threshold. The runner will record them on resume. No experiment jobs, local Python, or tests were run in this session.

## Implementation

| A7 item | Implementation and files changed |
| --- | --- |
| Five seeds and original locks | `core/protocols.py:22` preserves the lock seed list and defines `ANALYSIS_SEEDS`. `core/protocols.py:342` uses those seeds for final arm IDs. `scripts/collect_pool.py:18`, `scripts/stage1_runner.py:425`, `core/evaluate.py:194` and `core/stage_evidence.py:229` apply them to collection, fitting and evaluation admission. `core/stage_wandb.py:57` checks publication for the same five seeds. |
| Fit failure vs. stage stop | `infra/modal_posttrain.py:278` recognizes a runner-managed, complete RECAP flip failure within the GPU cap and keeps its failed receipt. Errors, collapse, zero-update and sampler parity failures, and non-RECAP gate failures retain the fatal path. `core/stage_evidence.py:101` validates the failed receipt against its rate, seed, recipe and locked lineage. `core/stage_exclusions.py:29` checks the ledger and its referenced SHA-256s. `core/stage_exclusions.py:62` records failures idempotently and writes the sidecar. `.gitignore:8` ignores the ledger's lock file. |
| Legacy pilot receipts | `scripts/stage1_runner.py:165` validates the legacy stop against the named receipt before archiving it. `scripts/stage1_runner.py:305` adopts failed fits before submission and after a newly completed attempt. Sparse RECAP's three failed trials are processed without a retry. |
| Selection and descriptive arms | `scripts/stage1_runner.py:387` omits the failed rates from pilot practice and omits zero-step practice for variants with no passing rates. `core/stage_evidence.py:292` ranks passing trials by success, breaking ties at the lower lr. With sparse excluded, surviving shaped variants use their own rates. If sparse had survived, a shaped variant would use the common rate only if its trial passed at that rate. `core/evaluate.py:282` records selected RECAP good > bad failures and freezes one deployment rate per eligible method. |
| Analysis gate exclusion | `core/stage_evidence.py:229` and `scripts/stage1_runner.py:414` omit a failed flip checkpoint from that seed's practice. `core/evaluate.py:474` checks and records good > bad failures from analysis practice. `scripts/stage1_runner.py:429` and `core/evaluate.py:194` filter the variant out across every seed at final admission. The run marker binds the exclusion ledger digest in `core/evaluate.py:419`. |
| Holm and reporting | `experiments/05_comparison/analysis.py:160` filters the original main family, computes df = 4 over the five admitted seeds, and reports surviving shaped variants descriptively against v1 and RFT with seed-t and two-way bootstrap intervals. `core/stage_reporting.py:119` publishes the separate descriptive contrasts and failed-gate evidence. |
| Power and cost | `experiments/05_comparison/power.py:10` sets S = 5, df = 4, N = 400 and first Holm threshold .05/3. `experiments/05_comparison/power.py:47` budgets 11, 16 or 21 final arms depending on the shaped variants' gates. It accounts for late exclusions and shows savings when exclusions precede the seed fits. `core/stage_preflight.py:19` checks the A7 report shape. `infra/modal_power.py:32` records the worker time and estimated compute cost. |
| Plan and usage | `experiments/05_comparison/PLAN.md:488` adds A7 and marks the A5 power and cost tables superseded. `docs/usage.md:124` updates the runner workflow and retains the command template. |
| CPU regression tests | `tests/test_stage1_runner.py:367` covers adoption and archival without resubmission, and `tests/test_stage1_runner.py:435` covers draining and stopping on a non-RECAP error. `tests/test_evaluate.py:308` covers dense selection over passing rates. Other tests in `tests/test_evaluate.py` cover label-gate exclusions, fatal failures and final admission. `tests/test_stage_analysis.py:66` covers seed IDs, df, Holm and descriptive intervals. `tests/test_stage_power.py:14` and `tests/test_stage_wandb.py:442` cover planning and five-seed publication. |

## What happens on the next `pilot-a`

1. The runner archives the exact pre-A7 flip-gate stop under `runs/stage1/.stage1-runner/prior-failures/` after validating and registering the cited failed fit.
2. It reuses the lock creation and verification receipts, demo-progress audit, v1 sampler parity, pilot pool, gate-decision collection and the pool review, assuming the same launcher arguments and assets. It runs or adopts the A7 power report and refreshes the source-bound Modal test certificate. The existing preflight review repeats because the power report and test certificate are new evidence.
3. It reuses eight SFT-continue and RFT fits, including their zero-step exports, plus the sparse RECAP zero-step export. It writes or completes the hashed exclusion ledger from the three original sparse RECAP failures. The only new training jobs are eight dense and time-only pilot fits, four per variant including each zero-step export. Pilot practice is the separate `pilot-b` phase.

No validated SFT-continue, RFT, or zero-step receipt changes validity under A7. The lock files, fit command identities, training receipt files, Φ source, and checkpoint derivation are untouched. The older power report remains the A5 record. The source-bound test certificate and the preflight review require fresh evidence. The three sparse failures remain failed-fit receipts and become exclusion evidence without checkpoint admission. A later analysis-seed failure leaves the other seed workflows free to complete their planned fits and practice. Final admission drops the variant across all five seeds.

## Modal compute

The A7 Modal run and table publication remain pending. The available Modal launcher starts a local Python interpreter, which the task forbids. No Modal charge was incurred in this session. The existing 60-second worker reservation is about **$0.001197** with the spend margin. That reservation is an estimate. When the worker runs, `runs/stage1/power-cost-a7.json` will report the worker seconds and estimated compute cost. The final arm count depends on the remaining gates.

## S2d2

| Review item | Fix | Regression coverage |
| --- | --- | --- |
| 1. Audit counts | Both assertions use 40 audited starts times the fixture's arm count, which gives 1,040 recordings. `tests/test_evaluate.py:573` and `tests/test_evaluate.py:580` | `tests/test_evaluate.py:571` |
| 2. Ledger evidence | Rebuild flip events from their failed training receipts and label events from the practice gates at the deployed rate. Require supported seeds, variants, gates and rates and an exact match to the reconstructed event. `core/stage_exclusions.py:34`, `core/stage_evidence.py:104` and `core/stage_evidence.py:379` | `tests/test_stage1_runner.py:457` and `tests/test_evaluate.py:346` |
| 3. Failed-fit adoption | Require a finite movement-vs-v1 measurement independently of the flip result. Pilot adoption compares all four input digests to the committed SFT-continue zero-step receipt. Analysis adoption checks the frozen pilot demo and gate digests and the committed seed-pool digest. `core/stage_evidence.py:48`, `core/stage_evidence.py:104`, `core/stage_evidence.py:121` and `scripts/stage1_runner.py:312` | `tests/test_evaluate.py:860` and `tests/test_stage1_runner.py:419`, `tests/test_stage1_runner.py:470`, `tests/test_stage1_runner.py:479`, `tests/test_stage1_runner.py:490` |
| 4. Recovery and retry | A durable pending update lets ledger reads or writes finish an interrupted append after revalidating its receipts. The runner checks registered trials before submission and stops if a referenced receipt is missing. `core/stage_exclusions.py:79`, `core/stage_exclusions.py:89`, `core/stage_exclusions.py:133` and `scripts/stage1_runner.py:343` | `tests/test_stage1_runner.py:514` and `tests/test_stage1_runner.py:539` |
| 5. Direct admission | Stage 1 training checks the seed allowlist for smoke and qualifying fits. Direct pilot practice rejects failed nonzero trials and all arms of a pilot-excluded variant before submission. `infra/modal_posttrain.py:318`, `core/evaluate.py:377` and `core/stage_evidence.py:297` | `tests/test_evaluate.py:874` and `tests/test_evaluate.py:1094` |
| 6. Deployment-rate gates | Check the sparse winner first, assign its rate to shaped variants with a passing trial at that rate, then check collapse and good > bad on each shaped variant's deployment checkpoint. `core/stage_evidence.py:358` | `tests/test_evaluate.py:367` |

`pilot-a` validates the existing SFT-continue zero-step completion before starting the remaining pilot fits so failed-fit adoption can use its input digests. The launcher arguments, completion identities, original lock pins and stored SFT/RFT/zero-step receipts were preserved. `scripts/stage1_runner.py:403`

Verification was limited to static source review and `git diff --check`. Claude will run the regressions on Modal.

## S2d3

| Review item | Fix | Regression coverage |
| --- | --- | --- |
| 1. Canonical ledger evidence | Resolve each flip trial's canonical receipt from its seed, variant and rate. Ledger reads and runner adoption check the pilot receipt against the committed SFT-continue zero-step input digests and check analysis receipts against the frozen pilot digests and the committed seed-pool digest. `core/stage_exclusions.py:60`, `core/stage_evidence.py:104`, `core/stage_evidence.py:113`, `core/stage_evidence.py:141` and `scripts/stage1_runner.py:305` | Rejects an alternate receipt and a canonical receipt with changed inputs even when the event and ledger hashes match. `tests/test_stage1_runner.py:477` and `tests/test_stage1_runner.py:492` |
| 2. Failed-fit recipe | Require batch size 64, EMA .999, the `vision+prefix` freeze rule and demo fraction .25 from the registered recipe. `core/stage_evidence.py:132` | Rejects changes to each of the four settings during adoption. `tests/test_stage1_runner.py:517` |
| 3. Crash recovery | Recover an old ledger paired with the new sidecar once the pending append validates and preserves existing events. `core/stage_exclusions.py:100` | Simulates the mixed on-disk state and checks the recovered events, sidecar and pending-file cleanup. `tests/test_stage1_runner.py:567` |
| 4. Standalone training retry | Check for a registered 400-step RECAP trial by seed, variant and rate before packing inputs or reserving compute. `infra/modal_posttrain.py:329` | Calls the standalone entry point after stop archival and asserts zero packing or reservation calls and an intact failed receipt. `tests/test_stage1_runner.py:608` |

The lock files, saved SFT/RFT/zero-step pilot receipts and their validation inputs were preserved. Verification was limited to static review and whitespace checks. Claude will run the regression tests on Modal.

## S2d4

| Astra item | Fix and regression |
| --- | --- |
| 1. Registered retry stops the stage | The shared guard makes an exact registered retry return normally, including when the requested destination is different. The standalone regression checks for zero packing and reservations, checks the global stop marker, and exercises the next `pilot-a` admission and sparse fit batch. `core/stage_exclusions.py:146`, `infra/modal_posttrain.py:328`, `scripts/stage1_runner.py:334` and `tests/test_stage1_runner.py:627` |
| 2. Registered outputs can be overwritten | The guard protects canonical fit and practice outputs, including parent destinations, directory aliases and copied receipts at the output filename. The standalone launchers check before packing or starting evaluation. Regressions cover a zero-step export, output aliases and runner and standalone evaluation directed at registered evidence. `core/stage_exclusions.py:146`, `infra/modal_posttrain.py:338`, `core/evaluate.py:425`, `scripts/stage1_runner.py:350` and `tests/test_stage1_runner.py:691` |
| 3. Label events can cite alternate summaries | The runner and validator share the pilot and analysis output names. The validator derives the source from the trial identity and checks label outcomes against the canonical summary and its checkpoint-bound training receipt. Regressions re-seal alternate summaries with a tie at the deployed rate for both pilot and analysis, and exercise registration from canonical analysis practice. `core/stage_layout.py:12`, `core/stage_evidence.py:177`, `core/stage_exclusions.py:59`, `tests/test_evaluate.py:382` and `tests/test_evaluate.py:1216` |
| 4. Off-protocol precision and GPU budgets | Each exclusion validates the registered offline settings, label and critic config, bf16 policy precision, the 3,600-second cap, recorded L4 GPU time within the cap, and committed input digests. Regressions cover FP32, a changed declared cap and over-cap recorded time, including for a label event. `core/stage_evidence.py:135`, `tests/test_stage1_runner.py:520`, `tests/test_stage1_runner.py:535` and `tests/test_evaluate.py:1216` |

Static inspection confirmed the three saved sparse failure receipts report bf16, L4 GPU times of 441.48, 432.95 and 444.72 seconds, and the four committed pilot input digests. The existing lock files, saved SFT/RFT and zero-step pilot receipts, fit command identities and passing-fit checks were preserved. The next `pilot-a` still requires the A7 power report, a fresh Modal test certificate and preflight review before the eight remaining shaped fits.

Verification was limited to static review and whitespace checks. Python, Torch, tests and Modal jobs were not run.

## S2d5

| Review item | Fix and regression |
| --- | --- |
| 1. Evaluation destination | Convert the parsed `--out` to a `Path` before acquiring the output lock. The registered-fit regression exercises the ordinary and Stage 1 evaluation entry points with string CLI arguments and checks for zero submissions. `core/evaluate.py:689`, `tests/test_stage1_runner.py:732` |
| 2. Test image after archival | Exclude the live ledger, sidecar, lock and pending update from the Modal test image. Stage evaluation fixtures use temporary evidence paths. The image-construction regression archives the pilot stop in a fixture, then checks the Modal mount rules against that ledger and its unmounted receipt. `infra/modal_tests.py:33`, `tests/test_evaluate.py:148`, `tests/test_stage1_runner.py:462` |
| 5. Sparse failures at archival | Reuse the existing failed-fit validation and registration for all saved sparse rates before archiving the stop. The regressions check all three rates immediately after archival and retry 1e-4 at a fresh destination before the pilot fit loop, with zero packing or spend reservations. `scripts/stage1_runner.py:165`, `tests/test_stage1_runner.py:426`, `tests/test_stage1_runner.py:663` |
| 3, 4 and 6. Operating rule | A7 and the usage guide require the runner for Stage 1 trials and prohibit hand edits to committed evidence. The evaluation, Modal post-training and Modal SFT CLIs reject destinations under `runs/stage1` without the runner's `MICROVLA_STAGE1_STEP`. `experiments/05_comparison/PLAN.md:490`, `docs/usage.md:126`, `core/stage_layout.py:15`, `core/evaluate.py:592`, `infra/modal_posttrain.py:641`, `infra/modal_sft.py:135`, `tests/test_stage1_runner.py:758` |

`git diff --check` passed. The three lock files matched their sidecar, and all files pinned by the lock verification and nine completed fit receipts matched their saved SHA-256s. Fit command identities and the validation paths for SFT-continue, RFT and zero-step receipts were preserved.

The resumed `pilot-a` Modal test certificate remains pending. The installed Modal launcher starts local Python, and the sandbox could not resolve `api.modal.com`. No local Python, Torch or tests ran, and the live pilot stop is still in place.

## S2d6

MUST-FIX 1. The runner archives the legacy pilot stop only after the validated ledger contains sparse RECAP pilot flip failures at all three rates, `3e-5`, `1e-4` and `3e-4`. `scripts/stage1_runner.py:187`

The regression removes the second (`1e-4`) training receipt, verifies the original stop marker stays in place, and checks that the 400-step fit is blocked before submission. `tests/test_stage1_runner.py:462`

Static review and whitespace checks passed. No local Python, Torch or tests ran.
