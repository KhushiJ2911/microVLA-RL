# Stage 2 review — `f45ecac`

**Do not launch the combined experiment from this commit.** I found a deterministic preflight failure, a final-evaluation recovery flaw, and several admission and fairness gaps.

I reviewed the committed snapshot against `phase2-comparison`, A8/A9, the three design briefs and `notes/INTEGRITY.md`. I excluded the concurrent working-tree changes and spend-guard internals. This was a static review, with no project execution or edits.

## P0 — launch blockers

### 1. The mandatory dispatcher fixture fails deterministically

`tests/test_stage2.py:617–639`, `scripts/stage2_jobs.py:182–183`

The fixture supplies `[obj.locks()]` as its evaluation arms. The dispatcher evaluates `arm["arm"]` while constructing the publication arguments. The supplied dictionary has no `arm` key, so it raises `KeyError` even though `publish` is mocked.

**Fix:** Supply realistic sampler-parity arm descriptors and assert the dispatched arm labels. This is one of the coder’s identified in-progress fixes.

### 2. Final recovery can replace already committed outcomes

`infra/modal_app.py:448–489`, `core/rollout.py:494–506,548–565,892–906`, `core/stage2_evaluate.py:98–113`

A worker returns a complete start, but the host commits its 46 rows individually. An interruption between commits leaves a partial start. Resume schedules the entire bundle again, including v1 and previously committed arms.

The journal subsequently uses the last row for each key. Ordinary rows have no outcome-consistency check. A different success result can therefore replace a previously committed observation under the same final run ID.

This violates the single-touch final requirement and the design’s missing-work-only recovery rule.

**Fix:** Persist a sealed, immutable worker-return bundle containing every arm and video digest before appending individual rows. Recover interrupted appends from that bundle. Reject conflicting duplicate outcomes and block ambiguous submissions until reconciled. Add interruption fixtures covering partial row commits, duplicate returns and changed outcomes.

### 3. The committed 46-arm smoke does not establish production readiness

`tests/test_expo.py:26–42,333–395`, `scripts/stage2_runner.py:439–492`, `core/stage2_evaluate.py:86–111`

The fixture uses miniature checkpoints, a two-step fake environment, locally remapped mounts and manually populated worker timing. It exercises the sequential loader, but bypasses the actual Modal evaluation worker, production checkpoint sizes, successful holds, video transport and result publication.

The first full production combination could therefore encounter a resource or integration failure after final access.

**Fix:** Complete the planned production 46-arm smoke on non-final starts at 12 GiB. Exercise actual checkpoint mounts, strict scoring, audit video, worker return, publication and recovery. Require its receipt before final admission.

## P1 — correctness and fairness

### 4. Stage 1 inputs are verified but not frozen at preflight

`scripts/stage2_runner.py:98–106,227–262`, `core/stage2_data.py:47–57,230–261`, `core/stage_test_evidence.py:21–33`

Preflight validates the snapshot and discards its inventory. The runner pins paths and source files, while later operations reread the Stage 1 artifacts. A coherent replacement snapshot can pass validation without matching the snapshot originally reviewed.

The selection reader also accepts any grid-valid RFT rate. The committed selection specifies `3e-5` for RFT and `1e-4` for SFT (`experiments/05_comparison/stage1/selection.json:29–32`).

**Fix:** Seal the exact Stage 1 selection, recordings, gate recording, practice summaries, training receipts and checkpoint digests at preflight. Reverify that inventory on import, resume and final admission.

### 5. Imported anchors receive weaker recipe validation

`core/stage_evidence.py:60–106`, `core/stage2_data.py:241–249`, `infra/modal_posttrain.py:605–612`

Anchor validation checks the learning rate, steps, lineage and gates, but omits several frozen recipe parameters, including batch size, demo fraction, freeze setting, EMA and precision. The flagged RECAP-dense path explicitly checks more of these parameters.

**Fix:** Validate the complete frozen Stage 1 configuration for both imported anchors, including the SFT demo-only exception and registered compute allowance. Add negative fixtures that modify one recipe parameter while preserving internally consistent digests.

### 6. Round-one cross-sampler pairing is incomplete

`core/stage2_data.py:60–104`, `methods/recap.py:257–261,314–324`, `scripts/stage2_runner.py:285–291,314–323,355–381`

The Euler recording inherits the correct selected Stage 1 job keys. However, the runner never compares its realized settled observations and poses against the selected Flow-SDE recording. Round two has a stronger cross-treatment pairing check.

A renderer or reset discrepancy between the archived and newly collected data could survive admission.

**Fix:** Extract the selected Stage 1 replica identities, settled hashes and chunk keys from the verified recording. Compare them against the shared Euler collection before fitting any learner. Preserve the comparison receipt.

### 7. Round-two movement gates differ between learner families

`methods/stage2_online.py:236–249`, `methods/stage2_euler_train.py:601–613`, `core/stage2_evidence.py:93–104,169–173`

Euler learners require positive EMA movement relative to their round-start deployment. Flow learners only establish positive movement relative to v1. A round-two Flow deployment identical to round one can therefore pass its movement gate.

Flow movement checks also omit the executable-command finiteness check available in `methods/recap.py:697–708`.

**Fix:** Record parent-relative and v1-relative raw and EMA movement for every online learner, check finite executable commands, and enforce the common per-round movement requirement consistently.

### 8. EXPO-FT expert movement can be confused with EMA rounding

`methods/stage2_euler_train.py:451–456,572–600`

Euler EMA uses `shadow * .999 + param * .001`. Floating-point rounding can change an unchanged tensor. Expert movement is then established solely by bitwise inequality of the deployed EMA against the initial expert.

**Fix:** Use the stable interpolation already employed by Flow learners at `methods/stage2_online.py:99–100`. Independently verify raw expert movement and deployed expert movement. Add a zero-gradient, unchanged-expert negative fixture.

## P1 — runner and recovery

### 9. A refused submission can permanently strand an unsubmitted fit

`infra/modal_stage2.py:166–184`, `infra/modal_posttrain.py:393–394,521–530`

Both fit paths write `started.json` before their last failure check. If a sibling fails during setup, that check can refuse submission. Resume nevertheless treats the fit as an unreconciled worker attempt.

The collection path already distinguishes this case.

**Fix:** Archive provably unsent attempts when the final guard refuses submission, following `core/stage2_collection.py:24–35`. Retain the existing blocking behavior for ambiguous or actually submitted attempts.

### 10. RECAP-dense starts as a batch without its own production smoke

`scripts/stage2_runner.py:606–633`, `tests/test_stage2.py:1293–1343`

The first flagged RECAP-dense fits can launch concurrently across three analysis seeds. Its fixture mocks the trainer, leaving the new descriptive gate handling and production practice path unverified.

**Fix:** Run the already-counted seed-zero RECAP-dense fit and corresponding practice gate first. Verify the receipt before releasing the remaining seeds. This preserves the registered five fits without adding tuning opportunities.

### 11. Host-side edit-noise verification lacks the worker runtime guarantee

`infra/modal_app.py:44–60,147–150`, `core/stage2_euler_data.py:17–18,71–76`, `core/stage2_evaluate.py:22–34`, `scripts/stage2_run.sh:1–10`

Workers pin CPU numerical settings. The submitting host independently regenerates Torch Gaussian draws for byte-exact verification without establishing equivalent runtime behavior. The cross-worker fixture compares the two remote environments only.

This is a portability risk requiring verification. A mismatch could reject valid collections or void final starts.

**Fix:** Establish host-versus-worker golden-vector agreement before collection, or perform canonical regeneration inside the pinned runtime.

## P2 — reporting and regression coverage

- **Failed RECAP-dense telemetry.** `infra/modal_posttrain.py:571–583`, `scripts/stage2_jobs.py:64–104,166–171`. A hard gate failure exits before the Stage 2 publication wrapper runs. Recovery scans online fit journals and existing payloads, leaving this failure without a guaranteed Stage 2 payload. Persist the flagged failure payload before propagating the failure.
- **Stage 1 command-boundary regression.** `core/evaluate.py:556–593`, `scripts/collect_pool.py:14–36`, `infra/modal_posttrain.py:706–726`. Argument parsing moved outside the original failure-recording boundaries. Restore guarded parsing for runner-managed Stage 1 commands while retaining protected-destination checks.
- **Zero-step timeout risk.** `core/stage2_protocol.py:30`, `infra/modal_stage2.py:174–184`, `methods/stage2_euler_train.py:526–570`. The 120-second zero-step allocation includes full shard verification, 512 singleton replay decisions, demo preparation and multiple production reloads. Its feasibility remains unverified. Measure this explicitly on Modal before releasing the batch. Preserve the registered training caps.
- **Flag consistency.** `scripts/stage2_jobs.py:33–38,182–184`, `core/stage_audit.py:52–59,108–112`. Some practice run names and audit outputs retain bare RECAP-dense identifiers. Keep canonical machine IDs, but attach the failed-gates display label everywhere results are presented.

## Checks that passed static review

| Area | Assessment |
|---|---|
| Experiment composition | Correct 46-arm construction and five analysis seeds. |
| Pilot allocation | Six counted first trials followed by twelve remaining trials. |
| PPO rate selection | Both variants use sparse PPO’s selected rate, with the independent dense winner retained. |
| Final disjointness | Generator excludes historical resets, Stage 1 practice/final/pools including reserve seeds, and Stage 2 practice/training resets. |
| PPO-dense | Separate shaped critic targets, zero terminal potential and decision-level GAE agree with A9. |
| DSRL | Fixed variance, joint likelihood, grouped advantages and distinct one-pass sampling are implemented. |
| EXPO | Conservative twin-Q selection, base ties, terminal masking, execution-length discount and joint optimizer transaction agree with the design. |
| Analysis | Correct six-test Holm family, descriptive separation, equal-task paired effects, df=4 seed-t inference, exact McNemar and common-start bootstrap. |
| Fixture isolation | No additional direct `.git` dependency identified in the sealed Stage 2 fixture suite. |

I treated A9 as controlling the combined design, retained A8’s balanced-discordance parity rule, and preserved the explicit descriptive exception for `recap-dense (failed pre-registered gates)`.

The deterministic fixture failure and final recovery flaw independently prevent approval. Runtime compatibility, memory and timeout feasibility still require Modal evidence.

VERDICT: MUST-FIX