# S2d — Amendment A7: 5 analysis seeds; failed-gate RECAP arms are excluded, not stage-stopping

Read first: experiments/05_comparison/PLAN.md (§1.4, §1.6, A1–A6), notes/research_log.md (entries of 2026-12-11),
runs/stage1/pilot-recap-*/training.json, scripts/stage1_runner.py, core/protocols.py, core/evaluate.py,
core/stage_reporting.py, core/stage_preflight.py, infra/modal_posttrain.py, scripts/posttrain.py.

Context (user decisions 2026-12-11, made before any practice-test or final-test outcome was seen):
- Stage 1 uses **5 analysis seeds (0–4)** instead of 7.
- Sparse RECAP (`recap`) failed the pre-registered flip gate at all three pilot lrs (0.0070/0.0079/0.0053 < 0.01).
  Code was audited (no bug). User decision: **a RECAP arm that fails a gate is dropped** (no seed fits, no practice
  evaluation, no final test) and reported as "failed gate" with its numbers; the stage continues. Thresholds and
  gates are unchanged. No arm gets extra tuning.

## Required changes

1. **Seeds.** Keep the existing locks and their hashes unchanged (they pre-register 7 analysis seeds; do NOT regenerate
   or edit any lock file). Add `ANALYSIS_SEEDS = (0, 1, 2, 3, 4)` in core/protocols.py and use it everywhere the
   runner, seed workflows, practice admission, final-arm ids, final admission, analysis (df = S − 1 = 4) and reporting
   iterate over analysis seeds. Seeds 5–6 stay in the locks, unused. The pilot seed 100 is unchanged.
2. **Gate failure of a RECAP variant in the pilot = exclusion, not a stage stop.** When a pilot RECAP-variant fit
   raises the flip-gate GateFailure (or fails good>bad in pilot practice), the runner records it in a committed,
   hashed exclusion record (e.g. `experiments/05_comparison/stage1/exclusions.json` + `.sha256`, written by code,
   not by hand) with variant, lr, gate values and receipt path, and does NOT write runs/stage1/failure.json for that
   event. Any other failure (errors, non-RECAP gate failures, collapse check, parity) still stops the stage exactly as
   now. A RECAP variant is excluded if **all three** of its nonzero-lr pilot fits fail the flip gate, or if its
   selected lr then fails good>bad on the pilot practice test. If at least one lr passes, selection proceeds over
   the passing lrs only, by the existing rule.
3. **Already-recorded pilot results must be reused, not re-run.** pilot-recap-3e-5/1e-4/3e-4 already failed the flip
   gate (training.json present, no latest.pt). The runner must turn those existing receipts into the exclusion
   record without resubmitting them. All already-validated SFT/RFT/zero-step receipts must stay valid (do not
   change anything that enters their validation/fingerprints; if that is impossible, say so in the report and stop).
4. **Selection without sparse RECAP.** PLAN A4 trains dense and time-only arms at the lr sparse RECAP selected
   ("common"). With sparse excluded there is no common lr: each non-excluded RECAP variant uses its own
   pilot-selected lr (existing selection rule over its passing lrs) and is labelled **descriptive** (estimates and
   CIs vs v1 and vs RFT; no hypothesis test). Family D is dropped. No "tuned recipe" arms exist.
5. **Analysis-seed gate failure** of a non-excluded RECAP variant on any analysis seed: exclude that variant from the
   final test entirely (all seeds), record it the same way; never substitute seeds.
6. **Main Holm family** becomes the pre-registered comparisons that do not involve an excluded arm:
   SFT-continue − v1, RFT − v1, SFT-continue − RFT (3 tests, Holm at family-wise α = .05). If sparse RECAP had
   passed it would have been the original 5; implement this generally (filter the original list by exclusions).
7. **Power and cost.** Recompute the power table for S = 5 (df = 4), N = 400, main family of 3 (first Holm threshold
   .05/3) on Modal via the existing infra/modal_power path, and the cost table for 5 seeds and the actual arm count.
   Update the preflight expectations (core/stage_preflight.py) accordingly.
8. **PLAN.md:** add "A7 (2026-12-11, user decisions, before any practice- or final-test outcome)" stating 1–7 with
   the pilot numbers; mark the A5 power/cost tables as superseded by A7's (to be filled after the Modal run).
9. **Tests.** Update/add CPU tests: exclusion record from existing failed receipts (no resubmission), stage still
   stops on non-RECAP failures, ANALYSIS_SEEDS used by final-arm ids and analysis, Holm family filtering, dense
   variant selected over passing lrs only. Do NOT run tests locally and do NOT run any Python/torch locally (no local
   compute at all, not even probes); Claude runs tests on Modal.
10. **docs/usage.md:** update the runner section (exclusions, 5 seeds). Keep the command template unchanged.

## Report
notes/briefs/sol_s2d_report.md: files changed, how each item is implemented (file:line), what happens on resume of
pilot-a (which steps are reused, which run: expected = the 8 dense/time-potential pilot fits only), any receipt whose
validity changes, and the Modal cost of the power/cost recompute.
