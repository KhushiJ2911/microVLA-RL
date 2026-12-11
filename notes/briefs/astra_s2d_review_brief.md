# Astra review — S2d Amendment A7 (read-only; do NOT run any Python/torch/tests locally — no local compute)

Review the uncommitted diff (`git diff`, plus new core/stage_exclusions.py) against the brief
notes/briefs/sol_s2d_amendment_a7.md and Sol's report notes/briefs/sol_s2d_report.md. Ignore
infra/modal_flip_diagnostic.py (already reviewed PASS).

Check with file:line evidence:
1. Fairness: thresholds and gates unchanged; no arm gets extra tuning; exclusions are decided only from gate
   receipts, never from practice/final success except the pre-registered good>bad check; no seed substitution.
2. Resume safety: on pilot-a resume, are the 3 existing sparse RECAP failure receipts adopted without resubmission,
   and do all validated SFT/RFT/zero receipts and the locks stay valid (no fingerprint/lock change)? Will exactly the
   8 dense/time-potential pilot fits run? What happens with the existing runs/stage1/failure.json (flip failure)?
3. Non-RECAP failures still stop the stage; the spend guard (assert_no_failure, reserve) is not weakened.
4. ANALYSIS_SEEDS used consistently (runner, seed workflows, practice admission, final-arm ids, final admission,
   analysis df = 4, reporting); seeds 5–6 never trained or evaluated; locks untouched.
5. Holm family filtering; descriptive-only shaped variants at their own passing lr; family D dropped; analysis
   correct for 3 tests.
6. Exclusion record integrity (written by code, hashed, cannot be silently edited or bypassed).
7. Any bug or path where the overnight run could fail midway (disk, RAM unchanged: --max-parallel 3).
End with one line: PASS, or MUST-FIX with a numbered list.
