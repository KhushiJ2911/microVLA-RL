# Astra: review the spend/test diffs and red-team the PLAN (read-only, run NOTHING locally)

You are the reviewer and red team (notes/phase2_spec.md). Do not execute Python, pytest or anything else; read only.
Repo-relative paths. Mark findings MUST-FIX or NOTE, concrete, file:line. <= 900 words total.

A. Diff review (`git diff` on the working tree): infra/spend.py + tests/test_spend.py (fixes your earlier
   double-count finding: in-flight billing credited via billed_while_running; RECEIPT_MARGIN 1 per spec) and
   infra/modal_tests.py + infra/modal_app.py + tests/test_modal_sources.py (pytest on Modal). Is the double count
   gone in all orderings, including concurrent sessions? Can the projection ever fall below actual billing? Any
   regressions? Tests are running on Modal now; Claude will report results separately.

B. Red-team experiments/05_comparison/PLAN.md (DRAFT v1) hard. It must survive senior robot-learning reviewers and
   follow the spec. In particular:
   1. Power analysis (§3): is sqrt(tau^2 + q/N) right for a per-seed task-stratified paired difference? Is q=.20
      justified for method-vs-v1 pairs? Is using the camera-shift diff SD (3.8-5.0, from-scratch seeds) as the
      upper reference sound? Would the spec's 5 seeds be honest to present as able to detect 4 points?
      Propose the cheapest design that genuinely reaches ~80% power after Holm, or say what to claim instead
      (e.g. MDE, equivalence bounds).
   2. Fairness: same demos, same env budget, same update budget, equal tuning (only shared lr tuned; RECAP's
      extra knobs fixed at defaults: is that fair to RECAP or to the others?). SFT-continue as a control: right
      budget? Does RFT's/RECAP's critic fit time count against the update budget?
   3. Is v1 evaluated once enough, given it is deterministic per start+noise? Any pairing subtlety?
   4. Pilot seed and tuning on the practice test: leakage? Winner's-curse issues?
   5. Cost table (§4): sanity-check against the stated per-episode rates; anything missing (critic fits, gates,
      image builds, failed-run retries)?
   6. Anything in the spec that the PLAN fails to cover.
   Give concrete text changes for every MUST-FIX.

End with: A verdict (PASS / MUST-FIX list) and B verdict.
