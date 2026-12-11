# S2d4 — fix all four MUST-FIX items in notes/briefs/astra_s2d3_review.md, at the root

Read notes/briefs/astra_s2d3_review.md (and earlier astra_s2d_review.md, astra_s2d2_review.md). Fix items 1–4, and
fix them structurally so this class of issue cannot recur:
- ONE canonical-evidence validator used for every exclusion event type (flip, good>bad, analysis-seed): it derives
  the receipt/summary path itself from (variant, seed, lr, phase) via the runner's canonical layout — never from the
  event — and validates the full registered recipe (all OFFLINE_SETTINGS fields, label lr/dropout, critic config,
  precision bf16, gpu_seconds_cap and recorded GPU time within it, committed input digests).
- ONE guard, called before packing or reserving in every training/evaluation entry point (runner and standalone),
  that refuses any --out that is a registered trial directory or contains a registered receipt, and that handles an
  already-registered trial by returning/exiting cleanly WITHOUT writing a fatal stop marker.
Add regressions for each Astra item, and assert the next pilot-a resume remains admissible after a rejected retry.
Keep scope to these. Do not change locks or anything entering the validation of the existing SFT/RFT/zero-step
pilot receipts. Do NOT run any Python, torch or tests locally (no local compute at all). Append an S2d4 section to
notes/briefs/sol_s2d_report.md with file:line.
