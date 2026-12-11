# S3j: fix notes/briefs/review_s3g_out.md items 1–4 on merged HEAD f45ecac
1+2 (spend guard): replace the crediting/reconciliation logic with the SIMPLEST CONSERVATIVE design (Claude's decision, safer than crediting):
  projected = project_billed_complete_hours (microvla-* apps, from 2026-12-08 UTC, from `modal billing report`) + sum of ALL reservations/receipts whose work may not yet be fully reflected in complete billing hours (keep each receipt at its full reserved-or-measured amount, whichever is larger, until 2 full billing hours after the job finished) + the new submission's estimate.
  Never subtract or credit billing increases against receipts. It may over-count briefly; that is intended. Fail closed if billing is unreadable.
  Ledger: do NOT migrate or rewrite the old workspace-scoped ledger file. Use a NEW separate ledger file for the project-scoped guard (e.g. ~/.local/state/microvla-rl/modal-spend-project.json) created fresh; the old file stays untouched forever. Stage 1 code paths in other checkouts keep using the old file.
  Tests: delayed report, overlapping jobs, hour boundary, unreadable billing → refusal, old ledger untouched.
3: fix the dispatcher fixture as prescribed.
4: add the production-sized 46-arm evaluation smoke as a runner step on non-final practice starts (actual worker, real checkpoints, audit video path), recording completion, peak memory, elapsed time and cost; final evaluation refuses to start without its passing receipt.
Report per item: file:line + test. No claims of passing tests.

## Agent rules (read first)
- You MAY use read-only shell commands: cat, sed -n, rg/grep, ls, find, nl, head, tail, git show/diff/log/status. Edit with your patch tool.
- You must NOT execute project code: no python, pytest, pip, torch, simulator, modal. Claude runs tests on Modal.
- Non-interactive: do not ask or wait; decide per the designs and notes/INTEGRITY.md; note decisions in your report.
