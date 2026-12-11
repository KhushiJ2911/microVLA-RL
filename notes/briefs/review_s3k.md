# Re-review: commit 9c6f452 vs your review notes/briefs/review_full_f45_out.md
Read-only. Use cat/sed/rg/git show/git diff freely; do NOT execute project code. Non-interactive. Rules: notes/INTEGRITY.md.
Diff: `git diff f45ecac..9c6f452`. Check every item (1–11, P2) is truly fixed with a meaningful test, and look for regressions or new crash risks introduced by these changes (including infra/spend.py new conservative project guard with a new ledger file). Rank must-fix with file:line and fix. End with exactly one line: VERDICT: PASS or VERDICT: MUST-FIX.
