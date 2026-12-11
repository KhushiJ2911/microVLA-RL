# S3l: fix every must-fix and P2 item in notes/briefs/review_s3k_out.md (HEAD 9c6f452), exactly as prescribed, with tests.
Spend guard principle (keep): conservative, never credits; billing high-water mark must never decrease capacity (use max of observed billed totals); the transition gap from the old ledger must be covered conservatively (e.g. seed the new ledger with the measured project spend from complete billing hours since 2026-12-08 plus any still-recent receipts from the old ledger, read-only — never modify the old ledger file).
Report per item: file:line + test. No claims of passing tests.

## Agent rules (read first)
- You MAY use read-only shell commands: cat, sed -n, rg/grep, ls, find, nl, head, tail, git show/diff/log/status. Edit with your patch tool.
- You must NOT execute project code: no python, pytest, pip, torch, simulator, modal. Claude runs tests on Modal.
- Non-interactive: do not ask or wait; decide per the designs and notes/INTEGRITY.md; note decisions in your report.
