# S3k: fix notes/briefs/review_full_f45_out.md on HEAD ec7fd37
Items 1 and 3 were addressed in S3j (ec7fd37): verify they now meet the review's fix exactly; finish anything missing. Then fix items 2, 4–11 and all P2 items exactly as prescribed, with tests. For item 10, RECAP-dense gets its own one-seed production smoke before its batch (same smoke-before-batch rule as every method).
Report per item: file:line + test. No claims of passing tests.

## Agent rules (read first)
- You MAY use read-only shell commands: cat, sed -n, rg/grep, ls, find, nl, head, tail, git show/diff/log/status. Edit with your patch tool.
- You must NOT execute project code: no python, pytest, pip, torch, simulator, modal. Claude runs tests on Modal.
- Non-interactive: do not ask or wait; decide per the designs and notes/INTEGRITY.md; note decisions in your report.
