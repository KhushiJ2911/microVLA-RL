# S3m: resolve notes/briefs/review_s3l_out.md by SIMPLIFYING the spend-guard transition (Claude's decision)
Remove all migration/seeding logic from the old workspace ledger. New rule:
- The project guard uses only its own ledger (modal-spend-project.json). If that file does not exist, create it empty; if it exists, keep its billing high-water mark (never lower it).
- Before any submission, read the OLD ledger (~/.local/state/microvla-rl/modal-spend.json) read-only. If it has ANY reservation that is incomplete, or completed less than 3 hours ago, REFUSE the submission with a clear message (those charges may not be in complete billing hours yet). Otherwise ignore the old ledger entirely: all its work is already in complete billing hours.
- projected = max(high-water mark, project billed from complete hours since 2026-12-08 UTC for microvla-* apps) + every new-ledger receipt/reservation (full reserved-or-measured amount, larger of the two) whose job is incomplete or finished < 2 full billing hours ago + the new estimate. Never credit/subtract. Fail closed if billing unreadable.
- Never write the old ledger.
Update tests accordingly (remove migration tests, add: old ledger recent/incomplete → refuse; old ledger stale → ignored and untouched; high-water mark never decreases; decreasing billing report doesn't reopen capacity).
Report: file:line + tests. No claims of passing tests.

## Agent rules (read first)
- You MAY use read-only shell commands: cat, sed -n, rg/grep, ls, find, nl, head, tail, git show/diff/log/status. Edit with your patch tool.
- You must NOT execute project code: no python, pytest, pip, torch, simulator, modal. Claude runs tests on Modal.
- Non-interactive: do not ask or wait; decide per notes/INTEGRITY.md; note decisions in your report.
