# Astra: re-review after Sol S1e (read-only, run NOTHING)

Your last review: notes/briefs/astra_s1d_review.md (items 3, 4, selection path, cost). Sol's brief:
notes/briefs/sol_s1e.md; report: notes/briefs/sol_s1e_report.md. Review the working-tree diff. Repo-relative
paths, file:line, MUST-FIX or NOTE, <= 500 words.
1. Are shard validation (finite prefixes, s2 vs t_index and the locked scale, finite mu/logp, device on receipt
   reuse), the pinned critic budget, and the single authoritative selection closed in production paths? Do the
   tests fail without the fixes?
2. The practice-starts-per-task knob: is the subset deterministic? Is it refused unless it equals the PLAN value?
3. Final pre-spend audit. From lock creation → pilot pool → pilot practice gates → freeze → seed pools → fits →
   per-seed gates → final test → analysis: is there **any remaining fairness or validity gap**? List anything a
   senior reviewer would attack.
Verdict: PASS or MUST-FIX list.
