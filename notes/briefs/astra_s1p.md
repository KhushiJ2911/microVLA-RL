# Astra: review Sol S1p (test fixes + parallel Stage 1 runner) (read-only, run NOTHING)
Brief: notes/briefs/sol_s1p.md; report: notes/briefs/sol_s1p_report.md. Review the diff for S1p and the rename
`recap-placebo` → `recap-time-potential` (done by sed by the orchestrator; check it is complete and consistent).
Focus on scripts/stage1_run.sh: identical outputs to the documented sequential commands; first-failure kill of
siblings and their Modal apps; failure record blocks later phases; resume never repays a completed paid step;
the spend cap passed to every paid step; the pilot stops after pilot-a and pilot-b for user review; concurrency
cannot double-reserve or overrun the cap. Same scope rule. <= 450 words, file:line. Verdict: PASS or MUST-FIX.
