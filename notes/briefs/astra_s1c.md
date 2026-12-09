# Astra: review Sol S1c (read-only, run NOTHING)

Reviewer/red team per notes/phase2_spec.md. Read only. Repo-relative paths, file:line, MUST-FIX or NOTE, <= 900 words.
Sol's brief: notes/briefs/sol_s1c.md (+ notes/briefs/sol_s1b_protocol_analysis.md); report: notes/briefs/sol_s1c_report.md.
The PLAN changed since your last look: experiments/05_comparison/PLAN.md §1.3a (shared round 1, Flow-SDE pool,
DSRL own round 1 on identical starts, pool-sampler parity gate), S = 8 seeds (0..7), pilot 100.
Review the full working-tree diff (`git diff` plus the new files scripts/collect_pool.py,
experiments/05_comparison/analysis.py, tests/test_stage_*.py, and core/protocols.py changes).

Priorities:
1. Did Part A fully close your three S1a MUST-FIXes (gate promotion, seed/v1 binding, β identity)?
2. Locks:
   - Are they disjoint from each other and from every phase-1 start (check the exclusion sources)?
   - Are they deterministic and hashed?
   - Can final.json be created without exposing its contents?
   - Is the round-1 preselection of 200 groups made before outcomes and recorded?
3. Pool collection with Flow-SDE: does it record everything for GRPO/PPO reuse, and does it reproduce v1
   behaviour except for the single stochastic step? Are seed → noise → reset mappings fixed by the lock?
4. 25-arm evaluation: are all arms of a start in one container? Is the noise identical across arms? Are mismatches
   voided for every arm? Is the timeout adequate? Are v1's outcomes reused correctly across comparisons?
5. analysis.py vs PLAN §1.6, exactly:
   - task-stratified d_s; d̄ with the seed-t CI (df = S − 1) and the two-sided t-test;
   - Holm over the 5-comparison family;
   - within-seed McNemar; the two-way bootstrap (seeds × starts within task, pairing preserved);
   - verdicts in either direction, and no equivalence claims.
   Are the synthetic tests hand-checkable and correct? Is there any way the analysis could silently drop seeds or
   arms?
6. `python -m experiments.05_comparison.analysis`: is a package name starting with a digit importable this way?
7. Any fairness leak between methods: data, demos, budget, tuning, gates, or evaluation.
Verdict: PASS or MUST-FIX list.
