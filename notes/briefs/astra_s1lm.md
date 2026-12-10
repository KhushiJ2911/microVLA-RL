# Astra: review Sol S1l (A3–A5 dense/placebo build) + S1m (wandb logging) (read-only, run NOTHING)

Briefs: notes/briefs/sol_s1l_dense.md, notes/briefs/sol_s1m_wandb.md; reports: notes/briefs/sol_s1l_report.md,
notes/briefs/sol_s1m_report.md. PLAN amendments A3–A5 are authoritative. Review the working-tree diff since commit
0c63bd4. Scope: MUST-FIX for documented-workflow defects that could bias results, break fairness between the RECAP
arms, waste spend or certify invalid data. Check especially: Φ implementation vs A4/A5 (names, grasp, hover,
z_target, release); logging cannot change actions/hashes/pairing; the shared affine critic encoding; the placebo fold
isolation; the common-lr rule; 36-arm admission and the timeout change; Holm families; seeds 0–6, N=400, practice 100
vs 200; wandb is read-only on results and nothing from the final leaks before completion. <= 600 words, file:line.
Verdict: PASS or MUST-FIX list.
