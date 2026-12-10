# Astra: review PLAN amendments A3 + A4 (read-only, run NOTHING)

Read experiments/05_comparison/PLAN.md amendments A3 and A4 (end of file), your fairness review
notes/briefs/astra_experiments_review.md, and methods/recap.py (critic fit, advantage_labels). Check: does A4
resolve your items 1–3 for Stage 1? Specifically: (a) is the soft-target BCE mapping of y' = success − Φ a valid,
loss-matched counterpart of the sparse critic, and is A' correct (terminal mask, lookahead, Φ(end)=0)? (b) is the
time-only placebo a valid control (fold isolation, leakage, scale)? (c) Φ definition holes (grasp check, drawer task,
distractor, lowering phase, z_target) and hackability; (d) is the primary common-lr / secondary tuned-recipe rule
sound; (e) A3: anything that breaks with 7 seeds, N = 400 or 10 practice starts per task (code constants, power).
Also say what code changes Sol needs. <= 500 words, file:line. Verdict: PASS or MUST-FIX list.
