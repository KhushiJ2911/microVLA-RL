# Astra: fairness red-team of the full experiment list (read-only, run NOTHING)

Read experiments/05_comparison/EXPERIMENTS.md and PLAN.md, and the dense-reward reports
(/home/keyu/Documents/ChatGPT/Mujuco/reports/Dense reward design for VLA RL.md and
/home/keyu/Documents/ChatGPT/Mujuco/reports/Why VLA RL avoids dense rewards.md). The user wants every comparison to be
fair enough to draw conclusions, and no compute wasted. Find: (1) any unfairness between arms (data, demos, budget,
tuning, sampler, evaluation, reward); (2) any conclusion §5 claims that the design does not support, or a needed
conclusion it cannot support; (3) any spend that buys nothing or could be cut without hurting fairness; (4) problems
in the dense-reward design (theory: γ=1 PBRS on RECAP's −1/step reward; Φ terminal = 0; shuffled-Φ control validity;
GRPO-graded labelling; tuning parity); (5) the cross-stage Option A vs B. <= 600 words, file:line where possible.
Verdict: PASS or MUST-FIX list, plus your recommendation on Option A/B.
