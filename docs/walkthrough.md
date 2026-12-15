# A short walkthrough of the project

## The question

“I had a small flow-matching VLA that already solved many LIBERO-Spatial tasks. I wanted to learn how to improve it from its own experience, and whether policy gradients bought anything beyond imitating successful attempts.”

The original microVLA model and its improved supervised recipes live in the [base repository](https://github.com/KhushiJ2911/microVLA). Its stronger supervised checkpoint is not an RL result. This repo's completed comparisons start from v1.

## Walk through one completed comparison

Open [experiment 03](../experiments/03_grpo_vs_online_rft). Explain why deterministic flow generation does not directly provide a tractable action likelihood for PPO. Show [the stochastic transition and replay code](../core/policies.py) and [group-relative advantages](../methods/grpo.py).

Then open [the held-out result JSON](../experiments/03_grpo_vs_online_rft/results/test_bench20-49.json): v1 solved 201/300, RFT 213/300, and GRPO 214/300. GRPO and RFT had almost balanced disagreements. The experiment did not demonstrate a policy-gradient advantage.

## Show what the average hides

Open [experiment 04](../experiments/04_offline_recap_vs_rft). Matched RFT solved 448/600 versus v1's 428/600. It gained 65 starts and lost 45. The paired interval includes zero, and there is only one training seed. Learning new successes while losing old ones is a more informative story than showing only the 74.7% headline.

Explain why RECAP was interesting: failures can contain useful actions, and a condition-dependent policy might use them. Then show the condition-flip measurement and the corrected trainability explanation. The result exposed a concrete issue to investigate; it did not establish that the general method fails.

## Show the later work honestly

Open [experiment 05](../experiments/05_comparison). PPO, shaping, DSRL and EXPO have implementations and pilot receipts. The complete comparison was blocked because several fits hit the KL stopping target before meeting the required update budget. There is no final ranking to claim.

Open [diagnostics](diagnostics.md) to show how the follow-up narrowed the questions: reward affects an optimizer step, unfreezing vision did not establish a reliable benefit under the tested recipe, and sampler transfer did not explain all the small gains.

## What I would change next

“First I would isolate the demonstration objective: full chunks versus the executed-prefix mask, under matched training and paired evaluation. Then I would test reward updates against a no-reward control with the same data and optimization budget. I want to know which signal improves behavior before expanding the method sweep.”

## Questions to be ready for

- **Is RFT policy-gradient RL?** Its reward selects trajectories; its optimizer is supervised flow regression. It is a reward-filtered imitation baseline.
- **Why paired evaluation?** It records which shared starts were gained or lost and reduces noise from different starts. Co-location also controls host-dependent simulator settling.
- **What does a significant result require?** A pre-specified comparison with uncertainty, adequate independent starts and training seeds, and a held-out evaluation. Pilot selection scores do not provide that evidence.
- **What is the main likelihood caveat?** The Gaussian density is conditional on one recorded stochastic transition. When the surrounding deterministic solver changes, it is not the full changing-policy trajectory ratio.
- **What did you learn from failure?** Check conditioning sensitivity, source/checkpoint identity, actual deployed action movement, and reward attribution before buying a large evaluation.
