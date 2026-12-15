# Methods and the questions behind them

The base policy learns a velocity field that transports Gaussian noise into an action chunk. With demonstration actions `a`, noise `eps`, and time `t`, supervised training regresses `v_theta((1-t)*a + t*eps, t, obs)` toward `eps-a`. Deployment integrates the field with Euler steps. See [the policy interface](../core/policies.py).

## SFT: establish the baseline

[Implementation](../methods/sft.py) · [experiment 01](../experiments/01_sft_demo_curve)

Train on expert action chunks before asking whether reward adds anything. The demo-count curve checks how much competence the starting model has. Continued-SFT controls later ask whether additional optimization alone explains a post-training gain.

The original base trainer supervises a full 16-action demonstration chunk. Recent post-training replay masks to the executed prefix, including its demonstration branch. Those objectives differ. Full-chunk versus masked demo supervision remains a useful prospective ablation; the existing freezing diagnostic does not settle it.

## RFT: can successful practice improve imitation?

[Implementation](../methods/rft.py) · experiments [02](../experiments/02_first_rft_awr), [03](../experiments/03_grpo_vs_online_rft), [04](../experiments/04_offline_recap_vs_rft)

Collect rollouts, discard failures, and apply the flow loss to successful executed prefixes, mixed with expert demos. The reward filters the dataset; the update itself is supervised imitation. This makes RFT an important comparator for policy-gradient RL.

A successful episode can contain poor intermediate actions. A failed episode can contain a useful grasp. RFT does not assign credit at that level. Offline matched RFT also uses a pooled dataset, so it should not be described as an identical online budget comparison with every earlier run.

## AWR: weight actions rather than reject entire episodes

[Implementation](../methods/awr.py) · [experiment 02](../experiments/02_first_rft_awr)

Estimate advantages and use exponentially weighted flow regression, with the implementation's normalization and clipping. This can use graded weights instead of a binary keep/discard decision. The early comparisons did not establish an advantage over RFT. Those runs are historical exploratory evidence, not part of the later completed held-out comparisons.

## RECAP: request useful behavior explicitly

[Labels and training](../methods/recap.py) · [conditioned policy](../methods/recap_policy.py) · [experiment 04](../experiments/04_offline_recap_vs_rft)

Fit a cross-fitted value model, estimate short-horizon improvement, label decisions good or bad, and train a condition-dependent flow policy on all episodes. Request the good condition at deployment. This is a simplified local implementation, not a reproduction of the complete π*0.6 system.

In experiment 04 the condition was a learned offset on an instruction token. Flipping it barely changed actions. The offset was trainable: the earlier frozen-embedding explanation was corrected. Later variants condition the action expert more directly and test condition sensitivity before evaluation. Their registered gates still failed, including the required good-over-bad direction for the dense variant. Preserve the label **recap-dense (failed pre-registered gates)**.

## GRPO: learn from relative outcomes

[Implementation](../methods/grpo.py) · [experiment 03](../experiments/03_grpo_vs_online_rft)

Four attempts from a shared start provide a group-relative success advantage. All-success and all-failure groups have zero reward contrast. The clipped update compares the current and behavior-policy Gaussian likelihoods at a recorded stochastic denoising transition, mixed with a demo loss.

This is an exact conditional density for that transition. It is not an exact importance ratio for the whole action-generation process when surrounding deterministic solver steps also change. That limitation matters when interpreting a Flow-SDE surrogate or transferring to Euler deployment.

## PPO: replace group-relative credit with a critic

[Value fitting and GAE](../methods/ppo.py) · [shared actor update](../methods/stage2_online.py) · [experiment 05](../experiments/05_comparison)

Cross-fit a value baseline on frozen policy features, construct generalized advantages, and use the clipped Flow-SDE objective. GRPO ranks sibling episode outcomes; PPO estimates decision-level advantages with a critic. Both still face sparse terminal feedback and the same surrogate-likelihood limitation.

The Stage 2 pilot enforced a KL target and a required accepted-update budget. Several fits stopped at the target early and therefore failed admission. A stopped fit is not evidence that the method is numerically broken, and it is not a completed benchmark.

## PPO-dense: add progress information

[Reward transformation](../methods/ppo_dense.py) · [simulator potential](../methods/progress.py)

Shape rewards with `r + Phi(next) - Phi(now)` and set terminal potential to zero. At discount one, total shaped return is the original return minus starting potential. This preserves trajectory ordering from a common start. It uses privileged simulator information during training; evaluation still scores ordinary task success.

With an exact shifted value baseline, sparse and shaped advantages can agree. The practical difference depends on baseline approximation. The pilot does not establish that dense rewards generally help or fail.

## DSRL: learn where the frozen policy starts in noise space

[Implementation](../methods/dsrl.py) · [Euler training](../methods/stage2_euler_train.py)

Keep v1 fixed. Learn a state-conditioned mean for its input Gaussian noise and optimize a clipped latent-policy objective with a prior penalty and demo regularization. The local variance is fixed. This tests adaptation through noise selection rather than changing the VLA weights. Pilot practice results exist; a completed final result does not.

## EXPO and EXPO-FT: edit a proposal, then choose

[Implementation](../methods/expo.py) · [training](../methods/stage2_euler_train.py) · [deployment](../methods/stage2_euler_policy.py)

Generate a base action prefix and one bounded Gaussian edit. Twin Q networks score the candidates. EXPO freezes the base; EXPO-FT additionally applies supervised action-expert updates. This repo's names refer to these local variants, not a claim to faithfully reproduce an external EXPO system.

Small Q differences can change candidate selection. An action-change gate therefore does not by itself prove that useful ranking was learned. The audit identifies this as a reason to test reward attribution and critic ranking directly.

## “Xplore”

The reconstruction request mentioned Xplore. No separate implementation, experiment record, or result under that name was located in the inspected RL worktrees. Its status is **unverified**. It is not included as a completed method or treated as an alias for EXPO or DSRL.
