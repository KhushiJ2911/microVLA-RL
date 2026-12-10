Fixed all three Astra findings. Stage 1 commands now record the first gate or step failure in the shared `runs/stage1/failure.json`. Failed gates save their telemetry locally after recording the marker. Standalone final analysis exits nonzero if publication is enabled and any of the seven results-bound seed receipts is missing or invalid. [Shared failure helper](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/spend.py:55) · [Analysis receipt check](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/experiments/05_comparison/analysis.py:262)

**All 10 paid Modal submission sites** now call `assert_no_failure()` immediately after setup and before submission.

| Work | Submission sites |
|---|---|
| Post-training | [GPU fit](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_posttrain.py:447), [GRPO check](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_posttrain.py:444), [DSRL fit](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_posttrain.py:557) |
| Rollouts | [Pool and evaluation waves](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_app.py:362), [Benchmark waves](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/core/bench_rollout.py:31) |
| SFT | [GPU sweep spawn](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_sft.py:168) |
| Publication | [W&B uploader](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_wandb.py:60) |
| Preflight | [Power](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_power.py:37), [Demo progress](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_progress.py:101), [Pytest worker](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_tests.py:115) |

Added an AST-based CI test that discovers Modal submission sites and fails if any lacks the adjacent shared guard. Added or extended regressions for first-failure preservation, practice and selection gate ordering, an uploader startup race, and a missing analysis receipt. [Submission audit test](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_modal_submission_guards.py:42) · [Practice gate test](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_evaluate.py:972) · [W&B and analysis tests](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_stage_wandb.py:70)

Verification was source inspection only. No project code, tests, or Modal jobs were run.