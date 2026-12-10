Implemented Stage 1 W&B logging for all fits, RECAP critics, pool collection, practice gates, and sampler parity. Final-test metrics and selected audit videos publish only from analysis after admission and completion are verified.

Online uploads use the existing `.netrc` → Modal secret path. Upload failures replay offline under the run’s `wandb/` directory and write a separate warning receipt, preserving the hashed experiment receipts.

Updated [docs/usage.md](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md) and added [mocked tests](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_stage_wandb.py) for byte-identical artifacts, offline fallback, expected metric keys, and final-test reporting. No project code, tests, or Modal jobs were run.