Fixed both reported failures. The A5 power calculation now integrates normal tails directly, avoiding the unstable noncentral-t evaluation. The final-evaluation test now reads the lock from the fixture’s actual directory. The production lock path was correct.

Added the [parallel Stage 1 runner](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/scripts/stage1_run.sh) with five explicit phases, receipt-based resume, and per-step logs. It preserves the documented pilot reviews and defaults to 20 concurrent fits and seven seed workflows. On failure, it kills sibling process groups, stops their named Modal apps, and records the failure in `runs/stage1/failure.json`, which blocks further phases until cleared. See the [updated usage guide](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md:113).

Added regression coverage for power-curve finiteness and monotonicity across all 24 scenarios, plus stubbed Bash tests for phase order, resume, and failure cleanup.

Verification was limited to source review. No tests or Modal jobs were run.