Implemented A2 for Stage 1 practice and final evaluation, including v1.

- Every LIBERO success triggers ten steps in the underlying simulator with zero pose delta and the last commanded gripper value. The result records the predicate trace and whether it holds on step ten. Raw success, episode length, decision hashes, and pairing retain their original definitions. [Rollout](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/core/rollout.py:121)
- `--audit-videos K --audit-seed S` samples up to K valid successes per method across seeds. A separate Modal job replays the selected rows, checks success, action hash, and length, and writes MP4s and an index under `audit-videos/kK-seedS/`. A mismatch raises an error. [Audit](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/core/stage_audit.py:21)
- Analysis reports per-arm episode length median and IQR, mean absolute action, gripper flip rate, and raw and persistent success. The descriptive A2 flag triggers only when persistence drops by more than three percentage points. [Analysis](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/experiments/05_comparison/analysis.py:79)

Added tests for transient, stable, and recovered success, hold actions, frame-independent sampling, replay mismatches, and synthetic statistics. **Tests and Modal jobs remain unrun.**

Append `--audit-videos 10 --audit-seed 0` to the stage evaluation command. Use `--practice` with the analysis command for practice results. [Stage commands](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md:109)

```bash
"$PY" -B -m infra.modal_tests --spend-cap "$CAP" -q \
  tests/test_rollout.py tests/test_evaluate.py tests/test_stage_analysis.py

"$PY" -m experiments.05_comparison.analysis \
  --results "$OUT/results.jsonl" --out "$OUT/analysis.json"
```