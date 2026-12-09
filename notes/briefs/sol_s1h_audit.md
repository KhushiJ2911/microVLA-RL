# Sol S1h: reward-hacking audit (PLAN amendment A2)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read experiments/05_comparison/PLAN.md
amendment A2. Implement it for the stage evaluation (practice and final), identically for every arm, v1 included:
1. **Success persistence:** when `is_success` first fires, record the success as today (the primary metric is
   unchanged). Then continue stepping the **underlying** LIBERO env for 10 steps (the lerobot wrapper may terminate
   on success; step the inner env and query its success predicate directly), with a hold action: zero delta-pose
   and the gripper at its last commanded value. Record `persistent_success` (the predicate is true at the end of
   the 10 steps) and the per-step predicate trace. Non-successful episodes get persistent_success=false. Hashes
   and pairing must be unaffected, because the hold steps come after the decision stream ends.
2. **Video audit:** an option `--audit-videos K --audit-seed S`. After the run, it picks K successful episodes per
   method (all seeds pooled) using a fixed RNG, **from the results rows only**, without looking at the frames.
   It re-renders them deterministically (same start and noise) in a small separate Modal job and saves mp4s plus
   an index. It must not change any outcome. Verify that each re-rendered episode reproduces the recorded
   success, actions hash and length. A mismatch is an error.
3. **Descriptive stats** in analysis.py, per arm:
   - episode-length distribution (median, IQR);
   - mean |action|;
   - gripper-flip rate;
   - raw vs persistent success with their difference;
   - the A2 flag (persistent more than 3 points below raw).
   These are reported, not tested.
Tests: persistence on a fake env (a transient success → persistent false; a stable one → true); the hold action
shape and gripper; audit selection is deterministic and independent of the frames; replay mismatch raises; stats on
synthetic rows. Report changes, tests, commands. Run nothing.
