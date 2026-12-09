# Astra: review the reward-hacking audit (Sol S1h) (read-only, run NOTHING)

PLAN amendment A2 (experiments/05_comparison/PLAN.md). Sol's brief: notes/briefs/sol_s1h_audit.md; report:
notes/briefs/sol_s1h_report.md. Review the working-tree diff for S1h. Same scope rule as last round: MUST-FIX only
for defects reachable through the documented workflow that could bias results, waste spend or certify invalid data.
Repo-relative, file:line, <= 500 words. Check especially:
(1) the persistence steps cannot alter the primary success, the hashes, the pairing or the noise of any arm, and they
    are identical for every arm;
(2) the hold action is correct for LIBERO's action convention (delta pose + gripper sign), and stepping the inner
    env after the wrapper's success is valid;
(3) the audit selection is fixed before viewing and the replay is deterministic;
(4) cost: the extra steps and the audit job are bounded and go through the spend guard.
Verdict: PASS or MUST-FIX list.
