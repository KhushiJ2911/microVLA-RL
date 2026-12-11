# S3h: fix every must-fix in notes/briefs/astra_s3d_review_out.md (review of DSRL/EXPO/EXPO-FT, 41-arm 800-start final)
Worktree: this directory (branch phase2-stage2). Apply each item exactly as prescribed, adapted to current HEAD (which also contains S3f fixes), with tests. Another coder is concurrently adding PPO-dense and a project-only spend cap in ../microVLA-RL-dense (methods/ppo_dense.py, infra/spend.py, infra/project_billing.py); avoid touching those files. Report per item: change (file:line) and test. No claims of passing tests.

## Agent rules (read first)
- You MAY and SHOULD use read-only shell commands to inspect files: cat, sed -n, rg/grep, ls, find, nl, head, tail, git show/diff/log/status. You may edit files with your patch tool.
- You must NOT execute project code: no python, pytest, pip, torch, simulator, modal, or anything that runs the project. Claude runs all tests on Modal.
- Do not ask for approval or wait for answers: this is a non-interactive run. Make the best decision per the design and notes/INTEGRITY.md, and note it in your report.
- Follow notes/INTEGRITY.md (binding).
