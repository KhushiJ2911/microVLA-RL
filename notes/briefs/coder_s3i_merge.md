# S3i: resolve merge conflicts + fix review_s3f findings
Worktree: this directory. A `git merge stage2-dense-ppo` is in progress with conflicts in: docs/usage.md, notes/research_log.md, scripts/stage2_runner.py, tests/test_expo.py, tests/test_spend.py. Both sides are wanted:
- ours (phase2-stage2 HEAD 9801957): S3f + S3h fixes (S3b and S3d review items) for DSRL/EXPO/EXPO-FT, runner, journals, etc.
- theirs (stage2-dense-ppo 64db154): PPO-dense arm (46-arm final, 6th Holm contrast PPO-dense − PPO) + project-only spend cap (microvla-* apps from 2026-12-08).
1. Resolve every conflict keeping both sides' intent; remove all conflict markers; check non-conflicting auto-merged files are coherent too (e.g. arm counts 46 everywhere, cost model, analysis, docs). Do NOT run git commands that modify state (Claude commits); just edit files.
2. Then fix every must-fix in notes/briefs/review_s3f_out.md that is still open after S3h (check each against current code; note in the report which were already fixed and where).
Report: conflict resolutions (file and what you kept), each review item (file:line + test). No claims of passing tests.

## Agent rules (read first)
- You MAY use read-only shell commands: cat, sed -n, rg/grep, ls, find, nl, head, tail, git show/diff/log/status. Edit with your patch tool.
- You must NOT execute project code: no python, pytest, pip, torch, simulator, modal. Claude runs tests on Modal.
- Non-interactive: don't ask or wait; decide per the designs and notes/INTEGRITY.md; note decisions in your report.
