# Full review of merged Stage 2 combined experiment (commit f45ecac)
Read-only reviewer. A coder is concurrently editing the working tree (spend guard, a dispatcher fixture, a 46-arm smoke step); review the COMMITTED state with `git show f45ecac:<path>` and `git diff phase2-comparison..f45ecac`. Ignore infra/spend.py details (being replaced) except its interface.
Scope: everything for a fair, correct, crash-free run of 46 arms (v1; SFT, RFT, RECAP-dense flagged; GRPO, PPO, PPO-dense, DSRL, EXPO, EXPO-FT) × 5 seeds, 800-start final, 18 pilot trials. Designs: notes/briefs/astra_stage2_design_final.md, astra_s3c_design_out.md, astra_s3e_dense_ppo_out.md; rules notes/INTEGRITY.md; PLAN.md A8/A9.
Hunt for: (1) anything that crashes on Modal at first use (imports, signatures, missing files, fixtures needing .git, test timeouts); (2) unequal treatment between methods; (3) algorithm bugs; (4) final lock disjointness/pairing; (5) analysis/Holm; (6) runner phase/resume/failure logic; (7) Stage 1 regressions.
Rank must-fix (P0 crash/unfair first) with file:line and fix. End with exactly one line: VERDICT: PASS or VERDICT: MUST-FIX.

## Agent rules (read first)
- You MAY use read-only shell commands: cat, sed -n, rg/grep, ls, find, nl, head, tail, git show/diff/log/status. Edit with your patch tool.
- You must NOT execute project code: no python, pytest, pip, torch, simulator, modal. Claude runs tests on Modal.
- Non-interactive: do not ask or wait; decide per the designs and notes/INTEGRITY.md; note decisions in your report.
