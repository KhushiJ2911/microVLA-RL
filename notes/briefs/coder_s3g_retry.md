# S3g retry: finish PPO-dense + project-only spend cap
Your previous attempt wrote partial work (infra/project_billing.py, infra/spend.py, methods/ppo_dense.py, tests, PLAN A9) but stopped because you thought you could not read files. You CAN read files (see rules). Finish the job described in notes/briefs/astra_s3g_code_dense.md (including its Addendum: project spend counts `microvla-*` apps from **2026-12-08T00:00 UTC**, not 2026-11-15; fix that constant), implementing notes/briefs/astra_s3e_dense_ppo_out.md fully: runner/protocol registration, training path, round-2 Φ geometry recording, analysis (PPO-dense − PPO as 6th Holm contrast), 46-arm × 800 final, cost model, docs, tests. Review your existing partial edits first. Keep shared-file edits (runner, protocol, analysis) minimal and clearly delimited: another coder is concurrently editing those in ../microVLA-RL-stage2 and Claude will merge.
Report: files changed, file:line per requirement, tests. No claims of passing tests.

## Agent rules (read first)
- You MAY and SHOULD use read-only shell commands to inspect files: cat, sed -n, rg/grep, ls, find, nl, head, tail, git show/diff/log/status. You may edit files with your patch tool.
- You must NOT execute project code: no python, pytest, pip, torch, simulator, modal, or anything that runs the project. Claude runs all tests on Modal.
- Do not ask for approval or wait for answers: this is a non-interactive run. Make the best decision per the design and notes/INTEGRITY.md, and note it in your report.
- Follow notes/INTEGRITY.md (binding).
