# S3f: fix Astra's S3b review (notes/briefs/astra_s3b_review_out.md, all ranked must-fixes P0–P2)
Work only in this worktree (branch phase2-stage2, HEAD bd006be includes your S3d). Run NOTHING locally. Edit files only.
Apply every must-fix exactly as Astra prescribes, adapted to the current S3d code (41 arms, 800 starts); add/repair tests; Stage 1 tests must still pass unchanged in meaning. Another agent is adding PPO-dense and a per-app spend cap in a separate worktree (files: methods/ppo.py, infra/spend.py, protocol/runner registration) — keep your edits to those spots minimal to ease merging.
Report per item: change (file:line) and test. No claims of passing tests.
