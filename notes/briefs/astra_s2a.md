# Astra: review Sol S2a before launch (read-only, run NOTHING). <= 300 words. PASS or MUST-FIX.
Brief: notes/briefs/sol_s2a_cache96.md. Report: notes/briefs/sol_s2a_report.md. Diff: `git diff` + untracked
infra/modal_demo_cache.py, infra/modal_cache_check.py. Facts: runs/cache-check.json.
Be adversarial about:
(a) the rebuilt cache is v1's EXACT training data: same 432 Spatial episodes/52,970 frames, same decode path and 96 px
resize as ../Mujuco/train.py preprocess at REVISION; the downloaded file subset is sufficient and correct; the claimed
reason a fingerprint mismatch is expected (shard mtimes) is true per train.py; the content admission (image_size + norm +
tokenizer) is a sound acceptance test, and what it can NOT detect (e.g. image pixels) — propose a cheap extra check if
one exists (e.g. compare a few decoded frames' stats vs something v1 stores, or val split equality) ;
(b) launch-time: Modal 1.6.4 kwargs, shared loader, no ephemeral_disk, spend guard ON (no opt-out in infra/spend.py),
ephemeral volume / transfer approach valid, per-file sha256 verification, atomic publish, laptop path, cost ≤ ~$0.45;
(c) admission change in modal_posttrain is correct, recorded in receipts, and no other 128 px assumption remains
(pack_subset, training image resize, pool shards, tests, docs); README/PLAN edits accurate;
(d) the guard-test fix from notes/briefs/astra_s1z_review.md is done.
