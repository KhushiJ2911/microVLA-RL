# Astra: quick pre-launch review of infra/modal_cache_check.py (read-only, run NOTHING). <= 150 words. PASS or MUST-FIX.
Brief: notes/briefs/sol_s1z_cache.md. I (Claude) reverted Sol's infra/spend.py `guard_stage1` opt-out (the guard stays
on; I archived the failure marker instead) and removed `guard_stage1=False` from the checker. tests/test_modal_submission_guards.py
still references guard_stage1 — list what must change there (do not edit). Check: will it launch (shared loader, valid
Modal kwargs, uploads only v1 + manifest, CPU only), is the torch.load done ONLY in the worker, is the comparison sound
(fields, norm diffs, fingerprint reasoning vs ../Mujuco/train.py:552 and :617), cost ≈ $0.01.
