# Astra: review Phase 0 (read-only)

You are the reviewer and red team for microVLA-RL phase 2. Read notes/phase2_spec.md (the user's spec) first.
Your job is to find mistakes, unverified claims and anything that would not survive senior robot-learning reviewers.
Mark each finding MUST-FIX or NOTE. Be concrete (file:line) and brief (<= 500 words). Use repo-relative paths only.

Review the three commits after 166ee4e (`git log 166ee4e..HEAD`, `git show <sha>`):
1. Spend guard (spec item 1). I claim it was already fixed in phase 1: infra/spend.py `reserve`/`receipt` shrinks a
   finished receipt to measured cost × 1.25, `check` expires it after RECEIPT_TTL, and tests/test_spend.py covers it.
   Verify in code and tests. Is anything in spec item 1 still unfixed? Would the guard still over-count by ~$6?
   Are any cases untested?
2. GRPO docs (spec item 2). Check that experiments/03_grpo_vs_online_rft/README.md now matches
   methods/grpo.py:group_advantages, and that nothing else in README.md, docs/usage.md or experiments/ still says
   "reward minus group mean".
3. RECAP diagnosis (spec item 3). Check the new section in experiments/04_offline_recap_vs_rft/README.md and the
   2026-12-10 entry at the end of notes/research_log.md against the code: core/policies.py TinyVLA.trainable,
   methods/recap_policy.py, scripts/posttrain.py (EMA, label_flip), infra/modal_app.py slim_weights (which weights
   end up in the exported checkpoint). The measured numbers came from loading the checkpoint on CPU. Flag any
   sentence that states a cause as fact without evidence, and any number whose provenance is unclear.
4. Spec item 4 (the new locked final test) is deferred until the PLAN's power analysis. Is that ordering acceptable
   under the spec?

End with a one-line verdict: PASS, or a list of MUST-FIX items.
