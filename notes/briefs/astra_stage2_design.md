# Astra — Stage 2 design draft (read-only; do NOT run any Python/torch/tests locally — reading and grep only)

Stage 1 (v1, SFT-continue, RFT, RECAP variants; A1–A7) is running now; do not change anything for it.
Draft the Stage 2 design (Flow-SDE GRPO and Flow-SDE PPO with a critic, "the online pair") as a proposed PLAN
section, following notes/phase2_spec.md and experiments/05_comparison/PLAN.md (§0–§1.6, §1.3a shared round 1,
A1–A7: 5 analysis seeds 0–4, pilot seed 100, 1,600 episodes + 400 updates budget per method/seed, equal 3-config
tuning budget on the pilot seed, same demos, gates incl. collapse, fresh locked final test per stage with v1 + RFT
anchors, task-stratified paired analysis, Holm). Use the existing code (methods/grpo.py, scripts/posttrain.py,
infra/modal_posttrain.py, core/rollout.py, core/protocols.py, scripts/stage1_runner.py, phase-1 notes in
notes/research_log.md for measured GRPO behaviour: KL .0035, clip .18, lr 3e-6, 803 GPU-s per round).

Write to notes/briefs/stage2_design_draft.md:
1. Exact definition of each arm (GRPO; PPO with a learned value critic): objective, Flow-SDE sampler, group size,
   rounds (round 1 = the 200 preselected intact four-replica groups of the seed's Stage 1 pool; round 2 = 800
   episodes collected by the arm's own updated policy), how 400 updates are split, KL/clip, critic architecture and
   budget for PPO (counted against the same update-compute cap), demo replay share.
2. What counts as "same budget" (episodes, optimizer steps, GPU-seconds) and how each is enforced.
3. Tuning grid (3 configs each) and selection rule; gates (zero-update parity, movement, collapse; any
   method-specific gate e.g. KL bound) — learn from Stage 1: every gate must be smoke-tested once before batches.
4. Final test: fresh lock (disjoint from Stage 1 locks), N per seed from a power analysis, arms (v1, RFT anchor per
   seed reused from Stage 1 checkpoints?, GRPO, PPO); comparison family and Holm.
5. Reuse: what existing code needs to change vs new (runner phases, locks, evidence, exclusions), with file:line.
6. Cost and wall-time estimate per item with measured rates (collection $0.00069/ep, eval $0.00056/ep, ×1.3).
7. Fairness risks and how each is closed; open decisions for the user (list, with a recommendation each).
Be concrete and conservative. Flag anything in the spec that is ambiguous.
