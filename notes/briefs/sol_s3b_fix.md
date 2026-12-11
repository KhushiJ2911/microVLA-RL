# S3b: fix Astra's S3a review + add SFT and RECAP-dense arms (user-approved 2026-12-12)
Work only in this worktree. Run NOTHING locally (no python, pytest, sim, probes, Modal). Edit files only.

## Part A: fix every item in notes/briefs/astra_s3a_review.md (items 1–13), exactly as Astra prescribes, with tests for each.

## Part B: user decisions (2026-12-12), record as amendment A9 additions in PLAN.md
1. The Stage 1 400-start final was stopped by the user before completion; no outcomes were read. The **official comparison for all methods is the single Stage 2 final on the common 1,600-start lock**.
2. **Add the five admitted Stage 1 SFT-continue checkpoints** (seeds 0–4, frozen selection 1e-4) to the Stage 2 final, admitted exactly like the RFT anchors (verify Stage 1 selection, pool, demo, training, gate and checkpoint digests and their seed practice collapse gate). Contrasts involving SFT are **descriptive** (not in the Holm family of five).
3. **Add RECAP-dense, trained on seeds 0–4**, as a **descriptive, flagged arm**:
   - Recipe: exactly the Stage 1 RECAP-dense recipe at the pilot rate 1e-4 (same OFFLINE_SETTINGS: 400 steps, batch 64, demo_frac .25, freeze vision+prefix, EMA .999, label lr 1e-3, dropout .2, pinned critic budget, Φ hash, per-task 70th percentile threshold), trained from the verified Stage 1 pools for seeds 0–4 (same pools SFT/RFT used), deployed at β=1 good label.
   - Run its action gate, flip gate and practice (good vs bad label, collapse) on the same seed practice starts as Stage 1 and **record** the outcomes, but failure of the flip / good>bad gate does **not** stop the run (it already failed pre-registered pilot gates; it is reported as "failed pre-registered gates, shown for completeness"). Zero-update/bit-identity, data-integrity, NaN and collapse-of-pipeline errors still stop.
   - Outputs under runs/stage2/ (not runs/stage1/), via the Stage 2 runner; Stage 1 checkout/runs untouched. Reuse the existing Stage 1 training code path (infra/modal_posttrain.py) with a Stage 2 destination guard; do not change Stage 1 behaviour.
   - Its contrasts are descriptive; label it clearly in analysis output, README tables and wandb as `recap-dense (failed pre-registered gates)`.
4. Final arms: v1 + 5×(RFT, SFT, RECAP-dense, GRPO, PPO) = 26 arms × 1,600 starts. Update cost table, analysis (Holm family of five unchanged; RFT−v1, SFT−v1, SFT−RFT, RECAP-dense−v1, RECAP-dense−RFT, and online-vs-SFT descriptive with same interval machinery), runner phases and docs. All arms of a start in one container as now; if 26 arms per container is too heavy, split arms across containers only if pairing evidence (settled hashes, noise identity) is still verified per start across all arms — document which you chose.

## Report
Per Astra item: what changed (file:line) and the test. Then Part B changes. No claims of passing tests.
