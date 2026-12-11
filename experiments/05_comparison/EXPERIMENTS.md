# Experiment 05: every planned experiment, the fairness contract, and what each result can conclude

Status: DRAFT (2026-12-10). The main comparison follows PLAN.md. The dense-reward ablation (§3) and the cross-stage
carry-forward (§4) are **PROPOSED, pending user approval**. Nothing has been run.

## 1. The fairness contract (applies to every arm in every stage, checked by code where possible)

| Held identical | Value | Enforced by |
|---|---|---|
| Start model | v1, sha256 dc4a45c6… | checkpoint hash in every training receipt |
| Suite and task rules | LIBERO-Spatial, 10 tasks, 220 steps, replan every 5, Euler 10 steps at test | stage lock |
| Seeds | 8 analysis seeds (0..7) per method; pilot seed 100 for tuning only, never analysed | receipts |
| Demonstrations | the same demo set for every method; 25% of each batch (SFT-continue: 100% by definition) | demo-ID hash |
| Environment budget | 1,600 episodes per seed (offline: one shared v1 pool; online: 2 × 800, round 1 shared) | pool receipts |
| Update budget | 400 optimizer steps × batch 64, same freezing, EMA 0.999, bf16, one L4, GPU-seconds capped incl. critics | training.json |
| Tuning budget | 3 learning rates {3e-5, 1e-4, 3e-4} per method, pilot seed + practice test only; all other knobs fixed in advance | selection.json |
| Reward (main comparison) | LIBERO's own success check (sparse), identical for all | code |
| Evaluation | one locked final test per stage, 600 new starts, all arms in the same container on the same starts and noise, run once | final lock + admission |
| Gates | zero-update parity, does-it-move, collapse ≥ v1 − 10, RECAP flip + good > bad, sampler parity ≤ 5 pts | non-zero exit, no checkpoint |
| Reward-hacking audit | 10-step success persistence, pre-registered video audit, behaviour stats; same for every arm | A2 |
| Analysis | pre-registered: per-seed paired difference, seed-t CI, Holm correction, McNemar, no equivalence claims | analysis.py |

Disclosed differences (method-inherent, not removable): RFT/RECAP learn from Flow-SDE-collected data; DSRL collects
its own round 1 (same starts and replica indices) because its policy acts on Euler noise; online methods see their own
round 2. A failed gate stops the stage; no seed is substituted and nothing is silently re-run.

## 2. Main comparison (sparse reward)

| Stage | New arms (8 seeds each) | Anchors on the same final test | Est. cost |
|---|---|---|---|
| 1 | SFT-continue, RFT, fixed RECAP | v1 | ≈ $39 |
| 2 | Flow-SDE GRPO, PPO with a critic | v1, RFT (re-evaluated, not retrained) | ≈ $45 |
| 3 | DSRL | v1, RFT | ≈ $20 |
| 4 | EXPO / EXPO-FT | v1, RFT | ≈ $35 (rough) |

Each stage's design and estimate are re-checked by review and approved by the user before any spend in that stage.

## 3. Dense-reward ablation (PROPOSED)

Question: **does perfect (simulator-state) progress information help, and for which methods?** It is a separate
pre-registered family (it does not change the main comparison's Holm family).
- Reward: potential-based shaping F = Φ(s') − Φ(s) (γ = 1), Φ = robosuite PickPlace staged progress on the **goal
  bowl** (reach 0.1, grasp 0.35, lift ≤ 0.5, hover ≤ 0.7). Lift and hover require both robosuite whole-finger groups
  to touch the goal bowl. Each group includes its pad and finger body.
  Φ = 0 at every episode end incl. timeout. Weights copied, not tuned. Success always dominates (Φ ≤ 0.7 < 1).
- Same pools (the dense arm relabels the same episodes), demos, budgets, gates, final test.
- **Tuning parity:** the dense arm gets its own 3-lr sweep on the pilot seed, exactly like the sparse arm.
- **Shuffled-Φ control:** Φ permuted across episodes within task; separates "progress information" from "extra
  reward scale".
- Free pre-flight checks before spend: Φ rises on the demos; top-Φ failures look like near-misses on video; the
  distractor bowl and the drawer-start task are handled.

| Stage | Dense arms | Comparison | Est. extra |
|---|---|---|---|
| 1 | RECAP-dense, RECAP-shuffled-Φ | RECAP-dense vs RECAP; RECAP-dense vs shuffled | ≈ +$11.5 |
| 2 | PPO-dense; GRPO-graded (outcome = 1 or max Φ; a changed method, labelled as such) | each vs its sparse arm | ≈ +$25 |
| 3 | DSRL-dense | vs DSRL | ≈ +$12 |
| 4 | EXPO-dense | vs EXPO | ≈ +$15 |

Decision rule: Stages 2–4 dense arms are re-proposed only after the Stage 1 dense result is reviewed.

## 4. Cross-stage comparisons (PROPOSED choice)

Each stage has its own fresh final test, so methods from different stages are **not** on the same starts.
- **Option A (no extra cost):** compare across stages only through the shared anchors, e.g.
  (GRPO − RFT on the Stage 2 test) vs (RECAP − RFT on the Stage 1 test). Valid but noisier, and stated as such.
- **Option B (recommended for clear conclusions):** carry every earlier trained method's frozen checkpoints onto each
  later stage's final test (re-evaluated, never retrained). The last stage's test then contains every method on
  identical starts. ≈ $0.44 per (method, seed) per test: ≈ +$7 in Stage 2, +$14 in Stage 3, +$17.5 in Stage 4.

## 5. What the results can and cannot conclude

Can conclude (at this budget, this suite, this model):
- whether a method beats v1, and whether RECAP / SFT-continue beat RFT, with corrected confidence intervals;
- a ranking among methods tested on the same final test;
- whether dense progress information changes a given method's success (within-method only).

Cannot conclude:
- rankings at other data or update budgets, other suites, larger models or real robots;
- that two methods are "equal" (only "no detectable difference at this power"; ~5 points detectable at 8 seeds);
- anything from the practice test or the pilot seed;
- dense vs sparse **across** different methods (GRPO-graded is a different method, not the same method with a new
  reward).

## 6. Not wasting compute
- Under [PLAN A9 S3s](PLAN.md#6-combined-stages-24-comparison), offline methods share Stage 1 pools.
  Online methods share a fresh Stage 2 round-one recording per sampler and seed on the locked groups.
- Pilot first (≈ $7 in Stage 1) with hard gates; a failed gate stops all spend.
- Code tests run on Modal (≈ $0.07 per run) before any experiment.
- Spend guard with a cap per call; the user approves each spend with estimate, purpose and running total.
