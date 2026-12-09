# 04: Offline RECAP (advantage-conditioned BC) vs matched RFT

**Question.** RFT throws the failures away. Can RECAP, the π*0.6 recipe, learn from **all** episodes by telling the
policy which moments were good, and so beat RFT trained on the same data?

## Method

The pool is every episode recorded in experiment 03: 2,720 episodes from 480 distinct starts. No new collection.

1. **Critic.** V(s) is the probability of eventual success, fitted on frozen v1 features plus the task, the
   behaviour policy and the remaining decision budget. It is cross-fitted by start, with 5 folds.
2. **Advantage.** A 3-decision bootstrap: A = V(s_{t+3}) − V(s_t), using the observed outcome if the episode ends
   sooner. A decision is labelled **good** (I = 1) when A is above its task's 70th percentile. Demos are always good.
3. **Policy.** Flow matching on every decision, conditioned on I. I is a learned, zero-initialised vector added to the
   first instruction token. At test time we always ask for I = 1. There is no CFG.
4. **Control: matched RFT.** The same pool, steps (400), batch (64), demo fraction (25%), freezing, lr (1e-4) and EMA
   (.999), but trained only on the successful episodes.

Code: [`methods/recap.py`](../../methods/recap.py), [`methods/recap_policy.py`](../../methods/recap_policy.py),
[`methods/rft.py`](../../methods/rft.py).

```bash
T="--base tiny:$MICROVLA_V1 --recap-run RUN_03 --gpu L4 --steps 400 --batch-size 64 --demo-frac .25 \
   --freeze vision+prefix --lr 1e-4 --ema .999 --seed 0"
python -m infra.modal_posttrain $T --mode recap --out runs/recap
python -m infra.modal_posttrain $T --mode matched-rft --out runs/matched-rft
python -m core.evaluate --backend modal --protocol recap-test --recap-run RUN_03 --fresh-lock results/fresh_lock_600.json \
  --policy recap:runs/recap/latest.pt tiny:runs/matched-rft/latest.pt --out runs/test
```

## Results

The critic works: out-of-fold AUC 0.88 and Brier 0.138, vs 0.74 / 0.215 for a per-task success-rate baseline.
Positive labels make up 36% of decisions in successful episodes and 22% in failures, so the label is more than
"this episode succeeded".

**Fresh locked test**: 600 random starts never used for training or any decision (60 per task), 4 arms run in the
same container, 0 start mismatches.

| Arm | Success | Wilson 95% |
|---|---:|---|
| v1 | 71.3% | 67.6–74.8 |
| RECAP | 72.3% | 68.6–75.8 |
| online RFT r2 (exp. 03) | 73.3% | 69.7–76.7 |
| **matched RFT** | **74.7%** | 71.0–78.0 |

- **Primary (pre-specified), RECAP vs matched RFT:** only-RECAP 33, only-RFT 47; exact McNemar p = 0.15. The difference
  is −2.3 points (task-stratified 95% CI −5.3 to +0.6). **RECAP is not better.**
- **Secondary (CIs only):**
  - matched RFT − v1: +3.3 (−0.1 to +6.8)
  - online RFT r2 − v1: +2.0 (−1.3 to +5.3)
  - matched RFT − online RFT r2: +1.3 (−1.9 to +4.5)

## Why RECAP lost: the conditioning never took

Flipping the label from good to bad on the same inputs changed the executed actions by only **0.0004** on average
(max 0.0059, 64 decisions). The policy effectively ignored I.

*Correction (2026-12-10).* An earlier version of this page said the label was ignored because it went into a frozen
prefix. That was wrong. `label_offset` matches neither freeze rule in `TinyVLA.trainable` (its name doesn't start with
`tokens.` and doesn't contain `.prefix.`), so it **was trained**. Checked in code: under `vision+prefix` it has
`requires_grad=True` and is in the optimizer's parameter groups. What *was* frozen are the prefix transformer layers
(`layers.*.prefix.*`), which carry the offset to the action expert through attention.

Measured in the deployed checkpoint (`results/recap_training.json`, run `v1-offline-recap`). The exported checkpoint
holds the EMA weights, and the raw weights were not kept, so only EMA values can be measured:

| | value |
|---|---:|
| ‖offset[bad]‖, ‖offset[good]‖ (EMA) | 0.0091, 0.0079 |
| ‖offset[good] − offset[bad]‖ (EMA) | 0.0125 |
| largest single coordinate (EMA) | 0.0017 |
| instruction-token embedding, mean row norm before the ×√256 scale | 0.44 (≈ 7 after scaling) |

So the learned difference is about 0.2% of the token it is added to. Likely causes, none proven individually:

1. **Zero-initialised offsets, separated only by a weak gradient.** Both rows start at zero, and only the difference
   between "good" and "bad" decisions pushes them apart. Neighbouring good and bad decisions look alike.
2. **Small step budget.** Adam at lr 1e-4 for 400 steps can move a coordinate by at most about 0.04, small against token
   embeddings scaled by √width. The measured maximum (0.0017) is far below even that bound, so the gradient direction
   was not consistent.
3. **EMA.** The deployed weights are an EMA (0.999) starting from v1, where the offset is zero. After 400 steps they keep
   about 67% of that zero start (0.999⁴⁰⁰ ≈ 0.67), so the EMA offset is a fraction of the raw one.
4. **Frozen path.** The offset reaches the action expert only through the frozen prefix layers.

So this "RECAP" was really **BC on everything, failures included**, which dilutes the successes. This tests the
wiring, not the idea. A proper rerun would:

- inject I into the trainable action expert
- give it its own higher lr
- exclude it from the EMA
- optionally drop the label 20–30% of the time

It must also pass the flip check (and show good > bad on dev) **before** any test spend.

## Takeaway

Offline RFT on the pooled data did as well as two rounds of online RFT, with no new collection.

Files:
- `results/test_fresh600.json`
- `results/dev_hard_tasks.json`
- `results/recap_training.json` (critic, labels, flip check)
- `results/fresh_lock_600.json` (the locked starts)
