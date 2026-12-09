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
  is −2.3 points (task-stratified 95% CI −5.3 to +0.6). **RECAP is not better** (one training seed).
- **Secondary (CIs only):**
  - matched RFT − v1: +3.3 (−0.1 to +6.8)
  - online RFT r2 − v1: +2.0 (−1.3 to +5.3)
  - matched RFT − online RFT r2: +1.3 (−1.9 to +4.5)

## The label barely moved the actions

Flipping the label from good to bad on 64 recorded decisions, with shared noise, changed the executed actions by
**0.00044** on average (max 0.0059) in normalised units (`results/recap_training.json`, `action_prefix_label_flip`).
That is small but not zero. This check does **not** explain the success-rate difference above, and it does not show
that RECAP behaved like BC on all episodes. Those are untested hypotheses.

*Correction (2026-12-10).* An earlier version of this page said the label was ignored because it went into a frozen
prefix. That was wrong. `label_offset` matches neither freeze rule in `TinyVLA.trainable` (`core/policies.py`): its
name doesn't start with `tokens.` and doesn't contain `.prefix.`. So it **was trained** (`requires_grad=True`, in the
optimizer groups; see also `tests/test_recap.py`). What was frozen: `camera_embedding`, `vision.*`, `tokens.*` and
the prefix transformer layers `layers.*.prefix.*`.

Measured on CPU in the deployed checkpoint (checkpoint sha256 as in `results/recap_training.json`). The export
(`infra/modal_app.py: slim_weights`) writes the EMA weights over the raw ones, and the raw weights were not kept, so
**only EMA values exist**:

| Quantity (EMA weights) | Value |
|---|---:|
| ‖label_offset[bad]‖, ‖label_offset[good]‖ | 0.0091, 0.0079 |
| ‖label_offset[good] − label_offset[bad]‖ | 0.0125 |
| largest single coordinate of label_offset | 0.0017 |
| the token the offset is added to: first instruction word `pick` (`tokens.weight[17]`), norm after the ×√256 scale | 7.368 |
| ratio good − bad / that token | 0.17% |

Hypotheses for why the label difference stayed small. **None has been tested**:
- **Zero init.** Both offsets start at zero, so only the gradient difference between good- and bad-labelled decisions
  separates them.
- **Small budget.** 400 steps at lr 1e-4 is a small update budget for two vectors that are compared against
  ~7-norm token embeddings.
- **EMA.** The deployed EMA (0.999) starts from v1's zero offset and, after 400 steps, still puts about 67% of its weight
  on the initial value (0.999⁴⁰⁰ ≈ 0.67). How large the raw offset was cannot be recovered.
- **Frozen path.** The offset reaches the action expert only through the frozen prefix layers.

The phase-2 RECAP (experiment 05) changes all four: the label goes into the action expert's time condition, with its
own lr, outside the EMA, and with label dropout. It must pass a pre-registered flip gate (≥ 0.01) and good > bad on the
practice test before any final-test spend.

## Takeaway

Offline RFT on the pooled data did as well as two rounds of online RFT, with no new collection.

Files:
- `results/test_fresh600.json`
- `results/dev_hard_tasks.json`
- `results/recap_training.json` (critic, labels, flip check)
- `results/fresh_lock_600.json` (the locked starts)
