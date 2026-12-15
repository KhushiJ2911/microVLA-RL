# 03: Flow-SDE GRPO (PPO on flow matching) vs online RFT

**Question.** Does a proper policy-gradient method beat "keep the successes and imitate them", given the same rollouts?

## Method: how PPO is applied to a flow-matching policy

A flow-matching policy produces an action chunk by integrating a learned velocity field from noise in 10
deterministic Euler steps. That gives no action likelihood, and PPO needs one for its ratio. Following πRL's
Flow-SDE, at collection time we pick **one** of the 9 intermediate denoising times t at random and replace that Euler
step with a stochastic one:

$$x' \sim \mathcal N\big(\mu_\theta(x, t, \text{obs}),\ s_t^2 I\big),\qquad \sigma_t^2 = 0.09\,\tfrac{t}{1-t},\quad s_t^2 = 0.1\,\sigma_t^2$$

We store `(x, t, x')`. At training time, the PPO ratio is the ratio of two Gaussian likelihoods of that one transition,
which is exact and cheap. All the other steps are deterministic, so they contribute nothing to the ratio.

- **Advantage (GRPO):** 4 episodes from the same reset. Reward = success (0/1), and the advantage is standardised within the
  group: `(r − mean) / (std + 1e-6)` (`methods/grpo.py: group_advantages`). There is no critic. Groups with all-success or all-failure give zero signal.
- **Update:** PPO clip 0.1, lr 3e-6, batch 384 rollout decisions + 64 demo samples (demo flow loss weight 0.25), up to
  3 reshuffled passes. Stop when the mean KL to the starting policy reaches 0.01, and roll back any step above 0.02.

Code: [`methods/grpo.py`](../../methods/grpo.py) (loss, replay check), `core/policies.py` (stochastic step).

**Control: online RFT** on the **same** collected episodes: keep the successes and fine-tune by flow matching
(lr 1e-4, EMA .999).

```bash
python -m scripts.rl_loop --mode grpo --base tiny:$MICROVLA_V1 --rounds 2 \
  --groups-per-task 20 --hard-groups-per-task 20 --steps 400 --lr 3e-6 --grpo-passes 3 \
  --grpo-rollout-batch 384 --grpo-demo-batch 64 --grpo-clip .1 --grpo-kl-max .02 \
  --sde-sigma-scale .3 --sde-times .1 .2 .3 .4 .5 .6 .7 .8 .9 --out runs/grpo
python -m scripts.rl_loop --mode rft --base tiny:$MICROVLA_V1 --rounds 2 --lr 1e-4 --ema .999 \
  --online-rft-from-grpo-data runs/grpo --out runs/rft
python -m core.evaluate --backend modal --protocol test --policy tiny:runs/grpo/... tiny:runs/rft/... tiny:$MICROVLA_V1 --out runs/test
```

Each round collects 800 episodes (200 resets × 4), with the hard tasks oversampled.

## Results

**Dev** (bench inits 10–19 + random resets, 240 paired starts, all arms run in the same container):

| | v1 | online RFT | GRPO |
|---|---:|---:|---:|
| Round 1 | 70.0% | 69.6% | 67.5% |
| Round 2 | 68.3% | **77.1%** (p = 0.003 vs v1) | 70.0% |

**Held-out test** (bench inits 20–49, 300 paired starts, never used for any decision):

| Arm | Success | Wilson 95% | vs v1 (gained/lost) | McNemar p |
|---|---:|---|---:|---:|
| v1 | 67.0% | 61.5–72.1 | – | – |
| GRPO r2 | 71.3% | 66.0–76.2 | 32 / 19 | 0.09 |
| online RFT r2 | 71.0% | 65.6–75.8 | 38 / 26 | 0.17 |

GRPO vs RFT: 31 / 30, p = 1.0. Per task, both RL arms gain on the three hardest tasks (4, 5, 9: v1 29/90 → GRPO 42,
RFT 43) and give a little back on easy ones.

## What we learned

- **The dev gain did not replicate.** RFT's +9 points on dev was a winner's curse: dev was looked at every round, and
  240 pairs can only resolve about 8 points. Both methods land at about +4 on held-out starts. That is the right
  direction, but it is not significant.
- **The KL is dominated by the least-noisy step (t = 0.1).** There s² is tiny, so a very small shift in μ gives a large
  KL. The first update hit the KL stop after 4 minibatches. Dropping low t would hide the largest real change, so we
  lowered the lr and enlarged the batch instead. Even 3 passes only moved executed actions by about 0.01 RMS per round:
  the PPO clip limits movement per update much more than filtered BC at lr 1e-4 does.
- **Evaluation infrastructure mattered most:**
  - LIBERO resets were history-dependent, because duplicate drawer/stove samplers accumulated across resets.
  - Modal's mixed CPUs settle the same start into different states, because BLAS and llvmpipe differ between CPUs.
  - Fix: rebuild the samplers on every reset, and run all arms of a start in one container. Since then there have
    been 0 start mismatches. A zero-update gate (v1 Euler vs v1 Flow-SDE, `results/gate2_zero_update.json`) checks that
    the stochastic sampler itself costs nothing.

Files: `results/dev_round{1,2}.json`, `results/test_bench20-49.json`.
