# 02: First post-training runs: RFT on v1, RFT vs AWR on a weak base

**Question.** Does the simplest RL method, rejection-sampling fine-tuning (RFT), improve the policy? Does weighting
by advantage (AWR) beat just keeping the successes?

## RFT on v1 (one round)

Collect 100 episodes from v1 on fresh random resets (10 per task) and keep the 69 successes (1,482 decisions).
Fine-tune on them by flow matching (500 steps, lr 1e-4, batch 8, EMA .999, vision and prefix frozen, plus 25% replay
of 5 demos per task).

```bash
python -m scripts.rl_loop --mode rft --base tiny:$MICROVLA_V1 --rounds 1 --out runs/rl/v1-rft
```

| Arm | Dev success (bench 10–19, 100 episodes) |
|---|---:|
| v1 | 65% |
| v1 + RFT round 0 | 74% (only-v1 3, only-RFT 12, McNemar p = 0.035) |

That was a promising first sign, but dev was also used for monitoring. Experiment 03 tests this properly.

## RFT vs AWR on the K=20 base

On the 27% K=20 base, both methods got the same data (200 episodes, 47 successes) and the same update. The only
difference was the per-sample weight:

- **RFT:** weight 1 on successes, 0 on failures.
- **AWR:** weight `min(20, exp(A/0.1))`, normalised to mean 1. The advantage is `A = G − V(s)`, where V is an MLP on
  frozen policy features (held-out AUC 0.79).

| Arm | Dev success |
|---|---:|
| K=20 base | 27% |
| + RFT | 29% (p = 0.84) |
| + AWR | 24% (p = 0.68) |

AWR's weights came out at about 5.5 on successes and 0.23 on failures, so in practice it was just a **soft RFT**.

## Takeaway

Starting from a weak base was a mistake. With 47 successes and mostly perceptual failures, no method can be told
apart from the others. We stopped this track and moved to the strong v1 base, with much more data per update and
larger, power-analysed evaluations.
