# microVLA-RL

Post-training methods for a tiny VLA, implemented minimally in PyTorch and compared on paired, locked test sets.

The base policy is the ~10M-parameter pi0.5-style model from [microVLA](https://github.com/KhushiJ2911/microVLA): a
prefix of image patches, instruction tokens and robot state, plus an action expert trained with flow matching. It
reaches about 70% on LIBERO-Spatial. Every method here starts from that model, called **v1**, and tries to raise its
success rate using the robot's own practice episodes. Each method lives in one file under `methods/`. Each experiment
has a folder under `experiments/` with the question, the commands, the results and what we learned.

## Results so far

Success on LIBERO-Spatial. The 600 fresh starts were never used for training or any decision. Every arm runs on the
same starts with the same noise, all inside one container.

| Method | Learns from | Fresh test (600 starts) | Held-out bench 20–49 (300) |
|---|---|---:|---:|
| v1 (SFT on all demos) | demonstrations | 71.3% | 67.0% |
| RECAP, offline (label barely used, see 04) | all episodes, tagged good/bad by a critic | 72.3% | – |
| Online RFT, 2 rounds | its own successes | 73.3% | 71.0% |
| Flow-SDE GRPO, 2 rounds | group-relative advantages, PPO | – | 71.3% |
| **Matched RFT, offline** | successes from the pooled 2,720 episodes | **74.7%** | – |

Every post-training method lands **1–4 points above v1**, and they agree in direction across two independent test sets.
No single difference is statistically conclusive: at this success rate, about 600 paired starts are needed to detect a
5-point change. The gains concentrate on the three hardest tasks.

## Combined Stages 2–4 official comparison

The user stopped the Stage 1 400-start final before completion and read no outcomes. The combined experiment has
one final with 46 arms on 800 locked starts, 80 per task, for 36,800 arm-episodes. All arms of each start share one
container and paired input noise.

| Arm | Checkpoints | Role |
|---|---:|---|
| v1 | 1 | Shared reference |
| SFT-continue | 5 | Admitted Stage 1 anchors at 1e-4, descriptive |
| RFT | 5 | Admitted Stage 1 anchors |
| recap-dense (failed pre-registered gates) | 5 | Stage 2 fits at 1e-4, descriptive |
| Flow-SDE GRPO | 5 | Stage 2 fits, confirmatory comparisons with v1 and RFT |
| Flow-SDE PPO | 5 | Stage 2 fits, confirmatory comparisons with v1, RFT and GRPO |
| Flow-SDE PPO-dense | 5 | Potential-shaped training, confirmatory comparison with same-seed PPO |
| DSRL, fixed-variance noise PPO | 5 | Frozen v1 with a learned noise mean, descriptive |
| EXPO (frozen base) | 5 | Twin Q selects the base prefix or one bounded Gaussian edit, descriptive |
| EXPO-FT | 5 | EXPO with supervised action-expert updates, descriptive |

Each online method has three pilot learning rates and five analysis seeds, with 800 episodes and 200 accepted
updates in each of two rounds. Both PPO variants use sparse PPO's pilot winner for analysis. Evaluation scores
ordinary LIBERO success. The first of six Holm thresholds is .05/6. The [combined experiment plan](experiments/05_comparison/PLAN.md#6-combined-stages-24-comparison)
estimates about $136–168 for Stage 2, including fresh shared v1 Flow-SDE and Euler recordings on the same
locked starts. The $210 project cap includes `microvla-` apps from
2026-12-08 00:00 UTC onward, including Stage 1.

## Methods

| File | Method | Idea in one line | Experiments |
|---|---|---|---|
| [`methods/sft.py`](methods/sft.py) | SFT | flow matching on demos (also the few-demo baselines) | [01](experiments/01_sft_demo_curve) |
| [`methods/rft.py`](methods/rft.py) | RFT (rejection-sampling FT) | collect, keep successes, imitate them | [02](experiments/02_first_rft_awr), [03](experiments/03_grpo_vs_online_rft), [04](experiments/04_offline_recap_vs_rft) |
| [`methods/awr.py`](methods/awr.py) | AWR | weight each action by `exp(advantage / β)` | [02](experiments/02_first_rft_awr) |
| [`methods/grpo.py`](methods/grpo.py) | Flow-SDE GRPO | one stochastic denoising step gives an exact likelihood, so PPO works with group-relative advantages | [03](experiments/03_grpo_vs_online_rft) |
| [`methods/recap.py`](methods/recap.py) | RECAP | train on all data with a good/bad advantage label, deploy with "good" | [04](experiments/04_offline_recap_vs_rft) |
| [`methods/dsrl.py`](methods/dsrl.py) | DSRL | keep the policy frozen and learn a policy over its input noise | coded, not run yet |
| [`methods/expo.py`](methods/expo.py) | EXPO and EXPO-FT | score one base proposal and one Gaussian edit with twin Q | [05](experiments/05_comparison/PLAN.md#6-combined-stages-24-comparison) |
| [microVLA-camera-shift](https://github.com/KhushiJ2911/microVLA-camera-shift) | Human-video co-training | add human/proxy video to SFT for camera robustness | separate repo |

## Experiments

| # | Question | Answer |
|---|---|---|
| [01](experiments/01_sft_demo_curve) | How many demos does SFT need? | Steep: 7 / 10 / 15 / 27% at 2 / 5 / 10 / 20 demos per task, vs 65% with all demos |
| [02](experiments/02_first_rft_awr) | Does RFT help? Does AWR beat it? | RFT on v1 looked good on dev. On a weak base nothing separates, and AWR ≈ soft RFT |
| [03](experiments/03_grpo_vs_online_rft) | PPO on flow matching vs RFT? | Tied on held-out starts (71.3 vs 71.0, v1 67.0). The dev gap was a winner's curse |
| [04](experiments/04_offline_recap_vs_rft) | Can RECAP learn from failures better than RFT? | Not as implemented (72.3 vs 74.7, one seed). The good/bad label barely changed actions (flip 0.0004) |

## How to run

Python 3.12, Linux. Rollouts and training run on [Modal](https://modal.com) (CPU containers for LIBERO, an L4 for
updates). Logging goes to wandb, which is optional (`WANDB_PROJECT`, `WANDB_ENTITY`).

```bash
git clone https://github.com/KhushiJ2911/microVLA.git
git clone https://github.com/KhushiJ2911/microVLA-RL.git && cd microVLA-RL
uv sync
export PYTHONPATH=                                                 # keep e.g. ROS packages out
export MICROVLA_ROOT=../microVLA                                   # model code (train.py) comes from microVLA
export MICROVLA_V1=$MICROVLA_ROOT/runs/libero_tiny/latest.pt       # the base policy, trained with microVLA
export MICROVLA_DEMO_CACHE=$MICROVLA_ROOT/runs/libero_cache_96     # demo cache, for demo replay
modal setup                                                        # once
```

The main entry points:

```bash
python -m methods.sft --demos-per-task 20 --cache $MICROVLA_DEMO_CACHE --out runs/sft-k20   # SFT baseline
python -m scripts.rl_loop --mode rft  --base tiny:$MICROVLA_V1 --rounds 2 --out runs/rft     # online RFT
python -m scripts.rl_loop --mode grpo --base tiny:$MICROVLA_V1 --rounds 2 --out runs/grpo    # Flow-SDE GRPO
python -m infra.modal_posttrain --mode recap --base tiny:$MICROVLA_V1 --recap-run runs/grpo --out runs/recap
python -m core.evaluate --backend modal --protocol test --policy tiny:runs/rft/... tiny:$MICROVLA_V1 --out runs/test
```

The exact settings for each result are in its experiment's README. Every flag, the recorded data format, and the
spend guard are described in [docs/usage.md](docs/usage.md).

Every Modal launch goes through a spend guard (`--spend-cap`, in dollars). It reserves the estimated cost before
starting and refuses to go over the cap. Tests are CPU-only and fast: `uv run pytest -q`.

## Layout

```
core/         policy interface and loading, LIBERO envs, rollouts, paired evaluation, value model
methods/      one file per post-training method
scripts/      posttrain.py (shared trainer, dispatches to a method), rl_loop.py (collect → update → evaluate)
infra/        Modal launchers (rollouts, SFT, post-training) and the spend guard
experiments/  one folder per experiment: README with question, commands, results; results/*.json
notes/        research log: chronological, everything that happened, including the mistakes
docs/         detailed usage
tests/
```

### Adding a method

1. Put the loss, data filtering or weighting in `methods/<name>.py`, with a docstring giving the objective and the
   command that runs it.
2. Register its `--mode` in `scripts/posttrain.py` (offline) or `scripts/rl_loop.py` (online).
3. Add its module to the Modal image source lists in `infra/`. `tests/test_modal_sources.py` catches a missing one.
4. Add `experiments/NN_<name>/` with the question, a comparison fixed in advance, and the results.

## How we evaluate (and why)

- **Paired starts.** Every arm runs the same reset with the same noise. We report exact McNemar tests and
  task-stratified paired confidence intervals, not just two success rates.
- **Co-located arms.** LIBERO's settled start state depends on the CPU (BLAS/llvmpipe differences across Modal
  machines), so all arms of a start run in one container. Each start's state is hashed and checked to match.
- **Locked test sets.** The test starts are fixed before training and never looked at during development. Dev is
  used only to catch collapse. Our one dev "win" (+9 points) shrank to +4 on held-out starts.
- **Matched controls.** Each new method is compared with RFT on the same data and the same update budget, not just
  with v1.

## Acknowledgements

πRL (Flow-SDE PPO for flow-matching VLAs), π*0.6 / RECAP (advantage-conditioned policies), AWR (Peng et al. 2019),
DSRL (Wagenmaker et al. 2025), LIBERO, and pi0.5 / openpi.
