# microVLA-RL

This repo implements post-training methods for [microVLA](https://github.com/KhushiJ2911/microVLA), a 10.5M-parameter pi0.5-style policy trained from scratch in PyTorch. I wanted to see whether a small robot policy could improve by practicing in LIBERO-Spatial and learning from its successes and failures.

I started with supervised baselines, then tried rejection-sampling fine-tuning, advantage-weighted regression, RECAP, and Flow-SDE policy gradients. Later experiments added critic-based PPO, dense reward shaping, noise-space RL, and a bounded action editor. The code, saved results, failed gates, and diagnostic checks are organized below.

**The strongest completed result is a small, uncertain gain from filtered imitation. Policy gradients have not demonstrated an advantage over matched RFT here.** The later multi-method comparison stopped during its pilot; its practice scores are not final-test results.

## Results

These are two separate evaluations. Compare methods within each table; the starting states and training pools differ.

**Experiment 03 — 300 paired held-out starts** ([result JSON](experiments/03_grpo_vs_online_rft/results/test_bench20-49.json)):

| Policy | Successes | Success |
|---|---:|---:|
| v1 | 201/300 | 67.0% |
| Online RFT, two rounds | 213/300 | 71.0% |
| Flow-SDE GRPO, two rounds | 214/300 | 71.3% |

GRPO won 31 head-to-head disagreements with RFT and lost 30 (exact McNemar p = 1.0). The apparent development-set lead did not carry over to held-out evaluation.

**Experiment 04 — 600 fresh paired starts** ([result JSON](experiments/04_offline_recap_vs_rft/results/test_fresh600.json)):

| Policy | Successes | Success |
|---|---:|---:|
| v1 | 428/600 | 71.3% |
| Simplified RECAP | 434/600 | 72.3% |
| Online RFT from experiment 03 | 440/600 | 73.3% |
| Matched offline RFT | 448/600 | 74.7% |

Offline RFT gained 65 starts and lost 45 relative to v1: +3.3 percentage points, paired 95% interval −0.1 to +6.8. RECAP minus matched RFT was −2.3 points [−5.3, +0.6]. Both intervals include zero. This comparison used one training seed and does not measure seed-to-seed training variability.

## What I tried

The order below follows the questions I investigated. The first GRPO experiment preceded the later standalone PPO implementation.

| Method | What changes | Evidence and status |
|---|---|---|
| [SFT](methods/sft.py) | Flow matching on expert demonstrations | [01: demo-count curve](experiments/01_sft_demo_curve); later continued-SFT and freezing controls |
| [RFT](methods/rft.py) | Keep successful rollouts and imitate their executed actions | [02: first runs](experiments/02_first_rft_awr), [03: online](experiments/03_grpo_vs_online_rft), [04: matched offline](experiments/04_offline_recap_vs_rft) |
| [AWR](methods/awr.py) | Weight imitation by estimated advantage | [02](experiments/02_first_rft_awr); early comparison, not a demonstrated win |
| [RECAP](methods/recap.py) | Train on successes and failures with a good/bad condition | [04](experiments/04_offline_recap_vs_rft); later variants failed registered admission gates |
| [GRPO](methods/grpo.py) | PPO-style updates with group-relative success advantages | [03](experiments/03_grpo_vs_online_rft); later pilot and diagnostics |
| [PPO](methods/ppo.py) | Flow-SDE likelihood updates with a value baseline and GAE | [05](experiments/05_comparison); pilot and diagnostics only |
| [PPO-dense](methods/ppo_dense.py) | Potential-based progress shaping during training | [05](experiments/05_comparison); pilot and diagnostics only |
| [DSRL](methods/dsrl.py) | Freeze v1 and learn the mean of its input-noise distribution | [05](experiments/05_comparison); fixed-variance local variant, pilot only |
| [EXPO / EXPO-FT](methods/expo.py) | Twin Q chooses a base proposal or one bounded Gaussian edit | [05](experiments/05_comparison); local editor variants, pilot only |

The [method notes](docs/methods.md) explain the objectives, implementation choices, and limits of each comparison. Human-video co-training and camera robustness live in [microVLA-camera-shift](https://github.com/KhushiJ2911/microVLA-camera-shift).

## Later experiments: what actually ran

[Experiment 05](experiments/05_comparison) contains the comparison plan, unchanged lock files, admission decisions, and saved pilot receipts. The Stage 2 smoke evaluation used 200 paired practice starts:

| v1 | GRPO | PPO | PPO-dense | DSRL | EXPO | EXPO-FT |
|---:|---:|---:|---:|---:|---:|---:|
| 141 | 143 | 140 | 144 | 140 | 141 | 140 |

Source: [practice summary](experiments/05_comparison/evidence/stage2/practice-smoke/summary.json). These small differences do not establish improvement. Higher-rate fits hit their KL stopping target before completing the required update budget, so the pilot could not admit a complete comparison. **There is no completed multi-seed final ranking.**

I then checked checkpoint loading, reward-gradient attribution, EMA versus raw weights, Euler versus Flow-SDE deployment, and which parts of the model to unfreeze. The [diagnostic record](docs/diagnostics.md) links the measurements and distinguishes findings from hypotheses. The registered final set was not used for this repository update.

## How it works

The base model conditions on two camera views, an instruction, and robot state. It predicts 16 seven-dimensional actions with flow matching, executes five, then replans. RFT and RECAP use supervised flow losses on recorded behavior. PPO and GRPO introduce a stochastic denoising transition so that a conditional Gaussian likelihood can be scored during training.

```mermaid
flowchart LR
    A[v1 checkpoint] --> B[Collect practice episodes]
    B --> C[Success-filtered imitation: RFT]
    B --> D[Value labels: RECAP]
    B --> E[Group or critic advantages: GRPO / PPO]
    C --> F[Admission checks]
    D --> F
    E --> F
    F --> G[Paired evaluation]
```

For evaluation, all policies for a start run in the same container with shared reset and input noise. This matters because identical LIBERO reset requests can settle differently across CPU hosts. The evaluator checks settled states and records paired wins and losses, alongside aggregate success.

## How to run

Python 3.12 on Linux. Training and simulation require the upstream model code, a v1 checkpoint, demonstration data, and the LIBERO assets. Checkpoints and large replay tensors are not bundled here. Modal execution requires an account and incurs compute charges.

```bash
git clone https://github.com/KhushiJ2911/microVLA.git
git clone https://github.com/KhushiJ2911/microVLA-RL.git
cd microVLA-RL
uv sync
export PYTHONPATH=
export MICROVLA_ROOT=../microVLA
export MICROVLA_V1=$MICROVLA_ROOT/runs/libero_tiny/latest.pt
export MICROVLA_DEMO_CACHE=$MICROVLA_ROOT/runs/libero_cache_96
```

Train the v1 checkpoint and prepare the demo cache using the upstream repo first, or provide compatible existing artifacts. Then:

```bash
uv run python -m methods.sft --help
uv run python -m scripts.rl_loop --help
uv run python -m core.evaluate --help
```

Exact historical commands are in experiments [01](experiments/01_sft_demo_curve), [02](experiments/02_first_rft_awr), [03](experiments/03_grpo_vs_online_rft), and [04](experiments/04_offline_recap_vs_rft). [Usage](docs/usage.md) covers flags, replay formats, and spend guards. The newer staged runners enforce their registered gates; the interrupted pilot should not be presented as a successful end-to-end run.

## Layout

```text
core/          policies, replay, LIBERO rollouts, paired evaluation, evidence checks
methods/       SFT, RFT, AWR, RECAP, GRPO, PPO, shaping, DSRL, EXPO
scripts/       collection/update loops, staged runners, diagnostic harnesses
infra/         Modal workers, source packaging, cost guards, interruption recovery
experiments/   questions, commands, result JSON, plans, locks, exclusions
notes/         chronological research log and technical audits
docs/         method explanations, diagnostics, evidence provenance
tests/        existing method and infrastructure tests
```

For a short walkthrough, see [the project walkthrough](docs/walkthrough.md). The [evidence index](docs/evidence.md) maps claims to saved artifacts. The [research log](notes/research_log.md) retains the chronology, including mistakes and corrections.

## References

This is a small-model learning project, with local adaptations rather than full reproductions of every named paper. It builds on [microVLA](https://github.com/KhushiJ2911/microVLA), LIBERO, pi0.5 / OpenPI, PPO, AWR, πRL's Flow-SDE approach, RECAP, and DSRL. See each method's source and the experiment notes for the implemented variant.
