# What I checked when post-training gains stayed small

These are practice-only diagnostics. They are useful for deciding the next experiment, but they are not replacements for the stopped registered comparison. This account was reconstructed from existing text receipts on 2026-12-15; it did not launch new jobs.

## Are the evaluators silently loading v1?

The [zero-update evaluation](../experiments/05_comparison/evidence/stage2/zero-parity/summary.json) reports identical outcomes to v1 for unchanged controls. Trained policies then gain some starts and lose others in the [smoke comparison](../experiments/05_comparison/evidence/stage2/practice-smoke/summary.json). The export and behavior hashes in the [training receipts](../experiments/05_comparison/evidence/stage2/fits) provide further checks on checkpoint identity.

This evidence weakens the hypothesis that every arm just runs the original model. It does not prove that the changes help, or that every historical artifact matches today's source.

## Does reward contribute to an optimizer step?

The first audited GRPO step aligned with a reward-only optimizer step at cosine 0.9875. Reversing the reward gradient changed the step direction to cosine −0.9742 relative to the ordinary step. Source: [B.json](../experiments/05_comparison/evidence/probe-1213/B.json), `curves.grpo[0]`.

Reward therefore affected that optimizer step. This does not establish better deployed behavior or identify the entire training trajectory's causal contribution. The [diagnostic harness snapshot](../scripts/diagnostics/probe_diagnostic.py) records the intervention.

## Is Euler deployment losing an improvement learned under Flow-SDE?

The [paired transfer check](../experiments/05_comparison/evidence/probe-transfer-1213/summary.json) evaluated each frozen checkpoint under both samplers on 200 practice starts:

| Checkpoint | Euler successes | Flow-SDE successes |
|---|---:|---:|
| v1 | 139 | 143 |
| GRPO | 144 | 148 |
| PPO | 142 | 151 |
| PPO-dense | 141 | 145 |

GRPO minus v1 was +2.5 points under both samplers, with interval −2 to +7 in each case. This particular check does not establish a general transfer failure. PPO's larger Flow-SDE point estimate is exploratory and does not establish a sampler interaction.

The same v1 scored 141 in the earlier smoke run and 142 in the freezing check below. Compare paired policies inside each run, rather than subtracting scores from separate runs.

## Would unfreezing perception solve it?

The [SFT freezing check](../experiments/05_comparison/evidence/probe-sft-1213/summary.json) compared a saved action-expert control with new prefix and full-model fits on 200 practice starts:

| Policy | Raw task successes |
|---|---:|
| v1 | 142 |
| Continued SFT, action expert only | 146 |
| Continued SFT, prefix + expert | 147 |
| Continued SFT, full model | 149 |

Full minus prefix: 15 gains and 13 losses, +1 point with paired 95% interval −4 to +6. This leaves a possible perception benefit unresolved. It does not justify identifying frozen vision as the established bottleneck. The expert control was a saved checkpoint, and identical worker environments were not certified; see the [research log](../notes/research_log.md) for the limitation.

## Why did RECAP fail its checks?

In [experiment 04](../experiments/04_offline_recap_vs_rft), changing the condition barely moved the proposed actions. The embedding was trainable; a previous explanation that it was frozen was wrong and is corrected in that experiment's README.

The later dense variant passed its action-movement threshold but failed the required good-over-bad practice direction: 135 successes for good, 147 for bad. Sources: [training receipt](../experiments/05_comparison/evidence/stage1/pilot-recap-dense-1e-4/training.json), [practice summary](../experiments/05_comparison/evidence/stage1/pilot-practice/summary.json), [exclusion ledger](../experiments/05_comparison/stage1/exclusions.json). This is a failed gate, not proof that advantage conditioning cannot work.

## What remains a hypothesis?

- EMA can attenuate a short update, but the [raw/EMA probe](../experiments/05_comparison/evidence/stage2-probe/summary-resumed.json) did not demonstrate a reliable rescue. It also has control mismatches and relaxed-KL diagnostic settings; it is not a replication.
- Sparse group feedback gives no relative signal on all-failure or all-success groups. That limits the available contrast, without explaining every task's result.
- Scoring a full latent transition while executing only a prefix may dilute or misalign the useful gradient. A conditional transition likelihood is not a complete changing-solver trajectory ratio.
- EXPO can change selection on tiny Q differences. Proposal movement alone cannot establish learned ranking quality.
- Masked demonstration supervision differs from the original full-chunk SFT recipe. A matched full-chunk versus prefix-mask ablation is a concrete next test.

The [technical audit](../notes/audit.md) separates verified implementation details from these hypotheses. Its `runs/...` paths refer to the original workspace; selected corresponding receipts are indexed in [evidence.md](evidence.md). Its proposed experiments are not completed results.

## Next experiment

Start from identical v1 weights. Compare full 16-action expert supervision with the current executed-prefix demo mask, holding demo indices, frames, noise, optimizer, update count, trainable layers, EMA, and deployment interval fixed. Use fresh diagnostic starts, preserve the registered final, and report gains and losses per task. If the corrected supervised objective helps, compare reward updates with a matched no-reward control before expanding the method sweep.
