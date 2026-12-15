# 05: matched post-training comparison and diagnostics

**Status on 2026-12-15: Stage 1 fits and practice checks exist; Stage 2 stopped during its pilot. No completed combined multi-seed final comparison is reported.**

The question was whether reward-based updates improve v1 beyond continued supervised training and success-filtered imitation under explicit budgets and admission checks. The [plan](PLAN.md) records the design and dated amendments. [EXPERIMENTS.md](EXPERIMENTS.md) is an earlier design draft, not an execution report; later PLAN amendments supersede it.

## Stage 1: continued SFT, RFT, and conditioned imitation

At the selected pilot settings, SFT-continue and RFT each solved 153/200 practice starts versus v1's 148. These are selection-set scores. They do not establish a held-out improvement. Dense RECAP's good label scored 135, versus 147 for bad, and failed the required direction gate.

Sources: [practice summary](evidence/stage1/pilot-practice/summary.json), [selection](stage1/selection.json), [exclusions](stage1/exclusions.json), and [dense RECAP training](evidence/stage1/pilot-recap-dense-1e-4/training.json). The dense arm remains **recap-dense (failed pre-registered gates)**. The research log records the earlier interrupted Stage 1 final and subsequent combined design.

## Stage 2: Flow-SDE PPO/GRPO, shaping, DSRL, and EXPO

The [practice smoke summary](evidence/stage2/practice-smoke/summary.json) contains these paired results, each out of 200:

| Arm | Successes | Gains over v1 | Losses from v1 |
|---|---:|---:|---:|
| v1 | 141 | — | — |
| GRPO | 143 | 13 | 11 |
| PPO | 140 | 9 | 10 |
| PPO-dense | 144 | 14 | 11 |
| DSRL | 140 | 13 | 14 |
| EXPO | 141 | 16 | 16 |
| EXPO-FT | 140 | 16 | 17 |

These are exploratory smoke scores, not final method estimates. [Zero-update controls](evidence/stage2/zero-parity/summary.json) test whether unchanged policies match v1. [Sampler parity](evidence/stage2/sampler-parity/summary.json) checks Euler versus Flow-SDE before interpreting learning.

The [failure receipt](evidence/stage2/failure.json) records that the pilot required exactly 200 accepted updates and full draws per round. At learning rate 3e-6, the [fit receipts](evidence/stage2/fits) show GRPO, PPO, PPO-dense, EXPO, and EXPO-FT stopping at their KL target after 112, 142, 80, 115, and 115 accepted updates. The grid could not be admitted under the registered rules. Failed rates and arms have not been removed to manufacture a winner.

## Follow-up diagnostics

See [the diagnostic account](../../docs/diagnostics.md) for reward-gradient attribution, raw versus EMA exports, sampler transfer, and partial/full SFT. These reuse practice data and do not substitute for the registered final.

## Reproduction and evidence limits

The staged entry point is [scripts/stage2_runner.py](../../scripts/stage2_runner.py), with settings and prerequisites in [PLAN.md](PLAN.md) and [usage](../../docs/usage.md). Historical training receipts retain checkpoint and worker-source hashes. Today's source export is not asserted to be byte-identical to every historical worker. Large weights, images, and replay tensors remain in the original local/Modal archives. Public receipts use normalized paths and run names, with a [provenance manifest](../../docs/provenance.json).

The final lock files were preserved unchanged. No final outcome was read or used in this packaging pass. No simulation, training, or paid job was launched.
