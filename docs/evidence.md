# Evidence index

The repository contains implementations, experiment records, JSON receipts, exclusions, and an ongoing research log. It does not bundle large checkpoints or replay tensors. A text receipt is evidence of a recorded run, not independent proof that the full run can be reproduced from the bundled files alone.

| Claim or question | Primary artifact | Scope |
|---|---|---|
| How much does SFT depend on demo count? | [01 results](../experiments/01_sft_demo_curve/results) | Historical SFT curve; its own protocol |
| What happened in the first RFT/AWR trials? | [02 record](../experiments/02_first_rft_awr) | Early exploratory runs |
| Does GRPO beat online RFT? | [300-start paired test](../experiments/03_grpo_vs_online_rft/results/test_bench20-49.json) | Completed held-out comparison |
| Can simplified RECAP beat matched RFT? | [600-start paired test](../experiments/04_offline_recap_vs_rft/results/test_fresh600.json) | Completed, one training seed |
| Was RECAP's condition responsive? | [Training receipt](../experiments/04_offline_recap_vs_rft/results/recap_training.json) | Original small-condition variant |
| What was registered for later work? | [Plan and amendments](../experiments/05_comparison/PLAN.md) | Design, not completion evidence |
| Which Stage 1 trials were selected or excluded? | [Selection](../experiments/05_comparison/stage1/selection.json), [exclusions](../experiments/05_comparison/stage1/exclusions.json) | Admission/selection, not held-out efficacy |
| What did the later methods score in smoke tests? | [200-start practice summary](../experiments/05_comparison/evidence/stage2/practice-smoke/summary.json) | Exploratory practice only |
| Why did the pilot stop? | [Failure receipt](../experiments/05_comparison/evidence/stage2/failure.json), [all recovered fit receipts](../experiments/05_comparison/evidence/stage2/fits) | Failed grid admission, not a completed multi-seed null result |
| Did unchanged controls match? | [Zero parity](../experiments/05_comparison/evidence/stage2/zero-parity/summary.json) | Infrastructure control |
| Does the sampler itself change scores? | [Sampler parity](../experiments/05_comparison/evidence/stage2/sampler-parity/summary.json) | Practice, unchanged v1 |
| Does reward affect the update? | [Gradient diagnostics](../experiments/05_comparison/evidence/probe-1213/B.json) | First-step intervention and related probes |
| Do EMA/raw or sampler changes help? | [EMA probe](../experiments/05_comparison/evidence/stage2-probe/summary-resumed.json), [transfer check](../experiments/05_comparison/evidence/probe-transfer-1213/summary.json) | Exploratory; read limitations |
| What does unfreezing change? | [SFT summary](../experiments/05_comparison/evidence/probe-sft-1213/summary.json) | One-seed practice diagnostic |
| What happened over time? | [Research log](../notes/research_log.md) | Chronology, failures, corrections |
| Where did this export come from? | [Provenance manifest](provenance.json) | Source branch/commit, paths, byte hashes |

## Recovered source and provenance

The public repo originally contained experiments 01–04. On 2026-12-15, its presentation was updated with a curated copy of the local `phase2-stage2` source plus later diagnostic notes and receipts. The manifest records the source commit and each exported file. The research log included uncommitted notes; this update does not backdate or invent an experiment history.

Public copies normalize identifying paths and run names. Checkpoint hashes, numerical results and historical seals are preserved. Embedded seals refer to the private originals. Use packaged_sha256 in the manifest to verify exported bytes. Diagnostic scripts require the original artifacts and path configuration.

Large local/Modal archives include model weights, replay packs, images and per-episode logs referenced by the receipts. Their presence and byte identity were not revalidated in this documentation pass. No claim is made that every historical run used today's code. Original research worktrees were left unchanged.

## Verification of this update

The packaging pass checks JSON parseability, Python syntax without importing project modules, local links in newly written guides, original receipt hashes, and unchanged registered lock bytes. It does not execute project code, run the ML test suite, access final-test outcomes, or launch simulation or paid compute. See [verification.json](verification.json) for the actual check results.
