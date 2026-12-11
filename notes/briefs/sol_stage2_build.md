# Stage 2 build (S3a): GRPO vs PPO-with-critic, per Astra's design

Work ONLY in this worktree (branch phase2-stage2). Stage 1 is running live from a different checkout; never touch ../microVLA-RL-phase2.
**Run nothing locally**: no python, pytest, sim, torch, checkpoint loads, probes or Modal calls. Edit files only. Claude runs the tests on Modal.

## Spec
Implement notes/briefs/astra_stage2_design_final.md (Astra's reviewed design) in full. The user has delegated the open decisions; adopt every recommendation in its §7 as written, with these dated amendments (2026-12-12, user-delegated):

1. **LR grid** {3e-7, 1e-6, 3e-6} for both arms (Stage 2 amendment in PLAN).
2. **Zero-step rollout parity uses the A8 rule** from Stage 1 (see core/stage_evidence.py `pilot_choices` and PLAN A8), not "zero discordant successes": complete pairing, integer counters, equal success counts, consistent table; bit-identical weights and gate actions/commands remain required. Record discordant starts. (Stage 1 measured that the evaluator is not bitwise repeatable for identical weights.)
3. **Parallelism for speed**: a `scripts/stage2_runner.py` (+ `scripts/stage2_run.sh`) modelled on the Stage 1 runner, with `--max-parallel N` for concurrent fits/seed workflows (fits run on Modal; the local per-fit process must stay light: avoid holding large packs in local RAM/disk where possible, and clean temp packs after upload; laptop has ~15 GB RAM, ~24 GB free disk; Stage 1 used --max-parallel 3). Rollout/evaluation should allow more Modal workers than now if the code has a concurrency/shard knob: expose it as a runner flag with a sensible default (e.g. up to 64 containers) without changing results (noise keyed by start/decision, all arms of a start in one container as now).
4. The pilot runs the first config (1e-6) for both arms end to end as the **smoke**, then the runner pauses for review ("reviewed" on stdin, like Stage 1) before the other four pilot jobs. Also a cheap fixture smoke of validators per the design's "Smoke every gate before batching".
5. Spend: every Modal submission goes through infra/spend.py reserve/cap like Stage 1; cap passed via env CAP. Never write the spend ledger directly.
6. Stage 2 outputs under runs/stage2/, its own failure record, selection, exclusions and locks under experiments/05_comparison/stage2/. Do not modify Stage 1 behaviour; any shared-code change must keep all Stage 1 tests valid (Stage 1's source certification must not be needed again, but its tests must still pass).
7. Log every curve to wandb as Stage 1 does (KL, clip fraction, ratio quantiles, losses, critic Brier, advantage stats, practice/final metrics).
8. Do not use the name "placebo" or similar invented labels; use descriptive names.

## Docs
- experiments/05_comparison/PLAN.md: add a Stage 2 section (from the design) and an amendment A9 recording the decisions above.
- docs/usage.md: Stage 2 runner usage, phases, launch template, recovery (archive failure record, rerun phase).

## Tests
Add Modal-runnable pytest coverage for: PPO critic (fold isolation, GAE on hand-worked success/failure/timeout traces), GRPO advantages, exact-budget admission (short fit fails, GPU overrun fails), round-2 behaviour identity, replay ratio gate, KL rollback never publishing rejected state, zero-step A8 parity, collapse boundary, final lock disjointness from all Stage 1 and phase-1 resets, 16-arm final admission with RFT anchors, analysis family of five with Holm, runner phase sequencing/resume/failure record, and that launchers refuse Stage 2 destinations outside the runner. Tests must not need .git (Modal image excludes it) and must stay under the Modal test timeout.

## Report
Write a report: files added/changed, how each design gate is enforced (file:line), runner phases and launch command, what remains unverified until Modal tests/smoke run. Be precise; no claims of passing tests.
