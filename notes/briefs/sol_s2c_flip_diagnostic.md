# S2c — RECAP flip-gate diagnostic (standalone, no Stage 1 code changes)

## Context
Stage 1 pilot-a stopped (PLAN A1): the RECAP label-flip gate (mean |a(good) − a(bad)| on the 64 locked gate
decisions, deployed EMA weights, threshold 0.01) failed at every pilot lr:
3e-5 → 0.0070, 1e-4 → 0.0079, 3e-4 → 0.0053 (runs/stage1/pilot-recap-*/training.json). The failed fits saved no
checkpoint. Hypothesis (unverified): EMA 0.999 over 400 steps keeps only ~33% of the trained change, so the deployed
policy barely uses the label. Note `methods/recap_policy.update_recap_ema` copies the label embedding raw (not EMA).

## Task
Write a NEW standalone script `infra/modal_flip_diagnostic.py` (same pattern as `infra/modal_phi_diagnostic.py`).
It must NOT modify any existing file except: adding its own test, and registering that test if the repo's guard
tests require it. Do not touch scripts/posttrain.py, methods/*, infra/modal_posttrain.py, core/*, locks, receipts,
the spend guard, or anything under runs/.

It runs ONE RECAP (sparse, variant `recap`) training on Modal (L4) that is identical to the Stage 1 pilot fit at
lr 1e-4: pilot seed 100, the pilot pool `runs/stage1/pool-100`, the same demo cache/demos, 400 steps, batch 64,
freeze vision+prefix, demo_frac .25, label lr 1e-3, label dropout 0.2, the pinned Stage 1 critic config, the same
training RNG. Reuse the existing functions (pool reading, critic fit, labelling, demo pack, training loop pieces)
by importing them; do not re-implement the method. If reuse of the training loop is impossible without editing
it, say so in the report and stop rather than editing it.

During training keep, in addition to the normal EMA 0.999 copy, shadow EMA copies at decays 0.99 and 0.995
(apply update_recap_ema semantics), and the raw weights. At steps 100, 200, 300, 400 measure, with the existing
`methods.recap` gate object on the same 64 locked gate decisions (`runs/stage1/gate-decisions`) and same noise:
mean |good − bad|, mean |good − null|, mean |deployed − v1| for each of: raw, EMA .99, EMA .995, EMA .999.
Also report the L2 norm of (label_embed[GOOD] − label_embed[BAD]) at those steps.
Sanity: at step 400 the EMA .999 numbers must match the pilot's recorded gates for pilot-recap-1e-4
(0.0079 / 0.0102 / 0.0203) within float tolerance if the training is bit-identical; report the match or mismatch.

Output: JSON to `--out` (default runs/flip-diagnostic.json) + a printed table. Write nothing else to runs/stage1.
Use the shared Modal loader (`from infra.modal_app import modal`), the spend guard `reserve()` with `--spend-cap`
required, and do NOT bypass `assert_no_failure` (runs/stage1/failure.json currently exists; the script must pass
an explicit diagnostic path that the guard already supports, or, if none exists, report that and stop — do NOT
add an opt-out to infra/spend.py).

## Tests
Add a CPU unit test that the shadow EMAs follow update_recap_ema semantics and that the script imports only via
the shared loader. Do not run tests locally (no local compute); Claude runs them on Modal.

## Report
Write notes/briefs/sol_s2c_report.md: files changed, how each Stage 1 setting is reused (with file:line), how the
failure.json guard is handled, estimated Modal cost.
