# S2h: Amendment A8, zero-step rollout parity gate (user-approved 2026-12-11)

Repo: this checkout, branch phase2-comparison. Edit files only. **Do not run anything locally**: no pytest, no python, no sim, no checkpoint loads, no probes. Claude runs the tests on Modal.

## Evidence (measured, already logged in notes/research_log.md S2g)
- The freeze phase stopped: `Stage 1 zero-step rollout parity failed for sft-continue`. The v1 vs sft-continue zero-step pair on 200 pilot practice starts: 147 both succeed, 51 both fail, only_a 1, only_b 1. Successes are 148 vs 148.
- S2g (Modal): the sft and rft zero-step exports have 0 differing tensors from v1 (deployed, raw and EMA overlay), the same norm, tokenizer and config, and bitwise-identical actions on the 64 gate decisions. The training receipts already carry `zero_update_bit_identical: true`, and `validate_training` requires it.
- Rollout evaluation is not bitwise repeatable for identical weights: v1 and the zero-step copy take identical action sequences on only 181/200 starts on the same worker; v1 compared with its own earlier sampler-parity run differs on 53 starts' actions and on 1 outcome. Exact per-start outcome agreement is therefore stricter than the evaluator can deliver for v1 against itself.

## User decision (approved)
Replace the zero-step rollout parity requirement as follows. Nothing else in the protocol changes.

The zero-step rollout parity check **passes** iff all of these hold:
1. A paired record exists for v1 vs the zero-step arm (either key order, as now).
2. `complete_pairs == planned_starts` and `incomplete_pairs == 0`.
3. The zero-step arm's practice successes equal v1's practice successes (same count).
4. The cell totals are consistent: `both_succeed + only_a == wins(first arm)`, `both_succeed + only_b == wins(second arm)`, and all four cells sum to `planned_starts`. Mind key order (`f"{reference} vs {spec}"` or the reverse) when mapping only_a/only_b to arms.
5. At most one zero-step arm per mode (keep the existing `mode in zero_steps` duplicate check).

The pre-existing weight/action bit-identity requirement stays: `validate_training` still requires `zero_update_bit_identical is True` for every receipt, including the 0-step receipts. Do not weaken it.

**Discordant outcomes are recorded, not hidden.** When `gate_flags` is given, record for each zero-step spec: `zero_step_rollout_parity` (bool, as now) plus `zero_step_discordant_starts` (int = only_a + only_b). Make sure this ends up in whatever freeze/selection output already carries `gate_flags` so the write-up can report it. If the selection record is hashed/sealed, include the new field through the existing sealing path (no hand-written hashes).

## Code
- core/stage_evidence.py `pilot_choices` (~lines 414–428): implement the rule above. Keep the error message text `Stage 1 zero-step rollout parity failed for {mode}` for failures.
- Check every other place that rechecks zero-step parity (e.g. final admission in core/evaluate.py, stage_reporting, stage_wandb) and make it apply the same A8 rule, so the freeze and final checks agree. Grep for `only_a`, `only_b`, `zero_step`, `rollout parity`.

## Tests (Claude will run on Modal)
- tests/test_evaluate.py parametrised case `("zero_step", None, "zero-step rollout parity failed")` currently sets only_a=1 alone. Under A8 that alone is an inconsistent table, so: change it to a real A8 failure (unequal success counts: change the zero-step arm's practice successes so it differs from v1 and the paired table consistently), and keep it expecting the failure.
- Add tests: (a) balanced discordance (only_a=1, only_b=1, equal counts, consistent table) **passes** freeze and records `zero_step_discordant_starts == 2`; (b) unequal counts fail; (c) inconsistent cell totals fail; (d) incomplete pairs fail; (e) a 0-step receipt with `zero_update_bit_identical` false still fails (existing coverage is fine if already present; point to it in your report).
- Update tests/test_stage_wandb.py only if needed.

## Docs
- experiments/05_comparison/PLAN.md: under `## Amendments`, append **A8 (2026-12-11, user-approved before the freeze phase)** with the evidence summary (3 bullets) and the new rule. Also edit §1.4 line "Zero-update parity is also verified as rollout success parity …" to point to A8 (equal success counts on the same starts and noise, with discordant starts reported; bit-identical weights and gate actions remain required).
- docs/usage.md ~line 249: "zero-step paired outcome parity" → describe the A8 rule.
- Do not touch notes/research_log.md (Claude writes it), the exclusions ledger, or runs/.

## Report
Write a short report: files changed, the exact new condition, every place that checks zero-step parity and how each now behaves, and the tests added. No claims about tests passing (you cannot run them).
