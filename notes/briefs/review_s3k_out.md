# Re-review of `9c6f452`

**Do not launch the combined experiment.** The original dispatcher failure is fixed, but a different mandatory fixture now fails deterministically. The revised spend guard also introduces an undercount risk.

I reviewed `git diff f45ecac..9c6f452` against the original findings and `notes/INTEGRITY.md`. This was read-only static inspection. No project code, tests or Modal jobs were executed.

## Ranked must-fix findings

### P0 — Mandatory PPO-dense fixture crashes

`tests/test_ppo_dense_rewards.py:142–147`, `core/stage2_data.py:142–148`, `core/stage_test_evidence.py:12–13`

`round1_index()` now calls `stage_recording(directory, lock, pairing_out=pairing)`. The existing fixture replaces that function with `validate(directory, original)`.

This deterministically raises `TypeError` for the unexpected `pairing_out` keyword before the pool-selection assertions execute. The fixture is mandatory for preflight.

**Fix:** Update the mock to accept and populate `pairing_out` with realistic replica identities, settled hashes and chunk keys. Assert the exact selected pairing order and digest. The new test at `tests/test_stage2.py:1240` constructs indices directly and misses this integration boundary.

### P0 — Decreasing billing reports can reopen spend capacity

`infra/spend.py:141–170,177–195,288–313`

The previous guard retained the highest observed project billing total (`f45ecac:infra/spend.py:338–343`). The replacement uses only the latest report. A syntactically valid empty page or downward revision can therefore reduce projected spend and authorize additional submissions against previously consumed capacity.

The corresponding monotonic-billing regression coverage was removed.

**Fix:** Persist the highest verified project-only billed total under the new ledger lock, or refuse unexplained decreases. Reject an unexplained empty historical baseline given the documented Stage 1 activity. Keep outstanding receipts fully additive. Add decreasing-report and empty-report tests across process restarts.

### P1 — Fresh ledger leaves a transition gap

`infra/spend.py:229–242,293–310`, `docs/usage.md:116–118`, `tests/test_project_billing.py:115–133`

The separate ledger correctly preserves the legacy workspace file. However, active or recently completed project jobs submitted through older checkouts are invisible until their billing appears. Those checkouts can also continue reserving independently.

The isolation fixture uses an empty legacy pending set, so it does not exercise this risk.

**Fix:** Establish a verified handoff with legacy submitters stopped and outstanding project work accounted for through complete billing hours. Alternatively, record independently verified carryover reservations in the new ledger. Test delayed billing across that handoff without modifying the legacy file.

### P1 — Production evaluation smoke can miss successful scoring and publication

`core/stage2_evaluate.py:63–81,97–108`, `core/rollout.py:138–141`, `core/stage_audit.py:36–49,90–98`, `tests/test_stage2.py:562–575`

The production worker, checkpoint mounts, memory checks, raw video transport and recovery are substantially improved. However, the fixture explicitly accepts an all-unsuccessful smoke with empty hold traces.

That execution skips successful-hold scoring and can publish an empty audit selection. `scored_holds` is informational.

**Fix:** Add a deterministic non-final integration diagnostic exercising successful strict scoring and actual audit-clip publication, bound to the same worker and source. Require that evidence before final admission. Preserve the registered scientific starts and avoid introducing a success-rate threshold or outcome-dependent retries.

## Original findings checklist

Test references below are in `tests/test_stage2.py` unless specified. “Fixed” means the implementation and meaningful regression coverage are present under static inspection.

| Item | Assessment | Regression coverage |
|---|---|---|
| 1. Dispatcher fixture | Fixed | `:857` checks both dispatched sampler labels |
| 2. Single-touch recovery | Fixed | `:397,518` cover partial commits, conflicting outcomes, duplicate returns and ambiguity |
| 3. Production evaluation smoke | **Partial** | `:397,562` miss mandatory successful-path coverage |
| 4. Frozen Stage 1 inputs | Fixed | `:1188,1221` reject replacement snapshots and changed selection rates |
| 5. Anchor recipes | Fixed | `:1636` mutates both recipes with coherent digests |
| 6. Round-one pairing | **Blocked** | `:1240` checks mismatches, but the import fixture crashes |
| 7. Movement gates | Fixed | `:256,276` cover unchanged parents and nonfinite commands |
| 8. EXPO-FT movement | Fixed | `tests/test_expo.py:193` checks zero-gradient and independent expert movement |
| 9. Refused submissions | Fixed | `:966,1009` distinguish unsent and ambiguous attempts |
| 10. Flagged dense smoke | Fixed in runner | `:1713` checks seed-zero ordering and batch blocking |
| 11. Host edit-noise agreement | Fixed in preflight | `:1267` rejects host, worker, runtime and source drift |

## P2 findings

| Finding | Assessment | Evidence |
|---|---|---|
| Failed `recap-dense (failed pre-registered gates)` telemetry | Fixed | `scripts/stage2_jobs.py:66–93,202–213`, test `:1767` |
| Stage 1 parsing boundaries | Fixed | Tests `:765,815,832` |
| Zero-step timeout | Instrumented, feasibility unverified | `scripts/stage2_runner.py:483–528,563–567`, tests `:654,714` |
| Flag consistency | Fixed in reviewed presentation paths | `core/stage_audit.py:58,120`, tests `:397,1767` |

The zero-step timing checks still depend on successful worker return. A hard timeout can prevent the phase breakdown from reaching the host. Preserve the registered cap and obtain actual Modal timing evidence before batch release.

## Additional audit hardening

` scripts/stage2_runner.py:454–460,793–800` and `experiments/05_comparison/stage2_analysis.py:48–95` do not independently revalidate completed final return bundles against `returns_sha256`. A subsequently damaged bundle can escape completed-phase verification even though published results remain pinned.

Reuse `ExactStarts.recover(..., complete=True)` before analysis and add a post-completion corruption fixture.

The conservative receipt arithmetic, overlapping reservations, hour-boundary handling, unreadable-report refusal and legacy-file isolation otherwise have useful regression coverage in `tests/test_project_billing.py` and `tests/test_spend.py`. Actual fixture success, production memory, host-worker agreement and timeout feasibility remain unverified.

VERDICT: MUST-FIX