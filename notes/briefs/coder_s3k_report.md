Implemented S3k against HEAD `ec7fd37`, covering all 11 numbered items and four P2 items. Item 1 already met the review requirement. Item 3 needed additional recovery and scoring coverage.

**Verification was static only.** No project code, tests, simulator, or Modal jobs were executed. Production readiness remains unverified.

### Per-item report

Test references below are in `tests/test_stage2.py` unless otherwise specified.

| Item | Implementation | Regression test |
|---|---|---|
| 1 | Verified realistic sampler descriptors and dispatched labels. `scripts/stage2_jobs.py:225` | `:857` — dispatcher fixture |
| 2 | Immutable worker-return bundles, video digests, interrupted-append recovery, duplicate rejection and ambiguous-submission blocking. `core/stage2_collection.py:105`, `core/rollout.py:544`, `core/stage2_evaluate.py:184` | `:518` — interruption, conflicts, duplicates and ambiguity |
| 3 | Extended the 12 GiB, 46-arm production smoke with partial publication recovery, strict hold validation and receipt revalidation before final access. `core/stage2_evaluate.py:56,84`, `infra/modal_app.py:498`, `scripts/stage2_runner.py:758` | `:397,562` — smoke admission, recovery and resource refusals |
| 4 | Sealed Stage 1 inventory, import/resume/admission rechecks and exact frozen learning rates. `core/stage2_data.py:21`, `scripts/stage2_runner.py:99,244,260,730` | `:1188,1221` — coherent replacement, changed bytes and alternative grid rate |
| 5 | Complete frozen anchor configuration validation, including demo fractions, precision and compute allowance. `core/stage2_data.py:53,318` | `:1636` — both anchors with internally consistent recipe mutations |
| 6 | Compared realized replica identities, settled hashes and authenticated chunk keys before fitting. Preserved comparison receipts. `methods/recap.py:283`, `core/stage2_data.py:151`, `scripts/stage2_runner.py:314` | `:1240` — cross-sampler mismatch and truncation |
| 7 | Common parent-relative and v1-relative movement evidence, finite executable commands and positive deployed EMA movement. `methods/stage2_online.py:134`, `core/stage2_evidence.py:93` | `:256,276` — movement boundaries, unchanged parent and nonfinite commands |
| 8 | Stable EMA interpolation and independent raw/deployed expert movement checks. `methods/stage2_euler_train.py:403,407,620` | `tests/test_expo.py:193` — zero-gradient and one-sided movement |
| 9 | Archive provably unsent fits only on final local guard refusal. Preserve ambiguous attempts. `infra/modal_app.py:321`, `infra/modal_stage2.py:183`, `infra/modal_posttrain.py:530` | `:966,1009` and `tests/test_modal_submission_guards.py:121` |
| 10 | Dedicated seed-zero production fit and practice gate, independently verified smoke receipt before releasing other seeds. `scripts/stage2_runner.py:680,701,717` | `:1713` — batch blocking and exactly five counted fits |
| 11 | Pinned host numerical environment and added host-versus-worker golden-vector agreement before collection. `scripts/stage2_run.sh:9`, `infra/modal_stage2_replay.py:18,32`, `scripts/stage2_jobs.py:281` | `:1267` — host, worker, runtime and source drift |
| P2 — Failed telemetry | Persist flagged failure payload before propagation and reconstruct missing payloads during recovery. `scripts/stage2_jobs.py:66,81,204`, `scripts/posttrain.py:268` | `:1767` — hard failure, recovery and empty telemetry |
| P2 — Stage 1 parsing | Restored guarded argument parsing while retaining destination protection. `core/evaluate.py:590`, `scripts/collect_pool.py:30`, `infra/modal_posttrain.py:727` | `:765,832` — protected destinations and managed parse failures |
| P2 — Zero-step timeout | Added explicit L4 timing evidence, Euler phase breakdown and pre-batch verification. `methods/stage2_euler_train.py:541,591`, `scripts/stage2_runner.py:483,523,563` | `:654,714` — timing completeness, overrun and release ordering |
| P2 — Flag consistency | Preserved canonical IDs and attached failed-gates display labels to practice telemetry, results and audit outputs. `scripts/stage2_jobs.py:33`, `core/stage_audit.py:52,102`, `core/stage2_evaluate.py:222` | `:397,1767` — audit labels, canonical counts and practice naming |

Updated `docs/usage.md` to document the revised workflow.

### Decisions and outstanding evidence

- **RECAP-dense** uses seed zero as its counted production smoke. The remaining four seeds wait for verified fit and practice evidence. Total allocation remains five fits.
- **Evaluation smoke** uses the first locked non-final practice start. It validates every observed successful hold without introducing a success-rate selection threshold.
- **Anchor compute allowance** is checked against the frozen training configuration’s 3,600-second cap.
- **Golden vectors** add one guarded CPU preflight job comparing 64 edit-noise draws.
- **Training caps** remain 120 seconds for zero-step, 1,800 seconds per trained round and 3,600 seconds total.

Claude’s Modal execution is still required to establish fixture results, actual golden-vector agreement, zero-step feasibility, production smoke measurements and final readiness.