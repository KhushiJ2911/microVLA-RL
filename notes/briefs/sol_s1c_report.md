Implemented S1c on `phase2-comparison`. Failed zero-update and RECAP flip gates now write `training.json` with `gates.passed=false` and a reason, exit nonzero, and leave no `latest.pt`. Qualifying runs require the locked practice recording. Explicit `--smoke-gates` runs are marked non-qualifying. Pool validation binds the manifest to its training seed and pins both the base checkpoint and every rollout row to preregistered v1. Direct Modal collection canonicalizes RECAP β before cache lookup and result writes.

Stage 1 uses pilot seed `100` and analysis seeds `0..7`. Each pool locks 1,600 episodes and preselects 200 intact four-replica groups before collection. S1d made Flow-SDE the seed-pool default and a requirement for qualifying runs. Practice gate decisions use Euler.

Final evaluation keeps **all 25 arms of each start in one Modal container**. I raised the Stage 1 timeout to **3,600 seconds** against the supplied estimate of **1,750 seconds** for 25 episodes. State, first-frame, or shared-noise mismatches void the start for every arm.

### Commands updated for S1d

```bash
LOCKS=experiments/05_comparison/stage1/locks
RUN=runs/stage1
SELECTION=experiments/05_comparison/stage1/selection.json

python -m core.protocols stage-lock --stage 1 --out "$LOCKS"
python -m core.protocols verify --stage 1 --locks "$LOCKS"

python -m core.evaluate --protocol stage --lock "$LOCKS/practice.json" --compare-sde \
  --policy "tiny:$V1" --out "$RUN/pool-sampler-parity" --spend-cap "$CAP" --wandb disabled
python -m scripts.collect_pool --seed 100 --locks "$LOCKS" \
  --base "tiny:$V1" --sampler flow-sde --out "$RUN/pool-100" --spend-cap "$CAP"
python -m scripts.collect_pool --practice --locks "$LOCKS" \
  --base "tiny:$V1" --out "$RUN/gate-decisions" --spend-cap "$CAP"

python -m core.evaluate --protocol stage --lock "$LOCKS/practice.json" \
  --policy "${PILOT_ARMS[@]}" --out "$RUN/pilot-practice" --spend-cap "$CAP" --wandb disabled
PILOT_EVIDENCE=(--selection "$SELECTION" --pilot-summary "$RUN/pilot-practice/summary.json"
                --sampler-summary "$RUN/pool-sampler-parity/summary.json")
python -m core.evaluate freeze-selection --locks "$LOCKS" "${PILOT_EVIDENCE[@]}"

python -m core.evaluate --protocol stage --lock "$LOCKS/final.json" \
  "${PILOT_EVIDENCE[@]}" --practice-summary "${PRACTICE_SUMMARIES[@]}" --policy "${FINAL_ARMS[@]}" \
  --out "$RUN/final" --spend-cap "$CAP" --wandb disabled

python -m experiments.05_comparison.analysis \
  --results "$RUN/final/results.jsonl" --out "$RUN/final/analysis.json"
```

The usage guide shows how to populate the pilot and final arm arrays and record every analysis seed's practice summary. [Stage 1 usage](../../docs/usage.md#stage-1-comparison)

### Files and tests

- Gates and training lineage: `scripts/posttrain.py`, `infra/modal_posttrain.py`, `methods/recap.py`
- Locks, collection, and evaluation: `core/protocols.py`, `scripts/collect_pool.py`, `core/rollout.py`, `infra/modal_app.py`, `core/evaluate.py`, `core/policies.py`, `methods/recap_policy.py`
- Analysis and usage: `experiments/05_comparison/analysis.py`, `pyproject.toml`, `docs/usage.md`
- Tests in `tests/test_recap.py`, `tests/test_evaluate.py`, `tests/test_rollout.py`, `tests/test_stage_protocols.py`, and `tests/test_stage_analysis.py` cover gate failures, manifest and digest rejection, β cache reuse, collection resume, Flow-SDE likelihood replay, lock disjointness, 25-arm co-location, whole-start voiding, and hand-calculated statistics.

PLAN §1.6 governs the verdicts. The analysis reports win, loss, or inconclusive, with the paired seed-t interval, a fixed-seed 10,000-draw two-way bootstrap, Holm adjustment, and exact within-seed McNemar tests. S1d binds final admission to the frozen pilot selection and the recorded practice evidence for collapse, RECAP good-versus-bad success, and pilot zero-step rollout parity.

**Read and edited only.** No tests, lock generation, Modal jobs, or commits were run. Actual 25-arm runtime remains unmeasured.
