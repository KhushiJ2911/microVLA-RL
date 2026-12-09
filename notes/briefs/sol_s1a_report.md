Implemented Stage 1 training and the spend-guard fix. No Python, tests, or Modal jobs ran locally. No commit was made.

- `infra/spend.py` now reconciles overlapping jobs as a group. It preserves billing credit through receipt shrinkage and late receipts. `infra/modal_tests.py` prints the exit code, skip count, and skip reasons.
- `methods/recap.py`, `methods/recap_policy.py`, `scripts/posttrain.py`, and `infra/modal_posttrain.py` implement expert-side label conditioning, matched offline budgets, pool and demo provenance, and the 64-decision gates. `training.json` records the budget, completed steps, GPU-seconds, and gate metrics.
- `core/policies.py`, `core/rollout.py`, `core/evaluate.py`, and `infra/modal_app.py` carry β through policy loading and Modal evaluation. Fixed checkpoints use `recap:PATH@beta=1.0`; experiment-04 checkpoints use `recap-legacy:PATH`.
- `tests/test_spend.py`, `tests/test_recap.py`, and `tests/test_modal_sources.py` cover both billing orderings, the projection floor, RECAP initialization parity, dropout, optimizer groups, EMA, CFG, legacy loading, matched budgets, and skip reporting.

New CLI options are `--pool DIR`, `--mode sft-continue`, `--label-lr` (default `1e-3`), `--label-dropout` (default `0.2`), and `--gate-decisions DIR`. The existing `--seed` drives training, and offline `--steps 0` exports a parity checkpoint.

For the preregistered gates, pass recorded v1 practice rollouts with `--gate-decisions DIR`. Omitting it uses the training pool for a smoke check, and the receipt records that choice. The action gates run on CPU inside the training worker. Practice rollout parity, collapse, and good-versus-bad success still need evaluation.

For Claude, from the repo root with the approved cumulative cap in `APPROVED_MODAL_SPEND_CAP`:

```bash
PYTHONPATH= MICROVLA_ROOT=../Mujuco ../Mujuco/.venv/bin/python -B -m infra.modal_tests --spend-cap "$APPROVED_MODAL_SPEND_CAP"
```