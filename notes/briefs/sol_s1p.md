# Sol S1p: 2 failing Modal tests + a parallel Stage 1 runner

Repo: this directory. **Run NOTHING locally.** Read and edit only.

**A. Failing tests (Modal run on the current tree):**
1. `tests/test_stage_power.py::test_a5_power_uses_df_six_400_starts_and_separate_holm_thresholds`:
   `brentq` hits NaN at effect ≈ 19.87 in `experiments/05_comparison/power.py:32` (`detection_power` returns NaN,
   probably from scipy's noncentral t at a large noncentrality). Make `detection_power` numerically robust (e.g.
   nct.sf with a fallback, clip, or a bracket that stops at the first effect with power ≥ .8). Then test the
   monotonicity and finiteness of the whole power curve on [0, 100] for every scenario.
2. `tests/test_evaluate.py::test_stage_final_uses_common_lr_and_admits_up_to_50_with_gated_tuned_recipes[final_stage0]`:
   FileNotFoundError `.../runs/locks/practice.json`. The setup prints a lock digest, but the test reads the locks
   from a different directory than the fixture wrote them to. Fix the test (or the code, if the code uses the wrong
   path) and say which.

**B. Parallel runner** `scripts/stage1_run.sh`, for user-approved speed. Fairness and outputs must be identical to
the documented sequential commands in docs/usage.md; only the wall-clock changes.
- `set -euo pipefail`. Requires CAP, PY, V1, DEMOS, RAW_SPATIAL_DEMOS. Phases are run explicitly:
  `pilot-a`, `pilot-b`, `freeze`, `seeds`, `final`.
- **pilot-a** (sequential where there is a dependency):
  - stage-lock + verify;
  - power;
  - tests with v1 assets;
  - demo progress;
  - sampler parity;
  - then pool-100 and gate-decisions in parallel;
  - then all 20 pilot fits (5 methods × {zero, 3 lr}) in parallel;
  - stop.
- **pilot-b:** the pilot practice evaluation.
- **freeze:** freeze-selection.
- **seeds:** for all 7 seeds in parallel:
  - pool, then the primary fits (in parallel within the seed), then tuned fits if selection requires them, then
    the seed's practice evaluation;
  - **on the first failure anywhere, stop every other running step** (kill the background jobs and stop their
    Modal apps by name), write a failure record, and exit non-zero;
  - other steps refuse to start while a failure record exists.
- **final:** the single final run plus the analysis.
- Each step logs to `$RUN/logs/<step>.log`. Use bounded parallelism (`--max-parallel`, default 20 fits and 7
  seeds). If Modal GPU concurrency is limited, fits simply queue.
- Resume: rerunning a phase skips steps whose receipts already validate, using the existing resume paths. It never
  re-runs a completed paid step.
- Update docs/usage.md.
- Tests: a bash-level test with stub commands, run on Modal by pytest via subprocess, checking:
  - one stub failure kills the siblings and blocks later phases;
  - completed steps are skipped on rerun;
  - the phase order.

Report changes and tests. Run nothing.
