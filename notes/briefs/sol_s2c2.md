# S2c2 — fix Astra MUST-FIX 1 in infra/modal_flip_diagnostic.py

Read notes/briefs/astra_s2c_review.md (MUST-FIX 1). Make `--out` safe: before any packing or spend reservation,
resolve the output path and reject it unless it is outside runs/stage1/, outside experiments/05_comparison/stage1/
(locks), and not equal to (or inside) the --base checkpoint, the --demo-cache directory, the pool, the gate-decisions
directory, or the spend ledger directory. Simplest acceptable rule: require the resolved --out to be a .json file
directly inside the repo's runs/ directory and not under runs/stage1. Add a regression test that the practice lock
path and a runs/stage1 path are rejected with no spend reservation. Only edit infra/modal_flip_diagnostic.py and
tests/test_modal_flip_diagnostic.py. Do not run tests locally. Append a short section to notes/briefs/sol_s2c_report.md.
