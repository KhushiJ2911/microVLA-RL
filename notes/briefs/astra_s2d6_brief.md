# Astra re-review — S2d6 (read-only; do NOT run any Python/torch/tests locally)

Scope (operating rule now in PLAN A7 / docs/usage.md): Stage 1 runs only through scripts/stage1_runner.py; standalone
launchers are not used for Stage 1 trials; committed evidence files are never hand-edited. Review the current
git diff (S2d..S2d6; report notes/briefs/sol_s2d_report.md). Confirm items 1, 2, 5 of notes/briefs/astra_s2d4_review.md
are fixed, the scope rule is stated and (where implemented) enforced, and earlier fixes stay intact.
MUST-FIX only for: unfair or wrong Stage 1 results; the runner path (pilot-a resume → pilot-b → freeze → seeds →
final) failing; repeated spend through the runner; forged/incorrect exclusions through the runner; tests that would
fail. Everything else: NOTE. End with one line: PASS, or MUST-FIX with a numbered list.
