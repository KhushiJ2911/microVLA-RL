# Sol S1v: modal_power direct import (do NOT run anything: no pytest, no python, no modal)
Failure in pilot-a (runs/stage1/logs/power.log): `infra/modal_power.py:8 import modal` -> ModuleNotFoundError
under the project interpreter (microVLA venv has no modal; the SDK lives in the uv tool install). Every other
local Modal entry point gets the SDK via `infra.modal_app.import_modal()` / `from infra.modal_app import modal`.
1. Make infra/modal_power.py obtain modal the same way as the other infra/modal_*.py modules. Minimal change.
2. Add a static (AST) regression test in tests/test_modal_submission_guards.py (or a new small test file):
   no module under infra/, scripts/, core/, methods/ may `import modal` / `from modal ...` at any level, except
   inside infra/modal_app.py's import_modal. Make sure the new test is included wherever REQUIRED_TESTS /
   preflight test evidence requires it (core/stage_test_evidence.py), if that list enumerates test files.
3. Check whether any other local entry point the runner launches (scripts/stage1_runner.py steps) would hit
   the same class of problem (wrong interpreter / missing local import path). Report; fix only if same class.
Write notes/briefs/sol_s1v_report.md (<=150 words): diff summary and findings for 3.
