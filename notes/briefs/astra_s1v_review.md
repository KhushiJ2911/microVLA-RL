**PASS** — `infra/modal_power.py` now uses the shared SDK loader. I found no other Stage 1 local entry point with the same import-path defect.

The AST guard walks every `.py` file in the four specified directories. It exempts both `import modal` statements inside `infra.modal_app.import_modal()`. Elsewhere, it checks each imported module’s original name, so it catches `import modal as m`, `from modal import X`, and imports nested inside functions or conditionals. `from infra.modal_app import modal` is correctly allowed.

The new pytest node ID matches `REQUIRED_TESTS`. `modal_tests` requires exactly one passing JUnit result per required node, the runner checks the source hash, and the runner tests cover a skipped import guard.

All four current lock-file hashes match both the `stage-lock` and `verify` receipts. After archiving `runs/stage1/failure.json`, resuming `pilot-a` with the same `PY` path and arguments skips both steps before launching a subprocess. `power` retries. Its failed import occurred before any spend reservation or Modal submission.

Static review only. No project code, tests, or Modal jobs were run.