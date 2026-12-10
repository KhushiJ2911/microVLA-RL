`infra/modal_power.py` now uses the shared Modal SDK loader. Stage 1 preflight requires the new AST test, which flags direct Modal imports anywhere under `infra/`, `scripts/`, `core/`, and `methods/` except inside `infra.modal_app.import_modal()`.

Static review found no other Stage 1 entry point with the same interpreter or import-path issue. No pytest, Python, or Modal commands were run.

[Sol S1v report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s1v_report.md)