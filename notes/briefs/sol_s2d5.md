# S2d5 — fix MUST-FIX 1, 2 and 5 of notes/briefs/astra_s2d4_review.md; scope rule for 3, 4, 6

1. Normalize the evaluation `--out` to Path before output_lock (item 1), with its regression passing.
2. Isolate the preflight/test ledger from the live exclusion ledger and cover image construction after archival
   (item 2). The Modal test run must pass on the resumed pilot-a state.
3. At archival, register ALL validated legacy sparse failures (3e-5, 1e-4, 3e-4) before clearing the stop (item 5),
   with a regression.
4. Items 3, 4, 6 concern standalone launchers and hand-resealed files. Do not build more machinery for them. Instead
   add to PLAN A7 and docs/usage.md an explicit operating rule: "Stage 1 is run only through scripts/stage1_runner.py
   (scripts/stage1_run.sh); standalone launchers (infra.modal_posttrain, infra.modal_sft, core.evaluate CLIs) are not
   used for Stage 1 trials, and committed evidence files are never edited by hand." Where cheap, make the standalone
   launchers refuse Stage 1 trial destinations (runs/stage1/**) unless invoked by the runner (the runner already sets
   MICROVLA_STAGE1_STEP); no other new machinery.
Do not change locks or anything entering the validation of the existing SFT/RFT/zero-step receipts. Do NOT run any
Python, torch or tests locally. Append an S2d5 section to notes/briefs/sol_s2d_report.md with file:line.
