# S2c3 — fix Astra S2c2 MUST-FIX 1 (symlinked input overwrite) in infra/modal_flip_diagnostic.py

Read notes/briefs/astra_s2c2_review.md. Close every overwrite path at once: before packing or reserving spend,
refuse if `--out` already exists in any form (os.path.lexists, so a symlink or dangling symlink also counts), and
write the final report with exclusive creation that never follows or replaces an existing path (os.open with
O_CREAT|O_EXCL|O_NOFOLLOW where available, writing to a new file; no atomic replace). Keep the existing
runs/ directory rule. Add regression tests: an existing --out file, an --out symlink to a protected input, both
refused before packing/reservation. Only edit infra/modal_flip_diagnostic.py and tests/test_modal_flip_diagnostic.py.
Do not run tests locally. Append a short section to notes/briefs/sol_s2c_report.md.
