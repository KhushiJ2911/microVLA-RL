# Astra review — S2c RECAP flip diagnostic (read-only)

Review the new files infra/modal_flip_diagnostic.py and tests/test_modal_flip_diagnostic.py against the brief
notes/briefs/sol_s2c_flip_diagnostic.md and Sol's report notes/briefs/sol_s2c_report.md. `git status` shows they are
the only code changes. Read the code they call (scripts/posttrain.py, infra/modal_posttrain.py, methods/recap.py,
methods/recap_policy.py, infra/spend.py) as needed.

Check, with file:line evidence:
1. Is the step-400 EMA .999 measurement truly the same computation as the Stage 1 pilot gate (same weights, same
   64 decisions, same noise, same deployment path)? Would the training be bit-identical to pilot-recap-1e-4
   (same RNG consumption; do shadow EMAs or the extra gate passes at steps 100/200/300 consume RNG or change
   training)? If not bit-identical, would the comparison still be informative?
2. Are the raw / EMA .99 / .995 measurements computed correctly (deployment built from the right state dicts;
   label embedding handled consistently; no aliasing between shadow copies and the live model)?
3. Spend-guard handling: it sets the existing MICROVLA_STAGE1_FAILURE override to runs/flip-diagnostic.stop. Is
   that an existing, intended mechanism, or a bypass of the Stage 1 stop? The Stage 1 runner is stopped
   (runs/stage1/failure.json exists for the flip-gate failure). Reservation still applies and caps spend?
4. Does it write anything under runs/stage1 or mutate any receipt, lock, cache, or pool? Any way it can corrupt
   Stage 1 state?
5. Any bug that would make the result misleading.

End with exactly one verdict line: PASS, or MUST-FIX with a numbered list.
