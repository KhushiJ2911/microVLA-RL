# Astra review S2h (A8 zero-step rollout parity)

Read-only. Do NOT run anything (no python, pytest, probes). Review only.

Brief Sol received: notes/briefs/sol_s2h_parity_a8.md (user-approved rule). Sol's report: notes/briefs/sol_s2h_report.md. Full diff: notes/briefs/s2h.diff (read the live files too).

Check:
1. The implementation matches the A8 rule exactly, including key-order mapping of only_a/only_b, type checks, and that nothing else was loosened (zero_update_bit_identical still required for 0-step receipts; duplicate zero-step per mode still refused; equal success counts required).
2. Adding `gate_flags` to the sealed selection manifest: does every reader/rebuilder of selection.json (freeze, seeds, final admission in core/evaluate.py, runner, wandb, reporting) still agree, so final admission will not reject a selection built by freeze? Does any comparison of a rebuilt selection with the stored one now break or become order-dependent?
3. Whether freeze can now proceed on the real pilot data (v1 148, every zero-step 148, sft pair 147/1/1/51) and whether any other zero-step pair could still fail for reasons unrelated to A8.
4. Tests are correct and cover the cases; anything that would fail on Modal.
5. Fairness: any way this lets a method get an advantage.

End with exactly one line: VERDICT: PASS or VERDICT: MUST-FIX followed by numbered must-fix items.


Round 2: Sol applied your two must-fix items (report notes/briefs/sol_s2h_fix_report.md; updated diff notes/briefs/s2h.diff). Re-check both and anything they touched. End with exactly one line VERDICT: PASS or VERDICT: MUST-FIX + items.
