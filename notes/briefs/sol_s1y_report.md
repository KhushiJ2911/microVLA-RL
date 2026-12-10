Φ grasp and A2 strict success now use robosuite’s whole-finger groups. The `bowl_pad_contacts` field keeps its name and stores one flag per finger. Weights, thresholds, and other gates are unchanged.

The new Φ hash invalidates the existing `demo-progress.json` even with its matching receipt. The next `pilot-a` run will recompute it. Pool and RECAP admission reject the old hash, and time-potential tables are rebuilt from validated pool data. The `stage-lock`, `verify`, and `power` receipts remain reusable. The `tests` receipt needs a refresh because it certifies the source tree.

Reclassifying the saved diagnostic contacts leaves one single-finger state in each affected demo. Updated the regression tests, usage docs, and A6. `git diff --check` passed. No Python, pytest, or Modal ran.

[Sol S1y report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s1y_report.md)

S1y2 checks the current Φ hash before reusing Stage 1 pool audits, gate decisions, fit receipts, or demo progress. The runner archives stale pool, gate, and fit outputs before recomputing them. The final run ID hashes the Φ implementation, binding strict-success rows and audit selection to that version. Analysis rejects stale or unversioned final markers. Added regression tests for recomputation and rejection. Tests and experiments were left unrun.
