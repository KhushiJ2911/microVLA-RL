# Sol S1y: Φ grasp contact groups -> robosuite whole-finger groups (code only; do NOT run python/pytest/modal)
Evidence (user approved this fix; no trained-policy outcomes have been seen): runs/phi-diagnostic.json and
notes/briefs/astra_phi_demo_review.md. In task 2 demo_0 and task 6 demo_0 the expert holds the bowl rim between
gripper0_finger1_pad_collision and gripper0_finger2_collision (finger body) for ~50 states; Φ's grasp test requires both
`left_fingerpad` and `right_fingerpad` groups, so it reports no grasp for the whole carry.
Change (minimal, principled):
1. methods/progress.py: use robosuite's own `important_geoms["left_finger"]` / `["right_finger"]` groups (each already
   includes that side's pad) instead of `left_fingerpad` / `right_fingerpad`, for BOTH the Φ grasp test and the A2
   strict-success "no contact" check (consistent: released = no contact between either finger and the bowl). Rename
   identifiers/keys/messages from "pad" to "finger" ONLY where it does not change stored receipt/shard field names that
   other code or tests depend on; if a stored field name such as `bowl_pad_contacts` is part of the shard/receipt schema,
   keep the field name and document its new meaning instead (lower risk). Keep all weights, thresholds and gates unchanged.
2. Φ version hash (progress.version_sha256) must change so every Φ-dependent receipt (demo-progress.json, pool shards,
   RECAP training receipts, time-potential tables) rejects the old Φ. Confirm pinned-evidence reuse of demo-progress.json
   does NOT accept the existing runs/stage1/demo-progress.json (it was computed with the old Φ) and the runner recomputes it.
   Confirm no other completed Stage 1 receipt (stage-lock, verify, power) depends on Φ; if one does, report it.
3. Update unit tests that encode the pad-only semantics, and add a test with a synthetic contact set
   {left pad, right finger body} -> grasped; {left finger body only} -> not grasped; {no contacts} -> released.
4. infra/modal_phi_diagnostic.py: keep working with the new groups (its summary should now report ~0 missed states).
5. experiments/05_comparison/PLAN.md: add amendment A6 at the end (same style as A1–A5): what was observed (2/20 demos,
   ~50 states, geom pair), cause, the change, that it was made before any policy outcome, the new Φ hash placeholder text
   "recorded in demo-progress.json", and that weights/thresholds are unchanged. Update docs/usage.md and
   experiments/05_comparison/EXPERIMENTS.md wherever they say "fingerpad"/"both pads".
Report notes/briefs/sol_s1y_report.md (<=200 words), including answers to 2.
