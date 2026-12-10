# Sol S1x: Φ grasp-detection diagnostic (write code only; do NOT run python/pytest/modal)
Context: notes/briefs/astra_phi_demo.md and notes/briefs/astra_phi_demo_review.md. In runs/stage1/demo-progress.json,
task 2 demo_0 and task 6 demo_0 never register a grasp (Φ <= 0.06) though the demos succeed; mid-carry flickers elsewhere.
User approved ~$0.05 of Modal CPU for a diagnostic. Do NOT change methods/progress.py or any Stage 1 behaviour/receipts.
Write infra/modal_phi_diagnostic.py (standalone, reuses infra/modal_progress.py helpers: pinned HF dataset+revision,
manifest size+sha256 verification, per-file download into a temp dir, default disk, HF_HUB_DISABLE_XET, shared modal
loader, infra.spend reserve() with an explicit --spend-cap, assert_no_failure is NOT needed since it is not a Stage 1 step
but it must not write runs/stage1/failure.json; app name distinct, e.g. "microvla-phi-diagnostic").
Scope: tasks 2 and 6 only, demo_0 and demo_1 of each (demo_1 = same-task control). For EVERY stored state (no subsampling):
 - Φ and each term/gate exactly as methods/progress.py computes them (call its functions; do not reimplement);
 - both pad contacts as progress.py defines them (bool each);
 - ALL active contacts between any gripper geom (whole gripper body subtree, by name) and any geom of the goal-bowl
   body subtree (by name), plus whether each geom is in progress.py's configured pad / bowl geom sets;
 - bowl–eef relative position, bowl z vs z_target, d_xy to plate, gripper opening (finger qpos).
Output: a JSON (--out) with per-state rows, plus a compact per-demo summary: count of states with (any finger-bowl contact
but progress.py grasp False) broken down by which geoms touched; first/last such state. Print the summary.
Timeout 15 min, CPU config like modal_progress. Add a small static unit test that the module imports only via the shared
modal loader and never touches runs/stage1/failure.json (existing AST guards must still pass).
Also add to docs/usage.md a 2-line "Φ diagnostic" note with the command. Report in notes/briefs/sol_s1x_report.md (<=150 words).
