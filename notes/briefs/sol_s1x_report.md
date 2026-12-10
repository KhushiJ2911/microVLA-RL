Implemented the [Φ diagnostic](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_phi_diagnostic.py). It replays every stored state in demos 0 and 1 of tasks 2 and 6, records the registered Φ terms and gates alongside contact geometry and finger qpos, and prints missed-grasp counts by geom pair with first and last state indices.

Added the [usage command](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md:171), [static guard test](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_modal_submission_guards.py:50), and [implementation report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s1x_report.md). The standalone submission uses the shared spend reservation, which still checks the Stage 1 failure marker. Diagnostic output is restricted to paths outside the Stage 1 run directory.

Syntax and whitespace checks passed. Python, pytest, and Modal were not run.

The missed-grasp counts and first and last indices now use Φ’s configured pad and bowl geoms from the full MuJoCo contact buffer, regardless of constraint activity. The summary also reports raw finger–bowl state and pair counts. Per-state contacts retain `constraint_active`. This update was reviewed by inspection only.
