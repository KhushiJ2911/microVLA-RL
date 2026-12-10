# Astra: pre-pilot review of Φ on expert demos (read-only, run NOTHING)
The pilot-a demo audit (runs/stage1/demo-progress.json; compact traces in
/tmp/claude-1000/s/912435219089/scratchpad/phi_traces.txt; code methods/progress.py, infra/modal_progress.py) replays 2
successful demos/task, sampling every 5th state. No outcome data from any trained policy has been seen yet.
Findings to diagnose from the code (and robosuite/LIBERO source if available in the venv, ../Mujuco/.venv):
1. task 2 demo_0 and task 6 demo_0: Φ never exceeds 0.06 (grasp never detected) though the demos succeed.
   What in the grasp test (both fingerpads contacting the goal bowl's collision geoms; goal-bowl identity
   akita_black_bowl_1; geom name matching) could miss a real grasp? Is the goal bowl object correctly identified for
   tasks 2 and 6 specifically (check their BDDL: is the target bowl named akita_black_bowl_1 there)?
2. Mid-carry flickers (e.g. task 7 demo_1 0.45 -> 0.05 -> 0.50; task 1 demo_0 four samples at 0.05 then 0.65) and dips
   from hover (~0.65) to lift level (~0.36-0.43) during the final lowering onto the plate (hover gate:
   z >= z_target-0.02 or d_xy <= 0.03). Are these real (contact lost / bowl off-centre) or artefacts?
3. Under PBRS with γ=1 do these defects create exploitable or misleading shaping (e.g. reward for hovering instead of
   lowering; penalty for correct placement)? How serious for the fairness/validity of the dense arm?
4. Recommend the minimal, principled fix (or "keep as pre-registered"), and what cheap Modal CPU diagnostic (if any)
   would confirm the cause before any code change. Note: Φ is pre-registered but no policy outcomes have been seen.
<= 350 words. Be concrete with file:line.
