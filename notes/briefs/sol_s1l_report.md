Implemented Stage 1 amendments A3–A5. Analysis uses seeds `0–6`, 400 final starts, and 100 practice starts per seed. Pilot practice and sampler parity each use 200 starts.

- Pool shards record pre-action geometry and goal-bowl contacts. Receipts hash the shards and Φ implementation, and the pilot receipt ranks the retained failure videos by peak Φ.
- All three Stage 1 RECAP variants share the affine BCE encoding. RECAP + time-only progress (control) uses tables built from training-fold episodes. Training receipts report potential distributions and terminal jumps.
- The primary RECAP arms share the sparse-selected learning rate. Practice pairs six primary deployments with three RECAP bad-label checks per start. Final admission supports 36 primary arms and up to 50 total, with tuned results reported descriptively. I raised the per-start Modal timeout to 4,800 seconds for the larger bundles.
- Analysis applies Holm separately to the five main contrasts and the two dense contrasts. It reports strict success after the tenth hold step for every final arm.

Added regression tests for the protocol counts, action and pairing invariance, Φ rules, time-only control fold isolation, admission, strict success, and power and cost calculations. I checked the goal and collision names against the source and added a Modal test for the pinned drawer environment. [LIBERO drawer task](https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/master/libero/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate.bddl) · [Robosuite Panda gripper](https://raw.githubusercontent.com/ARISE-Initiative/robosuite/v1.4.0/robosuite/models/grippers/panda_gripper.py)

**No tests, simulations, or Modal jobs ran.** The lock fixtures and digest assertions are updated. The checkout had no persisted Stage 1 locks, so generating `locks.sha256` and computing and publishing the A5 power and cost tables remain pending.

```bash
"$PY" -m core.protocols stage-lock --stage 1 --out "$LOCKS"
"$PY" -m core.protocols verify --stage 1 --locks "$LOCKS"
"$PY" -m infra.modal_tests --spend-cap "$CAP" -- -q
modal run -m infra.modal_power --out "$RUN/power-cost.json" --spend-cap "$CAP"
```

The full collection, training, evaluation, and demo and failure-video preflight commands are in [docs/usage.md](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md:109).
