**MUST-FIX before launch.** Static review only. No Python, tests, or Modal jobs ran.

1. The documented `$PY` points into `../microVLA`, which is absent on this laptop. Set `MICROVLA_ROOT="$PWD/../Mujuco"`, use its `.venv/bin/python`, and clear `PYTHONPATH`. The shared loader and worker kwargs match the installed Modal 1.6.4. The worker uses default disk and the `modal_progress` image recipe with h5py, LIBERO, robosuite, and `huggingface_hub`. [Setup](</home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md:7>)
2. The missed-grasp summary counts finger–bowl pairs even when `constraint_active` is false. Filter on that flag for counts and first/last indices. Keep the raw contacts so readers can reproduce Φ’s pad test. [Summary](</home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_phi_diagnostic.py:112>)

Every stored state uses `LiberoProgress.snapshot()` and `progress.from_recording()`. Named gripper and bowl roots cover both subtrees. Geom membership, finger positions, and gate values distinguish missed surfaces, omitted bowl geoms, sampling gaps, and threshold crossings.

The two pinned, hash-verified downloads share one worker. At repository rates, 15 minutes costs **$0.02965**, with **$0.04151 reserved** before submission. The output guard excludes `runs/stage1`, and the diagnostic has no failure-marker writer. Stage 1 runtime code is unchanged.