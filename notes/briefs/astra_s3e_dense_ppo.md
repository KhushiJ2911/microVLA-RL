# Astra design S3e: PPO with dense (potential-based) reward — sparse vs dense ablation (user decision 2026-12-12)
Read-only; run NOTHING. Sol is concurrently editing this worktree (S3d: DSRL/EXPO/EXPO-FT, 800-start final, 41 arms); another Astra is reviewing commit S3b. Read notes/briefs/sol_s3d_build.md, notes/briefs/astra_s3c_design_out.md, notes/briefs/astra_stage2_design_final.md for context.

User decision: the sparse-vs-dense reward question (originally A4, RECAP-only; dropped because all RECAP variants failed pilot gates) moves to PPO-with-critic: add arm **PPO-dense** next to PPO (sparse) in the combined experiment.
Design it concretely and frugally:
- Reward: reuse the Stage 1 dense potential Φ exactly (PLAN A4/A6: whole-finger contact progress potential, Φ hash 72be5687, PBRS F = Φ(s') − Φ(s) with γ=1 per replanning decision, Φ(end)=0, so optimal policy is unchanged). Check whether Φ needs privileged sim state at training time only (OK, training-only) and is never used at deployment/eval; confirm the fields exist in recorded rollouts (round-1 shared pool and round-2 collections) or what must be recorded.
- Same everything else as PPO (critic design, GAE λ=.95, clip, demos, budgets 800+800 episodes, 200+200 updates, 3,600 L4-s, LR grid {3e-7,1e-6,3e-6} with 3 pilot tries, gates incl. A8 parity, collapse, final 800 starts). Whether the critic target uses shaped or sparse return; whether a time-only control is needed (cost vs value; recommend).
- Analysis: PPO-dense − PPO as the key sparse-vs-dense contrast: confirmatory (add to Holm family) or descriptive? Recommend with power at 5 seeds × 800 starts.
- Cost (measured rates in PLAN §4 and S3c), implementation map (file:function), tests (PBRS telescoping, Φ hash pin, no Φ at eval, identical budgets), fairness risks.
End with: DESIGN READY or BLOCKERS: <list>.
