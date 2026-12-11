# S3d: add DSRL, EXPO, EXPO-FT to the combined experiment; final 800 starts (user decisions 2026-12-12)
Work only in this worktree. Run NOTHING locally (no python, pytest, sim, probes, Modal). Edit files only.
Astra is concurrently reviewing commit a5875ae (your S3b); its findings come in a later round — do not wait for them.

1. Implement notes/briefs/astra_s3c_design_out.md (Astra's DSRL/EXPO/EXPO-FT design) in full, including its tests, gates, exact budgets, deployment rules, cost model and implementation map. Adopt its recommendations for the "material design choices to register" and record them in PLAN.md amendment A9 (dated 2026-12-12, user-delegated).
2. User decision: Stages 2, 3, 4 combined into one experiment, one shared final. **Final lock = 800 starts (80 per task)**, not 1,600. Update lock generation, power report (MDE at 800), cost model, docs, README and tests accordingly. Keep 5 seeds, 3 LR tries per method, 800+800 training episodes, 200+200 updates.
3. Final arms: v1 + 5 × (SFT, RFT, RECAP-dense [descriptive, flagged], GRPO, PPO, DSRL, EXPO, EXPO-FT) = 41 arms × 800 starts. Holm family as Astra's design recommends; everything else descriptive.
4. Cap: runs use env CAP via infra/spend.py; nothing else about spend changes.
5. Name things descriptively (no invented labels like "placebo").
Report: files changed, how each Astra S3c gate/budget is enforced (file:line), tests added, anything left unverified. No claims of passing tests.
