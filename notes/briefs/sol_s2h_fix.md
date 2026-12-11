# S2h fix round (from Astra review notes/briefs/astra_s2h_review.md)
Edit files only. Do NOT run anything locally (no python, pytest, probes).
1. tests/test_evaluate.py balanced-discordance test: its publish stub reaches stage_wandb.config() -> `git rev-parse HEAD`, but the Modal test image excludes .git. Stub the Git lookup the same way the existing fixture in tests/test_stage_wandb.py (~line 46) does, keeping the real payload builder and assertions.
2. core/stage_evidence.py A8 predicate: require `type(pair.get("complete_pairs")) is int` and `type(pair.get("incomplete_pairs")) is int` (in addition to the equality checks). Add a rejection test with otherwise valid cells (e.g. complete_pairs 200.0, incomplete_pairs False).
Write a 3-line report.
