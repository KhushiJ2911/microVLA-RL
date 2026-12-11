Implemented all eight ranked S3f fixes in the supplied worktree, retaining S3d’s 41 arms and 800 starts.

| Priority | Change | Test coverage |
|---|---|---|
| P0 | Check protected destinations before Stage 1 failure recording. `infra/modal_power.py:31`, `infra/modal_progress.py:136`, `core/protocols.py:391` | `tests/test_stage2.py:458,498` |
| P1 | Recheck the stop marker immediately before `starmap` and archive refused waves as unsent. `infra/modal_app.py:406`, `core/stage2_collection.py:24` | `tests/test_stage2.py:647,679`, `tests/test_modal_submission_guards.py:116` |
| P1 | Repair slim-checkpoint stubs with deterministic mounted bytes and matching digests. `tests/test_evaluate.py:25`, `tests/test_spend.py:495` | `tests/test_evaluate.py:92,123`, `tests/test_spend.py:500,532` |
| P1 | Retain complete noise sequences and compare every shared decision against the longest sequence per replica. `methods/recap.py:306`, `core/stage2_data.py:110`, `scripts/stage2_runner.py:350` | `tests/test_stage2.py:799`, including unequal second hashes |
| P1 | Verify mounted worker sources and upstream `uv.lock`, then bind verified identity to receipts. `core/common.py:18`, `core/stage_test_evidence.py:59`, `infra/modal_posttrain.py:179`, `infra/modal_app.py:256,299` | `tests/test_stage2.py:739,770`, `tests/test_modal_sources.py:38` |
| P2 | Seal fixture arguments and required test IDs. Reject filtered, collection-only and incomplete reports before publication or adoption. `core/stage_test_evidence.py:76,97`, `infra/modal_tests.py:120,137,200`, `scripts/stage2_runner.py:248` | `tests/test_stage2.py:878,902,928` |
| P2 | Persist acknowledged updates in a per-fit Modal Volume journal, recover under the existing W&B ID and report incomplete journals. `infra/modal_stage2.py:41,122,168`, `scripts/stage2_jobs.py:79` | `tests/test_stage2.py:555,590,995` |
| P2 | Document and preflight all five SFT checkpoint/receipt pairs and the gate recording, including referenced shards. `docs/usage.md:370`, `core/stage2_data.py:19`, `scripts/stage2_runner.py:243` | `tests/test_stage2.py:715` |

Stage 1 assertions retain their original meaning. I also updated its mock upstream checkout to include `uv.lock` at `tests/test_stage1_runner.py:177`.

**Merge scope:** `methods/ppo.py`, `infra/spend.py` and Stage 2 method registration remain untouched.

**Verification:** Static review only. No local commands, tests, simulations or Modal jobs were run. Modal Volume journal behavior, worker mounts and runtime overhead remain unverified.