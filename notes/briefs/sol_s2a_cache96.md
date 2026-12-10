# Sol S2a: rebuild v1's exact 96 px demo cache on Modal + content-based cache admission (code only; run NOTHING)
Facts (runs/cache-check.json, ran on Modal): v1 (../Mujuco/.worktrees/infer/runs/libero_tiny/latest.pt, step 8000)
has config.image_size = 96 and cache_fingerprint 6d9052a1da009f745641a9b87bb81742f103e1bc627a46c64901392f07bfb5c7.
The only local cache is 128 px (fingerprint 9d64a176…, built for v3). norm (max abs diff 0.0) and tokenizer match v1.
v1's cache was built by ../Mujuco/train.py `preprocess(source=DATASET, cache="runs/libero_cache", image_size=96, seed=0,
stream=False)` (default args; read train.py:281-283 and 399-555 carefully: DATASET is a local HF snapshot path under
Path.home(), REVISION 86958911c0f959db2bbbdb107eb3e17c5f9c798e; identity.source embeds the resolved source path).
The laptop's HF snapshot dir has only metadata now. User approved ~$0.30–0.50 of Modal CPU. Laptop has 25 GB free.
Tasks:
1. infra/modal_demo_cache.py: on a Modal CPU worker, download from HF dataset HuggingFaceVLA/libero at REVISION ONLY the
   files preprocess needs for exactly the episodes v1 used (work out from train.py how the Spatial subset / task_texts
   were selected for v1, and whether 128 cache `identity`/`frames` (../Mujuco/.worktrees/infer/runs/libero_cache_128/
   manifest.json) tells you the episode set; the 96 cache must have the same frames=52,970 and episodes). Place the
   snapshot at the SAME absolute path v1 used, i.e. /home/keyu/.cache/huggingface/hub/datasets--HuggingFaceVLA--libero/
   snapshots/<REVISION> inside the container, and call Mujuco's own `preprocess(...)` unmodified with image_size=96,
   seed=0, stream=False, so identity.source and the fingerprint can reproduce v1's exactly. Report whether the manifest
   fingerprint == v1's 6d9052a1…. Do NOT put the user's username in any outgoing request beyond what this path already
   requires inside the container (no HF token, unauthenticated download is fine; set HF_HUB_DISABLE_XET=1 if needed).
   Transfer the finished cache (all *.bin + manifest.json, ~3 GB) back to the laptop into
   ../Mujuco/.worktrees/infer/runs/libero_cache_96 (atomically: temp dir then rename), verifying sha256 of every file
   (computed in the worker) after download. Use modal.Volume.ephemeral() or chunked returns — your call, but valid for
   Modal 1.6.4 and no ephemeral_disk request. Shared modal loader; reserve() with --spend-cap (keep the Stage 1 guard ON,
   do NOT add any opt-out to infra/spend.py); never write runs/stage1/failure.json. Print an honest cost estimate.
2. infra/modal_posttrain.py stage_demo_ids (:146-155): replace the hard-coded 128 with v1's own config image_size, and
   admit the cache iff (a) manifest fingerprint == v1 cache_fingerprint, OR (b) image_size == v1 config.image_size AND
   manifest norm == v1 norm exactly AND tokenizer == v1 tokenizer; record which path admitted it in the training receipt.
   Fix the error message. Update core/common.py default MICROVLA_DEMO_CACHE and infra/modal_cache_check.py DEFAULT_CACHE
   to the 96 cache. Grep for any other 128 px demo-cache assumption (pack_subset, demo image resize in training, pool
   shards, tests, docs/usage.md DEMOS) and fix consistently.
3. tests/test_modal_submission_guards.py: remove the guard_stage1 opt-out logic (Astra S1z MUST-FIX in
   notes/briefs/astra_s1z_review.md: drop `without_stage_guard`/`opts_out`, call reserved_diagnostic_calls(tree) for
   both diagnostics, keep worker.remote() inside reserve()). Include the new module in the diagnostics set. Add unit tests
   for the new admission rule (fingerprint path, content path, 128 cache rejected for a 96 model, norm mismatch rejected).
4. docs/usage.md: DEMOS → libero_cache_96 and a short "demo cache" note with the rebuild command.
Report notes/briefs/sol_s2a_report.md (<=200 words): episode-selection reasoning, expected fingerprint outcome, cost.
