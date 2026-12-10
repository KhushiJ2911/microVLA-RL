Implemented the [96 px Modal rebuild](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_demo_cache.py) and updated Stage 1 to record whether the cache was admitted by fingerprint or by an exact match on image size, normalization, and tokenizer. Updated the defaults and added tests for both admission paths and cache mismatches.

The rebuild selects 432 Spatial episodes totaling 52,970 frames. A fingerprint mismatch is expected because Mujuco hashes the original shard modification timestamps, which the 128 px reference manifest did not preserve. The launcher reports the actual match and verifies every downloaded file before publishing the cache.

Estimated worker compute is **$0.317 at the timeout**, with a **$0.443 reservation**. No jobs, downloads, or tests were run. [Usage and rebuild command](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md:19) · [S2a report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s2a_report.md)

## S2b

Stage 1 now checks v1's image size and recomputes the manifest fingerprint. Content admission also checks the pinned episode order and validation split and requires a passing, hashed pixel sidecar bound to the manifest. The builder transfers eight frame pairs from the local 128 px cache, verifies both cameras against Mujuco's source decodes at 128 and 96 px, and aborts publication on a mismatch. Training evidence retains the admission mode and requires it on reuse. Added regression tests and corrected the rebuild command to use Mujuco's Python from the phase-2 root. No tests or Modal jobs were run.
