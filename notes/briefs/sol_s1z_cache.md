# Sol S1z: v1 vs demo-cache metadata comparison on Modal (code only; do NOT run python/pytest/modal)
pilot-a fits fail locally: infra/modal_posttrain.py:149 "Stage-1 training requires v1's 128 px demo cache" because
v1's checkpoint `cache_fingerprint` != the cache manifest `fingerprint` (cache at $DEMOS =
../Mujuco/.worktrees/infer/runs/libero_cache_128, manifest self-consistent, fingerprint 9d64a176…; built Nov 14 02:24,
v1 latest.pt saved Nov 13 14:15). Checkpoints must NOT be loaded on the laptop. User approved ~$0.01 Modal CPU.
Write infra/modal_cache_check.py: upload ONLY v1 (--v1 path) and the cache manifest.json (not images.bin), on a small
CPU worker (1 cpu, ≤4 GiB, timeout 5 min; shared modal loader; spend reserve with --spend-cap; must not write
runs/stage1/failure.json; app name "microvla-cache-check"). In the worker: torch.load(map_location="cpu") v1; report:
cache_fingerprint, step, settings, meta keys, and for every field shared between v1's stored data metadata (norm,
tokenizer, demo/train/val episode ids, image_size, normalization, orientation, identity if stored, etc.) and the
manifest: equal or not, with a compact diff (for norm: max abs diff per array). Also recompute what the fingerprint of
the manifest would be under train.py's rule (../Mujuco/train.py:552) and say which manifest fields could explain the
fingerprint mismatch if v1 stores enough to tell. Output JSON to --out (outside runs/stage1) and print a summary.
Static guard tests must still pass (shared loader, no ephemeral_disk). Report notes/briefs/sol_s1z_report.md (<=120 words).
