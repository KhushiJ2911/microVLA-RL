# Sol S2b (code only; run NOTHING). Fix Astra MUST-FIX notes/briefs/astra_s2a_review.md:
1. stage_demo_ids fingerprint path: recompute the manifest digest (train.py:552 rule, `fingerprint` removed) and admit by
   fingerprint only if recomputed == stored == v1's; image_size must still equal v1's in every path.
2. Content path additionally requires: ordered episode records (identity episodes) and val_episodes equal to the pinned
   reference the builder checks (reuse the same reference/function; no duplication), plus the 128-vs-rebuild pixel check
   result recorded in the cache (see 3) present and passed.
3. In the Modal builder: after building, decode a fixed, documented set of source frames (e.g. 8 frames spread over
   episodes/tasks, both cameras) with Mujuco's own decode at 128 px and compare byte-for-byte with the existing 128 cache
   images at the same frame indices (upload only those few 128-cache frames — read them locally from images.bin by offset,
   NOT the whole 5 GB file; reading a few KB locally is fine). Write the result (frames, cameras, equal) into a sidecar
   JSON next to manifest.json in the 96 cache (do not modify manifest.json, so its fingerprint stays Mujuco's), hashed.
   Any mismatch -> fail the build, do not publish.
4. Resume path: a resumed/reused fit must carry a valid demo_cache_admission; receipt validation (core/stage_evidence.py)
   must keep and require it. Tests for 1, 2, 4.
5. docs/usage.md: the rebuild command uses PY=../Mujuco/.venv/bin/python from the phase-2 root.
Append <=120 words to notes/briefs/sol_s2a_report.md.
