# Sol S1y2 (code only; run nothing). Fix Astra MUST-FIX in notes/briefs/astra_s1y_review.md:
1. scripts/stage1_runner.py (~:176): before skipping a completed pool step / reusing its top-Φ failure audit (or any other
   Φ-derived receipt: gate-decisions, time-potential tables, demo-progress), require the artefact's recorded
   progress_sha256 to equal progress.version_sha256() of the current source; mismatch -> recompute (not reuse).
2. experiments/05_comparison/analysis.py (~:229): final A2 evidence (strict_success flags, audit selection) must be
   bound to the contact/Φ implementation hash: record progress.version_sha256() in the final run marker/receipt where
   strict_success is produced, and refuse admission when it differs from the current one.
3. Tests for both (old-hash artefact is rejected / recomputed). Keep the change minimal; no behaviour change otherwise.
Append <=100 words to notes/briefs/sol_s1y_report.md.
