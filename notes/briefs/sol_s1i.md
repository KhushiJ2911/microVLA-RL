# Sol S1i: redesign the video audit as in-run recording (Astra S1h MUST-FIX 1-4)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read notes/briefs/astra_s1h_review.md.
Replay in a fresh container is not reproducible across Modal CPUs (phase 1: 52/240 settled-start mismatches), so
**drop the replay design**. Instead:
1. **Pre-registered audit starts in the final lock.** At lock creation, the final lock RNG picks 4 starts per task
   (40) as `audit_starts`. They are recorded in final.json and covered by its sha256 (no outcome exists yet). For
   locks that were already created, fail (none exist yet; lock creation happens after this change).
2. **During the final evaluation**, every arm on an audit start records frames in the same container as the
   episode (the same episode, no replay), at 256 px, every step, plus the 10 persistence steps. Nothing else changes:
   the noise, the hashes and the pairing are identical, and the rendering must not alter the simulation (check that
   render-on-demand and full rendering give the same settled hash and the same actions in an existing test pattern,
   or document why rendering is side-effect-free). The extra time goes through the spend guard estimate.
3. **Selection after the run, fixed and persisted once:** after the final completes, a selection manifest is written
   once against the final run ID. It contains, per trained method (RFT, RECAP, SFT-continue; **not v1**), up to 10
   successful (seed, start) pairs drawn with a fixed RNG from the audit-start successes, using the results rows only.
   A second selection with different parameters is refused. The clips are published from the already-recorded
   frames, so no extra Modal job is needed. v1's audit-start frames are kept as a reference but are not part of the
   30-clip sample.
4. Remove `core/stage_audit.py` replay submission (keep any useful pieces). Update docs/usage.md, the tests and the
   analysis/report hooks.
Tests:
- audit starts are fixed by the lock and hashed;
- frames are recorded only for audit starts, for every arm;
- outcomes, actions and hashes are identical with and without recording, on a fake env;
- the selection is write-once and refuses changed parameters;
- the selection excludes v1 and draws ≤ 10 per method.
Report changes, tests, cost impact. Run nothing.
