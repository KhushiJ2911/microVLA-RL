# Sol S1j: Astra S1i MUST-FIX (2)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read notes/briefs/astra_s1i_review.md.
1. Persist the audit seed and count in the final run marker **before collection** (at run-ID creation). On resume,
   any different value is refused before any submission or publication. The episode draw itself still happens
   after completion. Test: an interrupted run, then a resume with a different seed → refused, zero submissions.
2. Before marking the final complete, and before reporting the retained count, verify **every** locked audit row's
   source MP4 (all 25 arms × 40 audit starts, v1 included) against its recorded digest. Missing or damaged files →
   the final stays incomplete with an explicit error, and analysis refuses to report. Test: delete a v1 reference
   clip after publication → analysis refuses.
Report changes and tests. Run nothing.
