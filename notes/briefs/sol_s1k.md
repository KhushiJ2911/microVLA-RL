# Sol S1k: Astra S1j MUST-FIX (1)

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read notes/briefs/astra_s1j_review.md.
On resume of the final run, verify every already-committed audit clip's digest under the results lock **before any
collection**. Missing or damaged → refuse with an explicit error and zero new submissions. Test: an interrupted run
with one damaged committed v1 clip plus pending starts → refused, zero submissions; an intact interrupted run still
resumes. Report changes and tests. Run nothing.
