# Sol S1s: Astra S1r (3 MUST-FIX) and a systematic sweep so this class stops recurring

Repo: this directory. **Run NOTHING locally.** Read and edit only. Read notes/briefs/astra_s1r_review.md.

**Fix the 3 items, then audit the whole Stage 1 path for the same two classes:**
- **Class 1:** every gate or step failure, in every module (fits, practice/pilot/final evaluation, pool
  collection, sampler parity, power, demo progress, analysis), writes the shared `failure.json` **first**. After
  that, its telemetry is local-only.
- **Class 2:** every paid Modal call, including GPU fits, rollout waves, W&B uploader workers, power, demo
  progress, and any other `.remote`/`.map`/`spawn`, rechecks `failure.json` immediately before submission (after
  cold setup).

Implement this through **one shared helper** (e.g. `infra/spend.py` or `core/stage_failure.py`):
`record_failure(...)` and `assert_no_failure()`. Do not add per-call ad hoc checks.

Add a test that **enumerates every paid submission site**, e.g. by grepping `.remote(`, `.map(`, `.spawn(` in
core/, infra/, methods/ and scripts/, and asserts each is guarded by the helper. That way any future site that
misses the guard fails CI.

**Item 3:** when publication is enabled, the standalone analysis command verifies all seven seed receipts before
exiting zero.

Report changes, the enumerated site list and tests. Run nothing.
