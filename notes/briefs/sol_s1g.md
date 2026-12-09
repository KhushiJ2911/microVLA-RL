# Sol S1g: Astra's S1f re-check (4 MUST-FIX) + a failing test fixture

Repo: this directory. **Run NOTHING locally.** Read and edit only. Each fix needs a test that fails without it.
A. **Failing tests (Modal run on the S1e tree):**
   tests/test_recap.py::test_collect_stage_pool_resumes_and_packs_both_samplers[euler-None] and [flow-sde-None] fail
   with `TypeError: byte indices must be integers or slices, not str` at tests/test_recap.py:~413
   (`data[key]` where `data` is bytes inside the fake `collect`). The fixture variable is shadowed. Fix the test so it
   uses the intended array dict, and check whether S1f changed that area.
B. Astra items (notes/briefs/astra_s1f_review.md has the file:line refs):
   1. Practice evaluation requires a matching training receipt for every non-v1 practice checkpoint **before
      submission**. A missing receipt → refuse with zero Modal submissions (test it).
   2. A completed final run with inconsistent artifacts (missing or truncated commits journal) stops with zero
      submissions. A genuinely interrupted run can still resume. Check completion before any collection.
   3. Analysis is anchored to the canonical final marker (runs/stage1/final) and the frozen selection sha256, not
      to files next to `--results`. Test: an alternate, internally consistent bundle is refused.
   4. Proposal dtype: enforce the recorder's float16 proposal dtype at sealing, or validate finiteness after
      casting to the training dtype. Test: a float64 1e100 proposal fails before the receipt is created.
Report changes and tests. Run nothing.
