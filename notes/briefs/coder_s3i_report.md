Resolved all five conflicted files and removed the conflict markers. Both branches’ intended changes are retained.

[Full S3i report — conflict decisions, review findings, file:line references and regression tests](notes/briefs/s3i_out.md)

| S3f finding | Disposition |
|---|---|
| 1. Duplicate update diagnostics | Already fixed in S3h |
| 2. Complete edit-noise verification | Already fixed in S3h |
| 3. Floating-point timing totals | Already fixed in S3h |
| 4. Nonfinite EXPO candidates and critics | Already fixed in S3h |
| 5. Feature extraction accounting | Already fixed in S3h |
| 6. Cross-worker exact replay | S3h implementation retained, Modal verification pending |
| 7. Stage 1 CLI failure recording | S3h fixes retained, remaining argument-error path fixed |

I also corrected sealed fixture certification, dense fixture source identities and journal timing telemetry.

The merged design retains **46 arms × 800 starts, six Holm contrasts, 18 pilot trials** and the $210 project-only ceiling from December 8, 2026 UTC.

**Verification was static only.** Conflict-marker searches and `git diff --check` produced no diagnostics. No project code, tests or Modal jobs ran. Git state remains untouched, so the five files still show `UU` until Claude stages them.