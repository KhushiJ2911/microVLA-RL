Implemented S3m. Removed migration, seeding, snapshot pinning, and legacy credit reconstruction.

### Changes
- `infra/spend.py:244` — Read-only old-ledger check before every admission. Refuses incomplete reservations and completions less than three hours old, regardless of app or amount.
- `infra/spend.py:296` — Creates an empty project ledger when absent. Protects against ledger path aliasing.
- `infra/spend.py:341–365` — Preserves the project billing high-water mark and adds outstanding charges and the new estimate without credits.
- `infra/spend.py:397` — Retains the larger reserved or measured amount.
- `docs/usage.md:118` — Updated transition instructions.

### Tests updated

| Coverage | Location |
|---|---|
| High-water mark survives restart and never decreases | `tests/test_project_billing.py:128,160` |
| Decreasing billing cannot reopen capacity | `tests/test_project_billing.py:168` |
| Incomplete or recent old reservations refuse | `tests/test_project_billing.py:185` |
| Stale old ledger ignored and untouched | `tests/test_project_billing.py:207` |
| Three-hour boundary and unresolved groups | `tests/test_project_billing.py:234,249` |
| Read-only locking and ledger separation | `tests/test_project_billing.py:263,281` |
| Unreadable billing leaves an empty project ledger | `tests/test_spend.py:361` |

**Decisions:** Ignore the legacy environment override. Fail closed on unreadable or locked old ledgers, unresolved groups, and existing project ledgers missing their high-water mark.

**Verification:** `git diff --check` reported no whitespace errors. No project code, tests, or Modal jobs executed. Runtime verification remains with Claude.