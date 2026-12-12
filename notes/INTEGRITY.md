# Integrity rules (user, 2026-12-12) — binding for Claude and every agent

1. **No mistakes, no misleading numbers.** Every number reported (results, costs, counts, times) comes from a primary source read at that moment (result files, receipts, logs, `modal billing report` filtered to this project's `microvla-*` apps) and states that source. The workspace-wide Modal meter includes other projects and is never reported as this project's spend.
2. **No reward hacking.** Never loosen a gate, change a metric or threshold, drop or add a seed/arm/start, retune one method more than another, or reword a result to look better, unless the user made a dated decision recorded in PLAN.md and notes/research_log.md before the affected outcomes were seen.
3. **Equal treatment.** Every method gets the same starting model (v1), data budget, update budget, compute cap, tuning procedure (3 LR tries on pilot seed 100), gates, and final starts. Exceptions are written in PLAN with their reason.
4. **Report everything.** Failed gates, negative results, voided starts, discordances, interruptions, and wasted spend are reported plainly. Flagged arms (e.g. RECAP-dense) are labelled as such everywhere.
5. **Final test is touched once.** No final outcome is used for tuning or design.
6. **Correct mistakes immediately**, say they were mistakes, and log the correction.
7. **Verify before claiming.** Causes are hypotheses until checked; code is reviewed by a different agent than its author; one cheap smoke run per method/gate before any batch.

## Logged correction (2026-12-12)
Claude reported the whole Modal workspace meter as "our spend" ($49–53) and later a loose "$60–85". Per-app billing (`modal billing report`, hourly since 2026-12-08, `microvla-s1-*`): Stage 1 ≈ $24.93. Earlier project work (2026-11-15 to 12-07, daily report, `microvla-*`): ≈ $33.30. Project total ≈ $58. The cap stops on 2026-12-11 were caused by other projects' spend (`sob-*`) counting in the workspace meter; the Stage 2 spend guard is being changed to count only `microvla-*` apps.

User decision (2026-12-12): this project's spend counts `microvla-*` apps from 2026-12-08 (Stage 1 onward) only; earlier work is a different project. Project spend so far ≈ $24.93 (hourly per-app report). Cap for the combined run: $210 on this basis.

Standing approval (user, 2026-12-12): small safety/fairness tests or diagnostics of ~$1–3 each may run without waiting for the user (including overnight), within the $210 cap; each is logged in notes/research_log.md with purpose and actual cost.

User decision (2026-12-12 ~12:40 IST): cap raised from $210 to $240 (project-only, same basis), with the instruction "please be very frugal in gpu usage". Project spend at the time: $58.00 by the per-app hourly report through 06:00 UTC (Stage 1 $23.96, Stage 2 attempts/probes $32.55, other $1.49).
