Fixed all four S2d3 items and added regression coverage for each.

1. Bound flip exclusions to the canonical trial receipt and its committed input digests.
2. Required the registered EMA, batch size, freeze rule, and demo fraction for failed-fit adoption.
3. Added recovery for an old ledger paired with a new sidecar after validating the pending append.
4. Blocked standalone resubmission of registered failures before packing or reserving compute.

Preserved the locks, saved pilot receipts, and existing SFT/RFT/zero-step receipt validation. The [S2d3 report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s2d_report.md:46) lists the implementation and regression locations.

Static checks passed. Claude will run the regressions on Modal.