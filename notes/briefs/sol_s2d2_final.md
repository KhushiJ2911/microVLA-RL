Fixed all six S2d2 review items and added regression coverage for each. The [S2d2 report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s2d_report.md:31) lists the fixes and tests with file and line references.

`pilot-a` now validates the existing SFT-continue zero-step completion first so failed-fit adoption can use its input digests. The original locks and the validation identities of the existing SFT, RFT, and zero-step receipts were preserved.

`git diff --check` passed. Python, Torch, and tests were left for Claude to run on Modal.