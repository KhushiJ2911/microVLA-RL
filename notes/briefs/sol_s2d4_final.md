Fixed all four S2d4 findings. Flip and good > bad exclusions now use one canonical validator for pilot and analysis seeds. It derives evidence paths from the runner layout and checks the full recipe, committed input digests, bf16 precision, and recorded L4 time against the 3,600-second cap.

Runner and standalone training and evaluation share an output guard. Registered retries return before packing or reserving compute, without creating `failure.json`. The added regressions cover all four findings and check that the next `pilot-a` resume remains admissible.

The lock files and existing SFT, RFT, and zero-step pilot receipt validation were preserved. Static review and `git diff --check` passed. No Python, Torch, tests, or Modal jobs ran.

[S2d4 report with file and line references](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s2d_report.md:57)