Fixed MUST-FIX 1. The runner archives the legacy pilot stop only after all three sparse RECAP flip failures appear in the validated ledger. [Runner](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/scripts/stage1_runner.py:187)

Added a regression that removes the second receipt (`1e-4`) and checks that the stop remains and the 400-step fit is blocked before submission. Appended the S2d6 report with file and line references. [Regression](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_stage1_runner.py:462) · [Report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s2d_report.md:83)

Static review and whitespace checks passed. No local Python, Torch, or tests ran.