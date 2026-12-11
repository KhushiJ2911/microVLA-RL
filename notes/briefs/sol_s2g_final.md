Added the [CPU Modal checkpoint diagnostic](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_ckpt_compare.py). It compares deployed, raw model, and EMA weights, checks metadata equality, and reports bitwise action parity on the 64 locked gate decisions. It uses the pilot’s `recap:` loader for the dense RECAP export.

Added [CPU tests](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_modal_ckpt_compare.py) for the shared Modal loader and unsafe output paths. The [S2g report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s2g_report.md) includes the launch command and explains the output.

The diagnostic and tests were left unrun. No comparison JSON was generated.