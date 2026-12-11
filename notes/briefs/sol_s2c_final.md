Added the standalone [RECAP flip diagnostic](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/infra/modal_flip_diagnostic.py), [CPU tests](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_modal_flip_diagnostic.py), and [implementation report](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/notes/briefs/sol_s2c_report.md).

The script reuses the Stage 1 training loop and locked gates. It measures raw weights and all three EMAs at steps 100, 200, 300, and 400, then compares the final `.999` gates against the pilot receipt. The spend guard checks `runs/flip-diagnostic.stop` through its existing path override. All three deliverables are new files.

Estimated Modal compute is **$0.17–$0.35**, with a **$1.45** reservation. The CPU tests, L4 fit, and pilot match are pending on Modal.