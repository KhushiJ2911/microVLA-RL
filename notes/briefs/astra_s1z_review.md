**MUST-FIX** — The checker looks launchable. The guard test still requires the reverted opt-out.

In [test_modal_submission_guards.py:100](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/tests/test_modal_submission_guards.py:100), remove `without_stage_guard` and the `opts_out` branch. At line 127, call `reserved_diagnostic_calls(tree)` for both diagnostics. Keep the requirement that `worker.remote()` sits inside `reserve(...)`. The report’s claim that a live failure marker permits launch is stale.

The checker uses the shared loader and valid Modal kwargs. Its only data uploads are v1 and `manifest.json`. Only the worker calls `torch.load`, mapped to CPU. One CPU and 4 GiB for five minutes reserve **$0.00925** including margin.

Shared-field comparisons and per-array maximum absolute norm differences are sound for v1. The sorted-JSON hash matches `train.py:552`. Line 617 saves norm, tokenizer, and fingerprint, but omits episode IDs and identity. Matching stored fields therefore leaves the mismatch unattributed.

Static review only.