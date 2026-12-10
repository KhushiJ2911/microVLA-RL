# Astra: review Sol S1w (read-only, run NOTHING)
Brief: notes/briefs/sol_s1w.md. Report: notes/briefs/sol_s1w_report.md and /tmp/claude-1000/s/912435219089/scratchpad/sol_s1w.log
(full transcript, contains Sol's Modal-arg audit table). Diff: `git diff` (uncommitted).
Failure: Modal rejected ephemeral_disk=32 GiB at FunctionCreate (min 512 GiB). This is the 2nd launch-time failure in
a row that tests could not catch; be adversarial about remaining launch-time failures.
Check: (a) correctness of the per-file download/verify/replay/delete loop; report fields, digests, demo ordering and
pinned-evidence reuse unchanged; (b) HF_HUB_DISABLE_XET + cache_dir actually keep peak disk ~one file with the
huggingface_hub version pinned for the image; (c) default Modal container disk is adequate; (d) INDEPENDENTLY redo the
audit of every Modal call site's resource kwargs against the installed SDK
(~/.local/share/uv/tools/modal/lib/python3.12/site-packages/modal), and ALSO trace every local command each runner phase
(pilot-a, pilot-b, freeze, seeds, final in scripts/stage1_runner.py) launches on the laptop: interpreter, imports,
env vars, files it expects, wandb login/secret names, Modal secret/volume names, GPU type strings. List any item that
would fail at launch or app creation. <= 300 words. Verdict: PASS or MUST-FIX.
