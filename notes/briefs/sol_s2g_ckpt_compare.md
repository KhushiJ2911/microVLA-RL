# S2g — checkpoint comparison diagnostic (standalone, CPU Modal, read-only on inputs)

The Stage 1 freeze failed: "zero-step rollout parity failed for sft-continue". On the 200 pilot practice starts,
v1 (`tiny:$V1`, the original 119 MB Mujuco checkpoint) and each zero-step export (runs/stage1/pilot-{sft-continue,
rft,recap-dense}-zero/latest.pt, 42 MB, written via infra/modal_app.slim_weights / the 0-step path of
scripts/posttrain.py) both succeed 148/200, but disagree on 2 starts (1 each way). The three zero-step exports agree
with each other 200/200. The in-memory 64-decision gate (methods/recap.ActionGates zero_update_bit_identical) passed.

Write NEW standalone infra/modal_ckpt_compare.py (pattern: infra/modal_phi_diagnostic.py; shared loader
`from infra.modal_app import modal`; spend guard reserve() with required --spend-cap; CPU only, small timeout).
Inputs: --base (v1 path), --other (one or more checkpoint paths), --out runs/ckpt-compare.json (must not exist;
runs/ only, not runs/stage1). On Modal CPU:
1. Load each checkpoint the way deployment does (core.policies TinyVLA / the tiny: spec path used by rollouts with
   cpu-fp32) and also raw torch.load. Report keys of each top-level dict, dtypes, and for the DEPLOYED weights
   (what the policy actually uses) per-tensor max |diff| and number of differing tensors vs v1; same for v1's raw
   `model` vs `ema` vs the export's weights (to tell whether the export used raw or EMA weights).
2. Compare norm and tokenizer and config objects for equality.
3. Run both deployed policies on the 64 gate decisions (methods.recap pack/runs/stage1/gate-decisions as
   ActionGates does) with the same noise, cpu-fp32, and report bitwise equality of actions.
Print a short table. Do not modify any existing file except adding a CPU test that the script uses the shared
loader and refuses unsafe --out. Do NOT run anything locally. Report in notes/briefs/sol_s2g_report.md.
