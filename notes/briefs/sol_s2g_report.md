# S2g checkpoint comparison

`infra/modal_ckpt_compare.py` compares the original v1 checkpoint with one or more zero-step exports in a single Modal CPU worker. The worker reads each checkpoint on CPU with `torch.load`, then uses `slim_checkpoint()` and the rollout policy loader. It uses `tiny:` for the unconditioned checkpoints and `recap:` for the dense RECAP export, matching the pilot arms. The RECAP label embedding appears as an extra tensor in the comparison with v1.

The JSON includes the SHA-256 and top-level keys of every input, raw model and EMA dtypes, and the dtypes in the deployed model. It records a per-tensor maximum absolute delta for the two deployed models and compares each export's saved `model` with v1's raw `model`, raw `ema`, and EMA overlaid on `model`. Missing keys, shape differences, and dtype differences count as differing tensors. The shared-key count can identify a backbone match when the export has an extra label tensor. A missing EMA is reported as unavailable. The report also checks exact equality of the saved and deployed norm, tokenizer, and config objects.

The launcher validates `runs/stage1/gate-decisions` against the practice lock and packs the same 64 decisions used by `ActionGates`. The worker replays the saved observations with seed-0 noise, in CPU FP32. It reports bitwise equality for normalized proposals and executable commands on the recorded executed prefixes, along with the original `zero_update_bit_identical` result. The table shows differing-tensor counts, deployed metadata equality, command bit equality, and the combined gate result. The gate covers fixed decisions, so a pass leaves full-rollout parity unresolved.

The launcher reserves about $0.017 against the required cumulative `--spend-cap` for the five-minute CPU worker timeout. The invocation uses its own `runs/ckpt-compare.stop` path so it can diagnose the recorded Stage 1 failure. It reads the Stage 1 inputs in place, stages the gate pack and deployed copies in temporary directories, and publishes the JSON by exclusive creation under the repo's `runs/` directory. The CPU test covers the shared Modal loader and early rejection of unsafe, existing, and symlinked output paths.

```bash
"$PY" -m infra.modal_ckpt_compare \
  --base "$V1" \
  --other runs/stage1/pilot-{sft-continue,rft,recap-dense}-zero/latest.pt \
  --out runs/ckpt-compare.json \
  --spend-cap "$CAP"
```

The launcher uses the same `MICROVLA_ROOT` as the Stage 1 pilot. The diagnostic and CPU test were left unrun, so checkpoint differences, action parity, and measured spend are pending.
