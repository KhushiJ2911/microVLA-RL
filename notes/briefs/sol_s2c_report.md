# S2c RECAP flip-gate diagnostic

- [infra/modal_flip_diagnostic.py](../../infra/modal_flip_diagnostic.py) submits one L4 fit. It writes `runs/flip-diagnostic.json` by default and prints the four weight versions at each measurement step.
- [tests/test_modal_flip_diagnostic.py](../../tests/test_modal_flip_diagnostic.py) checks both shadow decays against the production EMA updater over two CPU steps, including raw embedding copies, frozen weights, and RNG preservation. It also checks that the diagnostic uses the shared Modal SDK instance.
- [notes/briefs/sol_s2c_report.md](sol_s2c_report.md) records the implementation and run details. The existing guard test discovers the new submission through its direct `assert_no_failure()` call before `worker.remote()`. [tests/test_modal_submission_guards.py:68](../../tests/test_modal_submission_guards.py#L68)

## Pilot parity

| Setting | Stage 1 source reused |
| --- | --- |
| Sparse `recap`, seed 100, L4 | The pilot runner selects L4 and the locked pool for the fit seed. The diagnostic selects the first Stage 1 seed and uses the same training image, CPU and memory settings. [scripts/stage1_runner.py:282](../../scripts/stage1_runner.py#L282), [core/protocols.py:22](../../core/protocols.py#L22), [infra/modal_posttrain.py:418](../../infra/modal_posttrain.py#L418) |
| 400 updates, batch 64, LR `1e-4`, `vision+prefix`, demo fraction `.25`, EMA `.999` | `OFFLINE_SETTINGS` and `offline_settings()` supply and validate the policy settings. `train()` uses the existing optimizer and demo/rollout mixture. [infra/modal_posttrain.py:37](../../infra/modal_posttrain.py#L37), [scripts/posttrain.py:151](../../scripts/posttrain.py#L151), [scripts/posttrain.py:205](../../scripts/posttrain.py#L205) |
| Label LR `1e-3`, dropout `.2` | The pinned constants feed the existing label parameter group and dropout path. [core/protocols.py:31](../../core/protocols.py#L31), [scripts/posttrain.py:48](../../scripts/posttrain.py#L48), [methods/recap_policy.py:105](../../methods/recap_policy.py#L105) |
| Same v1 and rollout pool | The checkpoint must have the pinned v1 SHA-256. The diagnostic uses `slim_weights()`, `read_stage_locks()`, `read_stage_pool()` with Flow-SDE required for `runs/stage1/pool-100`, and `build_rollout_pack()`. [infra/modal_posttrain.py:357](../../infra/modal_posttrain.py#L357), [infra/modal_posttrain.py:378](../../infra/modal_posttrain.py#L378), [methods/recap.py:99](../../methods/recap.py#L99), [infra/modal_posttrain.py:66](../../infra/modal_posttrain.py#L66) |
| Same demo cache and 412 replay episodes | `checkpoint_demo_ids()`, `stage_demo_ids()` and `cached_demo_pack()` reuse the pilot's cache validation, explicit episode IDs, pack seed 0 and `demos_per_task=5` pack argument. The selected IDs and demo pack SHA-256 must match the pilot receipt. `train_on_gpu()` unpacks the demos for the original `DemoReplay`. [infra/modal_posttrain.py:136](../../infra/modal_posttrain.py#L136), [infra/modal_posttrain.py:401](../../infra/modal_posttrain.py#L401), [infra/modal_posttrain.py:588](../../infra/modal_posttrain.py#L588), [infra/modal_posttrain.py:192](../../infra/modal_posttrain.py#L192), [scripts/posttrain.py:87](../../scripts/posttrain.py#L87) |
| Pinned critic and labels | The original `prepare_recap()` extracts frozen v1 features in BF16, fits five folds at 300 steps each with LR `1e-3` and batch 256, then assigns the sparse advantage labels. [core/protocols.py:32](../../core/protocols.py#L32), [scripts/posttrain.py:132](../../scripts/posttrain.py#L132), [methods/recap.py:432](../../methods/recap.py#L432), [methods/recap.py:559](../../methods/recap.py#L559) |
| Training RNG and precision | The original worker and loop seed PyTorch and the separate NumPy rollout/demo streams with 100, then reseed PyTorch before optimization. The original L4 path uses BF16 autocast. Gate inference stays on CPU with the CPU RNG state saved and restored. [infra/modal_posttrain.py:195](../../infra/modal_posttrain.py#L195), [scripts/posttrain.py:36](../../scripts/posttrain.py#L36), [scripts/posttrain.py:66](../../scripts/posttrain.py#L66), [scripts/posttrain.py:182](../../scripts/posttrain.py#L182), [scripts/posttrain.py:219](../../scripts/posttrain.py#L219), [infra/modal_flip_diagnostic.py:73](../../infra/modal_flip_diagnostic.py#L73) |
| Same 64 gate decisions and noise | `stage_recording()` and `pack_gate_decisions()` rebuild the locked practice pack from `runs/stage1/gate-decisions` and check its hash against the pilot. The fit's original `ActionGates` instance supplies the v1 reference, executed-action masks and seed-0 noise to all measurements. [infra/modal_posttrain.py:383](../../infra/modal_posttrain.py#L383), [methods/recap.py:278](../../methods/recap.py#L278), [scripts/posttrain.py:119](../../scripts/posttrain.py#L119), [methods/recap.py:606](../../methods/recap.py#L606) |

The worker wraps the existing RECAP EMA update after each optimizer step. It clones the step-zero EMA state for the `.99` and `.995` copies before the first update and passes both copies through `update_recap_ema()`. This copies the current label embedding into every EMA, so the GOOD–BAD embedding L2 is shared across all four rows at each checkpoint. The original final Stage 1 gate supplies the step 400 EMA `.999` values even if the flip falls below `.01`. [infra/modal_flip_diagnostic.py:61](../../infra/modal_flip_diagnostic.py#L61), [methods/recap_policy.py:77](../../methods/recap_policy.py#L77), [scripts/posttrain.py:226](../../scripts/posttrain.py#L226), [scripts/posttrain.py:262](../../scripts/posttrain.py#L262), [infra/modal_posttrain.py:211](../../infra/modal_posttrain.py#L211)

The JSON and table report match or mismatch for each step 400 EMA `.999` metric against the pilot receipt, using relative tolerance `1e-5` and absolute tolerance `1e-7`. The reference values round to `0.0078892084`, `0.0101653021`, `0.0202720053`, in GOOD–BAD, GOOD–NULL and deployed–v1 order. Input hashes and the pilot config are checked before submission. [infra/modal_flip_diagnostic.py:103](../../infra/modal_flip_diagnostic.py#L103), [infra/modal_flip_diagnostic.py:144](../../infra/modal_flip_diagnostic.py#L144)

## Failure guard and cost

The launcher sets the existing `MICROVLA_STAGE1_FAILURE` input to the absolute path of `runs/flip-diagnostic.stop` for the diagnostic invocation. `assert_no_failure()` checks that path before packing, inside `reserve()`, and immediately before the L4 call. The Stage 1 runner uses `runs/stage1/failure.json` for its own stop decisions. The diagnostic puts any training checkpoint or gate failure receipt in the Modal worker's temporary directory, which the worker cleans up. [infra/spend.py:41](../../infra/spend.py#L41), [infra/spend.py:366](../../infra/spend.py#L366), [infra/modal_flip_diagnostic.py:186](../../infra/modal_flip_diagnostic.py#L186), [infra/modal_posttrain.py:186](../../infra/modal_posttrain.py#L186)

Budget about **$0.17–$0.35** in worker compute for an estimated 10–20 minutes on one L4 with 4 CPU cores and 6 GiB RAM. The original pilot used 433 GPU-worker seconds at an estimated $0.125. The extra CPU gate passes run while the L4 worker is allocated, so their runtime is included in the estimate. The one-hour timeout and `1.4` spend margin reserve about **$1.45** against the required cumulative `--spend-cap`. Image startup and builds can add billed cost. [infra/modal_sft.py:25](../../infra/modal_sft.py#L25), [infra/modal_flip_diagnostic.py:209](../../infra/modal_flip_diagnostic.py#L209), [infra/spend.py:382](../../infra/spend.py#L382)

Use the same reference checkout, checkpoint and 96 px demo cache as the pilot. The example assumes the Stage 1 shell already defines `MICROVLA_ROOT`, `PY`, `V1`, `DEMOS`, and an approved cumulative `CAP`.

```bash
MICROVLA_ROOT="$MICROVLA_ROOT" "$PY" -m infra.modal_flip_diagnostic \
  --base "$V1" --demo-cache "$DEMOS" --spend-cap "$CAP"
```

The CPU tests and L4 fit are pending on Modal. The pilot gate comparison has yet to be measured.

## S2c2 output path guard

Before packing or reserving spend, the launcher resolves `--out` and requires a `.json` file directly under the repository's `runs/` directory. It also checks the resolved path against Stage 1 data, the supplied checkpoint and demo cache, the configured spend ledger directory, and the diagnostic stop path. The default is `runs/flip-diagnostic.json` relative to the repository root.

The regression test checks that the practice lock and a path under `runs/stage1/` both exit with an argument error before packing or reserving spend. Tests were left unrun.

## S2c3 exclusive report creation

The launcher rejects any existing `--out` entry before packing or reserving spend, including symlinks and dangling symlinks. Reports still go directly under `runs/`. The final write creates the destination exclusively and uses `O_NOFOLLOW` where available, so a path created during the fit cannot be overwritten.

Regression coverage includes an existing report path, the demo cache manifest symlink from the Astra review, and a dangling symlink. Tests were left unrun locally.

## S2c4 output path normalization

The launcher rejects `..` components in `--out` before resolving the parent, then checks `lexists()` on the same destination used for the exclusive write. Both checks run before packing or reserving spend.

The regression case passes `runs/no-such-directory/../phi-diagnostic.json` with an existing `runs/phi-diagnostic.json` and asserts that neither `prepare_pilot()` nor `reserve()` is called. Tests were left unrun locally.
