# Sol S1m: log every Stage 1 curve to wandb (logging only; results must be unaffected)

Repo: this directory. **Run NOTHING locally.** Read and edit only.

**Entity:** `jaiswalkhushi2911-coep-technological-university-`. **Project:** `microvla-rl-phase2`. The auth path is
the existing ~/.netrc → Modal secret, as in infra/modal_sft.py `wandb_secrets`.

**Groups:** `stage1/pilot` and `stage1/seed{s}`. **Run names:** `{method}-{variant}-lr{lr}-seed{s}`.
The config of every run includes:
- the git commit;
- the lock sha256s;
- pool / demo / v1 hashes;
- Φ code hash;
- the full CLI args.

Log:
1. **Every training fit** (SFT, RFT, recap, recap-dense, recap-placebo, tuning and analysis), per step:
   - policy loss (flow-matching), with the demo and rollout parts separately;
   - learning rate;
   - grad norm;
   - EMA decay;
   - label-embed norm (RECAP);
   - cumulative GPU-seconds against the cap.

   For RECAP, per critic fold and per step: train loss and held-out loss. At the end:
   - OOF AUC / Brier and the baseline;
   - per-task thresholds and positive rates;
   - Φ / Φ_p distributions (histograms);
   - flip metric;
   - does-it-move;
   - gate decisions.
2. **Pool collection:** per task, success rate, episode length histogram and replica counts. Also a Φ-over-time
   curve per task (mean ± sd by decision index, split into successes and failures). Include the top-Φ failure
   videos for the pre-flight review.
3. **Practice gates and sampler parity:** a per-arm and per-task success table, the gate pass/fail flags and the
   parity difference.
4. **Final test (only after the run completes, as the analysis output):**
   - per-arm success;
   - persistence and strict success;
   - behaviour stats;
   - per-seed paired differences with CIs, for both Holm families;
   - the selected audit videos.

**Rules:**
- Logging is strictly read-only on the results. A wandb failure must never change, retry or fail a fit or an
  evaluation. On failure, fall back to offline mode, write a local wandb dir under the run, and record a warning
  in the receipt.
- Nothing from the final test is logged before admission and completion.

**Tests:**
- with wandb mocked, fits and evaluations produce bit-identical outputs and receipts with logging on and off;
- a wandb exception falls back to offline without changing outputs;
- the expected metric keys are emitted.

Update docs/usage.md. Report the changes and tests. Run nothing.
