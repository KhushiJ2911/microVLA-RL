- Stage 1 writes `failure.json` on the first failure, blocks new steps and paid submissions, and waits for active work to drain before exiting nonzero. Admitted work can publish its checkpoints and receipts. Reruns stay blocked while the marker exists.
- Power now reserves spend before entering the Modal app context. The spend guard retains active reservations through completion or billing reconciliation.
- Final analysis records W&B publication per seed and retries only seeds without a receipt. Older sequential uploads without receipts may be retried.
- Preflight requires explicit `PASSED` results for the drawer simulator and v1 parity tests, tied to the tested source tree hash.

Updated the [usage guide](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md) and added regression coverage for graceful draining, rerun blocking, spend admission, seed upload recovery, and preflight rejection. Only read and edited files. No tests, jobs, or validation commands ran.