Implemented all four S1e fixes. No project code, tests, or Modal jobs were run.

- **Shard validation** checks finite executed action prefixes, `mu_old`, and `logp_old`. It compares each recorded `s2` against the sampler’s exact FP32 calculation and revalidates the CPU device and worker configuration when reusing a receipt.
- **RECAP critic** is pinned to 300 updates per fold, five folds, learning rate `1e-3`, batch size 256, and BF16 feature extraction. Pilot training enforces the recipe, receipts record it, and final admission checks it.
- **Selection** freezes once at `experiments/05_comparison/stage1/selection.json` with a `selection.sha256` sidecar. Analysis training and final evaluation verify both files. A second freeze is refused.
- **Practice gates** default to 20 starts per task. The 10-start option takes the first ten locked starts per task for an analysis seed. Evidence records the count, final admission checks it against PLAN, and pilot practice stays at 200 starts. The [PLAN](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/experiments/05_comparison/PLAN.md) keeps the default at 20 and estimates $39.05 at 20 or $36.13 at 10.

Added regression cases for corrupt shards, incompatible receipt reuse, off-budget critic settings, a second freeze, selection tampering, and practice evidence that disagrees with PLAN.

**Unrun verification command**

```bash
"$PY" -B -m infra.modal_tests --spend-cap "$CAP" -q tests/test_recap.py tests/test_evaluate.py
```

Updated Stage 1 commands are in [docs/usage.md](/home/keyu/Documents/ChatGPT/microVLA-RL-phase2/docs/usage.md).