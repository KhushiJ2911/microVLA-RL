# 01: How many demos does the base model need? (SFT demo curve)

**Question.** Before post-training, how good is plain supervised fine-tuning (SFT) with few demos per task? Is a
few-demo model a usable starting point for RL?

**Setup.** The same ~10M microVLA recipe (500 distill + 5,500 flow-matching steps, batch 16), trained with
K = 2, 5, 10, 20 demos per task, compared with v1, which uses all ~43 demos per task. Evaluated on bench dev inits 10–19
(100 episodes per arm, 10 per task), on Modal.

```bash
python -m infra.modal_sft --demos-per-task 2,10,20 --out runs/sft-modal-sweep   # L4, ~$0.10 per model
python -m core.evaluate --backend modal --protocol dev --policy tiny:runs/sft-modal-sweep/k10/latest.pt tiny:$MICROVLA_V1 --out runs/eval/dev_k10
```

## Results

| Demos per task | Total demos | Dev success | Per task (of 10), t0..t9 |
|---:|---:|---:|---|
| 2 | 20 | 7% | 2 0 3 1 0 0 0 1 0 0 |
| 5 | 50 | 10% | 2 1 4 0 0 0 2 1 0 0 |
| 10 | 100 | 15% | 2 1 2 1 1 0 3 3 1 1 |
| 20 | 200 | 27% | 2 3 3 2 0 0 6 5 5 1 |
| ~43 (v1) | 432 | 65% | 7 8 8 8 3 2 9 9 4 7 |

Success falls off steeply below the full dataset (v1 vs K=5: McNemar p = 8e-16).

## Takeaway

Few-demo models fail mostly on **perception**: they pick the wrong bowl, or reach for the wrong place. With a frozen
vision encoder and a sparse success reward, self-imitation can't fix that, and a 7–27% success rate gives very little
learning signal (see experiment 02). All later experiments start from the strong **v1** base.

Files: `results/dev_*.json` (per-episode summaries, paired tests).
