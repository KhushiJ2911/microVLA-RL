"""Fit an episode-held-out value baseline for advantage-weighted regression."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ValueHead(nn.Sequential):
    def __init__(self, feature_dim, task_count):
        super().__init__(nn.Linear(feature_dim + task_count, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, features, task_one_hot):
        return super().forward(torch.cat((features, task_one_hot), dim=-1)).squeeze(-1)


def discounted_returns(length, success, gamma=0.95):
    """The final replan decision receives the terminal reward, with one discount per earlier decision."""
    return float(success) * gamma ** torch.arange(length - 1, -1, -1, dtype=torch.float32)


def success_auc(scores, labels):
    """Fraction of positive-negative pairs ordered correctly, counting ties as half."""
    _, bins = np.unique(scores.cpu().numpy(), return_inverse=True)
    positive = np.bincount(bins, weights=labels.cpu().numpy())
    negative = np.bincount(bins) - positive
    pairs = positive.sum() * negative.sum()
    return float(positive @ (negative.cumsum() - 0.5 * negative) / pairs) if pairs else None


def fit_value(features, ends, tasks, successes, *, gamma, steps, seed):
    """Return predicted values and holdout metrics for contiguous complete episodes."""
    device = features.device
    lengths = np.diff(ends, prepend=0)
    tasks = np.unique(tasks, return_inverse=True)[1]
    successes = np.asarray(successes, dtype=np.float32)
    returns = torch.cat([discounted_returns(n, s, gamma) for n, s in zip(lengths, successes)]).to(device)
    labels = torch.as_tensor(np.repeat(successes, lengths), device=device)
    one_hot = F.one_hot(torch.as_tensor(np.repeat(tasks, lengths), device=device)).float()

    rng = np.random.default_rng(seed)
    episodes = rng.permutation(len(ends))
    n_holdout = min(len(ends) - 1, max(1, round(0.2 * len(ends))))
    heldout = np.isin(np.arange(len(ends)), episodes[:n_holdout])
    val = torch.as_tensor(np.repeat(heldout, lengths), device=device)
    train_idx = (~val).nonzero().flatten()
    head = ValueHead(features.shape[-1], one_hot.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
    generator = torch.Generator(device=device).manual_seed(seed)
    for _ in range(steps):
        idx = train_idx[torch.randint(len(train_idx), (256,), generator=generator, device=device)]
        loss = F.binary_cross_entropy_with_logits(head(features[idx], one_hot[idx]), returns[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        logits = head(features, one_hot)
        values = logits.sigmoid()
        metrics = dict.fromkeys(("heldout_bce", "heldout_success_bce", "heldout_brier", "heldout_auc",
                                 "task_mean_brier"))
        if n_holdout:
            # Use per-task episode success rates from training, with a global rate for unseen tasks.
            counts = np.bincount(tasks[~heldout], minlength=one_hot.shape[-1])
            hits = np.bincount(tasks[~heldout], weights=successes[~heldout], minlength=len(counts))
            rates = np.divide(hits, counts, out=np.full(len(counts), successes[~heldout].mean(), dtype=float),
                              where=counts > 0)
            baseline = one_hot[val] @ values.new_tensor(rates)
            scores, outcomes = values[val], labels[val]
            metrics.update(heldout_bce=F.binary_cross_entropy_with_logits(logits[val], returns[val]).item(),
                           heldout_success_bce=F.binary_cross_entropy_with_logits(logits[val], outcomes).item(),
                           heldout_brier=(scores - outcomes).square().mean().item(),
                           heldout_auc=success_auc(scores, outcomes),
                           task_mean_brier=(baseline - outcomes).square().mean().item())
    metrics["heldout_episodes"] = n_holdout
    return returns, values, {f"value/{key}": value for key, value in metrics.items()}
