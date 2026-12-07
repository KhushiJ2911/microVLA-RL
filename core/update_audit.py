"""Fixed decision samples and transactional policy steps shared by GRPO and DSRL."""
from collections import defaultdict

import numpy as np
import torch


AUDIT_SIZE = 512


def stratified_indices(labels, seed, *, minimum=AUDIT_SIZE, require_minimum=True):
    """Draw without replacement, cycling through strata and keeping small strata intact."""
    strata = defaultdict(list)
    for index, label in enumerate(labels):
        strata[label].append(index)
    size = sum(map(len, strata.values()))
    if not size or (require_minimum and size < minimum):
        raise ValueError(f"Need {minimum} distinct audit decisions, found {size}")
    rng = np.random.default_rng(seed)
    pools = [list(rng.permutation(strata[key])) for key in sorted(strata)]
    target = min(size, max(minimum, len(pools)))
    selected = []
    while len(selected) < target:
        active = []
        for i in rng.permutation(len(pools)):
            pool = pools[i]
            selected.append(pool.pop())
            if len(selected) == target:
                break
            if pool:
                active.append(pool)
        pools = active
    return np.asarray(selected, dtype=np.int64)


def finite(*values):
    return torch.stack([torch.isfinite(value).all() for value in values]).all().item()


def gradient_norm(gradients):
    return torch.linalg.vector_norm(torch.stack([grad.detach().float().norm() for grad in gradients]))


def optimizer_candidate(optimizer, params, kl_max, audit):
    """The optimizer is discarded on rejection, so only parameters need a snapshot."""
    with torch.no_grad():
        previous = [p.detach().clone() for p in params]
        accepted = False
        try:
            optimizer.step()
            if not finite(*params):
                return {}, "nonfinite_weights"
            diagnostics = audit()
            if diagnostics is None:
                return {}, "nonfinite_audit"
            if diagnostics["kl"] > kl_max:
                return diagnostics, "kl_overshoot"
            accepted = True
            return diagnostics, None
        finally:
            if not accepted:
                for p, old in zip(params, previous, strict=True):
                    p.copy_(old)
                optimizer.zero_grad(set_to_none=True)


def likelihood_stats(log_ratio, ratio, advantage, clip):
    informative = advantage != 0
    clipped = ((ratio < 1 - clip) | (ratio > 1 + clip)) & informative
    count = int(informative.sum())
    quantiles = log_ratio.quantile(log_ratio.new_tensor([0.05, 0.5, 0.95])).tolist()
    return dict(clip_fraction=float(clipped.sum()) / max(count, 1), informative_decisions=count,
                log_ratio_p05=quantiles[0], log_ratio_p50=quantiles[1], log_ratio_p95=quantiles[2])
