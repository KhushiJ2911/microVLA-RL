"""Advantage-weighted regression on rollout proposals and optional demos.

Minimize mean(w * flow_loss), with w = min(exp((return - V) / beta), w_max)
normalized to mean one on rollout replay. Demos have unit weight. The critic
uses complete successful and failed episodes and frozen policy features.

Run python -m scripts.posttrain --mode awr --base tiny:BASE --rollouts REPLAY --steps N --out OUT.
"""
from contextlib import nullcontext
import math

import numpy as np
import torch

from core.value import fit_value


DEFAULTS = dict(gamma=0.95, beta=0.1, w_max=20., value_steps=300)


@torch.no_grad()
def advantage_weights(returns, values, beta, w_max):
    # AWR (Peng et al. 2019) upweights actions whose returns beat the state value.
    # Clip the exponential before scaling all replay weights to mean one.
    capped = (returns - values).double().clamp_max(beta * math.log(w_max))
    weights = ((capped - capped.max()) / beta).exp()
    return (weights / weights.mean()).float()


def prepare_awr(policy, rollout, args):
    from train import autocast

    policy.eval()
    features = []
    with torch.no_grad(), (nullcontext() if getattr(args, "fp32", False) else autocast(torch.device(args.device))):
        for shard, length in enumerate(np.diff(rollout.ends, prepend=0)):
            obs = rollout.observations(rollout._load(shard))
            for start in range(0, length, 32):
                batch = [{k: v[i] for k, v in obs.items()} for i in range(start, min(start + 32, length))]
                features.append(policy.features(policy.collate(batch)).float())

    returns, values, metrics = fit_value(torch.cat(features), rollout.ends, rollout.tasks, rollout.successes,
                                         gamma=args.gamma, steps=args.value_steps, seed=args.seed)
    weights = advantage_weights(returns, values, args.beta, args.w_max).cpu()
    success = np.repeat(rollout.successes, np.diff(rollout.ends, prepend=0)).astype(bool)
    metrics.update({"weights/mean": weights.mean().item(), "weights/max": weights.max().item(),
                    "weights/ess_fraction": (weights.mean().square() / weights.square().mean()).item()})
    for label, mask in (("success", success), ("failure", ~success)):
        metrics[f"weights/mean_{label}"] = weights[mask].mean().item() if mask.any() else None
    return dict(weights=weights, metrics=metrics)


def weighted_loss(loss, weights, count):
    if loss.shape != (count,):
        raise ValueError("AWR requires one policy loss per decision")
    return loss * loss.new_tensor(weights)


def validate_args(parser, args):
    if not (0 < args.gamma <= 1 and 0 < args.beta < math.inf and 1 <= args.w_max < math.inf
            and args.value_steps > 0):
        parser.error("AWR requires gamma in (0, 1], finite beta > 0 and w-max >= 1, and positive value-steps")
    if args.demo_cache and args.demo_frac == 1:
        parser.error("AWR requires rollout replay; use --demo-frac below 1")
