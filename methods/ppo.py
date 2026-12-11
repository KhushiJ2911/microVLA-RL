"""Out-of-fold linear values and decision-level GAE for Stage 2 PPO."""
from hashlib import sha256
import time

import numpy as np
import torch

from core import protocols
from methods import ppo_dense
from methods.recap import grouped_folds


def array_hash(values):
    values = np.ascontiguousarray(values)
    digest = sha256(f"{values.dtype.str}:{values.shape}:".encode())
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def terminal_gae(rewards, dones, values, *, reward_mode="sparse"):
    rewards, dones, values = map(np.asarray, (rewards, dones, values))
    if (rewards.ndim != 1 or rewards.shape != dones.shape or rewards.shape != values.shape or not len(dones)
            or dones.dtype != np.bool_ or not dones[-1] or dones[:-1].any()
            or not np.isfinite(rewards).all() or not np.isfinite(values).all()
            or reward_mode not in ("sparse", "dense")
            or reward_mode == "sparse" and (np.any(rewards[:-1] != 0) or rewards[-1] not in (0, 1))
            or reward_mode == "dense" and (np.any(np.abs(rewards[:-1]) > .7) or not -.7 <= rewards[-1] <= 1)):
        raise ValueError("GAE requires one complete episode with valid decision rewards")
    result = np.empty(len(values), dtype=np.float64)
    advantage = next_value = 0.
    for i in range(len(values) - 1, -1, -1):
        carry = 0. if dones[i] else next_value + .95 * advantage
        advantage = float(rewards[i]) - values[i] + carry
        result[i] = advantage
        next_value = values[i]
    return result


def cross_fit(features, targets, folds, *, ridge=.001, reward_mode="sparse"):
    features = np.asarray(features, dtype=np.float32)
    targets, folds = np.asarray(targets), np.asarray(folds)
    if (features.ndim != 2 or not features.shape[1] or len(features) != len(targets)
            or targets.shape != folds.shape or targets.ndim != 1 or set(folds) != set(range(5))
            or not np.isfinite(features).all() or not np.isfinite(targets).all()
            or reward_mode not in ("sparse", "dense")
            or reward_mode == "sparse" and not np.isin(targets, (0, 1)).all()
            or reward_mode == "dense" and np.any((targets < -.7) | (targets > 1))):
        raise ValueError("Invalid PPO critic inputs or incomplete five-fold coverage")
    dense = reward_mode == "dense"
    score, reference = ("mse", "mean_baseline_mse") if dense else ("brier", "prevalence_brier")
    predicted = np.full(len(targets), np.nan, dtype=np.float64)
    baseline = predicted.copy()
    evidence = []
    for fold in range(5):
        held = folds == fold
        x = features[~held].astype(np.float64)
        y = targets[~held].astype(np.float64)
        center, scale = x.mean(axis=0), x.std(axis=0)
        variable = scale > 0
        scale[~variable] = 1.
        x -= center
        x /= scale
        x[:, ~variable] = 0.
        prevalence = y.mean()
        gram = x.T @ x / len(x)
        gram.flat[::len(gram) + 1] += ridge
        head = np.linalg.solve(gram, x.T @ (y - prevalence) / len(x))
        test = (features[held] - center) / scale
        test[:, ~variable] = 0.
        values = test @ head + prevalence
        if not np.isfinite(head).all() or not np.isfinite(values).all():
            raise ValueError(f"Nonfinite PPO critic head or prediction in fold {fold}")
        predicted[held] = np.clip(values, -.7 if dense else 0., 1.)
        baseline[held] = prevalence
        evidence.append(dict(fold=fold, train=int((~held).sum()), held_out=int(held.sum()),
                             variable_features=int(variable.sum()),
                             head_sha256=array_hash(np.r_[prevalence, head]),
                             **{"train_mean" if dense else "prevalence": float(prevalence),
                                score: float(np.mean((predicted[held] - targets[held]) ** 2)),
                                reference: float(np.mean((prevalence - targets[held]) ** 2))}))
    if not np.isfinite(predicted).all():
        raise ValueError("Incomplete PPO held-out predictions")
    return predicted, dict(dimensions=features.shape[1], features=len(features), predictions=len(predicted),
                           feature_passes=1, solves=len(evidence), folds=evidence,
                           feature_sha256=array_hash(features), prediction_sha256=array_hash(predicted),
                           reward_mode=reward_mode, target_sha256=array_hash(targets),
                           **{score: float(np.mean((predicted - targets) ** 2)),
                              reference: float(np.mean((baseline - targets) ** 2))})


def advantages(policy, replay, episodes, seed, *, reward_mode="sparse", progress_sha256=None):
    # Frozen v1 features are the same in round 2 because vision and prefix never update.
    from train import autocast

    assignment = grouped_folds(episodes, seed, folds=5)
    episode_counts = np.diff(replay.ends, prepend=0)
    features = []
    with torch.no_grad(), autocast(policy.device):
        for episode in range(len(replay.shards)):
            obs = replay._load(episode)
            for start in range(0, episode_counts[episode], 32):
                batch = {key: torch.as_tensor(obs[key][start:start + 32], device=policy.device)
                         for key in ("images", "state", "tokens")}
                features.append(policy.features(batch).cpu().numpy())
    features = np.concatenate(features)
    started = time.perf_counter()
    rewards, dones, targets, traces = [], [], [], []
    for path, ep in zip(replay.shards, episodes, strict=True):
        with np.load(path, allow_pickle=False) as shard:
            dones.append(shard["done"])
            if reward_mode == "dense":
                row = dict(policy_calls=ep.decisions, success=ep.success, progress_sha256=progress_sha256)
                reward, target, phi = ppo_dense.labels(row, shard)
                traces.append(phi)
            else:
                reward, target = shard["reward"], np.full(ep.decisions, ep.success)
            rewards.append(reward)
            targets.append(target)
    shaping = {}
    if traces:
        shaping.update(phi_sha256=array_hash(np.concatenate(traces)),
                       increments=ppo_dense.diagnostics(episodes, traces),
                       shaping_seconds=time.perf_counter() - started)
    values, evidence = cross_fit(features, np.concatenate(targets), np.repeat(assignment, episode_counts),
                                 reward_mode=reward_mode)
    raw = np.concatenate([terminal_gae(r, done, values[start:end], reward_mode=reward_mode)
                          for r, done, start, end in zip(rewards, dones, replay.starts, replay.ends, strict=True)])
    sd = float(raw.std())
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("PPO requires nonzero finite decision advantage dispersion")
    advantage = ((raw - raw.mean()) / (sd + 1e-6)).astype(np.float32)
    folds = [dict(task=ep.task, reset=ep.reset, fold=int(fold), decisions=ep.decisions)
             for ep, fold in zip(episodes, assignment, strict=True)]
    evidence.update(raw_advantage_sd=sd, raw_advantage_mean=float(raw.mean()), episode_folds=folds,
                    fold_sha256=protocols.manifest_sha256(dict(episodes=folds)),
                    reward_sha256=array_hash(np.concatenate(rewards)), progress_sha256=progress_sha256,
                    advantage_sha256=array_hash(advantage), raw_advantage_sha256=array_hash(raw), **shaping)
    return advantage, evidence
