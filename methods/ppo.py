"""Out-of-fold linear values and decision-level GAE for Stage 2 PPO."""
from hashlib import sha256

import numpy as np
import torch

from methods.recap import grouped_folds


def array_hash(values):
    values = np.ascontiguousarray(values)
    digest = sha256(f"{values.dtype.str}:{values.shape}:".encode())
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def terminal_gae(rewards, dones, values):
    rewards, dones, values = map(np.asarray, (rewards, dones, values))
    if (rewards.ndim != 1 or rewards.shape != dones.shape or rewards.shape != values.shape or not len(dones)
            or dones.dtype != np.bool_ or not dones[-1] or dones[:-1].any()
            or np.any(rewards[:-1] != 0) or rewards[-1] not in (0, 1)
            or not np.isfinite(values).all()):
        raise ValueError("GAE requires one complete episode with sparse terminal binary reward")
    result = np.empty(len(values), dtype=np.float64)
    advantage = next_value = 0.
    for i in range(len(values) - 1, -1, -1):
        carry = 0. if dones[i] else next_value + .95 * advantage
        advantage = float(rewards[i]) - values[i] + carry
        result[i] = advantage
        next_value = values[i]
    return result


def cross_fit(features, targets, folds, *, ridge=.001):
    features = np.asarray(features, dtype=np.float32)
    targets, folds = np.asarray(targets), np.asarray(folds)
    if (features.ndim != 2 or not features.shape[1] or len(features) != len(targets)
            or targets.shape != folds.shape or targets.ndim != 1 or set(folds) != set(range(5))
            or not np.isfinite(features).all() or not np.isin(targets, (0, 1)).all()):
        raise ValueError("Invalid PPO critic inputs or incomplete five-fold coverage")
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
        predicted[held] = np.clip(values, 0., 1.)
        baseline[held] = prevalence
        evidence.append(dict(fold=fold, train=int((~held).sum()), held_out=int(held.sum()),
                             prevalence=float(prevalence), variable_features=int(variable.sum()),
                             head_sha256=array_hash(np.r_[prevalence, head]),
                             brier=float(np.mean((predicted[held] - targets[held]) ** 2)),
                             prevalence_brier=float(np.mean((prevalence - targets[held]) ** 2))))
    if not np.isfinite(predicted).all():
        raise ValueError("Incomplete PPO held-out predictions")
    return predicted, dict(dimensions=features.shape[1], features=len(features), predictions=len(predicted),
                           feature_passes=1, solves=len(evidence), folds=evidence,
                           feature_sha256=array_hash(features), prediction_sha256=array_hash(predicted),
                           brier=float(np.mean((predicted - targets) ** 2)),
                           prevalence_brier=float(np.mean((baseline - targets) ** 2)))


def advantages(policy, replay, episodes, seed):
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
    targets = np.repeat(replay.successes, episode_counts)
    values, evidence = cross_fit(features, targets, np.repeat(assignment, episode_counts))
    raw = []
    for path, start, end in zip(replay.shards, replay.starts, replay.ends, strict=True):
        with np.load(path, allow_pickle=False) as shard:
            raw.append(terminal_gae(shard["reward"], shard["done"], values[start:end]))
    raw = np.concatenate(raw)
    sd = float(raw.std())
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("PPO requires nonzero finite decision advantage dispersion")
    evidence.update(raw_advantage_sd=sd, raw_advantage_mean=float(raw.mean()),
                    episode_folds=[dict(task=ep.task, reset=ep.reset, fold=int(fold))
                                   for ep, fold in zip(episodes, assignment, strict=True)])
    return ((raw - raw.mean()) / (sd + 1e-6)).astype(np.float32), evidence
