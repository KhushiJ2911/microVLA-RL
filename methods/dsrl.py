"""Optimize the initial diffusion noise for a frozen VLA with DSRL.

Minimize clipped PPO loss + beta * KL(noise_policy || N(0, I)).
Use grouped rollout outcomes with prefix features and recorded Gaussian
noise samples, parameters and log likelihoods. The rollout training path
is implemented and has yet to run as an experiment.

Initialize with python -m methods.dsrl --base tiny:BASE --out NOISE.
Train with python -m scripts.rl_loop --mode dsrl --base dsrl:tiny:BASE@NOISE --rounds N --out OUT.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core.policies import read_tiny, torch_save

FIELDS = ("features", "z", "mean_old", "log_std_old", "logp_old")
CLIP, BETA, LR, KL_STOP = 0.2, 0.01, 3e-5, 0.05
EPOCHS, BATCH_SIZE = 1, 256
TASK_COUNT = 10


class NoisePolicy(nn.Module):
    def __init__(self, feature_dim, horizon, action_dim, task_count=TASK_COUNT, fixed_std=True):
        super().__init__()
        self.config = dict(feature_dim=feature_dim, horizon=horizon, action_dim=action_dim, task_count=task_count, fixed_std=fixed_std)
        self.shape = (horizon, action_dim)
        self.mean = nn.Sequential(nn.Linear(feature_dim + task_count, 64), nn.SiLU(),
                                  nn.Linear(64, horizon * action_dim))
        # Zero mean and unit variance reproduce the base's standard-normal noise.
        nn.init.zeros_(self.mean[-1].weight)
        nn.init.zeros_(self.mean[-1].bias)
        self.log_std = nn.Parameter(torch.zeros(horizon * action_dim), requires_grad=not fixed_std)

    def forward(self, features, tasks):
        one_hot = F.one_hot(tasks, self.config["task_count"]).float()
        mean = self.mean(torch.cat((features.detach().float(), one_hot), dim=-1)).reshape(-1, *self.shape)
        return mean, self.log_std.reshape(self.shape).expand_as(mean)

    @torch.no_grad()
    def sample(self, features, tasks, eps):
        # eps comes from the same per-chunk generator and shape as TinyVLA's base draw.
        mean, log_std = self(features, tasks)
        z = mean + log_std.exp() * eps
        return dict(features=features.detach(), z=z, mean_old=mean, log_std_old=log_std.detach(),
                    logp_old=logprob(z, mean, log_std))

    def checkpoint(self, base_sha256):
        return dict(config=self.config, model=self.state_dict(), base_sha256=base_sha256)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        with torch.random.fork_rng(devices=[]):
            policy = cls(**({"fixed_std": False} | checkpoint["config"]))
        policy.load_state_dict(checkpoint["model"])
        policy.set_fixed_std(policy.config["fixed_std"])
        return policy

    def set_fixed_std(self, fixed_std):
        if fixed_std and torch.count_nonzero(self.log_std):
            raise ValueError("Fixed std requires a behavior head with unit std")
        self.config["fixed_std"] = fixed_std
        self.log_std.requires_grad_(not fixed_std)


def logprob(z, mean, log_std):
    return (-0.5 * ((z - mean) * (-log_std).exp()).square() - log_std
            - 0.5 * math.log(2 * math.pi)).flatten(1).sum(1)


def gaussian_kl(mean_p, log_std_p, mean_q, log_std_q):
    # KL(p || q), summed across a whole noise chunk. expm1 is stable near equality.
    log_variance_ratio = 2 * (log_std_p - log_std_q)
    mean_term = ((mean_p - mean_q) * (-log_std_q).exp()).square()
    return (0.5 * (log_variance_ratio.expm1() - log_variance_ratio + mean_term)).flatten(1).sum(1)


def objective(policy, batch, beta=BETA, clip=CLIP):
    mean, log_std = policy(batch["features"], batch["task_id"])
    log_ratio = logprob(batch["z"], mean, log_std) - batch["logp_old"]
    # Standard PPO's 0.2 clip limits changes in the joint Gaussian likelihood.
    # Clip in log space before exponentiating for the clipped branch.
    clipped = log_ratio.clamp(math.log1p(-clip), math.log1p(clip))
    advantage = batch["advantage"]
    actor = -torch.minimum(log_ratio.exp() * advantage, clipped.exp() * advantage).mean()
    old_kl = gaussian_kl(batch["mean_old"], batch["log_std_old"], mean.detach(), log_std.detach()).mean()
    zeros = torch.zeros_like(mean)
    prior_kl = gaussian_kl(mean, log_std, zeros, zeros).mean()
    # The frozen denoiser was trained on standard-normal noise.
    loss = actor + beta * prior_kl
    metrics = dict(loss=loss.detach(), kl_old=old_kl.detach(), kl_prior=prior_kl.detach(),
                   clip_fraction=((log_ratio != clipped) & (advantage != 0)).sum() / (advantage != 0).sum().clamp_min(1),
                   mean_abs=mean.detach().abs().mean(), std=log_std.detach().exp().mean(),
                   actor_loss=actor)
    return loss, metrics, log_ratio.detach()


def replay_batch(directories, behavior_sha256, *, with_replay=False):
    from methods.grpo import GroupedReplay
    from core.rollout import SHARD_IDENTITY_FIELDS

    replay = GroupedReplay(directories, behavior_sha256, (*FIELDS, *SHARD_IDENTITY_FIELDS))
    fields = (*FIELDS, "task_id")
    parts = {key: [] for key in fields}
    for path in replay.shards:
        with np.load(path, allow_pickle=False) as data:
            for key in fields:
                parts[key].append(data[key])
    batch = {key: torch.from_numpy(np.concatenate(parts[key])) for key in fields}
    batch["advantage"] = torch.from_numpy(np.repeat(replay.advantages, np.diff(replay.ends, prepend=0)))
    return batch, replay.metrics, replay if with_replay else len(replay.shards)


def take(batch, indices):
    return {key: value[indices] for key, value in batch.items()}


class NoiseActionAudit:
    """Replay Euler with the same observations and standardized latent noise draws."""

    @torch.no_grad()
    def __init__(self, base, replay, batch, indices):
        self.base, self.parts = base, []
        replay.fields = ("images", "state", "tokens")
        starts = np.asarray([0, *replay.ends[:-1]])
        for offsets in indices.split(32):
            episodes = np.searchsorted(replay.ends, offsets.numpy(), side="right")
            observations = []
            for episode, i in zip(episodes, offsets.numpy() - starts[episodes], strict=True):
                data = replay._load(episode)
                if not all(key in data for key in replay.fields):
                    raise ValueError("DSRL's action audit requires collection with images")
                observations.append({key: data[key][i] for key in replay.fields})
            obs = base.collate(observations)
            prefix = base.model.prefix_cache(obs["images"], obs["state"], obs["tokens"])
            old = take(batch, offsets)
            eps = (old["z"] - old["mean_old"]) * (-old["log_std_old"]).exp()
            reference = self.actions(old["z"], prefix)
            self.parts.append((len(offsets), prefix, eps, reference))

    def actions(self, noise, prefix):
        for step in range(self.base.flow_steps):
            t = noise.new_full((len(noise),), 1 - step / self.base.flow_steps)
            noise = noise - self.base.model.cached_velocity(noise, t, *prefix) / self.base.flow_steps
        return self.base.action_prefix(noise)

    @torch.no_grad()
    def __call__(self, mean, log_std):
        sizes = [part[0] for part in self.parts]
        changes = []
        for mu, scale, (_, prefix, eps, old) in zip(mean.split(sizes), log_std.split(sizes), self.parts, strict=True):
            actions = self.actions(mu + scale.exp() * eps, prefix)
            changes.append((actions - old).square().flatten())
        return torch.cat(changes).mean().sqrt()


def update(policy, batch, *, seed=0, lr=LR, beta=BETA, epochs=EPOCHS, batch_size=BATCH_SIZE, max_steps=None,
           clip=CLIP, kl_max=KL_STOP, action_audit_factory=None):
    """Keep only post-step candidates that pass the fixed task-stratified audit."""
    from core.update_audit import finite, gradient_norm, likelihood_stats, optimizer_candidate, stratified_indices

    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    generator = torch.Generator().manual_seed(seed)
    size = len(batch["advantage"])
    indices = torch.from_numpy(stratified_indices(batch["task_id"].tolist(), seed))
    audit_batch = take(batch, indices)
    with torch.no_grad():
        _, initial, log_ratio = objective(policy, audit_batch, beta, clip)
        error = log_ratio.expm1().abs().max().item()
    if not (error <= 1e-3 and initial["kl_old"].item() <= 1e-6):
        raise ValueError(f"DSRL likelihood replay failed (max ratio error {error:.3g})")
    action_audit = action_audit_factory(indices) if action_audit_factory else None
    audit_eps = (audit_batch["z"] - audit_batch["mean_old"]) * (-audit_batch["log_std_old"]).exp()

    @torch.no_grad()
    def audit():
        loss, metrics, log_ratio = objective(policy, audit_batch, beta, clip)
        mean, log_std = policy(audit_batch["features"], audit_batch["task_id"])
        z = mean + log_std.exp() * audit_eps
        ratio = log_ratio.exp()
        changed = action_audit(mean, log_std) if action_audit else None
        if not finite(loss, ratio, log_ratio, z, *metrics.values(), *(() if changed is None else (changed,))):
            return None
        joint = gaussian_kl(audit_batch["mean_old"], audit_batch["log_std_old"], mean, log_std)
        task_kl = {str(task): joint[audit_batch["task_id"] == task].mean().item()
                   for task in audit_batch["task_id"].unique().tolist()}
        return {**{key: value.item() for key, value in metrics.items()}, "kl": metrics["kl_old"].item(),
                **likelihood_stats(log_ratio, ratio, audit_batch["advantage"], clip),
                "action_prefix_rms": changed.item() if changed is not None else None,
                "z_abs_p99": z.abs().flatten().quantile(.99).item(), "kl_by_task": task_kl}

    history, accepted, last_accepted, seen = [], 0, {}, set()
    for epoch in range(1, epochs + 1):
        for indices in torch.randperm(size, generator=generator).split(batch_size):
            seen.update(indices.tolist())
            minibatch = take(batch, indices)
            loss, metrics, log_ratio = objective(policy, minibatch, beta, clip)
            optimizer.zero_grad(set_to_none=True)
            diagnostics, reason = {}, None
            if not finite(loss, log_ratio, log_ratio.exp(), *metrics.values()):
                reason = "nonfinite_loss_or_ratio"
            else:
                # The prior term regularizes the noise head. DSRL has no demo loss.
                actor_norm = gradient_norm(torch.autograd.grad(metrics["actor_loss"], params, retain_graph=True))
                loss.backward()
                norm = gradient_norm([p.grad for p in params])
                if not finite(actor_norm, norm):
                    reason = "nonfinite_grad"
                    optimizer.zero_grad(set_to_none=True)
                else:
                    diagnostics, reason = optimizer_candidate(optimizer, params, kl_max, audit)
                    diagnostics.update(actor_grad_norm=actor_norm.item(), update_grad_norm=norm.item(), demo_grad_norm=0.)
            if reason is None:
                accepted += 1
                last_accepted = diagnostics
            history.append(dict(epoch=epoch, step=len(history) + 1, accepted_steps=accepted, accepted=reason is None,
                                early_stop=reason is not None, stop_reason=reason, **diagnostics))
            if reason or len(history) == max_steps:
                break
        if reason or len(history) == max_steps:
            break
    audit_counts = {str(task): int((audit_batch["task_id"] == task).sum())
                    for task in audit_batch["task_id"].unique().tolist()}
    return dict(**last_accepted, minibatches=accepted, accepted_steps=accepted, attempted_steps=len(history),
                early_stop=reason is not None, stop_reason=reason, last_candidate_kl=diagnostics.get("kl"),
                ratio_max_error=error, checked_decisions=len(audit_batch["advantage"]), audit_task_counts=audit_counts,
                unique_decisions_drawn=len(seen)), history


def train_on_cpu(data_path, behavior_sha256, settings):
    from io import BytesIO
    from tempfile import TemporaryDirectory
    import time
    from zipfile import ZipFile

    from core.policies import TinyVLA

    start = time.perf_counter()
    settings = dict(settings)
    torch.set_num_threads(settings.pop("threads", 1))
    data_path = Path(data_path)
    checkpoint = torch.load(data_path / "noise.pt", map_location="cpu", weights_only=True)
    policy = NoisePolicy.from_checkpoint(checkpoint)
    policy.set_fixed_std(settings.pop("fixed_std", policy.config["fixed_std"]))
    with TemporaryDirectory() as folder, ZipFile(data_path / "rollouts.zip") as pack:
        pack.extractall(folder)
        batch, group_metrics, replay = replay_batch([folder], behavior_sha256, with_replay=True)
        if (data_path / "base.pt").is_file():
            base = TinyVLA.load(data_path / "base.pt")
            settings["action_audit_factory"] = lambda indices: NoiseActionAudit(base, replay, batch, indices)
        metrics, history = update(policy, batch, **settings)
    payload = BytesIO()
    torch.save(policy.checkpoint(checkpoint["base_sha256"]), payload)
    return payload.getvalue(), {**group_metrics, **metrics}, history, time.perf_counter() - start


def initialize(base, out, seed=0, *, fixed_std=True):
    source = base.removeprefix("tiny:")
    if source == base:
        raise ValueError("DSRL initialization requires --base tiny:PATH")
    checkpoint, digest = read_tiny(source)
    config = checkpoint["config"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        policy = NoisePolicy(config["width"], config["horizon"], config["action_dim"], fixed_std=fixed_std)
    torch_save(out, policy.checkpoint(digest))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Initialize a standard-normal DSRL noise policy.")
    parser.add_argument("--base", required=True, help="tiny:PATH")
    parser.add_argument("--out", type=Path, required=True, help="output noise-policy checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixed-std", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    from core.stage2_layout import check_destination

    check_destination(args.out)
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    initialize(args.base, args.out, args.seed, fixed_std=args.fixed_std)


if __name__ == "__main__":
    main()
