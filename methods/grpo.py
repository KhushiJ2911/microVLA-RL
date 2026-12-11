"""Flow-SDE GRPO with one stochastic step in each denoising trajectory.

Minimize -E[min(r*A, clip(r)*A)], where r is the likelihood ratio for
the recorded stochastic transition and A is the standardized group reward.
Use four rollouts per reset with transition likelihoods, plus optional demos
for a flow-matching loss.

Train with python -m scripts.rl_loop --mode grpo --base tiny:BASE --rounds N --out OUT.
Check replay with python -m methods.grpo --check --base tiny:BASE --rollouts REPLAY.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import islice
import json
import math
from pathlib import Path

import numpy as np
import torch

from core.common import wandb_options
from core.policies import FLOW_SDE, SDE_FIELDS, TinyVLA, add_sde_args, load_policy, sde_indices, sde_settings
from core.replay import DemoReplay, RolloutReplay
from core.rollout import SETTLED_FIELDS, SHARD_IDENTITY_FIELDS, setup_threads
from core.update_audit import finite, gradient_norm, likelihood_stats, optimizer_candidate, stratified_indices
from infra.spend import DEFAULT_CAP

KL_TARGET, KL_STOP = 0.01, 0.02
ROLLOUT_BATCH, DEMO_BATCH, MAX_STEPS = 384, 64, 400
MAX_PASSES = 5
LR, CLIP, DEMO_WEIGHT = 3e-6, 0.1, 0.25
AUDIT_BATCH = 32
MIN_MIXED_GROUPS, MIN_MIXED_TASKS = 50, 6
GRPO_SETTINGS = dict(grpo_clip=CLIP, grpo_kl_max=KL_STOP, max_minibatches=MAX_STEPS,
                     grpo_rollout_batch=ROLLOUT_BATCH, grpo_demo_batch=DEMO_BATCH, grpo_passes=1)
PACK_FIELDS = (*SDE_FIELDS, *SHARD_IDENTITY_FIELDS, "chunk_seed")


def group_advantages(rewards):
    # GRPO uses the group's outcomes as its baseline. With gamma=1, every replan gets this advantage.
    rewards = np.asarray(rewards, dtype=np.float32)
    return (rewards - rewards.mean(axis=-1, keepdims=True)) / (rewards.std(axis=-1, keepdims=True) + 1e-6)


class GroupedReplay(RolloutReplay):
    """Index complete four-replica groups and assign one advantage per episode."""

    def __init__(self, directories, behavior_sha256, fields, *, shard_order=None):
        super().__init__(directories, "all", shard_order=shard_order)
        groups, mixed = defaultdict(list), Counter()
        self.advantages = np.zeros(len(self.shards), dtype=np.float32)
        for episode, path in enumerate(self.shards):
            with np.load(path, allow_pickle=False) as data:
                if not set(fields) <= set(data.files):
                    raise ValueError(f"Missing grouped policy record in {path}")
                identity = {key: data[key].item() for key in SHARD_IDENTITY_FIELDS}
                if "chunk_seed" in fields:
                    seeds = data["chunk_seed"]
                    if len(np.unique(seeds)) != len(seeds) or not len(seeds):
                        raise ValueError(f"Invalid chunk seed stream in {path}")
                    identity["initial_seed"] = int(seeds[0])
            if identity["behavior_sha256"] != behavior_sha256:
                raise ValueError(f"Behavior checkpoint mismatch in {path}")
            key = (self.tasks[episode], identity["group_id"])
            groups[key].append((episode, identity))
        if not groups:
            raise ValueError("No grouped rollout episodes")
        for (task, group), members in groups.items():
            episodes, identities = zip(*members)
            if len(members) != 4 or {m["replica_id"] for m in identities} != set(range(4)):
                raise ValueError(f"Expected four distinct replicas in group {group}")
            for key in ("reset_seed", *SETTLED_FIELDS):
                values = {m[key] for m in identities}
                if len(values) != 1 or None in values or "" in values:
                    raise ValueError(f"Replicas in group {group} disagree on {key}")
            if "initial_seed" in identities[0] and len({m["initial_seed"] for m in identities}) != 4:
                raise ValueError(f"Replicas in group {group} reuse the same chunk seed stream")
            rewards = [self.successes[e] for e in episodes]
            self.advantages[list(episodes)] = group_advantages(rewards)
            mixed[task] += int(any(rewards) and not all(rewards))
        counts = np.diff(self.ends, prepend=0)
        self.metrics = {f"mixed_groups/task_{task}": n for task, n in sorted(mixed.items())}
        self.metrics.update(mixed_groups=sum(mixed.values()), mixed_tasks=sum(n > 0 for n in mixed.values()),
                            success_episodes=sum(self.successes), failure_episodes=len(counts) - sum(self.successes),
                            success_decisions=int(counts[np.asarray(self.successes)].sum()),
                            failure_decisions=int(counts[~np.asarray(self.successes)].sum()))
        for label, advantage in (("episode", self.advantages), ("decision", np.repeat(self.advantages, counts))):
            self.metrics.update({f"advantage/{label}/{key}": float(getattr(advantage, key)())
                                 for key in ("mean", "std", "min", "max")})
            self.metrics[f"advantage/{label}/nonzero"] = int(np.count_nonzero(advantage))


class GroupReplay(GroupedReplay):
    cache_limit = 512 * 2**20

    def __init__(self, directories, behavior_sha256, *, shard_order=None):
        super().__init__(directories, behavior_sha256, PACK_FIELDS, shard_order=shard_order)
        self.fields = ("images", "state", "tokens", *SDE_FIELDS, "chunk_seed")
        self.times = []
        for path in self.shards:
            with np.load(path, allow_pickle=False) as data:
                self.times.append(data["t_index"])
        self.times = np.concatenate(self.times)
        self.starts = np.asarray([0, *self.ends[:-1]])

    def batch(self, policy, indices, *, with_seed=False):
        episodes = np.searchsorted(self.ends, indices, side="right")
        observations, transitions, seeds = [], [], []
        for episode, index in zip(episodes, indices - self.starts[episodes], strict=True):
            data = self._load(episode)
            observations.append({k: data[k][index] for k in ("images", "state", "tokens")})
            transitions.append({k: data[k][index] for k in SDE_FIELDS})
            if with_seed:
                seeds.append(int(data["chunk_seed"][index]))
        return (policy.collate(observations), policy.collate(transitions),
                torch.as_tensor(self.advantages[episodes], device=policy.device), seeds)


class FlowAudit:
    """Reuse one balanced sample and the frozen prefix for every candidate."""

    @torch.no_grad()
    def __init__(self, policy, replay, seed, sde, *, check_only=False):
        expected = set(sde_indices(**sde, steps=policy.flow_steps))
        observed = set(replay.times.tolist())
        if observed != expected:
            raise ValueError(f"Flow-SDE replay requires injection indices {sorted(expected)}. Found {sorted(observed)}.")
        tasks = np.repeat(replay.tasks, np.diff(replay.ends, prepend=0))
        indices = stratified_indices(zip(tasks, replay.times, strict=True), seed, require_minimum=not check_only)
        self.indices = indices
        sampled = Counter(zip(tasks[indices], replay.times[indices], strict=True))
        self.coverage = {str(task): {f"{(policy.flow_steps - step) / policy.flow_steps:g}": count
                                    for (t, step), count in sorted(sampled.items()) if t == task}
                         for task in sorted(set(tasks.tolist()))}
        self.policy, self.batches = policy, []
        for part in np.array_split(indices, math.ceil(len(indices) / AUDIT_BATCH)):
            batch, record, advantage, seeds = replay.batch(policy, part, with_seed=not check_only)
            with policy._sde_precision():
                prefix = policy.model.prefix_cache(batch["images"], batch["state"], batch["tokens"])
            s2 = record["s2"]
            t = (policy.flow_steps - record["t_index"]).float() / policy.flow_steps
            expected_s2 = sde["sigma_scale"] ** 2 / policy.flow_steps * t / (1 - t)
            if not torch.allclose(s2, expected_s2, rtol=1e-5, atol=0):
                raise ValueError("Flow-SDE replay variance disagrees with the requested sigma scale")
            if seeds:
                noise = torch.cat([policy.sample_noise(1, torch.Generator().manual_seed(s)) for s in seeds])
                eps = (record["y"] - record["mu_old"]) / s2.sqrt()[:, None, None]
                perturbation = noise.to(policy.device), eps
                actions = self.actions(prefix, record, perturbation)
                if not finite(*actions):
                    raise ValueError("Nonfinite behavior actions on the Flow-SDE audit")
            else:
                perturbation, actions = None, None
            self.batches.append((prefix, record, advantage, perturbation, actions))

    def actions(self, prefix, record, perturbation):
        with self.policy._sde_precision():
            proposal, _ = self.policy._denoise_sde(*perturbation, record["t_index"], record["s2"], prefix)
        prefix_actions = self.policy.action_prefix(proposal)
        commands = self.policy.env_post({"action": self.policy.adapter.postprocess(proposal)})["action"]
        return prefix_actions, commands[:, :prefix_actions.shape[1], -1]

    @torch.no_grad()
    def likelihoods(self):
        results = []
        for prefix, record, advantage, _, _ in self.batches:
            logp, kl = self.policy.logprob(None, record, prefix=prefix)
            results.append((logp - record["logp_old"], kl, record["t_index"], advantage))
        return tuple(torch.cat(parts) for parts in zip(*results, strict=True))

    def by_time(self, values, indices, reduction):
        return {f"{(self.policy.flow_steps - int(i)) / self.policy.flow_steps:g}": reduction(values[indices == i])
                for i in sorted(indices.unique().tolist(), reverse=True)}

    @torch.no_grad()
    def candidate(self, clip, *, ratio_quantiles=False):
        log_ratio, kl, times, advantage = self.likelihoods()
        ratio = log_ratio.exp()
        s2 = torch.cat([record["s2"] for _, record, _, _, _ in self.batches])
        displacement_sq = 2 * s2 * kl
        if not finite(log_ratio, ratio, kl, ratio * advantage, displacement_sq):
            return None
        metrics = dict(kl=kl.mean().item(), kl_by_time=self.by_time(kl, times, lambda x: x.mean().item()),
                       mean_displacement_sq_by_time=self.by_time(displacement_sq, times, lambda x: x.mean().item()),
                       **likelihood_stats(log_ratio, ratio, advantage, clip))
        if ratio_quantiles:
            p05, p50, p95 = ratio.quantile(ratio.new_tensor([.05, .50, .95])).tolist()
            metrics.update(ratio_p05=p05, ratio_p50=p50, ratio_p95=p95)
        # Record action change even for a finite KL overshoot so the rejected step is diagnosable.
        squared, flips, counts = [], [], []
        for prefix, record, _, perturbation, (old_actions, old_gripper) in self.batches:
            actions, gripper = self.actions(prefix, record, perturbation)
            change = (actions - old_actions).square()
            if not finite(change, gripper):
                return None
            squared.append(change.flatten(1).mean(1))
            flips.append((gripper.sign() != old_gripper.sign()).float().mean(1))
            counts.append(record["t_index"])
        change, flips, counts = (torch.cat(parts) for parts in (squared, flips, counts))
        metrics.update(action_prefix_rms=change.mean().sqrt().item(),
                       action_prefix_rms_by_time=self.by_time(change, counts, lambda x: x.mean().sqrt().item()),
                       gripper_flip_fraction=flips.mean().item())
        return metrics


def check_replay(audit, *, enforce=True):
    log_ratio, kl, times, _ = audit.likelihoods()
    error = log_ratio.expm1().abs()
    if not finite(log_ratio, error, kl):
        raise ValueError("Flow-SDE replay gate found a nonfinite ratio or KL")
    errors = audit.by_time(error, times, lambda x: x.max().item())
    maxima = audit.by_time(kl, times, lambda x: x.max().item())
    counts = audit.by_time(kl, times, len)
    by_time = {time: dict(ratio_max_error=errors[time], kl_max=maxima[time], decisions=count)
               for time, count in counts.items()}
    metrics = dict(ratio_max_error=error.max().item(), kl_max=kl.max().item(), replay_kl_max=kl.max().item(),
                   checked_decisions=len(kl), replay_by_time=by_time, audit_task_time_counts=audit.coverage)
    if enforce and not (metrics["ratio_max_error"] <= 1e-3 and metrics["replay_kl_max"] <= 1e-6):
        raise ValueError(f"Flow-SDE replay gate failed: {metrics}")
    print(json.dumps(metrics), flush=True)
    return metrics


def shuffled_minibatches(decisions, batch_size, passes, rng):
    for _ in range(passes):
        order = rng.permutation(decisions)
        for start in range(0, decisions, batch_size):
            yield order[start:start + batch_size]


def optimize(policy, replay, demo, audit, params, args, rng, logger):
    from train import autocast

    lr = getattr(args, "lr", LR)
    clip = getattr(args, "grpo_clip", CLIP)
    ceiling = getattr(args, "grpo_kl_max", KL_STOP)
    weight = args.demo_frac if hasattr(args, "demo_frac") else DEMO_WEIGHT
    rollout_batch = getattr(args, "grpo_rollout_batch", ROLLOUT_BATCH)
    demo_batch = getattr(args, "grpo_demo_batch", DEMO_BATCH)
    passes = getattr(args, "grpo_passes", GRPO_SETTINGS["grpo_passes"])
    if not 1 <= passes <= MAX_PASSES:
        raise ValueError(f"GRPO needs 1–{MAX_PASSES} passes")
    optimizer = torch.optim.AdamW(params, lr=lr)
    decisions = int(replay.ends[-1])
    batches_per_pass = math.ceil(decisions / rollout_batch)
    steps = min(getattr(args, "max_minibatches", MAX_STEPS), args.steps)
    batches = shuffled_minibatches(decisions, rollout_batch, passes, rng)
    accepted = drawn = accepted_decisions = 0
    last_accepted = {}
    clip_streak = max_clip_streak = 0
    for step, indices in enumerate(islice(batches, steps), 1):
        drawn += len(indices)
        batch, record, advantage, _ = replay.batch(policy, indices)
        logp, kl = policy.logprob(batch, record)
        ratio = (logp - record["logp_old"]).exp()  # Always compare with the collection policy.
        clipped = ratio.clamp(1 - clip, 1 + clip)
        actor = -torch.minimum(ratio * advantage, clipped * advantage).mean()
        optimizer.zero_grad(set_to_none=True)
        diagnostics, reason = {}, None
        if not finite(ratio, kl, actor):
            reason = "nonfinite_replay"
        else:
            with autocast(policy.device):
                if weight:
                    obs, actions, _ = zip(*demo.sample(demo_batch, rng))
                    batch = policy.collate(list(obs))
                    batch["actions"] = torch.as_tensor(np.stack(actions), device=policy.device)
                    fm = policy.loss(batch, reduction="mean")
                else:
                    fm = actor.new_zeros(())
            loss = (1 - weight) * actor + weight * fm
            if not finite(loss, fm):
                reason = "nonfinite_loss"
            else:
                # Keep unweighted norms so the two terms can be compared across demo weights.
                actor_grads = torch.autograd.grad(actor, params)
                demo_grads = torch.autograd.grad(fm, params) if weight else ()
                actor_norm = gradient_norm(actor_grads)
                demo_norm = gradient_norm(demo_grads) if weight else actor_norm.new_zeros(())
                for i, (p, grad) in enumerate(zip(params, actor_grads, strict=True)):
                    p.grad = (1 - weight) * grad
                    if weight:
                        p.grad.add_(demo_grads[i], alpha=weight)
                norm = torch.nn.utils.clip_grad_norm_(params, 1.)
                if not finite(actor_norm, demo_norm, norm, *(p.grad for p in params)):
                    reason = "nonfinite_grad"
                    optimizer.zero_grad(set_to_none=True)
                else:
                    metrics, reason = optimizer_candidate(optimizer, params, ceiling, lambda: audit.candidate(clip))
                    diagnostics.update(metrics, loss=loss.item(), actor_loss=actor.item(), demo_loss=fm.item(),
                                       actor_grad_norm=actor_norm.item(), demo_grad_norm=demo_norm.item())
        step_accepted = reason is None
        if step_accepted:
            accepted += 1
            accepted_decisions += len(indices)
            last_accepted = diagnostics
            if diagnostics["kl"] >= KL_TARGET:
                reason = "kl_target_reached"
        clip_streak = clip_streak + 1 if diagnostics.get("clip_fraction", 0.) > .70 else 0
        max_clip_streak = max(max_clip_streak, clip_streak)
        counts = dict(passes_completed=accepted // batches_per_pass, total_decisions_drawn=drawn,
                      unique_decisions_drawn=min(drawn, decisions),
                      unique_accepted_decisions=min(accepted_decisions, decisions))
        metrics = dict(step=step, accepted_steps=accepted, accepted=step_accepted, stop_reason=reason,
                       early_stop=reason is not None, kl_target=KL_TARGET, **counts,
                       kl_ceiling=ceiling, **diagnostics)
        print(json.dumps(metrics, allow_nan=False), flush=True)
        if logger:
            logger.log(metrics, step=step)
        if reason is not None:
            break
    return {**last_accepted, "minibatches": accepted, "accepted_steps": accepted, "attempted_steps": step,
            "early_stop": reason is not None, "stop_reason": reason,
            "last_candidate_kl": diagnostics.get("kl"), "max_high_clip_streak": max_clip_streak, **counts}


def train(args, *, check=False):
    setup_threads(getattr(args, "threads", 2))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    policy = load_policy(args.base, args.device)
    if not isinstance(policy, TinyVLA):
        raise ValueError("GRPO requires TinyVLA")
    digest = getattr(args, "behavior_sha256", policy.checkpoint_sha256)
    replay = GroupReplay(args.rollouts, digest)
    params = policy.trainable("vision+prefix")[0]["params"]
    sde = getattr(args, "sde", FLOW_SDE)
    audit = FlowAudit(policy, replay, args.seed, sde, check_only=check)
    gate = check_replay(audit)
    if check:
        return {**replay.metrics, **gate}
    weight = getattr(args, "demo_frac", DEMO_WEIGHT)
    if min(args.steps, *(getattr(args, key, GRPO_SETTINGS[key]) for key in
                        ("max_minibatches", "grpo_rollout_batch", "grpo_demo_batch"))) < 1:
        raise ValueError("GRPO needs positive step and batch sizes")
    if weight and args.demo_cache is None:
        raise ValueError("GRPO needs a demo cache for nonzero demo weight")
    demo = DemoReplay(args.demo_cache, policy, getattr(args, "demo_episodes_from_base", False)) if weight else None
    run = nullcontext()
    if args.wandb != "disabled":
        import wandb

        run = wandb.init(**wandb_options(), group=args.group, name=Path(args.out).name,
                         mode=args.wandb, dir=getattr(args, "wandb_dir", None))
    print(json.dumps(replay.metrics), flush=True)
    with run as logger:
        if logger:
            logger.summary.update({**replay.metrics, **gate, "kl_target": KL_TARGET})
        metrics = optimize(policy, replay, demo, audit, params, args, rng, logger)
        if logger:
            logger.summary.update(metrics)
    path = Path(args.out) / "latest.pt"
    policy.save(path, dict(step=metrics["accepted_steps"], grpo={**replay.metrics, **gate, **metrics}))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True, help="verify recorded SDE likelihoods")
    parser.add_argument("--base", required=True)
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--modal", action="store_true", help="check on an ephemeral Modal GPU")
    parser.add_argument("--gpu", type=str.upper, choices=("L4", "T4"), default="L4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    add_sde_args(parser)
    args = parser.parse_args(argv)
    args.sde = sde_settings(args)
    if args.modal:
        from infra.modal_posttrain import run_modal_posttrain

        args.mode, args.wandb = "grpo", "disabled"
        return run_modal_posttrain(args, check=True)
    return train(args, check=True)


if __name__ == "__main__":
    main()
