"""Advantage-conditioned behavior cloning on recorded rollout proposals.

Minimize flow loss on the executed prefix given label I = 1[A > q_0.7],
using the 70th percentile per task. The advantage A = V(s_next) - V(s)
uses three-decision lookahead or the terminal reward. Fit the critic on
grouped success and failure episodes. Demos and deployment use label 1.

Run python -m infra.modal_posttrain --mode recap --base tiny:BASE --recap-run RUN
with --steps 400 --batch-size 64 --ema .999 --freeze vision+prefix --out OUT.
"""
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from core.replay import RolloutReplay
from core.rollout import job_key
from core.value import ValueHead, success_auc


POOLS = ("grpo/round-000", "grpo/round-001", "grpo/round-002", "rft/round-001")
POOL_SIZES = (800, 800, 320, 800)
OFFLINE_MODES = ("recap", "matched-rft")
REPLAY_INDEX = "recap-index.json"
EXECUTE = 5
FOLDS = 5
LOOKAHEAD = 3


@dataclass(frozen=True)
class Episode:
    shard: str
    task: int
    reset: int
    behavior: str
    success: bool
    decisions: int
    steps: int
    limit: int

    @property
    def start(self):
        return self.task, self.reset


def read_pool(run):
    """Join committed results to their round manifests without locking or repairing the source."""
    run = Path(run)
    episodes = []
    fingerprint = sha256()
    for pool, expected in zip(POOLS, POOL_SIZES, strict=True):
        folder = run / pool
        manifest = (folder / "manifest.json").read_bytes()
        results = (folder / "collect/results.jsonl").read_bytes()
        if not results.endswith(b"\n"):
            raise ValueError(f"Incomplete results commit in {folder}")
        jobs = {job_key("", job): job for job in json.loads(manifest)}
        rows = [json.loads(line) for line in results.splitlines()]
        if len(rows) != expected or len({job_key("", row) for row in rows}) != expected:
            raise ValueError(f"Expected {expected} unique episodes in {folder}")
        behaviors = {row["checkpoint_sha256"] for row in rows}
        if len(behaviors) != 1:
            raise ValueError(f"Expected one behavior checkpoint in {folder}")
        for row in sorted(rows, key=lambda row: job_key("", row)):
            job = jobs.get(job_key("", row))
            reset = row["reset_seed"]
            if (job is None or tuple(row["init"]) != ("random", reset) or row["suite"] != "libero_spatial"
                    or any(row[field] != job[field] for field in ("group_id", "reset_seed", "replica_id"))
                    or row["n_action_steps"] != EXECUTE or not 0 < row["episode_length"] <= row["max_episode_steps"]
                    or row["policy_calls"] != (row["episode_length"] + EXECUTE - 1) // EXECUTE):
                raise ValueError(f"Unmatched rollout metadata in {folder}")
            shard = Path(row["trajectory"])
            if shard != Path("shards") / shard.name or shard.suffix != ".npz":
                raise ValueError(f"Invalid shard path in {folder}: {shard}")
            path = folder / "collect" / shard
            if not path.is_file():
                raise FileNotFoundError(path)
            episodes.append(Episode(str(path), row["task_id"], reset, row["checkpoint_sha256"], row["success"],
                                    row["policy_calls"], row["episode_length"], row["max_episode_steps"]))
        fingerprint.update(sha256(manifest).digest() + sha256(results).digest())
    return episodes, fingerprint.hexdigest()


class RecapReplay(RolloutReplay):
    """Uniform task, then uniform episode in task, then uniform decision in episode."""

    fields = ("images", "state", "tokens", "proposal", "task_id", "m", "executed_actions",
              "done", "reward", "reset_seed", "behavior_sha256")
    obs_fields = ("images", "state", "tokens")

    def __init__(self, directory, *, successes_only=False):
        directory = Path(directory)
        index = json.loads((directory / REPLAY_INDEX).read_text())
        self.fingerprint = index["pool_sha256"]
        self.episodes = [Episode(**row) for row in index["episodes"] if row["success"] or not successes_only]
        self.shards = [directory / episode.shard for episode in self.episodes]
        self.lengths = np.array([episode.decisions for episode in self.episodes])
        self.ends = self.lengths.cumsum()
        self.offsets = self.ends - self.lengths
        self.cache, self.cache_bytes = OrderedDict(), 0
        self.counts, self.by_task = Counter(), defaultdict(list)
        self.labels = None
        for shard, episode in enumerate(self.episodes):
            self.counts[episode.task] += episode.decisions
            self.by_task[episode.task].append(shard)
        if set(self.by_task) != set(index["tasks"]):
            raise ValueError("Every task needs at least one eligible episode")

    def _load(self, shard):
        new = shard not in self.cache
        data = super()._load(shard)
        if new:
            episode = self.episodes[shard]
            n = episode.decisions
            m = data["m"]
            proposal, executed = data["proposal"], data["executed_actions"]
            done, reward = data["done"], data["reward"]
            if (proposal.shape != (n, 16, 7) or executed.shape != (n, EXECUTE, 7)
                    or any(len(data[field]) != n for field in (*self.obs_fields, "task_id"))
                    or not np.all(data["task_id"] == episode.task) or data["reset_seed"].item() != episode.reset
                    or data["behavior_sha256"].item() != episode.behavior
                    or m.shape != (n,) or m.dtype.kind not in "iu" or not 1 <= m[-1] <= EXECUTE
                    or not np.all(m[:-1] == EXECUTE) or m.sum() != episode.steps
                    or done.shape != (n,) or not done[-1] or done[:-1].any()
                    or reward.shape != (n,) or reward[-1] != episode.success or reward[:-1].any()):
                raise ValueError(f"Invalid recorded episode: {self.shards[shard]}")
            mask = np.arange(EXECUTE) < m[:, None]
            if not (np.isfinite(proposal[:, :EXECUTE][mask]).all() and np.isfinite(executed[mask]).all()):
                raise ValueError(f"Nonfinite executed prefix: {self.shards[shard]}")
        return data

    def observations_at(self, data, i):
        return {field: data[field][i] for field in self.obs_fields}

    def sample(self, count, rng):
        samples = []
        for task in rng.choice(sorted(self.by_task), count):
            shard = rng.choice(self.by_task[task])
            i = rng.integers(self.lengths[shard])
            data = self._load(shard)
            m = int(data["m"][i])
            obs = dict(self.observations_at(data, i), executed_count=m)
            if self.labels is not None:
                obs["label"] = int(self.labels[self.offsets[shard] + i])
            # Keep the model's native horizon. Suffix slots get pure noise in the flow objective.
            actions = np.zeros(data["proposal"].shape[1:], dtype=np.float32)
            actions[:m] = data["proposal"][i, :m]
            samples.append((obs, actions, 1.))
        return samples


def grouped_folds(episodes, seed, folds=FOLDS):
    starts = defaultdict(set)
    for episode in episodes:
        starts[episode.task].add(episode.reset)
    rng = np.random.default_rng(seed)
    mapping = {}
    for task, resets in sorted(starts.items()):
        for i, reset in enumerate(rng.permutation(sorted(resets))):
            mapping[task, reset] = i % folds
    assignment = np.array([mapping[ep.start] for ep in episodes])
    if len(set(assignment)) != folds:
        raise ValueError(f"Need enough unique task/reset starts for {folds} folds")
    return assignment


def cross_fit(features, episodes, budget, *, seed, steps, folds=FOLDS):
    device = features.device
    lengths = np.array([ep.decisions for ep in episodes])
    assignment = grouped_folds(episodes, seed, folds)
    decision_fold = np.repeat(assignment, lengths)
    tasks = np.array([ep.task for ep in episodes])
    outcomes = np.array([ep.success for ep in episodes], dtype=np.float32)
    behaviors = np.unique([ep.behavior for ep in episodes], return_inverse=True)[1]
    episode_tasks = np.unique(tasks, return_inverse=True)[1]
    task, behavior = (torch.as_tensor(np.repeat(ids, lengths), device=device) for ids in (episode_tasks, behaviors))
    context = torch.cat((F.one_hot(task).float(), F.one_hot(behavior).float(), budget[:, None]), dim=1)
    targets = torch.as_tensor(np.repeat(outcomes, lengths), device=device)
    scores, baseline = torch.empty_like(targets), torch.empty_like(targets)
    for fold in range(folds):
        train, heldout = assignment != fold, assignment == fold
        val = torch.as_tensor(decision_fold == fold, device=device)
        train_indices = (~val).nonzero().flatten()
        counts = Counter(tasks[train])
        weights = np.repeat([1 / (counts[t] * n) if keep else 0 for t, n, keep in
                             zip(tasks, lengths, train, strict=True)], lengths)
        generator = torch.Generator(device=device).manual_seed(seed + fold)
        sampling = torch.as_tensor(weights, device=device)[train_indices]
        minibatches = train_indices[torch.multinomial(sampling, steps * 256, replacement=True,
                                                     generator=generator)].reshape(steps, 256)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + fold)
            head = ValueHead(features.shape[1], context.shape[1]).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
        for idx in minibatches:
            loss = F.binary_cross_entropy_with_logits(head(features[idx], context[idx]), targets[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            scores[val] = head(features[val], context[val]).sigmoid()
        rates = {}
        for task_id, behavior_id in set(zip(tasks[heldout], behaviors[heldout], strict=True)):
            members = train & (tasks == task_id) & (behaviors == behavior_id)
            if not members.any():
                members = train & (tasks == task_id)
            rates[task_id, behavior_id] = outcomes[members if members.any() else train].mean()
        fold_rates = [rates[t, b] for t, b in zip(tasks[heldout], behaviors[heldout], strict=True)]
        baseline[val] = scores.new_tensor(np.repeat(fold_rates, lengths[heldout]))
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite out-of-fold critic predictions")
    metrics = dict(oof_auc=success_auc(scores, targets), oof_brier=(scores - targets).square().mean().item(),
                   baseline_oof_auc=success_auc(baseline, targets),
                   baseline_oof_brier=(baseline - targets).square().mean().item())
    metrics["folds"] = [dict(episodes=int((assignment == f).sum()),
                             starts=len({ep.start for ep, i in zip(episodes, assignment, strict=True) if i == f}))
                        for f in range(folds)]
    return scores.cpu().numpy(), metrics


def advantage_labels(values, episodes):
    advantages, phases, terminal = [], [], []
    offset = 0
    for episode in episodes:
        n = episode.decisions
        v = values[offset:offset + n]
        next_values = np.concatenate((v[LOOKAHEAD:], np.full(min(LOOKAHEAD, n), episode.success)))
        advantages.extend(next_values - v)
        phases.extend(np.minimum(3 * np.arange(n) // n, 2))
        terminal.extend(np.arange(n) + LOOKAHEAD >= n)
        offset += n
    advantages, phases, terminal = map(np.asarray, (advantages, phases, terminal))
    lengths = [ep.decisions for ep in episodes]
    tasks = np.repeat([ep.task for ep in episodes], lengths)
    success = np.repeat([ep.success for ep in episodes], lengths).astype(bool)
    labels = np.zeros(len(values), dtype=bool)
    thresholds = {}
    for task in sorted(set(tasks)):
        mask = tasks == task
        threshold = float(np.quantile(advantages[mask], 0.7))
        thresholds[str(task)] = threshold
        labels[mask] = advantages[mask] > threshold

    def rates(mask):
        count = int(mask.sum())
        return dict(decisions=count, positive_rate=float(labels[mask].mean()) if count else None)

    by_outcome = {name: rates(mask) for name, mask in (("success", success), ("failure", ~success))}
    by_phase = {name: {**rates(phases == i), "success": rates((phases == i) & success),
                       "failure": rates((phases == i) & ~success)}
                for i, name in enumerate(("early", "middle", "late"))}
    return labels, dict(thresholds=thresholds, by_outcome=by_outcome, by_phase=by_phase,
                        terminal_bootstrap=rates(terminal), nonterminal_bootstrap=rates(~terminal), demo_label=1)


def prepare_recap(policy, replay, *, seed, steps, precision):
    """Score the recorded observations once with the frozen v1 prefix."""
    features, budgets = [], []
    max_budget = (max(episode.limit for episode in replay.episodes) + EXECUTE - 1) // EXECUTE
    policy.eval()
    with torch.no_grad(), precision:
        for shard, episode in enumerate(replay.episodes):
            data = replay._load(shard)
            indices = np.arange(episode.decisions)
            for batch in np.array_split(indices, (len(indices) + 31) // 32):
                obs = [replay.observations_at(data, i) for i in batch]
                features.append(policy.features(policy.collate(obs)))
            elapsed = np.cumsum(data["m"]) - data["m"]
            remaining = (episode.limit - elapsed + EXECUTE - 1) // EXECUTE
            budgets.extend(remaining / max_budget)
    values, critic = cross_fit(torch.cat(features), replay.episodes, features[0].new_tensor(budgets),
                               seed=seed, steps=steps)
    replay.labels, labels = advantage_labels(values, replay.episodes)
    return dict(critic=critic, labels=labels)


def label_flip(policy, replay, seed):
    rng = np.random.default_rng(seed)
    samples = replay.sample(64, rng)
    batch = policy.collate([obs for obs, _, _ in samples])
    noise = policy.sample_noise(len(samples), torch.Generator().manual_seed(seed))
    negative = policy.act(dict(batch, label=torch.zeros_like(batch["label"])), noise=noise)[1]
    positive = policy.act(dict(batch, label=torch.ones_like(batch["label"])), noise=noise)[1]
    count = batch["executed_count"].cpu().numpy()
    prefix = np.abs(positive[:, :policy.n_exec] - negative[:, :policy.n_exec])
    difference = prefix[np.arange(policy.n_exec) < count[:, None]]
    return dict(decisions=len(samples), mean_abs_executed_action_delta=float(difference.mean()),
                max_abs_executed_action_delta=float(difference.max()))
