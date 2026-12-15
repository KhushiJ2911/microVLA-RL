"""Index recorded rollouts and demonstration frames for post-training."""
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from core.policies import SDE_FIELDS
from core.rollout import SHARD_IDENTITY_FIELDS, Results
from methods import rft


class RolloutReplay:
    """Index episode NPZs without decompressing their images. Keep a bounded replay cache."""

    cache_limit = 256 * 2**20
    fields = ("images", "state", "tokens", "proposal", "task_id")

    def __init__(self, directories, mode, *, shard_order=None):
        self.shards, self.ends, self.counts = [], [], Counter()
        self.tasks, self.successes, self.weights = [], [], None
        self.cache, self.cache_bytes = OrderedDict(), 0
        seen = set()
        for directory in directories:
            directory = Path(directory).resolve()
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            if (directory / "results.jsonl").exists():
                with Results(directory) as results:
                    paths = [(directory / r["trajectory"], r["success"], r["policy_calls"], r["task_id"])
                             for r in results.rows.values() if r.get("trajectory")]
            else:
                paths = [(p, None, None, None) for p in sorted(directory.rglob("*.npz"))]
            if shard_order is None:
                paths.sort()
            else:
                by_name = {item[0].name: item for item in paths}
                if len(directories) != 1 or len(by_name) != len(paths) or set(by_name) != set(shard_order):
                    raise ValueError("Replay shards differ from the canonical episode order")
                paths = [by_name[name] for name in shard_order]
            for path, success, count, task in paths:
                if path in seen:
                    continue
                seen.add(path)
                if not path.is_file():
                    raise FileNotFoundError(path)
                if success is None:
                    with np.load(path, allow_pickle=False) as data:
                        reward, done, tasks = data["reward"], data["done"], data["task_id"]
                    if not len(done) or not done[-1] or done[:-1].any() or not np.all(tasks == tasks[0]):
                        raise ValueError(f"Expected one complete episode per shard: {path}")
                    success, count, task = bool(reward.any()), len(done), int(tasks[0])
                self.counts.setdefault(task, 0)
                if not rft.keep_online_episode(mode, success):
                    continue
                self.shards.append(path)
                self.ends.append((self.ends[-1] if self.ends else 0) + count)
                self.tasks.append(task)
                self.successes.append(success)
                self.counts[task] += count

    def _load(self, shard):
        if shard not in self.cache:
            with np.load(self.shards[shard], allow_pickle=False) as stored:
                data = {name: stored[name] for name in self.fields if name in stored}
            size = sum(v.nbytes for v in data.values())
            while self.cache and self.cache_bytes + size > self.cache_limit:
                _, (_, removed) = self.cache.popitem(last=False)
                self.cache_bytes -= removed
            self.cache[shard] = data, size
            self.cache_bytes += size
        self.cache.move_to_end(shard)
        return self.cache[shard][0]

    @staticmethod
    def observations(data):
        metadata = ("task_id", "task_text", "proposal", "executed_actions", "m", "reward", "done")
        if "behavior_sha256" in data:
            metadata += ("chunk_seed", *SHARD_IDENTITY_FIELDS, *SDE_FIELDS)
        return {k: v for k, v in data.items() if k not in metadata}

    def sample(self, count, rng):
        indices = rng.integers(self.ends[-1], size=count)
        shards = np.searchsorted(self.ends, indices, side="right")
        samples = []
        for index, shard in zip(indices, shards):
            i = index - (self.ends[shard - 1] if shard else 0)
            data = self._load(shard)
            obs = {k: v[i] for k, v in self.observations(data).items()}
            weight = self.weights[index] if self.weights is not None else 1.
            samples.append((obs, data["proposal"][i].astype(np.float32), weight))
        return samples


def demo_ids(meta):
    for source in (meta, meta.get("settings", {})):
        for key in ("episode_ids", "demo_episode_ids", "train_episode_ids"):
            if source.get(key) is not None:
                return list(map(int, source[key]))
    raise ValueError("Base checkpoint does not list selected demo episodes")


class DemoReplay:
    def __init__(self, path, policy, from_base):
        from train import Batches, tokenize

        self.data = Batches(path, policy.horizon)
        self.policy = policy
        ids = self.data.indices["train"]
        if from_base:
            wanted = demo_ids(policy.meta)
            episodes = self.data.arrays["episode"]
            ids = ids[np.isin(episodes[ids], wanted)]
            if set(wanted) != set(episodes[ids]):
                raise ValueError("Some selected base episodes are absent from the cache's training split")
        self.indices = ids
        self.tokens = tokenize(self.data.meta["identity"]["tasks"], policy.adapter.tok, truncate=True)
        self.counts = dict(Counter(map(int, self.data.arrays["task"][ids])))
        if not len(ids):
            raise ValueError("No demo frames available")

    def sample(self, count, rng, *, execution_prefix=False, conditioned=False, with_identity=False):
        from train import normalize, release_pages

        data = self.data
        idx = rng.choice(self.indices, count)
        future = np.minimum(idx[:, None] + np.arange(data.horizon), data.ends[idx, None])
        images = data.arrays["images"][idx]
        release_pages(data.arrays["images"])
        size = self.policy.model_config.image_size
        if images.shape[-2:] != (size, size):
            images = np.stack([np.stack([np.array(Image.fromarray(im.transpose(1, 2, 0)).resize(
                (size, size), Image.Resampling.BILINEAR)).transpose(2, 0, 1) for im in pair]) for pair in images])
        norm = self.policy.adapter.norm
        states = normalize(torch.from_numpy(data.arrays["state"][idx]), norm["state"]).numpy()
        actions = normalize(torch.from_numpy(data.arrays["actions"][future]), norm["action"]).numpy()
        tokens = self.tokens[data.arrays["task"][idx]]
        samples = [(dict(images=im, state=st, tokens=tok), act, 1.) for im, st, tok, act in
                   zip(images, states, tokens, actions)]
        if execution_prefix:
            counts = np.minimum(self.policy.n_exec, data.ends[idx] - idx + 1)
            for (obs, actions, _), count in zip(samples, counts, strict=True):
                obs["executed_count"] = int(count)
                if conditioned:
                    obs["label"] = 1
        if with_identity:
            for (obs, _, _), i in zip(samples, idx, strict=True):
                obs.update(task_id=int(data.arrays["task"][i]), demo_index=int(i))
        return samples
