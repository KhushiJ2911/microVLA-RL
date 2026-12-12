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
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from core import protocols
from core.policies import SDE_FIELDS, flow_sde_variance, sde_indices
from core.replay import RolloutReplay
from core.rollout import (GROUP_FIELDS, SETTLED_FIELDS, SHARD_IDENTITY_FIELDS, STAGE2_PAIRING_FIELDS,
                          chunk_seed, job_key, rollout_groups, same_shard)
from core.value import ValueHead, success_auc
from methods import progress


POOLS = ("grpo/round-000", "grpo/round-001", "grpo/round-002", "rft/round-001")
POOL_SIZES = (800, 800, 320, 800)
OFFLINE_MODES = ("recap", "matched-rft")
REPLAY_INDEX = "recap-index.json"
EXECUTE = 5
FOLDS = protocols.STAGE_RECAP_CRITIC["critic_folds"]
CRITIC_LR = protocols.STAGE_RECAP_CRITIC["critic_lr"]
CRITIC_BATCH_SIZE = protocols.STAGE_RECAP_CRITIC["critic_batch_size"]
LOOKAHEAD = 3
GATE_DECISIONS = 64
GATE_SEED = 0
FLIP_THRESHOLD = .01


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


def read_stage_pool(directory, base_sha256, seed, pools_lock, *, require_flow_sde=False):
    if base_sha256 != protocols.V1_SHA256:
        raise ValueError("Stage 1 requires the preregistered v1 checkpoint")
    manifest = pools_lock["pools"].get(str(seed))
    if manifest is None or manifest.get("seed") != seed:
        raise ValueError("The Stage 1 pool seed is absent from pools.json")
    episodes, receipt = stage_recording(directory, manifest)
    if require_flow_sde and receipt["sampler"] != "flow-sde":
        raise ValueError("Qualifying Stage 1 training requires a Flow-SDE seed pool")
    return episodes, receipt["sha256"], receipt["shard_sha256"]


def validate_proposal_prefix(proposal, m, decisions, path):
    if (proposal.shape != (decisions, 16, 7) or m.shape != (decisions,) or m.dtype.kind not in "iu"
            or np.any((m < 1) | (m > EXECUTE))):
        raise ValueError(f"Stage 1 shard {path} has an invalid proposal shape or prefix length")
    if proposal.dtype != np.float16:
        raise ValueError(f"Stage 1 shard {path} must use float16 proposals")
    prefix = np.arange(EXECUTE) < m[:, None]
    if not np.isfinite(proposal[:, :EXECUTE][prefix]).all():
        raise ValueError(f"Stage 1 shard {path} has a nonfinite proposal prefix")
    return prefix


def validate_flow_sde_shard(data, job, row, path):
    per_decision = (*RecapReplay.obs_fields, "task_id", "proposal", "executed_actions", "m",
                    "reward", "done", "chunk_seed", *SDE_FIELDS)
    identity = {field: job[field] for field in GROUP_FIELDS}
    identity.update({field: row[field] for field in SHARD_IDENTITY_FIELDS if field not in identity})
    identity.update(sampler="flow-sde", flow_steps=row["steps"],
                    sampler_settings=json.dumps(job["sde"], sort_keys=True))
    missing = set((*per_decision, *identity)) - set(data.files)
    if missing:
        raise ValueError(f"Flow-SDE shard {path} is missing fields: {', '.join(sorted(missing))}")
    for field, expected in identity.items():
        value = data[field]
        if value.ndim != 0 or value.item() != expected:
            raise ValueError(f"Flow-SDE shard {path} has mismatched {field}")

    n = row["policy_calls"]
    arrays = {field: data[field] for field in per_decision}
    for field, values in arrays.items():
        if values.shape[:1] != (n,):
            raise ValueError(f"Flow-SDE shard {path} has the wrong decision count for {field}")
    for field, ndim in zip(RecapReplay.obs_fields, (5, 2, 2), strict=True):
        if arrays[field].ndim != ndim or not all(arrays[field].shape):
            raise ValueError(f"Flow-SDE shard {path} has invalid observations in {field}")
    expected_seeds = np.array([chunk_seed(job, i) for i in range(n)], dtype=np.uint64)
    seeds, tasks = arrays["chunk_seed"], arrays["task_id"]
    if seeds.dtype != np.uint64 or not np.array_equal(seeds, expected_seeds):
        raise ValueError(f"Flow-SDE shard {path} has mismatched chunk seeds")
    if tasks.shape != (n,) or not np.all(tasks == job["task_id"]):
        raise ValueError(f"Flow-SDE shard {path} has mismatched task IDs")

    m, done, reward = (arrays[field] for field in ("m", "done", "reward"))
    prefix = validate_proposal_prefix(arrays["proposal"], m, n, path)
    action_shape = (n, 16, 7)
    if (arrays["executed_actions"].shape != (n, EXECUTE, 7)
            or any(values.shape != (n,) for values in (done, reward)) or not np.all(m[:-1] == EXECUTE)
            or m.sum() != row["episode_length"] or not done[-1] or done[:-1].any()
            or reward[-1] != row["success"] or reward[:-1].any()):
        raise ValueError(f"Flow-SDE shard {path} has invalid recorded actions or outcomes")
    if not np.isfinite(arrays["executed_actions"][prefix]).all():
        raise ValueError(f"Flow-SDE shard {path} has nonfinite executed actions")
    for field in ("x", "y", "mu_old", "s2", "logp_old"):
        values = arrays[field]
        shape = action_shape if field in ("x", "y", "mu_old") else (n,)
        if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Flow-SDE shard {path} has invalid {field}")
    time = arrays["t_index"]
    steps = row["steps"]
    if (time.shape != (n,) or time.dtype.kind not in "iu"
            or not np.isin(time, sde_indices(**job["sde"], steps=steps)).all()):
        raise ValueError(f"Flow-SDE shard {path} has invalid transition times")
    expected_s2 = flow_sde_variance(torch.as_tensor(time, dtype=torch.int64, device="cpu"),
                                   job["sde"]["sigma_scale"], steps).numpy()
    if not np.array_equal(arrays["s2"], expected_s2):
        raise ValueError(f"Flow-SDE shard {path} has incorrect transition variance s2")


def stage_recording(directory, locked, *, collecting=False, worker_signature=None, behavior_sha256=None,
                    expected_sampler=None, expected_producer=None, pairing_out=None):
    """Validate committed episodes against the locked manifest and build or verify their receipt."""
    folder = Path(directory)
    manifest = (folder / "manifest.json").read_bytes()
    if manifest != protocols.manifest_bytes(locked) or protocols.manifest_sha256(locked) != locked["sha256"]:
        raise ValueError("Stage 1 manifest seed, sha256 or job list disagrees with its lock")
    config = json.loads((folder / "collection.json").read_bytes())
    sampler, spec = config["sampler"], config["policy_spec"]
    stage2 = locked.get("stage") == 2 and behavior_sha256 is not None
    if config["lock_sha256"] != locked["sha256"] or not spec.startswith(
            ("tiny:", "stage2-euler:") if stage2 else "tiny:"):
        raise ValueError("Stage 1 collection config disagrees with its lock")
    grouped = locked["protocol"] in (protocols.STAGE2_GROUPED if stage2 else ("stage1-pool-v1",))
    behavior = behavior_sha256 if stage2 else protocols.V1_SHA256
    shaped = protocols.stage_records_progress(locked["protocol"], expected_producer)
    progress_digest = progress.version_sha256()
    # A9. Reconstruct the exact collection flags from the requested producer.
    if stage2:
        from core import stage2_protocol as s
        from core.stage2_evidence import settled_evidence

        if not expected_producer or config.get("producer") != expected_producer:
            raise ValueError("Stage 2 collection differs from the requested producer")
        if locked["protocol"] in protocols.STAGE2_ROUND1.values() and (
                expected_producer != "v1" or behavior != protocols.V1_SHA256):
            raise ValueError("Stage 2 round one requires the pinned v1 producer")
        if shaped and (progress_digest != s.PROGRESS_SHA256 or not spec.startswith("tiny:")):
            raise ValueError("PPO-dense requires the pinned progress implementation and TinyVLA")
    if stage2 and sampler != (expected_sampler or ("flow-sde" if grouped else "euler")):
        raise ValueError("Stage 2 recording requires its locked sampler")
    if not grouped and sampler != "euler":
        raise ValueError("Practice gate decisions require Euler rollouts")
    jobs = protocols.stage_collection_jobs(locked, sampler, producer=expected_producer)
    expected = {job_key(spec, job): job for job in jobs}
    results = (folder / "results.jsonl").read_bytes()
    if not results.endswith(b"\n"):
        raise ValueError(f"Incomplete results commit in {folder}")
    rows = {}
    for line in results.splitlines():
        row = json.loads(line)
        key = job_key(row["policy_spec"], row)
        job = expected.get(key)
        steps, limit, decisions = row["episode_length"], row["max_episode_steps"], row["policy_calls"]
        if row["checkpoint_sha256"] != behavior or row.get("behavior_sha256") != behavior:
            raise ValueError(f"Unexpected behavior checkpoint in {folder}" if stage2 else
                             f"Expected the preregistered v1 behavior checkpoint in {folder}")
        if stage2 and row.get("mounted_checkpoint_sha256") != behavior:
            raise ValueError(f"Stage 2 worker-loaded checkpoint differs from the admitted behavior in {folder}")
        if stage2 and (not config.get("worker_source_sha256")
                       or row.get("worker_source_sha256") != config["worker_source_sha256"]):
            raise ValueError(f"Stage 2 collection worker source disagrees with preflight in {folder}")
        if stage2 and spec.startswith("stage2-euler:") and row.get("policy") != config.get("producer"):
            raise ValueError(f"Stage 2 Euler worker policy differs from the recorded producer in {folder}")
        if stage2 and shaped and row.get("policy") != "tiny":
            raise ValueError(f"PPO-dense requires the TinyVLA producer in {folder}")
        if row.get("device") != "cpu":
            raise ValueError(f"Stage 1 collection requires a recorded CPU device in {folder}")
        if job and job.get("_progress") and row.get("progress_sha256") != progress_digest:
            raise ValueError(f"Different or missing progress implementation in {folder}")
        worker = row.get("modal_worker")
        if worker_signature is None:
            worker_signature = worker
        if (not isinstance(worker, dict) or worker.get("gpu", "unverified") is not None
                or worker.get("mujoco_gl") not in ("egl", "osmesa") or row.get("mujoco_gl") != worker["mujoco_gl"]
                or worker != worker_signature):
            raise ValueError(f"Stage 1 collection has a different or unverified CPU worker configuration in {folder}")
        if (job is None or any(job.get(field) != row.get(field) for field in GROUP_FIELDS)
                or row.get("sampler") != sampler or row["n_action_steps"] != EXECUTE or row["steps"] != 10
                or not all(row.get(field) for field in SETTLED_FIELDS) or type(row["success"]) is not bool
                or not 0 < steps <= limit == job["max_steps"] or decisions != (steps + EXECUTE - 1) // EXECUTE):
            raise ValueError(f"Stage 1 rollout metadata disagrees with the locked jobs in {folder}")
        if stage2 and grouped and key in rows:
            raise ValueError(f"Duplicate Stage 2 training episode in {folder}")
        if stage2:
            settled_evidence(row)
        if stage2 and grouped:
            noise = row.get("noise_sha256", [])
            if (not isinstance(noise, list) or not noise or len(noise) != decisions or any(
                    not isinstance(value, str) or len(value) != 64 for value in noise)):
                raise ValueError(f"Missing Stage 2 training decision noise fingerprints in {folder}")
        # Stage 1 can append a new commit when a partially written group is replayed.
        rows[key] = row
    if rows.keys() != expected.keys():
        raise ValueError(f"Incomplete Stage 1 rollouts in {folder}")
    fields = STAGE2_PAIRING_FIELDS if stage2 else SETTLED_FIELDS
    if grouped:
        for group in rollout_groups(jobs):
            members = [rows[job_key(spec, job)] for job in group]
            if not same_shard(members) or any(row[field] != members[0][field]
                                              for row in members[1:] for field in fields):
                raise ValueError(f"Stage 1 replicas disagree on the settled reset for {group[0]['group_id']}")

    episodes, digests, failure_videos, edits = [], {}, [], {}
    per_task = {str(task): dict(episodes=0, successes=0) for task in protocols.TASKS}
    for key, job in expected.items():
        row = rows[key]
        shard = Path(row["trajectory"])
        if shard != Path("shards") / shard.name or shard.suffix != ".npz" or shard.name in digests:
            raise ValueError(f"Invalid or duplicate shard path in {folder}: {shard}")
        with (folder / shard).open("rb") as file:
            if grouped:
                with np.load(file, allow_pickle=False) as data:
                    if sampler == "flow-sde":
                        validate_flow_sde_shard(data, job, row, folder / shard)
                    else:
                        validate_proposal_prefix(data["proposal"], data["m"], row["policy_calls"], folder / shard)
                        if stage2:
                            from core.stage2_euler_data import validate_shard

                            edit_stream = validate_shard(data, job, row, config["producer"])
                            if edit_stream is not None:
                                edits[key] = edit_stream
                    if pairing_out is not None:
                        pairing_out.append(dict(task=row["task_id"], reset=row["reset_seed"], replica=row["replica_id"],
                                                group=row["group_id"], noise_seed=row["noise_seed"],
                                                chunks=data["chunk_seed"].tolist(),
                                                **{field: row[field] for field in fields}))
                    if stage2:
                        if data["done"].dtype != np.bool_ or not np.isin(data["reward"], (0, 1)).all():
                            raise ValueError("Stage 2 requires Boolean terminals and binary rewards")
                    if job.get("_progress"):
                        progress.validate_inputs(data, row["policy_calls"])
                    if job.get("_failure_video") and not row["success"]:
                        video = Path(row["video"])
                        if video != Path("videos") / video.name or video.suffix != ".mp4":
                            raise ValueError(f"Invalid pilot failure video path in {folder}: {video}")
                        with (folder / video).open("rb") as clip:
                            digest = file_digest(clip, "sha256").hexdigest()
                        if row.get("video_sha256") != digest:
                            raise ValueError(f"Pilot failure video hash disagrees for {video}")
                        values = progress.from_recording(data)
                        failure_videos.append(dict(task_id=row["task_id"], start=row["init"][1],
                                                   replica_id=row["replica_id"], video=str(video), sha256=digest,
                                                   peak_phi=float(values.max()), decision=int(values.argmax())))
                file.seek(0)
            digests[shard.name] = file_digest(file, "sha256").hexdigest()
        task = row["task_id"]
        per_task[str(task)]["episodes"] += 1
        per_task[str(task)]["successes"] += row["success"]
        episodes.append(Episode(str(folder / shard), task, row["init"][1], behavior, row["success"],
                                row["policy_calls"], row["episode_length"], row["max_episode_steps"]))
    audit = {}
    if grouped and not stage2 and locked["seed"] == protocols.STAGE_SEEDS[0]:
        ranked = sorted(failure_videos, key=lambda row: (-row["peak_phi"], row["task_id"], row["start"], row["replica_id"]))
        audit.update(failure_videos=len(ranked), top_phi_failures=ranked[:10])
    provenance = (dict(stage=2, behavior_sha256=behavior, worker=worker_signature,
                       modal_cost=sum(row.get("modal_cost", 0.) for row in rows.values())) if stage2
                  else dict(base_sha256=protocols.V1_SHA256, progress_sha256=progress_digest))
    if stage2 and grouped:
        if shaped:
            provenance["progress_sha256"] = progress_digest
        provenance["pairing"] = sorted([
            dict(task=job["task_id"], reset=job["reset_seed"], replica=job["replica_id"],
                 noise_seed=job["noise_seed"], first_chunk_seed=chunk_seed(job, 0),
                 noise_sha256=rows[key]["noise_sha256"],
                 **({"edit_noise_sha256": edits[key]} if key in edits else {}),
                 **{field: rows[key][field] for field in STAGE2_PAIRING_FIELDS})
            for key, job in expected.items()
        ], key=lambda row: (row["task"], row["reset"], row["replica"]))
    receipt = protocols.seal_manifest(**config, **provenance, **audit,
                                      results_sha256=sha256(results).hexdigest(), shard_sha256=digests,
                                      per_task=per_task, episodes=len(episodes))
    if not collecting and json.loads((folder / "collection-manifest.json").read_bytes()) != receipt:
        raise ValueError(f"Stage 1 shard or results hashes disagree with the collection receipt in {folder}")
    return episodes, receipt


def pack_gate_decisions(episodes, path, *, key_path=None):
    fields = (*RecapReplay.obs_fields, "m")
    offsets = np.cumsum([0, *(episode.decisions for episode in episodes)])
    if offsets[-1] < GATE_DECISIONS:
        raise ValueError(f"Gate input needs at least {GATE_DECISIONS} distinct recorded decisions")
    rng = np.random.default_rng(GATE_SEED)
    indices = np.sort(rng.choice(offsets[-1], GATE_DECISIONS, replace=False))
    shards = np.searchsorted(offsets[1:], indices, side="right")
    observations = {field: [] for field in fields}
    keys = []
    for shard in np.unique(shards):
        decisions = indices[shards == shard] - offsets[shard]
        episode = episodes[shard]
        with np.load(episode.shard, allow_pickle=False) as data:
            for field in fields:
                if len(data[field]) != episode.decisions:
                    raise ValueError(f"Invalid gate episode: {episode.shard}")
                observations[field].append(data[field][decisions])
            if key_path is not None:
                from core.rollout import edit_seed

                keys.extend(dict(task=episode.task, reset=episode.reset, decision=int(i),
                                 chunk_seed=int(data["chunk_seed"][i]), edit_seed=edit_seed(int(data["chunk_seed"][i])))
                            for i in decisions)
    arrays = {field: np.concatenate(values) for field, values in observations.items()}
    if not np.all((arrays["m"] >= 1) & (arrays["m"] <= EXECUTE)):
        raise ValueError("Invalid executed-action counts in gate decisions")
    np.savez_compressed(path, **arrays)
    if key_path is not None:
        protocols.write_manifest(key_path, protocols.seal_manifest(decisions=keys))


class RecapReplay(RolloutReplay):
    """Uniform task, then uniform episode in task, then uniform decision in episode."""

    fields = ("images", "state", "tokens", "proposal", "task_id", "m", "executed_actions",
              "done", "reward", "reset_seed", "behavior_sha256", *progress.FIELDS)
    obs_fields = ("images", "state", "tokens")

    def __init__(self, directory, *, successes_only=False):
        directory = Path(directory)
        index = json.loads((directory / REPLAY_INDEX).read_text())
        self.fingerprint = index["pool_sha256"]
        self.stage_pool = index.get("stage_pool", False)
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
                    or ((not self.stage_pool or "behavior_sha256" in data)
                        and data["behavior_sha256"].item() != episode.behavior)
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


def time_potential_table(episodes, traces, training):
    """Estimate one mean and sample count per task and elapsed decision."""
    totals, counts = {}, {}
    for episode, values, keep in zip(episodes, traces, training, strict=True):
        if not keep:
            continue
        task, n = episode.task, len(values)
        total = totals.get(task, np.zeros(0))
        count = counts.get(task, np.zeros(0, dtype=int))
        if n > len(count):
            total = np.pad(total, (0, n - len(total)))
            count = np.pad(count, (0, n - len(count)))
        total[:n] += values
        count[:n] += 1
        totals[task], counts[task] = total, count
    means = {task: np.minimum(totals[task] / count, progress.MAX_PHI) for task, count in counts.items()}
    return means, counts


def time_potential_values(episodes, table):
    return [table[ep.task][np.minimum(np.arange(ep.decisions), len(table[ep.task]) - 1)] for ep in episodes]


def potential_distribution(traces):
    def histogram(values, lower, upper):
        edges = np.linspace(lower, upper, 8 if lower == 0 else 15)
        counts, _ = np.histogram(values, edges)
        return dict(edges=edges.tolist(), counts=counts.tolist(), mean=float(values.mean()))

    terminal = -np.array([values[-1] for values in traces])
    increments = np.concatenate([np.diff(values, append=0.) for values in traces])
    return dict(values=histogram(np.concatenate(traces), 0, progress.MAX_PHI),
                start_values=histogram(np.array([values[0] for values in traces]), 0, progress.MAX_PHI),
                increments=histogram(increments, -progress.MAX_PHI, progress.MAX_PHI),
                terminal_jumps=histogram(terminal, -progress.MAX_PHI, progress.MAX_PHI),
                mean_abs_increment=float(np.abs(increments).mean()))


def soft_targets(success, phi):
    return (success - phi + progress.MAX_PHI) / (1 + progress.MAX_PHI)


def decode_values(q, phi):
    return (1 + progress.MAX_PHI) * q - progress.MAX_PHI + phi


def cross_fit(features, episodes, budget, *, seed, steps, folds=FOLDS, variant=None, phi=None, telemetry=None):
    if variant is not None and variant not in protocols.RECAP_VARIANTS:
        raise ValueError(f"Unknown RECAP variant {variant}")
    if variant in protocols.RECAP_VARIANTS[1:] and phi is None:
        raise ValueError(f"{variant} requires the recorded progress traces")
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
    binary = torch.as_tensor(np.repeat(outcomes, lengths), device=device)
    scores, baseline = torch.empty_like(binary), torch.empty_like(binary)
    zero = torch.zeros_like(binary)
    dense = binary.new_tensor(np.concatenate(phi)) if variant == "recap-dense" else None
    fold_tables, time_potential_oof = [], [None] * len(episodes)
    for fold in range(folds):
        train, heldout = assignment != fold, assignment == fold
        val = torch.as_tensor(decision_fold == fold, device=device)
        train_indices = (~val).nonzero().flatten()
        shaping = zero
        if variant == "recap-dense":
            shaping = dense
        elif variant == "recap-time-potential":
            table, bin_counts = time_potential_table(episodes, phi, train)
            traces = time_potential_values(episodes, table)
            shaping = torch.as_tensor(np.concatenate(traces), device=device, dtype=binary.dtype)
            for i in np.flatnonzero(heldout):
                time_potential_oof[i] = traces[i]
            fold_tables.append(dict(fold=fold, tasks={str(task): dict(means=table[task].tolist(), counts=count.tolist())
                                                      for task, count in sorted(bin_counts.items())}))
        targets = soft_targets(binary, shaping) if variant is not None else binary
        counts = Counter(tasks[train])
        weights = np.repeat([1 / (counts[t] * n) if keep else 0 for t, n, keep in
                             zip(tasks, lengths, train, strict=True)], lengths)
        generator = torch.Generator(device=device).manual_seed(seed + fold)
        sampling = torch.as_tensor(weights, device=device)[train_indices]
        minibatches = train_indices[torch.multinomial(sampling, steps * CRITIC_BATCH_SIZE, replacement=True,
                                                     generator=generator)].reshape(steps, CRITIC_BATCH_SIZE)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + fold)
            head = ValueHead(features.shape[1], context.shape[1]).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=CRITIC_LR)
        train_losses = []
        for idx in minibatches:
            loss = F.binary_cross_entropy_with_logits(head(features[idx], context[idx]), targets[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if telemetry is not None:
                train_losses.append(loss.detach())
        with torch.no_grad():
            logits = head(features[val], context[val])
            heldout_loss = F.binary_cross_entropy_with_logits(logits, targets[val]).item() if variant is not None else None
            q = logits.sigmoid()
            scores[val] = decode_values(q, shaping[val]) if variant is not None else q
        if train_losses:
            # Transfer the training curve together after the fold finishes.
            for step, train_loss in enumerate(torch.stack(train_losses).tolist(), 1):
                event = {f"critic/fold_{fold}/step": step, f"critic/fold_{fold}/train_loss": train_loss}
                if step == steps and heldout_loss is not None:
                    event[f"critic/fold_{fold}/heldout_loss"] = heldout_loss
                telemetry.capture(lambda: event)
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
    metrics = dict(oof_auc=success_auc(scores, binary), oof_brier=(scores - binary).square().mean().item(),
                   baseline_oof_auc=success_auc(baseline, binary),
                   baseline_oof_brier=(baseline - binary).square().mean().item())
    if phi is not None:
        metrics["phi"] = potential_distribution(phi)
    elif variant == "recap":
        metrics["phi"] = potential_distribution([np.zeros(n) for n in lengths])
    if fold_tables:
        metrics["phi_time_potential"] = dict(**potential_distribution(time_potential_oof), fold_bins=fold_tables)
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


def prepare_recap(policy, replay, *, seed, steps, precision, variant=None, telemetry=None):
    """Score the recorded observations once with the frozen v1 prefix."""
    features, budgets = [], []
    phi = [] if variant in ("recap-dense", "recap-time-potential") else None
    max_budget = (max(episode.limit for episode in replay.episodes) + EXECUTE - 1) // EXECUTE
    policy.eval()
    with torch.no_grad(), precision:
        for shard, episode in enumerate(replay.episodes):
            data = replay._load(shard)
            if phi is not None:
                progress.validate_inputs(data, episode.decisions)
                phi.append(progress.from_recording(data))
            indices = np.arange(episode.decisions)
            for batch in np.array_split(indices, (len(indices) + 31) // 32):
                obs = [replay.observations_at(data, i) for i in batch]
                features.append(policy.features(policy.collate(obs)))
            elapsed = np.cumsum(data["m"]) - data["m"]
            remaining = (episode.limit - elapsed + EXECUTE - 1) // EXECUTE
            budgets.extend(remaining / max_budget)
    values, critic = cross_fit(torch.cat(features), replay.episodes, features[0].new_tensor(budgets),
                               seed=seed, steps=steps, variant=variant, phi=phi,
                               **({"telemetry": telemetry} if telemetry is not None else {}))
    replay.labels, labels = advantage_labels(values, replay.episodes)
    if telemetry is not None:
        def task_rates():
            tasks = np.repeat([ep.task for ep in replay.episodes], [ep.decisions for ep in replay.episodes])
            return {f"recap/task_{task}/positive_rate": float(replay.labels[tasks == int(task)].mean())
                    for task in labels["thresholds"]}

        telemetry.capture(task_rates)
    return dict(critic=critic, labels=labels)


def label_flip(policy, replay, seed):
    rng = np.random.default_rng(seed)
    samples = replay.sample(64, rng)
    batch = policy.collate([obs for obs, _, _ in samples])
    noise = policy.sample_noise(len(samples), torch.Generator().manual_seed(seed))
    negative = policy.act(dict(batch, label=torch.zeros_like(batch["label"])), noise=noise)[0]
    positive = policy.act(dict(batch, label=torch.ones_like(batch["label"])), noise=noise)[0]
    count = batch["executed_count"].cpu().numpy()
    prefix = (positive[:, :policy.n_exec] - negative[:, :policy.n_exec]).float().abs().cpu().numpy()
    difference = prefix[np.arange(policy.n_exec) < count[:, None]]
    return dict(decisions=len(samples), mean_abs_executed_action_delta=float(difference.mean()),
                max_abs_executed_action_delta=float(difference.max()))


class ActionGates:
    """CPU Euler checks of normalized proposals and executable commands on fixed inputs."""

    def __init__(self, path, base, initialized):
        with np.load(path, allow_pickle=False) as data:
            self.batch = {field: torch.from_numpy(data[field]) for field in RecapReplay.obs_fields}
            self.executed = torch.arange(base.n_exec) < torch.from_numpy(data["m"])[:, None]
        self.noise = base.sample_noise(GATE_DECISIONS, torch.Generator().manual_seed(GATE_SEED))
        self.reference, commands = self.actions(base)
        initial, initial_commands = self.actions(initialized)
        self.zero_update = (all(torch.isfinite(value).all() for value in (self.reference, commands))
                            and torch.equal(self.reference.view(torch.uint8), initial.view(torch.uint8))
                            and torch.equal(commands.view(torch.uint8), initial_commands.view(torch.uint8)))

    def actions(self, policy, label=None):
        proposals, commands = [], []
        for start in range(0, len(self.noise), 8):
            rows = slice(start, start + 8)
            noise = self.noise[rows]
            batch = {key: value[rows] for key, value in self.batch.items()}
            if label is not None:
                batch["label"] = torch.full((len(noise),), label, dtype=torch.long)
            proposal, action = policy.act(batch, noise=noise)
            proposals.append(proposal[:, :policy.n_exec])
            commands.append(torch.from_numpy(action[:, :policy.n_exec]))
        return torch.cat(proposals)[self.executed], torch.cat(commands)[self.executed]

    def measure(self, policy, *, conditioned, require_finite_commands=False):
        from methods.recap_policy import BAD, NULL

        def delta(left, right):
            value = (left - right).abs().mean().item()
            return value if math.isfinite(value) else None

        def checked_actions(label=None):
            proposals, commands = self.actions(policy, label)
            if require_finite_commands and not torch.isfinite(commands).all():
                raise ValueError("Nonfinite Stage 2 RECAP-dense executable actions")
            return proposals

        deployed = checked_actions()
        metrics = dict(decisions=GATE_DECISIONS, noise_seed=GATE_SEED, zero_update_bit_identical=self.zero_update,
                       mean_abs_action_delta_vs_v1=delta(deployed, self.reference))
        if conditioned:
            bad = checked_actions(BAD)
            null = checked_actions(NULL)
            flip = delta(deployed, bad)
            metrics.update(mean_abs_good_bad_action_delta=flip, label_flip_passed=flip is not None and flip >= FLIP_THRESHOLD,
                           mean_abs_good_null_action_delta=delta(deployed, null))
        return metrics
