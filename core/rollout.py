"""Collect LIBERO episodes and store one compressed NumPy shard per recorded episode."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext, suppress
import fcntl
import gc
import hashlib
import io
import itertools
import json
import multiprocessing
from multiprocessing.util import Finalize
import os
from pathlib import Path
import tempfile
import time
import traceback
from uuid import uuid4

import numpy as np
import torch

from core import envs
from core.policies import (DSRLPolicy, RECAP_SPECS, TINY_SPECS, TinyVLA, checkpoint_digest, dsrl_digest, dsrl_paths,
                           load_policy, tiny_policy_spec, tiny_spec_parts)

GROUP_FIELDS = ("group_id", "reset_seed", "replica_id")
SETTLED_FIELDS = ("settled_pose_sha256", "settled_obs_sha256")
STAGE2_PAIRING_FIELDS = (*SETTLED_FIELDS, "settled_obs_components", "host_cpu")
SHARD_IDENTITY_FIELDS = (*GROUP_FIELDS, *SETTLED_FIELDS, "behavior_sha256")
FIRST_FRAME_FIELD = "first_frame_sha256"


def verify_reset(job):
    return "group_id" in job or job.get("verify_reset", False)


def host_cpu(*, include_flags=False):
    try:
        first_cpu = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
    except OSError:
        first_cpu = ""
    fields = dict(tuple(part.strip() for part in line.split(":", 1))
                  for line in first_cpu.splitlines() if ":" in line)
    flags = fields.get("flags", fields.get("Features"))
    names = sorted(flags.split()) if flags else []
    result = dict(model_name=fields.get("model name"),
                  flags_sha256=hashlib.sha256(" ".join(names).encode()).hexdigest() if names else None)
    if include_flags:
        result["flags"] = names
    return result


def shard_metadata():
    return dict(shard_id=uuid4().hex, host_cpu=host_cpu())


def same_shard(rows):
    first = rows[0]
    return bool(first.get("shard_id") and first.get("host_cpu")
                and all((row.get("shard_id"), row.get("host_cpu")) == (first["shard_id"], first["host_cpu"])
                        for row in rows))


def rollout_groups(jobs):
    """Require complete, contiguous four-replica groups in manifest order."""
    seen = set()
    groups = []
    for group, members in itertools.groupby(jobs, key=lambda job: job.get("group_id")):
        members = list(members)
        if group is None or group in seen or len(members) != 4 or {j.get("replica_id") for j in members} != set(range(4)):
            raise ValueError(f"Expected four contiguous replicas of rollout group {group}")
        seen.add(group)
        groups.append(members)
    return groups


def chunk_seed(job, chunk):
    suite, task, (kind, init) = job["suite"], job["task_id"], job["init"]
    seed = job["noise_seed"]
    if kind == "bench" and seed == 0:
        return envs.bench.seed(suite, task, init, chunk)
    key = f"{suite}:{task}:{kind}:{init}:{seed}:{chunk}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def edit_seed(base_seed):
    key = f"stage2-edit-v1:{base_seed}:gaussian-edit:0"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def edit_draw(seed):
    return torch.randn(1, 35, generator=torch.Generator().manual_seed(seed))


def score_success_hold(env, action, cameras, frames, progress):
    trace = envs.success_hold(env, action, cameras=cameras, frames=frames)
    return trace, progress.strict_success(trace[-1]) if progress is not None else False


class _Episode:
    """Simulator state for one episode, shared by the local and subprocess paths."""

    def __init__(self, env, job, n_exec, render_on_demand):
        self.env = env
        self.limit = min(env.call("_max_episode_steps")[0], job.get("max_steps", float("inf")))
        if self.limit < 1:
            raise ValueError("Episode limit must be positive")
        self.n_exec = n_exec
        self.stage_eval = job.get("_stage_eval", False)
        self.audit_render = self.stage_eval or job.get("_failure_video", False)
        self.strict = job.get("_strict_success", False)
        self.elapsed = 0
        self.success_trace = []
        self.frames = job.get("_frames")
        self.cameras = envs.OnDemandCameras(env) if render_on_demand else None
        self.obs = envs.reset(env, job["init"], self.cameras)
        self.progress = envs.progress_reader(env) if job.get("_progress") or self.strict else None
        self.record_progress = job.get("_progress", False)
        self.strict_success = False
        self.pose_hash = envs.settled_pose_hash(env) if verify_reset(job) else None
        self.text = envs.task_text(env)
        self._capture_frame()

    def _capture_frame(self):
        if self.frames is not None:
            frame = envs.audit_frame(self.env) if self.audit_render else self.env.render()[0].copy()
            self.frames.append(frame)

    def execute(self, actions, advance=None):
        env = self.env
        on_demand = self.cameras is not None and (self.frames is None or self.audit_render)
        for m, action in enumerate(actions, 1):
            candidate = m == self.n_exec and self.elapsed + 1 < self.limit
            if on_demand:
                with self.cameras.stepping(candidate):
                    obs, _, terminated, truncated, info = env.step(action[None])
            else:
                obs, _, terminated, truncated, info = env.step(action[None])
            self.elapsed += 1
            result = info.get("final_info", info)
            if not isinstance(result, dict):
                result = result[0] or {}
            success = bool(np.asarray(result.get("is_success", False)).item())
            done = success or bool(terminated[0] or truncated[0]) or self.elapsed >= self.limit
            self._capture_frame()
            if done:
                if success and self.stage_eval:
                    self.success_trace, self.strict_success = score_success_hold(
                        env, action, self.cameras, self.frames, self.progress if self.strict else None)
                return None, m, success, done
            if m < self.n_exec and advance is not None:
                advance(obs, self.text)
        if on_demand:
            self.cameras.finish(obs)
        return obs, m, success, done


class _Trace:
    """Policy-side episode bookkeeping and the existing row/shard format."""

    def __init__(self, job, record):
        self.start = time.perf_counter()
        self.job = job
        self.record = record
        self.decisions = []
        self.latencies = []
        self.elapsed = 0
        self.noise_digests = [] if job.get("_fingerprint") or job.get("_verify_noise") else None
        self.trajectory_digest = hashlib.sha256() if job.get("_fingerprint") else None
        self.actions_digest = hashlib.sha256() if job.get("_stage_eval") else None
        self.action_abs_sum = 0.
        self.action_values = 0
        self.gripper_flips = 0
        self.last_gripper = None
        self.edit_noise_digests = []
        self.edit_winners = []

    def accept(self, prepared, proposal, actions, result, transition=None):
        self.obs, m, self.success, done = result
        self.elapsed += m
        if self.actions_digest is not None:
            executed = actions[:m]
            self.actions_digest.update(executed.tobytes())
            self.action_abs_sum += float(np.abs(executed).sum(dtype=np.float64))
            self.action_values += executed.size
            gripper = np.sign(executed[:, -1])
            self.gripper_flips += int(np.count_nonzero(gripper[1:] * gripper[:-1] < 0))
            if self.last_gripper is not None:
                self.gripper_flips += int(self.last_gripper * gripper[0] < 0)
            self.last_gripper = gripper[-1]
        if self.trajectory_digest is not None:
            for key in sorted(prepared):
                self.trajectory_digest.update(np.asarray(prepared[key]).tobytes())
            self.trajectory_digest.update(proposal.contiguous().view(torch.uint8).numpy().tobytes())
            self.trajectory_digest.update(actions[:m].tobytes())
            self.trajectory_digest.update(np.asarray((m, self.success, done), dtype=np.int64).tobytes())
        if self.record:
            if transition is not None and "features" in transition and not self.job.get("record_images"):
                prepared = {}
            executed = np.zeros_like(actions) if self.job.get("_stage2_euler") else np.zeros_like(actions, dtype=np.float32)
            executed[:m] = actions[:m]
            self.decisions.append({**prepared, "task_id": self.job["task_id"], "task_text": self.text,
                                   "proposal": proposal.to(torch.float16).numpy(),
                                   "executed_actions": executed, "m": m, "reward": int(self.success), "done": done,
                                   **(transition or {})})
            if self.job.get("_stage2_euler"):
                index = len(self.decisions) - 1
                self.decisions[-1].update(
                    selected_prefix=proposal[:5].float().numpy(), decision_index=index,
                    successor_index=-1 if done else index + 1,
                    successor_seed=np.uint64(0 if done else chunk_seed(self.job, index + 1)),
                    terminal_kind=("continue" if not done else "success" if self.success else
                                   "timeout" if self.elapsed >= self.limit else "failure"))
        return done

    def finish(self, policy, success_trace=(), strict_success=False):
        job = self.job
        kind, index = job["init"]
        row = dict(suite=job["suite"], task_id=job["task_id"], task_text=self.text, init=[kind, index],
                   init_index=index if kind == "bench" else None, noise_seed=job["noise_seed"],
                   env_seed=envs.ENV_SEED if kind == "bench" else index, success=self.success,
                   episode_length=self.elapsed, policy_calls=len(self.latencies),
                   mean_policy_latency_s=float(np.mean(self.latencies)),
                   wall_time_s=time.perf_counter() - self.start, policy=policy.name,
                   checkpoint_sha256=policy.checkpoint_sha256, steps=getattr(policy, "flow_steps", None),
                   max_episode_steps=self.limit, chunk_size=policy.horizon, n_action_steps=policy.n_exec,
                   checkpoint_n_action_steps=getattr(policy, "checkpoint_n_action_steps", policy.n_exec),
                   device=str(getattr(policy, "device", "unknown")), mujoco_gl=os.environ.get("MUJOCO_GL"))
        if hasattr(policy, "mounted_checkpoint_sha256"):
            row["mounted_checkpoint_sha256"] = policy.mounted_checkpoint_sha256
        if "replicate" in job:
            row["replicate"] = job["replicate"]
        if self.noise_digests is not None:
            row["noise_sha256"] = self.noise_digests
        if self.trajectory_digest is not None:
            row["trajectory_sha256"] = self.trajectory_digest.hexdigest()
        if job.get("_stage_eval"):
            row.update(arm=job["_arm"], method=job.get("_method", job["_arm"]), start=index,
                       actions_sha256=self.actions_digest.hexdigest(),
                       persistent_success=bool(success_trace and success_trace[-1]),
                       success_trace=list(success_trace), mean_abs_action=self.action_abs_sum / self.action_values,
                       gripper_flips=self.gripper_flips, **{FIRST_FRAME_FIELD: self.first_frame_hash})
        if job.get("_deployment_metrics"):
            count = len(self.latencies)
            expo = policy.name in ("expo", "expo-ft")
            row["deployment"] = dict(prefix_passes=count, expert_calls=count * policy.flow_steps,
                                     noise_head_calls=count if policy.name == "dsrl" else 0,
                                     editor_calls=count if expo else 0, q_scores=4 * count if expo else 0,
                                     edit_wins=sum(self.edit_winners), edit_winners=self.edit_winners,
                                     edit_noise_sha256=self.edit_noise_digests,
                                     decision_latency_s=self.latencies,
                                     p50_decision_s=float(np.percentile(self.latencies, 50)),
                                     p95_decision_s=float(np.percentile(self.latencies, 95)))
        if job.get("_strict_success"):
            row["strict_success"] = strict_success
        if job.get("_stage_record"):
            row["sampler"] = "flow-sde" if job.get("sde") is not None else "euler"
            row["behavior_sha256"] = policy.checkpoint_sha256
        if hasattr(policy, "bundle_components"):
            row["bundle_components"] = policy.bundle_components
        if job.get("_progress"):
            from methods.progress import version_sha256

            row["progress_sha256"] = version_sha256()
        data = {k: np.stack([d[k] for d in self.decisions]) for k in self.decisions[0]} if self.decisions else None
        if job.get("sde") is not None:
            row["sde"] = job["sde"]
        if policy.name == "dsrl" and data is not None:
            row["record_images"] = "images" in data
        if data is not None and (job.get("sde") is not None or policy.name == "dsrl" or job.get("_stage_record")):
            data["behavior_sha256"] = np.asarray(policy.checkpoint_sha256)
        if "group_id" in job:
            row.update({key: job[key] for key in GROUP_FIELDS})
        if verify_reset(job):
            row.update(settled_pose_sha256=self.pose_hash, settled_obs_sha256=self.settled_obs_hash,
                       settled_obs_components=self.settled_obs_components)
        if data is not None:
            data.update({key: np.asarray(row[key]) for key in (*GROUP_FIELDS, *SETTLED_FIELDS) if key in row})
            if job.get("_stage_record"):
                data.update(sampler=np.asarray(row["sampler"]), flow_steps=np.asarray(row["steps"]),
                            sampler_settings=np.asarray(json.dumps(job.get("sde"), sort_keys=True)),
                            reset_seed=np.asarray(index))
        return row, data


def _decide(policy, traces):
    from methods.stage2_euler_policy import EulerPolicy

    if not 1 <= policy.n_exec <= policy.horizon:
        raise ValueError("Policy execution horizon must be positive and no larger than its chunk")
    prepared = []
    for trace in traces:
        checking = verify_reset(trace.job) and not trace.latencies
        if checking:
            # Snapshot raw inputs before a policy can preprocess them in place.
            trace.settled_obs_components = {key: _observation_hash({key: value})
                                            for key, value in trace.obs.items()}
        raw = checking and trace.job.get("_eval")
        if raw:
            # Evaluation can compare policies with different observation preprocessing.
            trace.settled_obs_hash = _observation_hash(trace.obs)
            if trace.job.get("_stage_eval"):
                cameras = trace.obs.get("pixels", {key: value for key, value in trace.obs.items()
                                                   if key.startswith("observation.images.")})
                if not cameras:
                    raise ValueError("Stage evaluation requires first-frame camera images")
                trace.first_frame_hash = _observation_hash(cameras)
        obs = policy.observe(trace.obs, trace.text)
        prepared.append(obs)
        if checking and not raw:
            trace.settled_obs_hash = _observation_hash(obs)
    batch = policy.collate(prepared)
    generators = [torch.Generator(device="cpu").manual_seed(chunk_seed(trace.job, len(trace.latencies)))
                  for trace in traces]
    dsrl = isinstance(policy, DSRLPolicy)
    euler = isinstance(policy, EulerPolicy)
    if isinstance(policy, (TinyVLA, DSRLPolicy, EulerPolicy)):
        # Draw each row at the historical singleton shape, independent of batch position and size.
        noises = [policy.sample_noise(1, generator) for generator in generators]
        for trace, noise in zip(traces, noises, strict=True):
            if trace.noise_digests is not None:
                trace.noise_digests.append(hashlib.sha256(noise.numpy().tobytes()).hexdigest())
        kwargs = {"noise": torch.cat(noises)}
    else:
        kwargs = {"generator": generators[0]}
    sde = traces[0].job.get("sde")
    if sde is not None and not isinstance(policy, TinyVLA):
        raise ValueError("Flow-SDE collection requires TinyVLA")
    if any(trace.job.get("sde") != sde for trace in traces):
        raise ValueError("A vector batch must use one sampler configuration")
    tick = time.perf_counter()
    record = any(trace.record for trace in traces)
    shared = record and traces[0].job.get("_stage2_euler") and not euler
    if shared or euler and policy.name != "dsrl":
        edit_keys = [edit_seed(g.initial_seed()) for g in generators]
        eta = torch.cat([edit_draw(key) for key in edit_keys])
        for trace, noise in zip(traces, eta, strict=True):
            trace.edit_noise_digests.append(hashlib.sha256(noise.numpy().tobytes()).hexdigest())
    if euler:
        output = policy.act(batch, **kwargs, task_ids=[trace.job["task_id"] for trace in traces],
                            edit_noise=None if policy.name == "dsrl" else eta, record=True)
        if policy.name != "dsrl":
            for trace, winner in zip(traces, output[2]["winner"], strict=True):
                trace.edit_winners.append(bool(winner))
    elif dsrl:
        output = policy.act(batch, **kwargs, task_ids=[trace.job["task_id"] for trace in traces], record=record)
    elif sde is not None:
        output = policy.act(batch, **kwargs, generator=generators, sde=sde)
    elif shared:
        output = policy.act(batch, **kwargs, record_features=True)
    else:
        output = policy.act(batch, **kwargs)
    latency = time.perf_counter() - tick
    for trace in traces:
        trace.latencies.append(latency)
    proposals, actions = output[:2]
    records = [None] * len(traces)
    if shared:
        from methods.dsrl import logprob

        eps = kwargs["noise"].float()
        zero = torch.zeros_like(eps)
        output[2].update(z=eps, mean_old=zero, log_std_old=zero,
                         logp_old=logprob(eps, zero, zero), base_prefix=proposals[:, :5].float())
    if (dsrl or euler or shared or sde is not None) and record:
        fields = {k: v.cpu().numpy() for k, v in output[2].items()}
        records = [{**{k: v[i] for k, v in fields.items()},
                    "chunk_seed": np.uint64(generators[i].initial_seed())} for i in range(len(traces))]
        if shared or euler and policy.name != "dsrl":
            for i, entry in enumerate(records):
                entry["edit_seed"] = np.uint64(edit_keys[i])
                entry["edit_noise_sha256"] = traces[i].edit_noise_digests[-1]
    elif record and any(trace.job.get("_stage_record") for trace in traces):
        records = [{"chunk_seed": np.uint64(g.initial_seed())} for g in generators]
    expected = (len(traces), policy.horizon)
    if proposals.ndim != 3 or actions.ndim != 3 or proposals.shape[:2] != expected or actions.shape[:2] != expected:
        raise ValueError(f"Unexpected policy chunk shapes: {proposals.shape}, {actions.shape}")
    if not torch.isfinite(proposals).all() or not np.isfinite(actions).all():
        raise ValueError("Policy produced a nonfinite action")
    return prepared, proposals.cpu(), actions[:, :policy.n_exec], records


def _observation_hash(obs):
    digest = hashlib.sha256()
    for key in sorted(obs):
        value = obs[key]
        if isinstance(value, dict):
            digest.update(_observation_hash(value).encode())
        else:
            digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def run_episode(policy, env, job, record, *, render_on_demand=True):
    """Run one episode. A shard has one leading row per policy call."""
    policy.reset()
    trace = _Trace(job, record)
    needs_history = policy.needs_step_observations
    episode = _Episode(env, job, policy.n_exec, render_on_demand and not needs_history)
    trace.obs, trace.text, trace.limit = episode.obs, episode.text, episode.limit
    trace.pose_hash = episode.pose_hash
    while True:
        prepared, proposals, actions, records = _decide(policy, [trace])
        if episode.record_progress:
            records[0] = {**(records[0] or {}), **episode.progress.snapshot()}
        result = episode.execute(actions[0], policy.advance if needs_history else None)
        if trace.accept(prepared[0], proposals[0], actions[0], result, records[0]):
            return trace.finish(policy, episode.success_trace, episode.strict_success)


def trajectory_bytes(trajectory):
    with io.BytesIO() as f:
        np.savez_compressed(f, **trajectory)
        return f.getvalue()


def read_trajectory(source):
    with np.load(io.BytesIO(source) if isinstance(source, bytes) else source, allow_pickle=False) as data:
        return dict(data)


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def index_range(value):
    try:
        ids = []
        for part in value.split(","):
            bounds = [int(n) for n in part.split("-")]
            if len(bounds) not in (1, 2) or bounds[0] < 0 or bounds[-1] < bounds[0]:
                raise ValueError
            ids.extend(range(bounds[0], bounds[-1] + 1))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated indices or inclusive ranges, e.g. 0-9") from exc
    return sorted(set(ids))


def make_jobs(suite, tasks, inits, noise_seed, max_steps=None):
    kind, _, value = inits.partition(":")
    if kind == "bench":
        indices = index_range(value)
        if not indices or indices[-1] >= 50:
            raise ValueError("Use benchmark initial states within 0-49")
    elif kind == "random":
        try:
            first, sep, last = value.partition("-")
            start, stop = (int(first), int(last) + 1) if sep else (0, int(first))
            if not 0 <= start < stop <= 2**32:
                raise ValueError
        except ValueError as exc:
            raise ValueError("Use random:N or random:START-END with seeds within 0..2**32-1") from exc
        indices = range(start, stop)
    else:
        raise ValueError("Use bench:0-19, random:N or random:START-END")
    jobs = [dict(suite=suite, task_id=task, init=(kind, i), noise_seed=noise_seed)
            for task, i in itertools.product(tasks, indices)]
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        for job in jobs:
            job["max_steps"] = min(max_steps, envs.MAX_STEPS[suite])
    return jobs


def job_key(spec, job):
    # A random init stores the absolute reset seed, including any range offset.
    limit = job.get("max_steps", job.get("max_episode_steps", envs.MAX_STEPS[job["suite"]]))
    key = (spec, job["suite"], job["task_id"], *job["init"], job["noise_seed"], limit)
    return key if job.get("sde") is None else (*key, json.dumps(job["sde"], sort_keys=True))


def artifact_stem(key):
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]


class Results:
    """Write artifacts before the JSONL commit and repair only unfinished runs."""

    def __init__(self, out, *, completion_path=None, unique=False):
        self.out = Path(out)
        self.path = self.out / "results.jsonl"
        self.completion_path = completion_path
        self.unique = unique
        self.rows = {}
        self.identities = {}

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = (self.out / ".lock").open("a")
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            # The publisher writes the completion file while holding this lock.
            self.completed = self.completion_path is not None and self.completion_path.exists()
            if self.completed and not self.path.is_file():
                raise ValueError(f"Completed rollout is missing its commits journal: {self.path}")
            with self.path.open("rb" if self.completed else "a+b") as f:
                f.seek(0)
                while line := f.readline():
                    if not line.endswith(b"\n"):
                        if self.completed:
                            raise ValueError(f"Completed rollout has a truncated commits journal: {self.path}")
                        f.truncate(f.tell() - len(line))
                        f.flush()
                        os.fsync(f.fileno())
                        break
                    row = json.loads(line)
                    self._check_identity(row)
                    self.rows[self._commit_key(row)] = row
        except BaseException:
            self.lock.close()
            raise
        return self

    def __exit__(self, *_):
        self.lock.close()

    def pending(self, spec, jobs, record=False, success_only=False):
        if spec.startswith((*TINY_SPECS, "dsrl:")) and spec in self.identities:
            if spec.startswith("dsrl:"):
                digest = dsrl_digest(*(checkpoint_digest(path) for path in dsrl_paths(spec)))
            else:
                _, path, _ = tiny_spec_parts(spec)
                digest = checkpoint_digest(path)
            self._check_identity(dict(policy_spec=spec, checkpoint_sha256=digest))
        for job in jobs:
            row = self.rows.get(job_key(spec, job))
            # The Stage evaluator verifies committed audit clips before collection and at finalization.
            if (row is None or (record and (row["success"] or not success_only)
                                and (not self._has_file(row, "trajectory") or (
                                    spec.startswith("dsrl:") and job.get("record_images")
                                    and not row.get("record_images"))))
                    or (job.get("_fingerprint") and "trajectory_sha256" not in row)
                    or (job.get("_verify_noise") and not row.get("noise_sha256"))
                    or (job.get("_progress") and not row.get("progress_sha256"))
                    or (job.get("_strict_success") and "strict_success" not in row)
                    or (job.get("_stage_eval") and (not row.get(FIRST_FRAME_FIELD) or row.get("arm") != job["_arm"]))
                    or (job.get("video") and not job.get("_stage_eval")
                        and (not job.get("_failure_video") or not row["success"])
                        and not self._has_file(row, "video"))):
                yield job

    def _has_file(self, row, kind):
        return bool(row.get(kind) and (self.out / row[kind]).is_file())

    def _check_identity(self, row):
        spec, digest = row["policy_spec"], row["checkpoint_sha256"]
        if self.identities.setdefault(spec, digest) != digest:
            raise ValueError(f"Checkpoint changed for {spec}. Choose a new output directory.")

    def _commit_key(self, row):
        key = job_key(row["policy_spec"], row)
        if self.unique and key in self.rows:
            raise ValueError(f"Duplicate evaluation commit for {key}")
        return key

    def commit(self, row, trajectory=None, video=None):
        key = self._commit_key(row)
        previous = self.rows.get(key, {})
        self._check_identity(row)
        stem = artifact_stem(key)
        for kind, data, path in (("trajectory", trajectory, f"shards/{stem}.npz"),
                                 ("video", video, f"videos/{stem}.mp4")):
            if data is not None:
                atomic_bytes(self.out / path, data)
                row[kind] = path
            elif self._has_file(previous, kind):
                if row["success"] != previous["success"]:
                    raise ValueError("Episode outcome changed while regenerating an artifact")
                row[kind] = previous[kind]
                if kind == "trajectory" and "record_images" in previous:
                    row["record_images"] = previous["record_images"]
        envs.bench.append_row(self.path, row)
        self.rows[key] = row


def _load_rollout_policy(spec, device, base_sha256, mounted_sha256=None, *, shared_base=None):
    policy = (load_policy(spec, device, base_sha256=base_sha256) if shared_base is None else
              load_policy(spec, device, base_sha256=base_sha256, shared_base=shared_base))
    if base_sha256 is not None and spec.startswith(TINY_SPECS):
        if mounted_sha256 is not None and policy.checkpoint_sha256 != mounted_sha256:
            raise ValueError("Worker-loaded checkpoint disagrees with the mounted digest")
        policy.mounted_checkpoint_sha256 = policy.checkpoint_sha256
        policy.checkpoint_sha256 = base_sha256
    return policy


class Runner:
    """Reuse the current task's environment per worker."""

    def __init__(self, spec, device, *, render_on_demand=True, base_sha256=None, mounted_sha256=None, policy=None):
        self.policy = _load_rollout_policy(spec, device, base_sha256, mounted_sha256) if policy is None else policy
        self.spec, self.env, self.task = spec, None, None
        self.render_on_demand = render_on_demand

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.task = None
            # Release cyclic Robosuite objects while the display still exists.
            gc.collect()

    def run(self, job, record=False, success_only=False):
        return self.run_policy(self.spec, self.policy, job, record, success_only)

    def run_policy(self, spec, policy, job, record=False, success_only=False):
        task = job["suite"], job["task_id"]
        if task != self.task:
            self.close()
            self.env = envs.make_env(*task)
            self.task = task
        if job.get("video"):
            job = {**job, "_frames": []}
        row, trajectory = run_episode(policy, self.env, job, record, render_on_demand=self.render_on_demand)
        keep_video = job.get("video") and (not job.get("_failure_video") or not row["success"])
        video = _encode_video(job["_frames"], self.env) if keep_video else None
        return _output(spec, row, trajectory, video, success_only)


def _encode_video(frames, env):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "episode.mp4"
        envs.bench.save_video(path, frames, env.metadata["render_fps"])
        return path.read_bytes()


def _output(spec, row, trajectory, video, success_only):
    row["policy_spec"] = spec
    keep = trajectory is not None and (row["success"] or not success_only)
    return row, trajectory_bytes(trajectory) if keep else None, video


def _sim_worker(pipe, render_on_demand, render_env):
    for key, value in render_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    env, task, episode = None, None, None
    try:
        while True:
            command, value = pipe.recv()
            if command == "reset":
                job = value
                episode = None
                requested_task = job["suite"], job["task_id"]
                if requested_task != task:
                    if env is not None:
                        env.close()
                        gc.collect()
                    env = envs.make_env(*requested_task)
                    task = requested_task
                if job.get("video"):
                    job = {**job, "_frames": []}
                episode = _Episode(env, job, job["_n_exec"], render_on_demand)
                pipe.send((True, (episode.obs, episode.text, episode.limit, episode.pose_hash)))
            else:
                assert command == "step"
                progress = episode.progress.snapshot() if episode.record_progress else {}
                result = episode.execute(value)
                keep_video = result[-1] and (not episode.audit_render or episode.stage_eval or not result[2])
                video = _encode_video(episode.frames, env) if keep_video and episode.frames is not None else None
                pipe.send((True, (result, video, episode.success_trace, episode.strict_success, progress)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        with suppress(OSError):
            pipe.send((False, traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
            gc.collect()
        pipe.close()


class _SimProcess:
    def __init__(self, context, render_on_demand, render_env):
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=_sim_worker, args=(child, render_on_demand, render_env),
                                       daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.pipe.close()
            raise
        finally:
            child.close()

    def send(self, command, value):
        try:
            self.pipe.send((command, value))
        except (BrokenPipeError, EOFError) as exc:
            raise RuntimeError("LIBERO subprocess exited before accepting work") from exc

    def receive(self):
        try:
            ok, value = self.pipe.recv()
        except EOFError as exc:
            self.process.join(1)
            raise RuntimeError(f"LIBERO subprocess exited with code {self.process.exitcode}") from exc
        if not ok:
            raise RuntimeError(f"LIBERO subprocess failed\n{value}")
        return value


class VectorRunner:
    """Run simulator chunks in parallel and share one TinyVLA-based policy across slots."""

    def __init__(self, spec, device, num_envs, *, render_on_demand=True, render_env=None, base_sha256=None,
                 mounted_sha256=None):
        if not spec.startswith((*TINY_SPECS, "dsrl:")) or num_envs < 1:
            raise ValueError("Vector rollouts require a TinyVLA policy and at least one simulator")
        self.spec = spec
        self.policy = _load_rollout_policy(spec, device, base_sha256, mounted_sha256)
        self.num_envs = num_envs
        self.render_on_demand = render_on_demand
        self.render_env = render_env or {}

    def run_many(self, jobs, record=False, success_only=False):
        bundles = (((self.spec, job),) for job in jobs)
        return _vector_outputs({self.spec: self.policy}, bundles, self.num_envs, self.render_on_demand,
                               self.render_env, record, success_only)


def _vector_outputs(policies, bundles, num_envs, render_on_demand, render_env, record=False, success_only=False):
    bundles = iter(bundles)
    context = multiprocessing.get_context("spawn")
    sims, active, remaining = [], {}, {}

    def reset_slot(sim):
        arms = remaining[sim]
        entry = next(arms, None)
        if entry is None:
            bundle = next(bundles, None)
            if bundle is None:
                return False
            arms = remaining[sim] = iter(enumerate(bundle))
            entry = next(arms)
        arm, (spec, job) = entry
        active[sim] = arm, spec, _Trace(job, record)
        sim.send("reset", dict(job, _n_exec=policies[spec].n_exec))
        return True

    def receive_reset(sim):
        trace = active[sim][2]
        trace.obs, trace.text, trace.limit, trace.pose_hash = sim.receive()

    try:
        for bundle in itertools.islice(bundles, num_envs):
            sim = _SimProcess(context, render_on_demand, render_env)
            sims.append(sim)
            remaining[sim] = iter(enumerate(bundle))
            reset_slot(sim)
        for sim in active:
            receive_reset(sim)
        while active:
            batches = {}
            for sim, (arm, spec, trace) in active.items():
                batches.setdefault((arm, spec), []).append((sim, trace))
            resetting = []
            for (_, spec), batch in batches.items():
                policy = policies[spec]
                with torch.inference_mode():
                    prepared, proposals, actions, records = _decide(policy, [trace for _, trace in batch])
                for (sim, _), chunk in zip(batch, actions, strict=True):
                    sim.send("step", chunk)
                for index, (sim, trace) in enumerate(batch):
                    result, video, success_trace, strict_success, progress = sim.receive()
                    transition = {**(records[index] or {}), **progress} if progress else records[index]
                    if trace.accept(prepared[index], proposals[index], actions[index], result, transition):
                        row, trajectory = trace.finish(policy, success_trace, strict_success)
                        del active[sim]
                        if reset_slot(sim):
                            resetting.append(sim)
                        yield _output(spec, row, trajectory, video, success_only)
            for sim in resetting:
                receive_reset(sim)
    finally:
        for sim in sims:
            sim.pipe.close()
        deadline = time.monotonic() + 5
        for sim in sims:
            sim.process.join(max(0, deadline - time.monotonic()))
            if sim.process.is_alive():
                sim.process.terminate()
        for sim in sims:
            sim.process.join(2)
            if sim.process.is_alive():
                sim.process.kill()
                sim.process.join()
            sim.process.close()


@contextmanager
def evaluation_runner(arms, device, num_envs, render_on_demand, render_env=None, *, sequential=False):
    """Load each distinct policy once and run all arms of each job on one worker."""
    vector = render_env is not None or num_envs > 1
    if vector and any(not arm[0].startswith((*TINY_SPECS, "dsrl:")) for arm in arms.values()):
        raise ValueError("Vector rollouts require TinyVLA policies")
    if sequential:
        if vector:
            raise ValueError("Stage 2 sequential model loading requires one environment per worker")
        with ExitStack() as stack:
            runner = Runner("", device, render_on_demand=render_on_demand, policy=False)
            stack.callback(runner.close)

            def run(shard):
                metadata = shard_metadata()
                shared_base = None
                for bundle in shard:
                    for spec, job in bundle:
                        tick = time.perf_counter()
                        source, *digests = arms[spec]
                        policy = _load_rollout_policy(source, device, *digests,
                                                      shared_base=shared_base if source.startswith("stage2-euler:") else None)
                        if job.get("_arm") == "v1" and type(policy) is TinyVLA:
                            shared_base = policy
                        output = runner.run_policy(spec, policy, job)
                        del policy
                        output[0].update(metadata, worker_arm_seconds=time.perf_counter() - tick)
                        yield output

            yield run
        return
    policies = {spec: _load_rollout_policy(arm[0], device, *arm[1:]) for spec, arm in arms.items()}
    with ExitStack() as stack:
        if not vector:
            spec = next(iter(policies))
            runner = Runner(spec, device, render_on_demand=render_on_demand, policy=policies[spec])
            stack.callback(runner.close)

        def run(shard):
            metadata = shard_metadata()
            if vector:
                outputs = _vector_outputs(policies, shard, num_envs, render_on_demand, render_env or {})
            else:
                outputs = (runner.run_policy(spec, policies[spec], job) for bundle in shard for spec, job in bundle)
            with closing(outputs):
                for output in outputs:
                    output[0].update(metadata)
                    yield output

        yield run


def setup_threads(threads):
    # Mesa can otherwise create one render thread per host core for each process.
    os.environ.setdefault("LP_NUM_THREADS", str(threads))
    torch.set_num_threads(threads)


def _worker_init(spec, device, threads, render_on_demand):
    global _worker
    setup_threads(threads)
    _worker = Runner(spec, device, render_on_demand=render_on_demand)
    Finalize(None, _worker.close, exitpriority=10)


def _worker_run(payload):
    return _worker.run(*payload)


@contextmanager
def _local_runner(spec, device, workers, num_envs, render_on_demand):
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads = max(1, min(2, available // workers))
    if num_envs > 1:
        if workers != 1:
            raise ValueError("Use one local policy process for vectorized rollout")
        setup_threads(1)
        yield VectorRunner(spec, device, num_envs, render_on_demand=render_on_demand).run_many
    elif workers == 1:
        setup_threads(threads)
        runner = Runner(spec, device, render_on_demand=render_on_demand)
        try:
            yield lambda jobs, record, success_only: (runner.run(job, record, success_only) for job in jobs)
        finally:
            runner.close()
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_worker_init, initargs=(spec, device, threads, render_on_demand)) as pool:
            yield lambda jobs, record, success_only: pool_map(
                pool, workers, ((job, record, success_only) for job in jobs))


def pool_map(pool, workers, items, run=_worker_run):
    """Keep only a bounded number of jobs and results in flight."""
    from concurrent.futures import FIRST_COMPLETED, wait

    remaining = iter(items)
    futures = {pool.submit(run, item) for item in itertools.islice(remaining, workers)}
    while futures:
        ready, futures = wait(futures, return_when=FIRST_COMPLETED)
        for future in ready:
            yield future.result()
            if (item := next(remaining, None)) is not None:
                futures.add(pool.submit(run, item))


def pending_evaluation(results, bundles, worker=None):
    jobs_by_spec = {}
    for bundle in bundles:
        for spec, job in bundle:
            jobs_by_spec.setdefault(spec, []).append(job)
    pending = {job_key(spec, job) for spec, jobs in jobs_by_spec.items() for job in results.pending(spec, jobs)}
    for bundle in bundles:
        keys = [job_key(spec, job) for spec, job in bundle]
        rows = [results.rows.get(key, {}) for key in keys]
        if (pending.intersection(keys) or not same_shard(rows)
                or any(job.get("verify_reset") and not all(row.get(field) for field in SETTLED_FIELDS)
                       for (_, job), row in zip(bundle, rows, strict=True))
                or any(row.get("modal_worker") != worker for row in rows)):
            yield [(spec, dict(job, video=True) if row.get("video") and not job.get("_stage_eval") else job)
                   for (spec, job), row in zip(bundle, rows, strict=True)]


def _eval_worker_init(arms, device, threads, render_on_demand):
    global _eval_worker
    setup_threads(threads)
    context = evaluation_runner(arms, device, 1, render_on_demand)
    _eval_worker = context.__enter__()
    Finalize(None, context.__exit__, (None, None, None), exitpriority=10)


def _eval_worker_run(shard):
    return list(_eval_worker(shard))


def collect_evaluation_local(results, bundles, device, workers, shard_size, *, num_envs=1, render_on_demand=True):
    if min(workers, num_envs, shard_size) < 1 or (workers > 1 and num_envs > 1):
        raise ValueError("Use positive shard, worker and environment counts, with at most one process setting above 1")
    pending = list(pending_evaluation(results, bundles))
    if not pending:
        return
    shards = itertools.batched(pending, shard_size)
    arms = {spec: (spec, None) for spec, _ in pending[0]}
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads = max(1, min(2, available // workers))
    with ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_eval_worker_init, initargs=(arms, device, threads, render_on_demand)))
            batches = pool_map(pool, workers, shards, _eval_worker_run)
        else:
            setup_threads(1 if num_envs > 1 else threads)
            run = stack.enter_context(evaluation_runner(arms, device, num_envs, render_on_demand))
            batches = (run(shard) for shard in shards)
        for batch in batches:
            with closing(iter(batch)) if workers == 1 else nullcontext(batch) as outputs:
                for row, trajectory, video in outputs:
                    results.commit(row, trajectory, video)
                    print(json.dumps(row), flush=True)


def collect_local(results, spec, jobs, device, workers, record=False, success_only=False, *,
                  num_envs=1, render_on_demand=True):
    pending = list(results.pending(spec, jobs, record, success_only))
    if not pending:
        return
    with _local_runner(spec, device, workers, num_envs, render_on_demand) as run:
        with closing(run(pending, record, success_only)) as outputs:
            for row, trajectory, video in outputs:
                results.commit(row, trajectory, video)
                print(json.dumps(row), flush=True)


def job_args(parser):
    parser.add_argument("--suite", choices=envs.MAX_STEPS, default="libero_spatial")
    parser.add_argument("--tasks", type=index_range, default="0-9")
    parser.add_argument("--inits", default="bench:0-19", help="bench:0-19, random:N, or random:START-END (inclusive)")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--out", required=True)


def add_rollout_worker_args(parser):
    parser.add_argument("--rollout-cpu", type=float, default=2.)
    parser.add_argument("--rollout-memory", type=int, help="MiB, defaults to sizing by simulator count")
    parser.add_argument("--rollout-num-envs", type=int, default=1)
    parser.add_argument("--rollout-gpu", type=str.upper, choices=("T4", "L4"))
    parser.add_argument("--rollout-lp-threads", type=int)
    parser.add_argument("--render-every-step", action="store_true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    job_args(parser)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=1, help="simulators sharing one TinyVLA policy process")
    parser.add_argument("--render-every-step", action="store_true", help="use the original camera observation path")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-images", action="store_true", help="include TinyVLA inputs in DSRL shards")
    parser.add_argument("--success-only-record", action="store_true")
    args = parser.parse_args()
    from core.stage2_layout import check_destination

    check_destination(args.out)
    if args.policy.startswith(RECAP_SPECS):
        args.policy = tiny_policy_spec(*tiny_spec_parts(args.policy))
    if min(args.workers, args.num_envs) < 1 or (args.workers > 1 and args.num_envs > 1):
        parser.error("Use positive --workers and --num-envs, with at most one greater than 1")
    record = args.record or args.record_images
    if args.success_only_record and not record:
        parser.error("Combine --success-only-record with --record")
    jobs = make_jobs(args.suite, args.tasks, args.inits, args.noise_seed, args.max_steps)
    if args.record_images:
        jobs = [dict(job, record_images=True) for job in jobs]
    with Results(args.out) as results:
        collect_local(results, args.policy, jobs, args.device, args.workers, record, args.success_only_record,
                      num_envs=args.num_envs, render_on_demand=not args.render_every_step)


if __name__ == "__main__":
    main()
