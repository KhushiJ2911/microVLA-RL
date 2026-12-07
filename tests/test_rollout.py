import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

from core import envs
from core import rollout
from core.common import V1_CHECKPOINT
from core.policies import load_policy
from core.rollout import (
    Results, VectorRunner, _Episode, chunk_seed, job_key, make_jobs, read_trajectory, run_episode, setup_threads,
    trajectory_bytes,
)


def test_trajectory_npz_round_trip(tmp_path):
    trajectory = dict(images=np.zeros((2, 2, 3, 96, 96), np.uint8), state=np.zeros((2, 8), np.float32),
                      task_id=np.zeros(2, np.int64), proposal=np.ones((2, 16, 7), np.float16),
                      executed_actions=np.ones((2, 5, 7), np.float32), m=np.array([5, 2]),
                      reward=np.array([0, 1]), done=np.array([False, True]))
    data = trajectory_bytes(trajectory)
    assert all(np.array_equal(v, read_trajectory(data)[k]) for k, v in trajectory.items())
    job = make_jobs("libero_spatial", [0], "bench:0", 0)[0]
    assert chunk_seed(job, 3) == envs.bench.seed("libero_spatial", 0, 0, 3)
    spec = "test:policy"
    row = dict(job, policy_spec=spec, max_episode_steps=220, success=True, checkpoint_sha256=None)
    with Results(tmp_path) as results:
        results.commit(row, data)
        assert not list(results.pending(spec, [job], record=True))
    with (tmp_path / "results.jsonl").open("ab") as f:
        f.write(b'{"interrupted":')
    with Results(tmp_path) as results:
        stored = results.rows[job_key(spec, job)]
        assert not list(results.pending(spec, [job], record=True))
        for k, value in read_trajectory(tmp_path / stored["trajectory"]).items():
            np.testing.assert_array_equal(value, trajectory[k])


@pytest.fixture
def software_gl(tmp_path, monkeypatch):
    monkeypatch.setenv("NUMBA_CACHE_DIR", os.environ.get("NUMBA_CACHE_DIR", str(tmp_path / "numba")))
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", os.environ.get("LIBGL_ALWAYS_SOFTWARE", "1"))
    mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if mesa.exists() and "__EGL_VENDOR_LIBRARY_FILENAMES" not in os.environ:
        monkeypatch.setenv("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa))
    setup_threads(2)


@pytest.fixture
def tiny_checkpoint():
    if not V1_CHECKPOINT.is_file():
        pytest.skip(f"Mujuco checkpoint unavailable: {V1_CHECKPOINT}")
    return f"tiny:{V1_CHECKPOINT}"


@pytest.fixture
def libero_env_factory(software_gl):
    @contextmanager
    def create(task_id, resolution=128):
        env = None
        try:
            env = envs.make_env("libero_spatial", task_id, resolution=resolution)
            yield env
        except ModuleNotFoundError as exc:
            pytest.skip(f"LIBERO dependencies unavailable: {exc}")
        except Exception as exc:
            if any(word in str(exc).lower() for word in ("egl", "osmesa", "opengl", "glfw", "framebuffer")):
                pytest.skip(f"Headless rendering unavailable: {exc}")
            raise
        finally:
            if env is not None:
                env.close()

    return create


@pytest.fixture
def libero_env(libero_env_factory, request):
    with libero_env_factory(*getattr(request, "param", (0, 128))) as env:
        env._envs[0]._ensure_env()  # Probe the unmodified renderer before testing the new path.
        yield env


def test_short_libero_episode(tiny_checkpoint, libero_env):
    policy = load_policy(tiny_checkpoint, "cpu")
    job = make_jobs("libero_spatial", [0], "bench:0", 0, max_steps=15)[0]
    row, data = run_episode(policy, libero_env, job, record=True)
    assert 0 < row["episode_length"] <= 15
    assert row["episode_length"] == data["m"].sum()
    assert row["policy_calls"] == len(data["images"])
    assert data["images"].dtype == np.uint8 and data["proposal"].dtype == np.float16
    assert data["done"][-1] and not data["done"][:-1].any()
    assert bool(data["reward"].any()) == row["success"]


@pytest.mark.parametrize("libero_env", [(4, 128), (0, 128)], ids=["task4", "task0"], indirect=True)
def test_libero_reset_replays_after_other_seeds(libero_env):
    cameras = envs.OnDemandCameras(libero_env)

    def snapshot(init, render_on_demand=True):
        obs = envs.reset(libero_env, init, cameras if render_on_demand else None)
        images = {key: value.copy() for key, value in obs.items() if key.startswith("observation.images.")}
        assert len(images) == 2
        return envs.settled_pose_hash(libero_env), images

    def assert_same_reset(first, repeated):
        assert first[0] == repeated[0]
        assert first[1].keys() == repeated[1].keys()
        for key in first[1]:
            np.testing.assert_array_equal(first[1][key], repeated[1][key], err_msg=key)

    random_init = ("random", 1019064)
    first = snapshot(random_init)
    if cameras.raw.task_id == 4:
        benchmark = snapshot(("bench", 0), render_on_demand=False)
    other_seed = snapshot(("random", 1019065))
    if cameras.raw.task_id == 4:
        assert_same_reset(benchmark, snapshot(("bench", 0)))
    assert_same_reset(first, snapshot(random_init))
    assert first[0] != other_seed[0]
    assert any(not np.array_equal(image, other_seed[1][key]) for key, image in first[1].items())


def test_libero_reset_replays_after_actions_and_task_switches(libero_env_factory):
    cases = {
        2: (("bench", 8), ("random", 12)),
        4: (("bench", 0), ("random", 2182865695)),
    }
    rng = np.random.default_rng(1729)
    fingerprints = {}

    def check_reset(env, cameras, task, init):
        obs = envs.reset(env, init, cameras)
        digest = hashlib.sha256()
        for key in sorted(obs):
            digest.update(obs[key].tobytes())
        actual = envs.settled_pose_hash(env), digest.hexdigest()
        assert actual == fingerprints.setdefault((task, init), actual), (task, init)

    def act(env, cameras, steps):
        for action in rng.uniform(-0.25, 0.25, (steps, 7)).astype(np.float32):
            action[-1] = -1
            with cameras.stepping(False):
                _, _, terminated, truncated, _ = env.step(action[None])
            if terminated[0] or truncated[0]:
                break

    for task, (bench_init, random_init) in cases.items():
        bench_steps, random_steps = (60, 17) if task == 2 else (17, 60)
        with libero_env_factory(task) as env:
            cameras = envs.OnDemandCameras(env)
            check_reset(env, cameras, task, bench_init)
            act(env, cameras, bench_steps)
            check_reset(env, cameras, task, bench_init)
            check_reset(env, cameras, task, random_init)
            act(env, cameras, random_steps)
            check_reset(env, cameras, task, random_init)

    # Switch tasks through the same close/recreate path a shard worker uses.
    for task, (bench_init, random_init) in cases.items():
        with libero_env_factory(task) as env:
            cameras = envs.OnDemandCameras(env)
            check_reset(env, cameras, task, random_init)
            check_reset(env, cameras, task, bench_init)


@pytest.mark.parametrize("libero_env", [(2, 128)], indirect=True)
def test_libero_benchmark_restore_clears_unserialized_data(libero_env, monkeypatch):
    cameras = envs.OnDemandCameras(libero_env)
    init = ("bench", 8)
    expected_obs = envs.reset(libero_env, init, cameras)
    expected_pose = envs.settled_pose_hash(libero_env)
    libero = cameras.raw._env
    reset_libero = libero.reset

    def reset_with_dirty_data():
        obs = reset_libero()
        data = libero.sim.data._data
        data.qacc_warmstart[:] = 1
        data.qfrc_applied[:] = 0.1
        return obs

    monkeypatch.setattr(libero, "reset", reset_with_dirty_data)
    actual_obs = envs.reset(libero_env, init, cameras)
    assert envs.settled_pose_hash(libero_env) == expected_pose
    for key in expected_obs:
        np.testing.assert_array_equal(actual_obs[key], expected_obs[key], err_msg=key)


@pytest.mark.parametrize("libero_env", [(0, 256)], indirect=True)
def test_render_on_demand_bitwise(libero_env, monkeypatch):
    import mujoco

    job = make_jobs("libero_spatial", [0], "random:7-7", 0, max_steps=13)[0]
    actions = np.random.default_rng(42).uniform(-0.1, 0.1, (15, 7)).astype(np.float32)
    actions[:, -1] = -1
    render = mujoco.mjr_render
    renders = []

    def count_render(*args, **kwargs):
        renders.append(1)
        return render(*args, **kwargs)

    monkeypatch.setattr(mujoco, "mjr_render", count_render)

    def collect(env, on_demand):
        episode = _Episode(env, job, 5, on_demand)
        observations, status = [episode.obs], []
        for chunk in np.split(actions, 3):
            obs, *flags = episode.execute(chunk)
            status.append(flags)
            if obs is not None:
                observations.append(obs)
        return observations, status

    legacy, legacy_status = collect(libero_env, False)
    assert len(renders) > 2 * 13
    libero_env.close()
    renders.clear()
    fresh = envs.make_env("libero_spatial", 0, resolution=256)
    try:
        on_demand, on_demand_status = collect(fresh, True)
        assert len(renders) == 2 * len(on_demand) == 6
        renders.clear()
        frames = []
        video = _Episode(fresh, {**job, "_frames": frames, "max_steps": 2}, 5, True)
        video.execute(actions[:5])
        assert len(renders) == 2 * len(frames) == 6
        np.testing.assert_array_equal(frames[0], legacy[0]["observation.images.image"][0])
    finally:
        fresh.close()
    assert legacy_status == on_demand_status
    for old, new in zip(legacy, on_demand, strict=True):
        assert old.keys() == new.keys()
        assert sum(value.shape == (1, 256, 256, 3) for value in old.values()) == 2
        for key in old:
            np.testing.assert_array_equal(old[key], new[key], err_msg=key)


class _SmallSimulator:
    """In-process simulator slot with staggered episodes for the vector scheduling test."""

    def __init__(self, _context, _render_on_demand, _render_env):
        from types import SimpleNamespace

        self.obs = {f"observation.images.{key}": np.zeros((1, 16, 16, 3), dtype=np.uint8)
                    for key in ("image", "image2")}
        self.obs["observation.state"] = np.zeros((1, 8), dtype=np.float32)
        self.pipe = SimpleNamespace(close=lambda: None)
        self.process = SimpleNamespace(join=lambda *_: None, is_alive=lambda: False, close=lambda: None)

    def send(self, command, value):
        if command == "reset":
            self.n_exec = value["_n_exec"]
            self.remaining = value["max_steps"]
            self.result = (self.obs, "put the bowl on the plate", self.remaining, "synthetic-pose")
        else:
            assert command == "step" and len(value) == self.n_exec
            m = min(len(value), self.remaining)
            self.remaining -= m
            self.result = (self.obs if self.remaining else None, m, False, self.remaining == 0), None

    def receive(self):
        return self.result


def test_vector_rollout_keeps_job_noise(tiny_checkpoint, monkeypatch):
    monkeypatch.setattr(rollout, "_SimProcess", _SmallSimulator)
    torch.set_num_threads(1)
    jobs = make_jobs("libero_spatial", [0], "random:3", 9)
    for job, limit in zip(jobs, (6, 2, 7), strict=True):
        job.update(max_steps=limit, _fingerprint=True)
    runner = VectorRunner(tiny_checkpoint, "cpu", 2)
    act = runner.policy.act
    batch_sizes = []

    def count_batch(batch, **kwargs):
        batch_sizes.append(len(batch["state"]))
        return act(batch, **kwargs)

    monkeypatch.setattr(runner.policy, "act", count_batch)
    outputs = list(runner.run_many(jobs, record=True))
    assert batch_sizes == [2, 2, 1]
    assert len(outputs) == len(jobs)
    for row, data, _ in outputs:
        job = jobs[row["env_seed"]]
        trajectory = read_trajectory(data)
        assert row["episode_length"] == trajectory["m"].sum() == job["max_steps"]
        assert trajectory["done"][-1]
        expected_noise = []
        for chunk in range(row["policy_calls"]):
            noise = torch.randn(1, runner.policy.horizon, runner.policy.model_config.action_dim,
                                generator=torch.Generator().manual_seed(chunk_seed(job, chunk)))
            expected_noise.append(hashlib.sha256(noise.numpy().tobytes()).hexdigest())
        assert row["noise_sha256"] == expected_noise


def test_vector_evaluation_keeps_each_jobs_arms_in_one_slot(tiny_checkpoint, monkeypatch):
    from core.policies import FLOW_SDE

    slots = []

    class Simulator(_SmallSimulator):
        def __init__(self, *args):
            super().__init__(*args)
            self.resets = []
            slots.append(self.resets)

        def send(self, command, value):
            if command == "reset":
                self.resets.append((value["init"], "sde" in value))
            super().send(command, value)

    monkeypatch.setattr(rollout, "_SimProcess", Simulator)
    jobs = make_jobs("libero_spatial", [0], "random:3", 9, max_steps=2)
    bundles = []
    for job in jobs:
        job.update(_fingerprint=True, _eval=True, verify_reset=True)
        bundles.append([(tiny_checkpoint, job), (tiny_checkpoint, dict(job, sde=FLOW_SDE))])
    with rollout.evaluation_runner({tiny_checkpoint: (tiny_checkpoint, None)}, "cpu", 2, True) as run:
        rows = [row for row, _, _ in run(bundles)]
    assert len(slots) == 2
    for slot in slots:
        assert all(euler[0] == sde[0] and not euler[1] and sde[1] for euler, sde in zip(slot[::2], slot[1::2], strict=True))
    for job in jobs:
        euler, sde = [row for row in rows if row["init"] == list(job["init"])]
        assert euler["noise_sha256"] == sde["noise_sha256"]
        assert euler["settled_obs_sha256"] == sde["settled_obs_sha256"]
        assert rollout.same_shard([euler, sde])
