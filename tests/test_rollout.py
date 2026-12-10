import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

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
from test_posttrain import synthetic_replay  # noqa: F401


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


def test_spatial_drawer_progress_uses_existing_named_bodies_and_collision_geoms(libero_env_factory):
    from methods import progress

    with libero_env_factory(4) as env:
        envs.reset(env, ("bench", 0))
        reader = envs.progress_reader(env)
        domain = envs._libero_env(env)._env.env
        model = domain.sim.model
        assert [tuple(part.lower() for part in goal) for goal in domain.parsed_problem["goal_state"]] == [
            ("on", progress.GOAL_BOWL, progress.GOAL_PLATE)]
        for name, body in ((progress.GOAL_BOWL, reader.bowl), (progress.GOAL_PLATE, reader.plate)):
            assert model.body_id2name(body) == domain.objects_dict[name].root_body
        assert reader.bowl_geoms and reader.bowl_geoms.isdisjoint(
            model.geom_name2id(name) for name in domain.objects_dict["akita_black_bowl_2"].contact_geoms)
        robot, = domain.robots
        prefix = robot.gripper.naming_prefix
        for ids, side in zip(reader.finger_geoms, (1, 2), strict=True):
            assert {model.geom_id2name(geom) for geom in ids} == {
                f"{prefix}finger{side}_collision", f"{prefix}finger{side}_pad_collision"}
        cabinet_top = model.site_name2id("wooden_cabinet_1_top_side")
        assert reader.initial_z[0] > reader.initial_z[1]
        assert progress.z_target(reader.initial_z) > domain.sim.data.site_xpos[cabinet_top, 2]
        assert np.isfinite(reader.snapshot()["eef_position"]).all()


@pytest.mark.parametrize(("success", "predicate_trace"), [
    (True, [True] + [False] * 9),
    (True, [True] * 10),
    (True, [False] + [True] * 9),
    (False, []),
], ids=["transient", "persistent", "recovered", "failure"])
def test_stage_success_hold_preserves_policy_stream(monkeypatch, success, predicate_trace):
    from methods import progress

    actions = np.ones((4, 7), dtype=np.float32)
    actions[:, -1] = [-1, -.5, .625, -1]
    image_key = "observation.images.image"

    class Cameras:
        def __init__(self, env):
            self.env = env

        @contextmanager
        def stepping(self, decision):
            self.env.camera_gate = decision
            try:
                yield
            finally:
                self.env.camera_gate = None

        def finish(self, obs):
            obs.update(self.env.observation())

    monkeypatch.setattr(envs, "OnDemandCameras", Cameras)
    monkeypatch.setattr(envs, "reset", lambda env, *_: env.observation())
    monkeypatch.setattr(envs, "settled_pose_hash", lambda env: str(env.observation()[image_key][0, 0, 0, 0]))
    monkeypatch.setattr(envs, "task_text", lambda _: "task")
    monkeypatch.setattr(envs, "audit_frame", lambda env: env.capture())
    job = dict(suite="libero_spatial", task_id=0, init=("random", 1), noise_seed=0, _stage_eval=True,
               _eval=True, _fingerprint=True, verify_reset=True, _arm="v1")

    def run(on_demand, frames, log_progress=False):
        domain = SimpleNamespace(done=False, ignore_done=False)
        wrapped, held, queries, noise = [], [], [], []

        def observation():
            pixels = np.full((1, 2, 2, 3), len(wrapped), dtype=np.uint8)
            return {image_key: pixels}

        def step(batch):
            assert batch.shape == (1, 7) and not domain.done
            wrapped.append(batch[0].copy())
            domain.done = len(wrapped) == 3
            won = domain.done and success
            obs = observation()
            if env.camera_gate is not None:
                obs[image_key].fill(255)
            return obs, [0], [won], [False], {"is_success": [won]}

        def inner_step(action):
            assert not domain.done and domain.ignore_done
            held.append(action.copy())

        def predicate():
            queries.append(len(held))
            return predicate_trace[len(held) - 1]

        def capture():
            assert env.camera_gate is None
            return np.full((256, 256, 3), len(wrapped) + len(held), dtype=np.uint8)

        def snapshot():
            values = {key: np.zeros(shape, dtype=bool if key == "bowl_pad_contacts" else float)
                      for key, shape in progress.FIELDS.items()}
            values["eef_position"][0] = len(wrapped)
            return values

        def strict(on_plate):
            assert len(held) == 10 and on_plate == predicate_trace[-1]
            return on_plate

        def act(batch, *, generator):
            step_index = int(batch[0][image_key][0, 0, 0, 0])
            noise.append(generator.initial_seed())
            return torch.zeros((1, 2, 7)), actions[None, step_index:step_index + 2]

        inner = SimpleNamespace(env=domain, step=inner_step, check_success=predicate)
        raw = SimpleNamespace(init_state_id=0, _env=inner)
        env = SimpleNamespace(num_envs=1, use_async_envs=False, step=step, call=lambda _: (3,), _envs=[raw],
                              camera_gate=None, observation=observation, capture=capture)
        policy = SimpleNamespace(reset=lambda: None, observe=lambda obs, _: obs, collate=lambda obs: obs, act=act,
                                 name="tiny", checkpoint_sha256="checkpoint", horizon=2, n_exec=2,
                                 needs_step_observations=False)
        monkeypatch.setattr(envs, "progress_reader", lambda _: SimpleNamespace(snapshot=snapshot, strict_success=strict))
        row, data = run_episode(policy, env, dict(job, _frames=frames, _progress=log_progress, _strict_success=True),
                                record=True, render_on_demand=on_demand)
        assert domain.done and not domain.ignore_done
        return row, data, wrapped, held, queries, noise

    frames = []
    row, data, wrapped, held, queries, noise = run(True, frames)
    for on_demand, other_frames in ((True, None), (False, None), (False, [])):
        comparison, other_data, other_wrapped, other_held, other_queries, other_noise = run(on_demand, other_frames, True)
        timing_fields = {"wall_time_s", "mean_policy_latency_s", "progress_sha256"}
        assert {k: v for k, v in row.items() if k not in timing_fields} == {
            k: v for k, v in comparison.items() if k not in timing_fields}
        assert set(other_data) - set(data) == set(progress.FIELDS)
        progress.validate_inputs(other_data, 2)
        assert other_data["eef_position"][:, 0].tolist() == [0., 2.]
        for key in data:
            np.testing.assert_array_equal(data[key], other_data[key])
        np.testing.assert_array_equal(wrapped, other_wrapped)
        np.testing.assert_array_equal(held, other_held)
        assert queries == other_queries and noise == other_noise
        if other_frames is not None:
            np.testing.assert_array_equal(frames, other_frames)

    assert row["success"] is success
    assert row["persistent_success"] is bool(predicate_trace and predicate_trace[-1])
    assert row["strict_success"] is row["persistent_success"]
    assert row["success_trace"] == predicate_trace
    assert len(held) == len(predicate_trace) and queries == list(range(1, len(held) + 1))
    for hold in held:
        assert hold.shape == (7,) and hold.dtype == actions.dtype and hold[-1] == .625
        np.testing.assert_array_equal(hold[:-1], np.zeros(6))
    np.testing.assert_array_equal(wrapped, actions[:3])
    assert len(frames) == 1 + len(wrapped) + len(held)
    assert all(frame.shape == (256, 256, 3) for frame in frames)
    assert [int(frame[0, 0, 0]) for frame in frames] == list(range(len(frames)))
    assert row["episode_length"] == 3 and row["policy_calls"] == 2 and data["m"].tolist() == [2, 1]
    assert row["actions_sha256"] == hashlib.sha256(actions[:3].tobytes()).hexdigest()
    assert row["mean_abs_action"] == pytest.approx(np.abs(actions[:3]).mean())
    assert row["gripper_flips"] == 1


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

    def collect(env, on_demand, audit_frames=None):
        episode = _Episode(env, dict(job, verify_reset=True, _stage_eval=audit_frames is not None, _frames=audit_frames),
                           5, on_demand)
        observations, status = [episode.obs], []
        for chunk in np.split(actions, 3):
            obs, *flags = episode.execute(chunk)
            status.append(flags)
            if obs is not None:
                observations.append(obs)
        return observations, status, (episode.pose_hash, envs.settled_pose_hash(env))

    legacy, legacy_status, legacy_poses = collect(libero_env, False)
    assert len(renders) > 2 * 13
    libero_env.close()
    renders.clear()
    fresh = envs.make_env("libero_spatial", 0, resolution=256)
    try:
        on_demand, on_demand_status, on_demand_poses = collect(fresh, True)
        assert len(renders) == 2 * len(on_demand) == 6
        renders.clear()
        audit_frames = []
        recorded, recorded_status, recorded_poses = collect(fresh, True, audit_frames)
        assert len(renders) == 2 * len(recorded) + len(audit_frames)
        assert len(audit_frames) == 14 and all(frame.shape == (256, 256, 3) for frame in audit_frames)
        renders.clear()
        frames = []
        video = _Episode(fresh, {**job, "_frames": frames, "max_steps": 2}, 5, True)
        video.execute(actions[:5])
        assert len(renders) == 2 * len(frames) == 6
        np.testing.assert_array_equal(frames[0], legacy[0]["observation.images.image"][0])
    finally:
        fresh.close()
    assert legacy_status == on_demand_status == recorded_status
    assert legacy_poses == on_demand_poses == recorded_poses
    for old, demand, audit in zip(legacy, on_demand, recorded, strict=True):
        assert old.keys() == demand.keys() == audit.keys()
        assert sum(value.shape == (1, 256, 256, 3) for value in old.values()) == 2
        for key in old:
            np.testing.assert_array_equal(old[key], demand[key], err_msg=key)
            np.testing.assert_array_equal(old[key], audit[key], err_msg=key)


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
            self.limit = self.remaining
            self.progress = value.get("_progress", False)
            self.result = (self.obs, "put the bowl on the plate", self.remaining, "synthetic-pose")
        else:
            assert command == "step" and len(value) == self.n_exec
            snapshot = {}
            if self.progress:
                from methods import progress

                snapshot = {key: np.zeros(shape, dtype=bool if key == "bowl_pad_contacts" else float)
                            for key, shape in progress.FIELDS.items()}
                snapshot["eef_position"][0] = self.limit - self.remaining
            m = min(len(value), self.remaining)
            self.remaining -= m
            self.result = (self.obs if self.remaining else None, m, False, self.remaining == 0), None, [], False, snapshot

    def receive(self):
        return self.result


def test_stage_flow_sde_record_retains_reusable_transition(synthetic_replay, monkeypatch):
    import json

    from core.policies import FLOW_SDE, SDE_FIELDS
    from core.protocols import stage_collection_jobs

    base, _, _, observations = synthetic_replay
    job, = make_jobs("libero_spatial", [0], "random:12-12", 99, max_steps=7)
    job.update(group_id="one", reset_seed=12, replica_id=0, verify_reset=True)
    job, = stage_collection_jobs({"protocol": "stage1-pool-v1", "seed": 0, "jobs": [job]}, "flow-sde")
    monkeypatch.setattr(rollout, "_SimProcess", _SmallSimulator)
    runner = VectorRunner(f"tiny:{base}", "cpu", 1)
    monkeypatch.setattr(runner.policy, "observe", lambda *_: {key: observations[key][0]
                                                            for key in ("images", "state", "tokens")})
    (row, payload, _), = list(runner.run_many([job], record=True))
    data = read_trajectory(payload)
    assert set(SDE_FIELDS).issubset(data)
    assert data["images"].shape[0] == data["state"].shape[0] == data["tokens"].shape[0] == 2
    assert data["proposal"].shape == data["executed_actions"].shape == (2, 5, 7)
    assert data["m"].tolist() == [5, 2]
    assert data["done"].tolist() == [False, True] and data["reward"].tolist() == [0, 0]
    assert data["chunk_seed"].tolist() == [chunk_seed(job, i) for i in range(2)]
    assert data["task_id"].tolist() == [0, 0]
    assert row["progress_sha256"] and data["eef_position"][:, 0].tolist() == [0., 5.]
    assert row["sampler"] == data["sampler"].item() == "flow-sde"
    assert json.loads(data["sampler_settings"].item()) == dict(FLOW_SDE, times=list(FLOW_SDE["times"]))
    for field in (*rollout.GROUP_FIELDS, *rollout.SETTLED_FIELDS, "behavior_sha256"):
        assert row[field] == data[field].item()
    batch = runner.policy.collate([{key: data[key][i] for key in ("images", "state", "tokens")} for i in range(2)])
    transitions = {key: torch.from_numpy(data[key]) for key in SDE_FIELDS}
    logp, _ = runner.policy.logprob(batch, transitions)
    torch.testing.assert_close(logp, transitions["logp_old"], atol=1e-4, rtol=0)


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
        job.update(_fingerprint=True, _eval=True, _stage_eval=True, _arm="euler", verify_reset=True)
        bundles.append([(tiny_checkpoint, job), (tiny_checkpoint, dict(job, sde=FLOW_SDE, _arm="flow-sde"))])
    with rollout.evaluation_runner({tiny_checkpoint: (tiny_checkpoint, None)}, "cpu", 2, True) as run:
        rows = [row for row, _, _ in run(bundles)]
    assert len(slots) == 2
    for slot in slots:
        assert all(euler[0] == sde[0] and not euler[1] and sde[1] for euler, sde in zip(slot[::2], slot[1::2], strict=True))
    for job in jobs:
        euler, sde = [row for row in rows if row["init"] == list(job["init"])]
        assert euler["noise_sha256"] == sde["noise_sha256"]
        assert euler["settled_obs_sha256"] == sde["settled_obs_sha256"]
        assert euler["first_frame_sha256"] == sde["first_frame_sha256"]
        assert (euler["arm"], sde["arm"]) == ("euler", "flow-sde")
        assert rollout.same_shard([euler, sde])
