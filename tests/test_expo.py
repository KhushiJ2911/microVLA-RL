"""CPU fixtures for the combined experiment's Euler learners and production bundles."""
from dataclasses import asdict
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import protocols as p, rollout, stage2_evidence as gates, stage2_protocol as s
from core.policies import TinyVLA, load_policy, read_tiny, torch_save
from core.stage2_euler_data import OBS, validate_shard
from core.stage2_evaluate import bundles_for
from infra.modal_app import _mount_policies
from methods import expo
from methods.recap import GATE_SEED
from methods.recap_policy import RecapVLA
from methods.stage2_euler_policy import EulerPolicy, bitwise, weights_hash
from methods.stage2_euler_train import (
    DeploymentGate, candidate_update, components, dsrl_demo_loss, one_pass_batches, replay_compatibility,
)


@pytest.fixture
def tiny_euler(tmp_path):
    from train import Config, MicroVLA

    cfg = Config(image_size=16, num_cameras=2, vocab_size=8, horizon=16, action_dim=7, state_dim=8,
                 width=24, depth=1, heads=2, head_dim=12, mlp=32, expert_width=16, expert_mlp=24,
                 vit_width=24, vit_depth=1, vit_heads=2)
    torch.set_num_threads(2)
    base = tmp_path / "v1.pt"
    torch_save(base, dict(phase="train", config=asdict(cfg), model=MicroVLA(cfg).state_dict(),
                          tokenizer={"length": 3, "vocab": {"<pad>": 0, "<unk>": 1, "pick": 2}},
                          norm={key: {"center": [0.] * n, "scale": [1.] * n}
                                for key, n in (("state", 8), ("action", 7))}))
    rng = np.random.default_rng(8)
    obs = dict(images=rng.integers(256, size=(64, 2, 3, 16, 16), dtype=np.uint8),
               state=np.zeros((64, 8), np.float32), tokens=np.tile([2, 0, 0], (64, 1)))
    return base, obs


@pytest.mark.parametrize("method", s.EULER_METHODS)
def test_real_zero_step_production_reload_and_task_keys(tmp_path, tiny_euler, method):
    path, obs = tiny_euler
    v1 = TinyVLA.load(path)
    gate_path = tmp_path / "gate.npz"
    np.savez(gate_path, **obs, m=np.tile([1, 2, 3, 5], 16))
    keys = p.seal_manifest(decisions=[dict(task=index % 10, reset=123 + index, decision=1, chunk_seed=index,
                                         edit_seed=rollout.edit_seed(index)) for index in range(64)])
    gate = DeploymentGate(gate_path, keys, v1)
    policy = EulerPolicy(TinyVLA.load(path), method, v1.model_config.width, seed=100)
    bundle = tmp_path / "method.pt"
    policy.save(bundle, meta={})
    reloaded = load_policy(f"stage2-euler:{bundle}", "cpu")
    assert reloaded.component_hashes() == policy.component_hashes()
    acted = gate.measure(reloaded, zero=True)
    assert all(bitwise(x, y) for x, y in zip(acted[:2], gate.reference[:2], strict=True))

    if method == "dsrl":
        stateful = reloaded.actor.mean[-1]
    else:
        stateful = reloaded.actor.net[0]
    # A task-conditioned alteration must be visible without changing the underlying v1 hash.
    batch = {key: torch.from_numpy(value[:1]) for key, value in obs.items()}
    with torch.no_grad():
        if method == "dsrl":
            reloaded.actor.mean[0].weight.zero_()
            reloaded.actor.mean[0].bias.zero_()
            reloaded.actor.mean[0].weight[0, -10] = 1
            stateful.weight[0, 0] = 1
        else:
            stateful.weight.zero_()
            stateful.bias.zero_()
            stateful.weight[0, v1.model_config.width] = 1
            reloaded.actor.net[2].weight.zero_()
            reloaded.actor.net[2].bias.zero_()
            reloaded.actor.net[2].weight[0, 0] = 1
            reloaded.actor.net[-1].weight[0, 0] = 1
    noise = v1.sample_noise(1, torch.Generator().manual_seed(GATE_SEED))
    eta = rollout.edit_draw(7)
    first = reloaded.act(batch, noise=noise, task_ids=[0], edit_noise=eta, record=True)[2]
    second = reloaded.act(batch, noise=noise, task_ids=[1], edit_noise=eta, record=True)[2]
    key = "mean_old" if method == "dsrl" else "edited_prefix"
    assert not bitwise(first[key], second[key])
    assert weights_hash(reloaded.base.model) == weights_hash(v1.model)


def test_twin_selector_base_tie_both_winners_and_bounded_edit():
    features = torch.randn(2, 3)
    base = torch.zeros(2, 5, 7)
    eta = torch.stack((torch.ones(35), -torch.ones(35)))
    editor = expo.EditPolicy(3)
    critics = expo.TwinQ(3)
    selected, record = expo.select_action(editor, critics, features, base, eta)
    torch.testing.assert_close(selected, base)
    assert not record["winner"].any() and not record["twin_scores"].any()

    class IncreasingQ(torch.nn.Module):
        def forward(self, _, action):
            return action.flatten(1)[:, :1].expand(-1, 2)

    chosen, record = expo.select_action(editor, IncreasingQ(), features, base, eta)
    assert record["winner"].tolist() == [True, False]
    assert (record["edited_prefix"] - base).abs().max() <= .05
    assert torch.equal(chosen[1], base[1])
    assert not torch.equal(chosen[0], base[0])


def test_loaded_q_can_change_actions_at_identical_base_digest(tmp_path, tiny_euler):
    path, obs = tiny_euler
    v1 = TinyVLA.load(path)
    policy = EulerPolicy(TinyVLA.load(path), "expo", 24)
    with torch.no_grad():
        policy.actor.net[-1].bias[0] = 1.
        for critic in (policy.critics.first, policy.critics.second):
            for layer in (critic[0], critic[2], critic[4]):
                layer.weight.zero_()
                layer.bias.zero_()
            critic[0].weight[0, -35] = .01
            critic[2].weight[0, 0] = 1.
            critic[4].weight[0, 0] = 1.
    output = tmp_path / "edited.pt"
    policy.save(output, {})
    loaded = load_policy(f"stage2-euler:{output}", "cpu")
    assert weights_hash(loaded.base.model) == weights_hash(v1.model)
    batch = {key: torch.from_numpy(value[:1]) for key, value in obs.items()}
    eps = v1.sample_noise(1, torch.Generator().manual_seed(12))
    proposal, _, info = loaded.act(batch, noise=eps, task_ids=[0], edit_noise=torch.zeros(1, 35), record=True)
    assert info["winner"].item()
    assert not bitwise(proposal[:, :5], info["base_prefix"])


def test_td_success_failure_timeout_and_environment_step_discount():
    reward = torch.tensor([1., 0., 0., 0., 0.])
    done = torch.tensor([True, True, True, False, False])
    value = torch.tensor([float("nan"), float("nan"), float("nan"), 2., 2.])
    counts = torch.tensor([2, 3, 5, 2, 5])
    torch.testing.assert_close(expo.td_target(reward, done, counts, value),
                               torch.tensor([1., 0., 0., 2 * .99**2, 2 * .99**5]))


def test_ft_masks_tail_and_owns_only_the_action_expert(tiny_euler):
    path, obs = tiny_euler
    policy = EulerPolicy(TinyVLA.load(path), "expo-ft", 24)
    config = s.fit_config("expo-ft", 0, 1e-4, 1)
    groups = components(policy, config["components"])
    ids = [id(param) for group in groups.values() for param in group]
    assert len(set(ids)) == len(ids) and config["components"]["action_expert"] == 1e-4 / 3
    assert not any(param.requires_grad for param in policy.target.parameters())
    assert not any(param.requires_grad for name, param in policy.base.model.named_parameters()
                   if name.startswith(("vision.", "camera_embedding", "tokens.")) or ".prefix." in name)
    obs = {key: torch.from_numpy(value[:2]) for key, value in obs.items()}
    prefixes = torch.ones(2, 5, 7)
    counts = torch.tensor([1, 2])
    changed = prefixes.clone()
    changed[0, 1:] = 1000
    changed[1, 2:] = -1000
    torch.manual_seed(7)
    original_loss = expo.expert_flow_loss(policy.base, obs, prefixes, counts)
    torch.manual_seed(7)
    masked_loss = expo.expert_flow_loss(policy.base, obs, changed, counts)
    torch.testing.assert_close(original_loss, masked_loss, rtol=0, atol=0)
    original_loss.backward()
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in groups["action_expert"])
    assert not any(param.grad is not None for param in [*groups["editor"], *groups["twin_q"]])


def test_dsrl_demo_differentiates_frozen_euler_and_enforces_one_pass(tiny_euler):
    path, obs = tiny_euler
    policy = EulerPolicy(TinyVLA.load(path), "dsrl", 24)
    batch = {key: torch.from_numpy(value[:2]) for key, value in obs.items()}
    eps = policy.sample_noise(2, torch.Generator().manual_seed(16))
    tasks = torch.tensor([0, 1])
    reference = policy.base.act(batch, noise=eps)[0]
    actual = policy.act(batch, noise=eps, task_ids=tasks)[0]
    assert bitwise(reference, actual)
    loss = dsrl_demo_loss(policy, batch, tasks, torch.zeros_like(eps[:, :5]), torch.tensor([1, 5]), eps)
    loss.backward()
    assert policy.actor.mean[-1].weight.grad.abs().sum() > 0
    assert all(param.grad is None and not param.requires_grad for param in policy.base.model.parameters())
    batches = list(one_pass_batches(9599, np.random.default_rng(1)))
    assert len(batches) == 199
    batches = list(one_pass_batches(9600, np.random.default_rng(1)))
    assert len(batches) == 200 and len(np.unique(np.concatenate(batches))) == 9600


def test_expo_atomic_rollback_includes_critic_and_expert(tiny_euler):
    path, _ = tiny_euler
    policy = EulerPolicy(TinyVLA.load(path), "expo-ft", 24)
    groups = components(policy, s.fit_config("expo-ft", 0, 1e-4, 1)["components"])
    optimizer = torch.optim.Adam([dict(params=group, lr=1e-4) for group in groups.values()])
    before = policy.component_hashes()
    losses = {name: sum(param.sum() for param in params) for name, params in groups.items()}
    calls = []
    original = optimizer.step

    def step():
        calls.append("step")
        original()
        with torch.no_grad():
            groups["twin_q"][0].fill_(float("nan"))

    optimizer.step = step
    _, reason = candidate_update(optimizer, groups, losses, lambda: {"kl": 0.})
    assert reason == "nonfinite_weights" and len(calls) == 1
    assert policy.component_hashes() == before
    optimizer.step = original
    losses = {name: sum(param.sum() for param in params) for name, params in groups.items()}
    _, reason = candidate_update(optimizer, groups, losses, lambda: {"kl": .0201})
    assert reason == "kl_overshoot" and policy.component_hashes() == before


def test_production_digest_and_46_arm_sequential_loader(tmp_path, tiny_euler, monkeypatch):
    path, _ = tiny_euler
    ckpt, _ = read_tiny(path)
    arms = []
    for label in s.FINAL_ARMS:
        method = label.partition(":")[0]
        kind, output = "tiny", tmp_path / f"{label}.pt"
        if method in s.EULER_METHODS:
            kind = "stage2-euler"
            EulerPolicy(TinyVLA(ckpt), method, 24).save(output, {})
        elif method == s.DENSE:
            kind = "recap"
            RecapVLA(ckpt, initialize=True).save(output, {})
        else:
            torch_save(output, ckpt)
        arms.append(dict(arm=label, method=method, spec=f"{kind}:{output}", sha256=s.digest(output)))
    mounts, digests, _ = _mount_policies([arm["spec"] for arm in arms], tmp_path, original=True)
    local = {spec: (spec, *mounts[spec][1:]) for spec in mounts}
    job = dict(suite=p.SUITE, task_id=0, init=["random", 42], noise_seed=17)
    bundle = bundles_for([job], arms, set(), final=True)
    seen = {}

    def observe_loaded(runner, spec, policy, job):
        seen[job["_arm"]] = (policy.name, id(policy.base if isinstance(policy, EulerPolicy) else policy))
        return dict(checkpoint_sha256=policy.checkpoint_sha256), None, None

    monkeypatch.setattr(rollout.Runner, "run_policy", observe_loaded)
    with rollout.evaluation_runner(local, "cpu", 1, True, sequential=True) as run:
        rows = list(run(bundle))
    assert list(seen) == list(s.FINAL_ARMS) and len(rows) == 46
    for arm, row in zip(arms, rows, strict=True):
        assert row[0]["checkpoint_sha256"] == digests[arm["spec"]]
        method = arm["method"]
        if method in ("dsrl", "expo"):
            assert seen[arm["arm"]] == (method, seen["v1"][1])

    original = arms[-1]["spec"].partition(":")[2]
    state, _ = read_tiny(original)
    tensor = next(iter(state["stage2_euler"]["twin_q"].values()))
    tensor.add_(1)
    torch_save(original, state)
    with pytest.raises(ValueError, match="component digest"):
        load_policy(arms[-1]["spec"], "cpu")


@pytest.fixture
def decision_env(tiny_euler, monkeypatch):
    """A seven-step episode with a shortened last decision and visible pre-action positions."""
    from methods import progress

    path, obs = tiny_euler
    policy = TinyVLA.load(path)
    policy.mounted_checkpoint_sha256 = policy.checkpoint_sha256
    env = SimpleNamespace(call=lambda _: (220,), close=lambda: None)
    raw = {"observation.images.image": obs["images"][:1]}

    def reset(*args):
        env.elapsed = 0
        return raw

    def step(action):
        env.elapsed += 1
        return raw, [0], [env.elapsed == 7], [False], {"is_success": [env.elapsed == 7]}

    def snapshot():
        data = {key: np.zeros(shape, dtype=bool if key == "bowl_pad_contacts" else float)
                for key, shape in progress.FIELDS.items()}
        data["eef_position"][0] = env.elapsed
        return data

    env.step = step
    reader = SimpleNamespace(snapshot=snapshot, strict_success=lambda on: on and env.elapsed == 7)
    monkeypatch.setattr(rollout.envs, "make_env", lambda *_: env)
    monkeypatch.setattr(rollout.envs, "reset", reset)
    monkeypatch.setattr(rollout.envs, "task_text", lambda _: "pick")
    monkeypatch.setattr(rollout.envs, "settled_pose_hash", lambda _: "pose")
    monkeypatch.setattr(rollout.envs, "progress_reader", lambda _: reader)
    monkeypatch.setattr(rollout.envs, "success_hold", lambda *a, **kw: [True] * 10)
    monkeypatch.setattr(TinyVLA, "observe", lambda *_: {k: v[0] for k, v in obs.items()})
    return policy, env, reader


def test_ppo_dense_round_two_recording_and_validator(tmp_path, decision_env, monkeypatch):
    from methods.recap import stage_recording

    policy, env, _ = decision_env
    jobs = [dict(suite=p.SUITE, task_id=0, init=["random", 42], max_steps=220, noise_seed=17 + i,
                 reset_seed=42, group_id="one", replica_id=i) for i in range(4)]
    lock = p.seal_manifest(stage=2, protocol="stage2-round2-v1", jobs=jobs)
    assert not any(j.get("_progress") for j in p.stage_collection_jobs(lock, "flow-sde", producer="ppo"))
    jobs = p.stage_collection_jobs(lock, "flow-sde", producer=s.PPO_DENSE)
    config = dict(lock_sha256=lock["sha256"], policy_spec="tiny:ema", sampler="flow-sde", producer=s.PPO_DENSE)
    p.write_manifest(tmp_path / "manifest.json", lock)
    p.write_manifest(tmp_path / "collection.json", config)
    (tmp_path / "shards").mkdir()
    rows = []
    monkeypatch.setenv("MUJOCO_GL", "egl")
    for i, job in enumerate(jobs):
        row, data = rollout.run_episode(policy, env, job, True, render_on_demand=False)
        assert data["eef_position"][:, 0].tolist() == [0., 5.]
        assert data["m"].tolist() == [5, 2] and data["reward"].tolist() == [0, 1]
        assert row["progress_sha256"] == s.PROGRESS_SHA256
        row.update(trajectory=f"shards/{i}.npz", shard_id="one", host_cpu={"name": "fixture"},
                   modal_worker=dict(gpu=None, mujoco_gl="egl"), policy_spec=config["policy_spec"])
        np.savez(tmp_path / row["trajectory"], **data)
        rows.append(row)

    def validate(**changes):
        (tmp_path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        options = dict(collecting=True, behavior_sha256=policy.checkpoint_sha256, expected_sampler="flow-sde",
                       expected_producer=s.PPO_DENSE)
        return stage_recording(tmp_path, lock, **(options | changes))

    episodes, receipt = validate()
    assert len(episodes) == 4 and receipt["progress_sha256"] == s.PROGRESS_SHA256
    assert receipt["producer"] == s.PPO_DENSE
    with pytest.raises(ValueError, match="producer"):
        validate(expected_producer="ppo")
    rows[0]["progress_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="progress implementation"):
        validate()
    rows[0]["progress_sha256"] = s.PROGRESS_SHA256
    for change in (dict(bowl_pad_contacts=None), dict(bowl_pad_contacts=np.ones((2, 2))),
                   dict(initial_bowl_plate_z=np.ones((2, 2))), dict(done=[True, True]), dict(reward=[.1, 1])):
        np.savez(tmp_path / rows[-1]["trajectory"], **{k: v for k, v in (data | change).items() if v is not None})
        with pytest.raises(ValueError, match="progress field|settled start|outcomes"):
            validate()

    # Drive the vector subprocess's actual reset/step path without starting a subprocess.
    commands = iter([("reset", dict(jobs[0], _n_exec=5)), *[("step", np.zeros((5, 7)))] * 2])
    sent = []

    def receive():
        command = next(commands, None)
        if command is None:
            raise EOFError
        return command

    rollout._sim_worker(SimpleNamespace(recv=receive, send=sent.append, close=lambda: None), False, {})
    assert all(ok for ok, _ in sent)
    assert [response[-1]["eef_position"][0] for _, response in sent[1:]] == [0., 5.]


@pytest.mark.parametrize("final", [False, True])
def test_ppo_dense_ema_euler_with_strict_scoring_only(tmp_path, decision_env, monkeypatch, final):
    from methods import progress

    reference, env, reader = decision_env
    path = tmp_path / "ema.pt"
    reference.save(path, dict(stage2=s.fit_config(s.PPO_DENSE, 0, 1e-6, 2)))
    arm = dict(arm="ppo-dense:0", method=s.PPO_DENSE, spec=f"tiny:{path}")
    job = dict(suite=p.SUITE, task_id=0, init=["random", 42], noise_seed=17, verify_reset=True)
    ((spec, evaluation),), = bundles_for([job], [arm], set(), final=final)
    assert evaluation["sde"] is None and not evaluation.get("_progress") and evaluation["_strict_success"]
    actor = load_policy(spec, "cpu")
    assert type(actor) is TinyVLA and weights_hash(actor.model) == weights_hash(reference.model)

    def forbidden(*args, **kwargs):
        pytest.fail("Deployment requested privileged training data or stochastic sampling")

    monkeypatch.setattr(reader, "snapshot", forbidden)
    monkeypatch.setattr(progress, "from_recording", forbidden)
    monkeypatch.setattr(actor, "_sample_sde", forbidden)
    row, data = rollout.run_episode(actor, env, evaluation, False, render_on_demand=False)
    assert data is None and row["strict_success"] and row["success"] and "progress_sha256" not in row


def test_euler_shard_terminal_and_replica_identity(tiny_euler, monkeypatch):
    path, obs = tiny_euler
    policy = TinyVLA.load(path)
    monkeypatch.setattr(policy, "observe", lambda observations, _: observations)
    job = dict(suite=p.SUITE, task_id=2, init=["random", 42], noise_seed=17, max_steps=220,
               group_id="group", reset_seed=42, replica_id=1, _stage_record=True, _stage2_euler=True,
               record_images=True, _verify_noise=True)
    trace = rollout._Trace(job, True)
    trace.obs = {key: values[0] for key, values in obs.items()}
    trace.text, trace.limit, trace.pose_hash = "pick", 220, "pose"
    for result in ((trace.obs, 5, False, False), (None, 2, True, True)):
        with torch.inference_mode():
            prepared, proposals, actions, records = rollout._decide(policy, [trace])
        trace.accept(prepared[0], proposals[0], actions[0], result, records[0])
    row, shard = trace.finish(policy)
    validate_shard(shard, job, row, "v1")
    assert shard["selected_prefix"].dtype == np.float32 and "images" in shard and "z" in shard
    changed = dict(shard, successor_seed=shard["successor_seed"][::-1])
    with pytest.raises(ValueError, match="successor"):
        validate_shard(changed, job, row, "v1")
    with pytest.raises(ValueError, match="episode identity"):
        validate_shard(shard, dict(job, replica_id=2), row, "v1")

    fake = type("Replay", (), {"rows": lambda _, indices: iter([
        ({key: value[0] for key, value in shard.items() if value.ndim}, 0)])})()
    initialized = EulerPolicy(TinyVLA.load(path), "dsrl", 24)
    receipt = replay_compatibility(initialized, fake, dict(producer="v1", behavior_sha256=row["behavior_sha256"],
                                                         recording_sha256="b" * 64), [0])
    assert receipt["ratio_max_error"] == 0 and receipt["kl_max"] == 0

    eps = policy.sample_noise(1, torch.Generator().manual_seed(rollout.chunk_seed(job, 0)))
    assert row["noise_sha256"][0] == sha256(eps.numpy().tobytes()).hexdigest()


def test_base_and_edit_streams_ignore_batch_order_and_prior_episode_length(tiny_euler, monkeypatch):
    path, obs = tiny_euler
    policy = EulerPolicy(TinyVLA.load(path), "expo", 24)
    monkeypatch.setattr(policy, "observe", lambda observations, _: observations)

    def make(task, decisions=0):
        job = dict(suite=p.SUITE, task_id=task, init=["random", task + 40], noise_seed=112 + task,
                   _verify_noise=True)
        trace = rollout._Trace(job, True)
        trace.obs = {key: values[task] for key, values in obs.items()}
        trace.text, trace.latencies = "pick", [0.] * decisions
        return trace

    with torch.inference_mode():
        first, second = make(0), make(1, 2)
        _, _, _, records = rollout._decide(policy, [first, second])
        reordered = [make(1, 2), make(0)]
        _, _, _, again = rollout._decide(policy, reordered)
        solo = make(1, 2)
        _, _, _, singleton = rollout._decide(policy, [solo])
    assert first.noise_digests == reordered[1].noise_digests
    assert records[0]["edit_seed"] == again[1]["edit_seed"]
    assert second.noise_digests == reordered[0].noise_digests == solo.noise_digests
    assert records[1]["edit_noise_sha256"] == again[0]["edit_noise_sha256"] == singleton[0]["edit_noise_sha256"]
    assert records[0]["edit_noise_sha256"] != records[1]["edit_noise_sha256"]
