"""CPU fixtures for the combined experiment's Euler learners and production bundles."""
from dataclasses import asdict
from hashlib import sha256
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import protocols as p, rollout, stage2_evidence as gates, stage2_protocol as s
from core.policies import TinyVLA, count_feature_rows, load_policy, read_tiny, torch_save
from core.stage2_euler_data import OBS, validate_shard
from core.stage2_evaluate import bundles_for, deployment_metrics, pairing_reasons
from infra.modal_app import _mount_policies
from methods import dsrl, expo, stage2_euler_train as train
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


def raw_observation(obs):
    return {"observation.images.image": obs["images"][:1, 0],
            "observation.images.image2": obs["images"][:1, 1],
            "observation.state": obs["state"][:1]}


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


def test_nonfinite_losing_candidate_and_individual_target_heads(tiny_euler):
    path, obs = tiny_euler
    batch = {key: torch.from_numpy(value[:1]) for key, value in obs.items()}
    policy = EulerPolicy(TinyVLA.load(path), "expo", 24)
    eps = policy.sample_noise(1, torch.Generator().manual_seed(9))
    eta = rollout.edit_draw(8)
    # Corrupt just the edited row, which loses the tie even with a finite score.
    def corrupt(_, inputs, scores):
        scores[1, 0] = float("nan")

    with policy.critics.register_forward_hook(corrupt), pytest.raises(expo.NonfiniteCandidate):
        policy.act(batch, noise=eps, task_ids=[0], edit_noise=eta)
    values = dict(reward=torch.zeros(1), done=torch.tensor([False]), m=torch.tensor([5]))
    pair = ([0], torch.zeros(1, 34), eps[:, :5], eta)
    for head in (policy.target.first, policy.target.second):
        with torch.no_grad():
            head[-1].bias.fill_(float("inf"))
        with pytest.raises(expo.NonfiniteCandidate):
            train.targets_for(policy, values, pair)
        with torch.no_grad():
            head[-1].bias.zero_()
    with torch.no_grad():
        policy.actor.net[-1].bias[0] = float("nan")
    with pytest.raises(expo.NonfiniteCandidate):
        policy.act(batch, noise=eps, task_ids=[0], edit_noise=eta)


def test_ft_editor_motion_holds_base_features_and_draws_fixed(tmp_path, tiny_euler, monkeypatch):
    path, obs = tiny_euler
    gate_path = tmp_path / "gate.npz"
    np.savez(gate_path, **obs, m=np.full(64, 5))
    keys = dict(decisions=[dict(task=i % 10, reset=i, decision=0, chunk_seed=i, edit_seed=rollout.edit_seed(i))
                           for i in range(64)])
    gate = DeploymentGate(gate_path, keys, TinyVLA.load(path))
    policy = EulerPolicy(TinyVLA.load(path), "expo-ft", 24)
    with torch.no_grad():
        policy.actor.net[-1].weight.fill_(.01)
    initial = gate.measure(policy)
    original = policy.euler
    monkeypatch.setattr(policy, "euler", lambda *args: original(*args) + .125)
    movement = gate.movement(gate.measure(policy), initial)
    assert movement["actor_delta"] == 0 and movement["common_noise_base_delta"] > 0
    assert movement["parent_delta"] > 0
    with torch.no_grad():
        policy.actor.net[-1].bias[0] += 1
    assert gate.movement(gate.measure(policy), initial)["actor_delta"] > 0


def test_ft_zero_gradient_cannot_fake_expert_movement():
    from copy import deepcopy

    raw = torch.nn.Linear(256, 1, bias=False)
    with torch.no_grad():
        raw.weight.copy_(torch.linspace(-1., 1., 256))
    initial = {"weight": raw.weight.detach().clone()}
    optimizer = torch.optim.Adam(raw.parameters(), lr=1e-4)
    raw.weight.grad = torch.zeros_like(raw.weight)
    optimizer.step()
    deployed = deepcopy(raw)
    with torch.no_grad():
        for _ in range(200):
            deployed.weight.copy_(train.candidate_ema([deployed.weight], [raw.weight], s.SETTINGS["ema"])[0])
        assert bitwise(initial["weight"], deployed.weight)
        changed = deepcopy(raw)
        changed.weight.add_(.01)
    for actor, ema in ((raw, deployed), (changed, deployed), (raw, changed)):
        with pytest.raises(gates.GateError, match="expert movement"):
            train.expert_movement(initial, actor, ema)
    assert train.expert_movement(initial, changed, changed) == dict(raw_changed_expert_tensors=1,
                                                                   changed_expert_tensors=1)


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


@pytest.mark.parametrize("method", s.EULER_METHODS)
def test_run_updates_accept_journal_and_reject(tiny_euler, monkeypatch, method):
    from train import update_ema

    path, obs = tiny_euler
    policy = EulerPolicy(TinyVLA.load(path), method, 24)
    config = s.fit_config(method, 0, s.METHOD_RATES[method][0], 1)
    groups = components(policy, config["components"])
    size = 2 * s.ROLLOUT_BATCH

    class Replay:
        def rows(self, indices):
            return ((dict(chunk_seed=int(i)), 0) for i in indices)

        def batch(self, model, indices):
            batch = {key: torch.from_numpy(value[indices % 64]) for key, value in obs.items()}
            tasks = torch.as_tensor(indices % 10)
            z = torch.cat([train.base_draw(model, i) for i in indices])
            zero = torch.zeros_like(z)
            values = dict(features=model.base.features(batch), task_id=tasks, base_prefix=z[:, :5],
                          selected_prefix=z[:, :5], m=torch.full_like(tasks, 5), reward=torch.ones_like(tasks),
                          done=tasks != 0, z=z, mean_old=zero, log_std_old=zero, logp_old=dsrl.logprob(z, zero, zero),
                          advantage=torch.ones(len(indices)))
            return batch, values

    def demos(count, rng, **kwargs):
        for i in range(count):
            batch = {key: value[i] for key, value in obs.items()}
            yield dict(batch, task_id=i % 10, executed_count=5, demo_index=i), np.zeros((16, 7), np.float32), i

    replay = Replay()
    audit = train.CandidateAudit(policy, replay, np.arange(size))
    real_measure = audit.measure
    initial = policy.component_hashes()
    # Reference Stage 1 directly on the deployed modules, independent of optimizer groups.
    actor = torch.nn.ModuleList([policy.actor, policy.base.model] if method == "expo-ft" else [policy.actor])
    named = [(name, param) for name, param in actor.named_parameters() if param.requires_grad]
    expected = {name: param.detach().clone() for name, param in named}
    monkeypatch.setattr(s, "STEPS", 1)
    for reject in (False, True):
        before = policy.component_hashes()
        optimizer = torch.optim.Adam([dict(params=group, lr=config["components"][key]) for key, group in groups.items()])
        events = []
        metrics = dict(gpu="L4", decisions=size)
        monkeypatch.setattr(audit, "measure", (lambda: dict(real_measure(), kl=.0201)) if reject else real_measure)

        def run():
            return train.run_updates(policy, replay, SimpleNamespace(sample=demos), config, optimizer, groups,
                                     audit, time.perf_counter(), s.ROUND_SECONDS, metrics,
                                     lambda event: events.append(json.loads(json.dumps(event, allow_nan=False))))

        if reject:
            with pytest.raises(gates.GateError, match="accepted updates"):
                run()
            assert policy.component_hashes() == before
            assert events[0]["stop_reason"] == "kl_overshoot" and metrics["accepted_steps"] == 0
        else:
            trained, ema = run()
            update_ema(expected, actor, .999)
            for value, actual, (name, param) in zip(ema, trained, named, strict=True):
                assert actual is param, name
                assert bitwise(value, expected[name]), name
            assert policy.component_hashes()["actor"] != initial["actor"]
            if method != "dsrl":
                assert policy.component_hashes()["target_q"] != initial["target_q"]
        assert events == metrics["updates"] and len(events) == 1
        event, = events
        key = "prior_kl" if method == "dsrl" else "edit_saturation"
        assert key in event and key in event["minibatch"] and event["accepted"] is (not reject)
        assert metrics["component_seconds"] == event["component_seconds"]


def test_production_digest_and_46_arm_sequential_loader(tmp_path, tiny_euler, monkeypatch):
    path, obs = tiny_euler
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
    job = dict(suite=p.SUITE, task_id=0, init=["random", 42], noise_seed=17, verify_reset=True)
    bundle = bundles_for([job], arms, set(), final=True)
    seen = {}

    class FixtureEnv:
        def call(self, name):
            assert name == "_max_episode_steps"
            return [2]

        def step(self, action):
            assert action.shape == (1, 7) and np.isfinite(action).all()
            return None, 0., [False], [False], {}

        def close(self):
            pass

    def observe(policy, raw, text):
        seen[len(seen)] = id(policy)
        return {key: value[0] for key, value in obs.items()}

    monkeypatch.setattr(TinyVLA, "observe", observe)
    monkeypatch.setattr(rollout.envs, "make_env", lambda *_: FixtureEnv())
    raw = raw_observation(obs)
    monkeypatch.setattr(rollout.envs, "reset", lambda *_: raw)
    monkeypatch.setattr(rollout.envs, "task_text", lambda _: "pick")
    monkeypatch.setattr(rollout.envs, "settled_pose_hash", lambda _: "a" * 64)
    monkeypatch.setattr(rollout, "host_cpu", lambda: dict(flags_sha256="b" * 64))
    monkeypatch.setattr(rollout.envs, "progress_reader", lambda _: None)
    with rollout.evaluation_runner(local, "cpu", 1, False, sequential=True) as run:
        rows = list(run(bundle))
    episodes = [row for row, _, _ in rows]
    assert [row["arm"] for row in episodes] == list(s.FINAL_ARMS) and len(seen) == 46
    assert not pairing_reasons(episodes, job)
    assert episodes[0]["settled_obs_sha256"] == rollout._observation_hash(raw)
    assert episodes[0]["settled_obs_components"] == {
        key: rollout._observation_hash({key: value}) for key, value in raw.items()}
    for i, (arm, row) in enumerate(zip(arms, episodes, strict=True)):
        assert row["checkpoint_sha256"] == digests[arm["spec"]]
        assert row["episode_length"] == 2 and row["policy_calls"] == 1 and row["actions_sha256"]
        row["deployment"]["allocated_worker_seconds"] = row["worker_arm_seconds"]
        method = arm["method"]
        if method in ("dsrl", "expo"):
            assert seen[i] == seen[0]
        if method in s.EULER_METHODS:
            assert row["policy"] == method
    totals = deployment_metrics(episodes, arms)
    for arm in arms:
        method = arm["method"]
        info = totals[s.display_arm(arm["arm"])]
        assert info["prefix_passes"] == 1 and info["expert_calls"] == 10
        assert info["noise_head_calls"] == int(method == "dsrl")
        assert info["editor_calls"] == int(method in ("expo", "expo-ft"))
        assert info["q_scores"] == 4 * info["editor_calls"] and info["p50_decision_s"] > 0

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
    raw = raw_observation(obs)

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
    monkeypatch.setattr(rollout.envs, "settled_pose_hash", lambda _: "a" * 64)
    monkeypatch.setattr(rollout.envs, "progress_reader", lambda _: reader)
    monkeypatch.setattr(rollout.envs, "success_hold", lambda *a, **kw: [True] * 10)
    monkeypatch.setattr(TinyVLA, "observe", lambda *_: {k: v[0] for k, v in obs.items()})
    return policy, env, reader


def test_ppo_dense_round_two_recording_and_validator(tmp_path, decision_env, monkeypatch):
    check_flow_recording(tmp_path, decision_env, monkeypatch, s.PPO_DENSE)


def test_v1_flow_round_one_recording_and_validator(tmp_path, decision_env, monkeypatch):
    check_flow_recording(tmp_path, decision_env, monkeypatch, "v1")


def check_flow_recording(tmp_path, decision_env, monkeypatch, producer):
    from methods.recap import stage_recording

    policy, env, _ = decision_env
    jobs = [dict(suite=p.SUITE, task_id=0, init=["random", 42], max_steps=220, noise_seed=17 + i,
                 reset_seed=42, group_id="one", replica_id=i) for i in range(4)]
    if producer == "v1":
        monkeypatch.setattr(p, "V1_SHA256", policy.checkpoint_sha256)
        monkeypatch.setattr(s, "EPISODES", 4)
        pool = p.seal_manifest(seed=s.PILOT, jobs=jobs, round_one_group_ids=["one"])
        lock = s.round1_lock(pool, "flow-sde")
    else:
        lock = p.seal_manifest(stage=2, protocol="stage2-round2-v1", jobs=jobs)
        assert not any(j.get("_progress") for j in p.stage_collection_jobs(lock, "flow-sde", producer="ppo"))
    jobs = p.stage_collection_jobs(lock, "flow-sde", producer=producer)
    config = dict(lock_sha256=lock["sha256"], policy_spec="tiny:ema", sampler="flow-sde", producer=producer,
                  worker_source_sha256="a" * 64)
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
        raw = rollout.envs.reset(env, job["init"])
        assert row["settled_obs_components"] == {
            key: rollout._observation_hash({key: value}) for key, value in raw.items()}
        assert row["settled_obs_sha256"] == rollout._observation_hash(policy.observe(raw, "pick"))
        row.update(trajectory=f"shards/{i}.npz", shard_id="one", host_cpu={"flags_sha256": "b" * 64},
                   modal_worker=dict(gpu=None, mujoco_gl="egl"), policy_spec=config["policy_spec"],
                   worker_source_sha256=config["worker_source_sha256"])
        np.savez(tmp_path / row["trajectory"], **data)
        rows.append(row)

    def validate(**changes):
        (tmp_path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        options = dict(collecting=True, behavior_sha256=policy.checkpoint_sha256, expected_sampler="flow-sde",
                       expected_producer=producer)
        return stage_recording(tmp_path, lock, **(options | changes))

    pairing = []
    episodes, receipt = validate(pairing_out=pairing)
    assert len(episodes) == 4 and receipt["progress_sha256"] == s.PROGRESS_SHA256
    assert receipt["producer"] == producer
    for evidence in (pairing, receipt["pairing"]):
        for record, row in zip(evidence, rows, strict=True):
            assert record["host_cpu"] == row["host_cpu"]
            assert record["settled_obs_components"] == row["settled_obs_components"]
    components = rows[-1]["settled_obs_components"]
    rows[-1]["settled_obs_components"] = components | {"observation.state": "0" * 64}
    with pytest.raises(ValueError, match="settled reset"):
        validate()
    rows[-1]["settled_obs_components"] = components
    assert [row["chunks"] for row in pairing] == [[rollout.chunk_seed(job, i) for i in range(2)] for job in jobs]
    if producer == "v1":
        with pytest.raises(ValueError, match="pinned v1"):
            validate(behavior_sha256="0" * 64)
    rows[0]["worker_source_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="worker source"):
        validate()
    rows[0]["worker_source_sha256"] = config["worker_source_sha256"]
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
    bad = shard["edit_noise_sha256"].copy()
    bad[1] = "0" * 64
    with pytest.raises(ValueError, match="edit noise"):
        validate_shard(dict(shard, edit_noise_sha256=bad), job, row, "v1")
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

    # A mismatch on the first decision must not hide another field or the partial final chunk.
    shard["selected_prefix"][0, 0, 0] += 1
    shard["features"][0, 0] += 1
    shard["executed_actions"][1, 0, 0] += 1
    shard["executed_actions"][1, 2:] = 100  # Only two commands were executed.
    replay = SimpleNamespace(rows=lambda indices: (
        ({key: value[i] for key, value in shard.items() if value.ndim}, 0) for i in indices))
    with pytest.raises(gates.GateError, match="feature, prefix or command"):
        replay_compatibility(initialized, replay, dict(producer="v1"), [0, 1])
    diagnostics = replay_compatibility(initialized, replay, dict(producer="v1"), [0, 1], diagnose=True)
    assert [item["index"] for item in diagnostics] == [0, 1]
    assert [{key for key, diff in item["fields"].items() if diff["mismatch"]} for item in diagnostics] == [
        {"selected_prefix", "features"}, {"executed_actions"}]
    assert diagnostics[1]["fields"]["executed_actions"]["max_abs_diff"] == pytest.approx(1.)
    assert train.replay_difference(torch.tensor([-0.]), torch.tensor([0.])) == dict(mismatch=True, max_abs_diff=0.)

    eps = policy.sample_noise(1, torch.Generator().manual_seed(rollout.chunk_seed(job, 0)))
    assert row["noise_sha256"][0] == sha256(eps.numpy().tobytes()).hexdigest()


def test_v1_odd_head_vision_replays_bitwise_from_recorded_shards(tmp_path, tiny_euler, monkeypatch):
    from unittest.mock import patch

    from train import Config, MicroVLA

    path, _ = tiny_euler
    checkpoint, _ = read_tiny(path)
    # Use v1's actual projection dimensions. Two heads in tiny_euler would
    # use the fused encoder and skip the transposed self-attention input.
    cfg = Config(**(checkpoint["config"] | dict(image_size=96, vit_width=192, vit_heads=3)))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = MicroVLA(cfg)
    # A freshly initialized action expert otherwise ignores the prefix cache.
    with torch.no_grad():
        model.layers[0].action.attn_norm.modulation.bias[2 * cfg.expert_width:].fill_(1.)
    torch_save(path, dict(checkpoint, config=asdict(cfg), model=model.state_dict()))
    (tmp_path / "actor.pt").write_bytes(path.read_bytes())
    rng = np.random.default_rng(8)
    raw = {f"observation.images.{name}": rng.integers(256, size=(1, 128, 128, 3), dtype=np.uint8)
           for name in ("image", "image2")}
    raw["observation.state"] = rng.uniform(-1, 1, (1, 8))
    env = SimpleNamespace(call=lambda _: [2], step=lambda _: (raw, 0., [False], [False], {}), close=lambda: None)
    monkeypatch.setattr(rollout.envs, "make_env", lambda *_: env)
    monkeypatch.setattr(rollout.envs, "reset", lambda *_: raw)
    monkeypatch.setattr(rollout.envs, "task_text", lambda _: "pick")
    monkeypatch.setattr(rollout.envs, "settled_pose_hash", lambda _: "a" * 64)

    # Check the dispatch input too, even on BLAS builds where mm and bmm
    # happen to round identically. Do not hook the encoder (it affects dispatch).
    projections = []
    linear = torch.nn.functional.linear

    def capture(x, weight, bias=None):
        result = linear(x, weight, bias)
        if weight.shape == (576, 192):
            assert torch.is_inference_mode_enabled() and weight.t().requires_grad
            assert x.shape == (144, 2, 192) and not x.is_contiguous()
            projections.append(result)
        return result

    jobs = [dict(suite=p.SUITE, task_id=0, init=["random", 42], noise_seed=17 + i,
                 reset_seed=42, group_id="one", replica_id=i) for i in range(4)]
    folder = tmp_path / "rollouts"
    folder.mkdir()
    shards = {}
    runner = rollout.Runner(f"tiny:{path}", "cpu", render_on_demand=False)
    try:
        for job in p.stage_collection_jobs(dict(protocol=p.STAGE2_ROUND1["euler"], jobs=jobs), "euler"):
            with patch.object(torch.nn.functional, "linear", capture):
                row, data, _ = runner.run(job, record=True)
            shard = folder / f"{job['replica_id']}.npz"
            shard.write_bytes(data)
            shards[shard.name] = s.digest(shard)
    finally:
        runner.close()
    collected, projections = projections, []
    assert len(collected) == len(jobs)
    recorded = rollout.read_trajectory(data)
    validate_shard(recorded, job, row, "v1")
    assert recorded["images"].dtype == np.uint8 and recorded["state"].dtype == np.float32
    np.savez(tmp_path / "gate.npz", **{k: np.repeat(recorded[k], 64, axis=0) for k in (*OBS, "m")})
    keys = p.seal_manifest(decisions=[dict(task=i % 10, reset=i, decision=0, chunk_seed=i,
                                           edit_seed=rollout.edit_seed(i)) for i in range(64)])
    p.write_manifest(tmp_path / "gate-keys.json", keys)
    monkeypatch.setattr(p, "V1_SHA256", s.digest(path))
    monkeypatch.setattr(s, "EPISODES", len(jobs))
    recording = dict(producer="v1", behavior_sha256=p.V1_SHA256, recording_sha256="b" * 64,
                     decisions=len(jobs), shards=shards, shard_order=list(shards))
    inputs = dict(recording=recording, actor_sha256=p.V1_SHA256, config=s.fit_config("dsrl", 100, 1e-5, 0),
                  gate_pack_sha256=s.digest(tmp_path / "gate.npz"),
                  gate_keys_sha256=s.digest(tmp_path / "gate-keys.json"))
    _, gate, policy, replay = train.prepare_euler_replay(inputs, tmp_path)
    assert not any(param.requires_grad for param in policy.base.model.parameters())
    with patch.object(torch.nn.functional, "linear", capture):
        receipt = replay_compatibility(policy, replay, recording, np.arange(len(jobs)))
    assert receipt["checked_decisions"] == len(jobs)
    assert all(bitwise(a, b) for a, b in zip(collected, projections, strict=True))
    assert not any(param.requires_grad for param in policy.base.model.parameters())
    bundle = tmp_path / "initialized.pt"
    policy.save(bundle, {})
    measured = gate.measure(load_policy(f"stage2-euler:{bundle}", "cpu"), zero=True)
    assert all(bitwise(a, b) for a, b in zip(measured[:2], gate.reference[:2], strict=True))


def test_shared_recording_uses_one_prefix_and_counts_fit_extractions(tiny_euler, monkeypatch):
    path, obs = tiny_euler
    v1 = TinyVLA.load(path)
    job = dict(suite=p.SUITE, task_id=0, init=["random", 42], noise_seed=17, _stage2_euler=True)
    trace = rollout._Trace(job, True)
    trace.text, trace.obs = "pick", {key: value[0] for key, value in obs.items()}
    monkeypatch.setattr(v1, "observe", lambda raw, _: raw)
    batch = v1.collate([trace.obs])
    noise = train.base_draw(v1, rollout.chunk_seed(job, 0))
    native, commands = v1.act(batch, noise=noise)
    original = v1.model.prefix_cache
    calls = []

    def prefix(*args):
        assert not trace.latencies
        calls.append(True)
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(v1.model, "prefix_cache", prefix)
        _, proposal, actions, records = rollout._decide(v1, [trace])
    assert calls == [True] and len(trace.latencies) == 1
    assert bitwise(native, proposal) and bitwise(commands[:, :5], actions)
    metrics = {}
    with count_feature_rows(metrics):
        assert bitwise(v1.features(batch)[0], records[0]["features"])
        TinyVLA.load(path).features(batch)
    v1.features(batch)
    assert metrics["fit_feature_rows"] == dict(cpu=2, cuda=0)


def test_cross_worker_replay_binds_gate_and_real_exports(tmp_path, tiny_euler):
    from infra.modal_stage2_replay import check_replay, singleton_hashes

    path, obs = tiny_euler
    np.savez(tmp_path / "gate.npz", **obs, m=np.full(64, 5))
    keys = p.seal_manifest(decisions=[dict(task=i % 10, chunk_seed=i, edit_seed=rollout.edit_seed(i))
                                     for i in range(64)])
    p.write_manifest(tmp_path / "gate-keys.json", keys)
    for method in s.EULER_METHODS:
        EulerPolicy(TinyVLA.load(path), method, 24).save(tmp_path / f"{method}.pt", {})
    digests = {name: s.digest(tmp_path / name) for name in (
        "gate.npz", "gate-keys.json", *(method + ".pt" for method in s.EULER_METHODS))}
    hashes = singleton_hashes(tmp_path, digests)
    result = dict(source_sha256="approved", artifacts=digests, cpu_inference={"threads": 2}, hashes=hashes)
    workers = {role: dict(result, role=role) for role in ("collector", "l4")}
    check_replay(workers, digests, "approved")
    changed = dict(hashes, expo=[*hashes["expo"][:-1], "f" * 64])
    for mismatch in (dict(hashes=changed), dict(cpu_inference={"threads": 1}), dict(source_sha256="changed"),
                     dict(artifacts={}), dict(role="collector")):
        with pytest.raises(ValueError, match="replay mismatch"):
            check_replay(dict(workers, l4=workers["l4"] | mismatch), digests, "approved")
    with pytest.raises(ValueError, match="artifact digest"):
        singleton_hashes(tmp_path, digests | {"expo.pt": "f" * 64})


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
