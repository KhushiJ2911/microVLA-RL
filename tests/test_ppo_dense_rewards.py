from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import protocols as p, stage2_data, stage2_evidence as gates, stage2_protocol as s
from methods import ppo, ppo_dense, progress
from methods.recap import Episode


def episode(n, success):
    row = dict(progress_sha256=ppo_dense.PROGRESS_SHA256, policy_calls=n, success=success)
    data = {key: np.zeros((n, *shape), dtype=bool if key == "bowl_pad_contacts" else float)
            for key, shape in progress.FIELDS.items()}
    data["eef_position"][:, 0] = np.linspace(.2, 0, n)
    data["bowl_pad_contacts"][-1] = True
    data.update(reward=np.zeros(n, dtype=int), done=np.arange(n) == n - 1, m=np.full(n, 5))
    data["reward"][-1] = int(success)
    return row, data


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("n", [1, 4, 44])
def test_pbrs_telescopes_from_each_decision(n, success):
    row, data = episode(n, success)
    if n < 44:
        data["m"][-1] = 2
    if n > 1:
        data["bowl_pad_contacts"][0] = True
    phi = progress.from_recording(data)
    sparse = data["reward"].copy()
    rewards = ppo_dense.decision_rewards(row, data)
    np.testing.assert_array_equal(data["reward"], sparse)
    if n > 1:
        assert rewards[0] < 0
    assert rewards.shape == (n,)
    np.testing.assert_allclose(rewards[:-1], phi[1:] - phi[:-1])
    assert rewards[-1] == pytest.approx(float(success) - phi[-1])
    np.testing.assert_allclose(rewards[::-1].cumsum()[::-1], float(success) - phi, atol=1e-14)
    values = np.linspace(.2, .8, n)
    np.testing.assert_allclose(ppo.terminal_gae(rewards, data["done"], values - phi, reward_mode="dense"),
                               ppo.terminal_gae(sparse, data["done"], values), atol=1e-14)


def test_pin_checks_source_and_episode_independently(monkeypatch):
    row, data = episode(2, True)
    assert progress.version_sha256() == ppo_dense.PROGRESS_SHA256
    changed = ppo_dense.PROGRESS_SHA256[:8] + "0" * 56
    with pytest.raises(ValueError, match="pinned"):
        ppo_dense.decision_rewards(dict(row, progress_sha256=changed), data)
    monkeypatch.setattr(progress, "version_sha256", lambda: changed)
    with pytest.raises(ValueError, match="pinned"):
        ppo_dense.decision_rewards(row, data)


@pytest.mark.parametrize("field", tuple(progress.FIELDS))
def test_every_decision_needs_geometry(field):
    row, data = episode(3, False)
    data[field] = data[field][:-1]
    with pytest.raises(ValueError, match=field):
        ppo_dense.decision_rewards(row, data)


def test_validation_and_zero_potential_equivalence(monkeypatch):
    row, data = episode(3, True)
    monkeypatch.setattr(progress, "from_recording", lambda _: np.zeros(3))
    rewards, targets, _ = ppo_dense.labels(row, data)
    np.testing.assert_array_equal(targets, np.ones(3))
    np.testing.assert_array_equal(rewards, data["reward"])
    values = [.1, .2, .3]
    np.testing.assert_array_equal(ppo.terminal_gae(rewards, data["done"], values, reward_mode="dense"),
                                  ppo.terminal_gae(data["reward"], data["done"], values))
    for bad in ([1, 0, 1], [0, 0, .5], [0, 0, 0]):
        with pytest.raises(ValueError, match="sparse"):
            ppo_dense.labels(row, dict(data, reward=np.asarray(bad)))
    for mode in ("sparse", "dense"):
        with pytest.raises(ValueError, match="complete"):
            ppo.terminal_gae(rewards, [True, False, True], values, reward_mode=mode)
    with pytest.raises(ValueError, match="complete"):
        ppo.terminal_gae([.1, -.1, 1], data["done"], values)


def test_dense_critic_fits_shaped_targets_without_geometry_features(tmp_path):
    episodes, paths, inputs, seen, targets = [], [], [], [], []
    for i in range(10):
        n = 1 + i % 3
        row, data = episode(n, i % 2 == 0)
        data["eef_position"][0, 0] = i / 10
        path = tmp_path / f"{i}.npz"
        np.savez(path, **data)
        paths.append(path)
        episodes.append(Episode(str(path), 0, i, p.V1_SHA256, row["success"], n, n * 5, 220))
        targets.extend(float(row["success"]) - progress.from_recording(data))
        inputs.append(dict.fromkeys(("images", "state", "tokens"), np.full((n, 1), i, np.float32)))

    def extract(batch):
        assert set(batch) == {"images", "state", "tokens"}
        seen.extend(batch["state"].flatten().tolist())
        return batch["state"]

    ends = np.cumsum([ep.decisions for ep in episodes])
    replay = SimpleNamespace(shards=paths, ends=ends, starts=np.r_[0, ends[:-1]], _load=inputs.__getitem__)
    adv, report = ppo.advantages(SimpleNamespace(device=torch.device("cpu"), features=extract), replay,
                                 episodes, 100, reward_mode="dense", progress_sha256=s.PROGRESS_SHA256)
    assert seen == [i for i, ep in enumerate(episodes) for _ in range(ep.decisions)]
    assert report["target_sha256"] == ppo.array_hash(targets)
    assert report["advantage_sha256"] == ppo.array_hash(adv)
    assert report["feature_passes"] == 1 and report["solves"] == 5
    assert report["predictions"] == len(seen) and report["raw_advantage_sd"] > 0
    assert sum(cell["terminal_count"] for cell in report["increments"]) == len(episodes)
    assert all(cell["mean_terminal_increment"] < 0 for cell in report["increments"])
    assert "brier" not in report and 0 <= report["mse"] <= 2.89


def test_mse_above_one_and_sparse_validation():
    x, targets = np.ones((5, 1)), np.array([-.7, 1., 1., 1., 1.])
    predicted, report = ppo.cross_fit(x, targets, np.arange(5), reward_mode="dense")
    assert np.all((predicted >= -.7) & (predicted <= 1))
    assert report["folds"][0]["mse"] == pytest.approx(2.89)
    assert report["folds"][0]["mean_baseline_mse"] == pytest.approx(2.89)
    with pytest.raises(ValueError, match="critic"):
        ppo.cross_fit(x, targets, np.arange(5))
    with pytest.raises(ValueError, match="critic"):
        ppo.cross_fit(x, targets - .1, np.arange(5), reward_mode="dense")


def test_original_pool_import_selects_only_locked_groups(tmp_path, monkeypatch):
    from core.rollout import SETTLED_FIELDS, chunk_seed

    lock = p.stage_locks(list(range(50)), {}, p.FINAL_PER_TASK)["pools"]["pools"]["0"]

    def pairing(job):
        return dict(task=job["task_id"], reset=job["reset_seed"], replica=job["replica_id"],
                    group=job["group_id"], noise_seed=job["noise_seed"],
                    chunks=[chunk_seed(job, i) for i in range(2)],
                    **{field: p.manifest_sha256(dict(field=field, init=job["init"])) for field in SETTLED_FIELDS})

    episodes = [Episode(f"{job['reset_seed']}-{job['replica_id']}.npz", job["task_id"], job["reset_seed"],
                        p.V1_SHA256, True, 2, 10, 220) for job in lock["jobs"]]
    receipt = dict(sha256="a" * 64, sampler="flow-sde", progress_sha256=s.PROGRESS_SHA256,
                   shard_sha256={ep.shard: "b" * 64 for ep in episodes})
    (tmp_path / "results.jsonl").touch()

    def validate(directory, original, *, pairing_out):
        assert original == lock and len(original["jobs"]) == 1600
        pairing_out.extend(pairing(job) for job in original["jobs"])
        return episodes, receipt

    monkeypatch.setattr(stage2_data, "stage_recording", validate)
    index = stage2_data.round1_index(tmp_path, lock)
    flow_lock = s.round1_lock(lock, "flow-sde")
    expected = [pairing(job) for job in flow_lock["jobs"]]
    assert len(index["shards"]) == 800 and set(index["shards"]) == {
        f"{row['reset']}-{row['replica']}.npz" for row in expected}
    assert index["pairing"] == expected
    assert index["pairing_sha256"] == p.manifest_sha256(dict(pairing=expected))
    assert index["progress_sha256"] == s.PROGRESS_SHA256
    selected = [ep for ep in episodes if ep.shard in index["shards"]]
    fresh = stage2_data.recording_index(selected, dict(receipt, producer="v1"), flow_lock)
    assert fresh["progress_sha256"] == s.PROGRESS_SHA256
    for method in s.FLOW_METHODS:
        config = s.fit_config(method, 0, 1e-6, 1)
        gates.behavior_identity(config, p.V1_SHA256, p.V1_SHA256, fresh, None)
        with pytest.raises(gates.GateError, match="producer"):
            gates.behavior_identity(config, p.V1_SHA256, p.V1_SHA256, index, None)
    receipt["progress_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned"):
        stage2_data.recording_index(selected, dict(receipt, producer="v1"), flow_lock)
    with pytest.raises(ValueError, match="pinned"):
        stage2_data.round1_index(tmp_path, lock)


def test_dense_behavior_and_budget_are_pinned():
    assert s.METHOD_RATES[s.PPO_DENSE] == s.METHOD_RATES["ppo"] == (1e-6, 3e-7, 3e-6)
    dense, sparse = [s.fit_config(method, 0, 1e-6, 2) for method in (s.PPO_DENSE, "ppo")]
    assert dense == dict(sparse, method=s.PPO_DENSE, progress_sha256=s.PROGRESS_SHA256, reward_mode="dense")
    assert (dense["steps"], dense["max_attempts"], dense["round_seconds"], dense["full_seconds"]) == (200, 200, 1800, 3600)
    assert (dense["rollout_batch"], dense["demo_batch"]) == (48, 16)
    sha = "a" * 64
    parent = dict(checkpoint_sha256=sha, inputs=dict(config=dict(dense, round=1)))
    index = dict(sampler="flow-sde", behavior_sha256=sha, producer=s.PPO_DENSE, progress_sha256=s.PROGRESS_SHA256)
    gates.behavior_identity(dense, sha, sha, index, parent)
    for change in (dict(producer="ppo"), dict(progress_sha256=None), dict(sampler="euler"), dict(behavior_sha256=p.V1_SHA256)):
        with pytest.raises(gates.GateError):
            gates.behavior_identity(dense, sha, sha, index | change, parent)


def test_zero_phi_reproduces_sparse_round_on_common_support(tmp_path, monkeypatch):
    # Constant features keep both fitted predictions inside the common clipping interval.
    paths, episodes = [], []
    for i in range(5):
        path = tmp_path / f"{i}.npz"
        row, data = episode(2, bool(i % 2))
        np.savez(path, **data)
        paths.append(path)
        episodes.append(Episode(str(path), 0, i, p.V1_SHA256, row["success"], 2, 10, 220))
    obs = dict.fromkeys(("images", "state", "tokens"), np.ones((2, 1), np.float32))
    replay = SimpleNamespace(shards=paths, starts=np.arange(0, 10, 2), ends=np.arange(2, 11, 2),
                             _load=lambda _: obs)
    policy = SimpleNamespace(device=torch.device("cpu"), features=lambda batch: batch["state"])
    sparse, a = ppo.advantages(policy, replay, episodes, 100)
    monkeypatch.setattr(progress, "from_recording", lambda _: np.zeros(2))
    dense, b = ppo.advantages(policy, replay, episodes, 100, reward_mode="dense", progress_sha256=s.PROGRESS_SHA256)
    assert a["prediction_sha256"] == b["prediction_sha256"] and a["brier"] == b["mse"]
    np.testing.assert_array_equal(dense, sparse)
