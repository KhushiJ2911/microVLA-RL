from io import BytesIO
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from methods import dsrl
from core import evaluate
from methods import grpo
from infra.modal_app import slim_checkpoint
from infra.modal_posttrain import build_rollout_pack
from core.policies import TinyVLA, checkpoint_digest, dsrl_digest, load_policy, torch_save
from core.protocols import evaluation_jobs, training_jobs
from scripts.rl_loop import metrics_for, run_loop
from core.rollout import Results, _Trace, _decide, chunk_seed, shard_metadata, trajectory_bytes
from test_posttrain import synthetic_replay  # noqa: F401
from test_rl_loop import loop_args


def test_initial_noise_matches_112_base_coordinates():
    actor = dsrl.NoisePolicy(4, 16, 7)
    base = SimpleNamespace(horizon=16, model_config=SimpleNamespace(action_dim=7))
    generator = torch.Generator().manual_seed(73)
    eps = TinyVLA.sample_noise(base, 3, generator)
    replay = TinyVLA.sample_noise(base, 3, torch.Generator().manual_seed(73))
    record = actor.sample(torch.ones(3, 4, dtype=torch.float16), torch.arange(3), eps)
    assert torch.equal(record["z"], replay)
    assert torch.equal(record["mean_old"], torch.zeros_like(eps))
    assert torch.equal(record["log_std_old"], torch.zeros_like(eps))
    torch.testing.assert_close(record["logp_old"], torch.distributions.Normal(0., 1.).log_prob(eps).sum((1, 2)))


def test_stage2_fixed_noise_joint_gaussian_kl_and_likelihood():
    eps = torch.linspace(-1, 1, 112).reshape(1, 16, 7)
    old_mean = torch.zeros_like(eps)
    new_mean = torch.full_like(eps, .25)
    unit_log_std = torch.zeros_like(eps)
    kl = dsrl.gaussian_kl(old_mean, unit_log_std, new_mean, unit_log_std)
    torch.testing.assert_close(kl, torch.tensor([112 * .25**2 / 2]))
    log_ratio = dsrl.logprob(eps, new_mean, unit_log_std) - dsrl.logprob(eps, old_mean, unit_log_std)
    torch.testing.assert_close(log_ratio, -kl, atol=1e-5, rtol=0)


@torch.inference_mode()
def test_batched_wrapper_matches_euler_and_records_compact_shards(tmp_path, synthetic_replay, monkeypatch):
    base, _, _, data = synthetic_replay
    base_spec = f"tiny:{base}"
    head = tmp_path / "noise.pt"
    dsrl.initialize(base_spec, head, 3)
    spec = f"dsrl:{base_spec}@{head}"
    policy = load_policy(spec, "cpu")
    slim = tmp_path / "slim.pt"
    original_digest = slim_checkpoint(base, slim)
    mounted = load_policy(f"dsrl:tiny:{slim}@{head}", "cpu", base_sha256=original_digest)
    assert mounted.checkpoint_sha256 == policy.checkpoint_sha256
    with pytest.raises(ValueError, match="different TinyVLA"):
        load_policy(f"dsrl:tiny:{slim}@{head}", "cpu")
    assert all(not p.requires_grad for p in policy.base.parameters())

    for model in (policy, policy.base):
        monkeypatch.setattr(model, "observe", lambda obs, _: obs)
    jobs = [dict(job, sde=None, _fingerprint=True, max_steps=15)
            for job in training_jobs(-1, 1, 1, 1, tasks=[0])[:2]]
    jobs[1]["record_images"] = True
    def make_traces():
        traces = [_Trace(job, record=True) for job in jobs]
        for trace in traces:
            trace.obs = {key: data[key][0] for key in ("images", "state", "tokens")}
            trace.text, trace.limit, trace.pose_hash = "pick", 15, "pose"
        return traces

    traces = make_traces()
    prepared, proposals, actions, records = _decide(policy, traces)
    _, base_proposals, base_actions, _ = _decide(policy.base, make_traces())
    assert torch.equal(proposals, base_proposals)
    np.testing.assert_array_equal(actions, base_actions)
    with Results(tmp_path / "results") as results:
        for i, trace in enumerate(traces):
            trace.accept(prepared[i], proposals[i], actions[i], (None, 1, i == 0, True), records[i])
            row, shard = trace.finish(policy)
            assert shard["features"].dtype == np.float16
            assert (("images" in shard) == (i == 1)) and row["record_images"] == (i == 1)
            assert shard["replica_id"].item() == i
            assert shard["group_id"].item() == jobs[i]["group_id"]
            assert shard["reset_seed"].item() == jobs[i]["reset_seed"]
            assert shard["behavior_sha256"].item() == policy.checkpoint_sha256
            expected_seed = chunk_seed(jobs[i], 0)
            assert shard["chunk_seed"].item() == expected_seed
            np.testing.assert_array_equal(shard["z"], policy.sample_noise(
                1, torch.Generator().manual_seed(expected_seed)).numpy())
            results.commit(dict(row, policy_spec=spec), trajectory_bytes(shard))
        assert not list(results.pending(spec, jobs, record=True))
        with_images = dict(jobs[0], record_images=True)
        assert list(results.pending(spec, [with_images], record=True)) == [with_images]
        head.write_bytes(b"changed noise checkpoint")
        with pytest.raises(ValueError, match="Checkpoint changed"):
            list(results.pending(spec, jobs))


def test_cpu_update_replays_group_advantages_and_improves_toy_loss(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(5)
    actor = dsrl.NoisePolicy(4, 16, 7)
    rollout_dir = tmp_path / "rollouts"
    rollout_dir.mkdir()
    torch_save(tmp_path / "noise.pt", actor.checkpoint("base"))
    behavior = dsrl_digest("base", checkpoint_digest(tmp_path / "noise.pt"))
    rewards = [1, 1, 0, 0]
    lengths = [170, 86, 170, 86]
    for replica, (reward, length) in enumerate(zip(rewards, lengths, strict=True)):
        eps = torch.zeros(length, 16, 7)
        eps[:, 0, 0] = 1 if reward else -1
        features = torch.full((length, 4), 0.25, dtype=torch.float16)
        with torch.no_grad():
            transition = actor.sample(features, torch.zeros(length, dtype=torch.long), eps)
        record = {key: value.numpy() for key, value in transition.items()}
        record.update(task_id=np.zeros(length, dtype=np.int64), reward=[0] * (length - 1) + [reward],
                      done=[False] * (length - 1) + [True], group_id="0:0:1", replica_id=replica, reset_seed=1,
                      settled_pose_sha256="pose", settled_obs_sha256="obs", behavior_sha256=behavior,
                      images=np.zeros((length, 2, 3, 16, 16), dtype=np.uint8))
        (rollout_dir / f"{replica}.npz").write_bytes(trajectory_bytes(record))
    batch, group_metrics, episodes = dsrl.replay_batch([rollout_dir], behavior)
    assert episodes == 4 and group_metrics["mixed_groups/task_0"] == 1
    np.testing.assert_array_equal(batch["advantage"], np.repeat(grpo.group_advantages(rewards), lengths))
    starting_loss, metrics, log_ratio = dsrl.objective(actor, batch)
    assert torch.equal(log_ratio.exp(), torch.ones_like(log_ratio))
    assert metrics["kl_old"] == metrics["kl_prior"] == 0.
    pack = tmp_path / "rollouts.zip"
    assert build_rollout_pack([rollout_dir], "dsrl", pack)["kept_decisions"] == sum(lengths)
    with ZipFile(pack) as archive:
        shard = archive.read(archive.namelist()[0])
        with np.load(BytesIO(shard), allow_pickle=False) as data:
            assert "images" in data and "features" in data
            assert shard == sorted(rollout_dir.glob("*.npz"))[0].read_bytes()
    checkpoint, metrics, history, _ = dsrl.train_on_cpu(tmp_path, behavior, dict(max_steps=3, epochs=2))
    assert len(history) == metrics["minibatches"] == 3
    assert metrics["ratio_max_error"] == 0. and not metrics["early_stop"]
    assert metrics["loss"] < starting_loss.item()
    trained = dsrl.NoisePolicy.from_checkpoint(torch.load(BytesIO(checkpoint), weights_only=True))
    assert trained(batch["features"], batch["task_id"])[0][:, 0, 0].mean() > 0.
    assert not trained.log_std.requires_grad and torch.equal(trained.log_std, torch.zeros_like(trained.log_std))
    assert all(step["kl_old"] <= dsrl.KL_STOP for step in history)


def test_dsrl_rolls_back_final_overshooting_step_and_nonfinite_candidate(monkeypatch):
    policy = dsrl.NoisePolicy(4, 16, 7)
    features = torch.full((512, 4), .25)
    tasks = torch.arange(512) % 10
    advantage = torch.ones(512)
    batch = dict(policy.sample(features, tasks, torch.ones(512, 16, 7)), task_id=tasks, advantage=advantage)
    before = {key: tensor.clone() for key, tensor in policy.state_dict().items()}
    result, history = dsrl.update(policy, batch, max_steps=1, kl_max=0.)
    assert result["accepted_steps"] == 0 and history[0]["stop_reason"] == "kl_overshoot"
    assert history[0]["kl"] > 0.
    torch.testing.assert_close(policy.state_dict(), before, rtol=0, atol=0)

    step = torch.optim.Adam.step
    def corrupt_candidate(opt):
        step(opt)
        with torch.no_grad():
            policy.mean[-1].bias.fill_(float("nan"))

    monkeypatch.setattr(torch.optim.Adam, "step", corrupt_candidate)
    result, history = dsrl.update(policy, batch, max_steps=1)
    assert result["accepted_steps"] == 0 and history[0]["stop_reason"] == "nonfinite_weights"
    torch.testing.assert_close(policy.state_dict(), before, rtol=0, atol=0)


def test_dsrl_preserves_legacy_std_and_accepts_explicit_learned_std():
    policy = dsrl.NoisePolicy(4, 16, 7, fixed_std=False)
    with torch.no_grad():
        policy.log_std.fill_(.1)
    state = policy.checkpoint("base")
    del state["config"]["fixed_std"]
    restored = dsrl.NoisePolicy.from_checkpoint(state)
    assert restored.log_std.requires_grad
    torch.testing.assert_close(restored.log_std, policy.log_std)
    with pytest.raises(ValueError, match="unit std"):
        restored.set_fixed_std(True)


def test_loop_keeps_grpo_manifests_and_resumes_on_budget(tmp_path, synthetic_replay):
    base, _, _, _ = synthetic_replay
    config = tmp_path / "config"
    config.mkdir()
    args = loop_args(config)
    args.base, args.mode = f"tiny:{base}", "dsrl"
    args.groups_per_task = args.hard_groups_per_task = 1
    args.include_previous, args.demo_frac, args.budget = False, 0, .2
    specs, batches, updates = [], [], []

    def collect(results, spec, jobs, *, record, **_):
        specs.append(spec)
        batches.append(jobs)
        assert record
        for job in jobs:
            results.commit(dict(job, policy_spec=spec, checkpoint_sha256=dsrl_digest(
                checkpoint_digest(base), checkpoint_digest(spec.rpartition("@")[2])),
                success=True, modal_cost=.01, settled_pose_sha256="pose", settled_obs_sha256="obs"), b"record")

    def train(settings, *, quiet):
        updates.append(settings.base)
        stats = dict(cpu_seconds=1., modal_cost=.1, kept_decisions=40, rollout_pack_bytes=1024,
                     dsrl_metrics={"dsrl/kl_prior": .001})
        settings.out.mkdir(parents=True)
        (settings.out / "latest.pt").write_bytes(b"updated actor")
        (settings.out / "training.json").write_text(json.dumps(stats))
        (settings.out / "train.log").write_text("")
        return stats

    assert "train" not in run_loop(args, collect=collect, train=train)["rounds"][0]
    args.budget = 2.
    state = run_loop(args, collect=collect, train=train)
    assert len(specs) == 2 and updates == specs
    assert specs[1] == f"dsrl:{args.base}@{args.out / 'round-000/train/latest.pt'}"
    for round_index, batch in enumerate(batches):
        expected = training_jobs(round_index, args.seed, 1, 1)
        manifest = (args.out / f"round-{round_index:03d}" / "manifest.json").read_text()
        assert manifest == json.dumps(expected, indent=2, sort_keys=True) + "\n"
        assert batch == [{key: value for key, value in job.items() if key != "sde"} for job in expected]
    assert metrics_for(state, 1)["dsrl/kl_prior"] == .001
    assert run_loop(args, collect=collect, train=train) == state


def test_paired_dev_sanity_subset(tmp_path, monkeypatch):
    batches = []

    def collect(results, bundles, *_args, **_kwargs):
        batches.extend(bundles)
        for bundle in bundles:
            metadata = shard_metadata()
            for spec, job in bundle:
                results.commit(dict(job, **metadata, policy_spec=spec, checkpoint_sha256=None, success=True,
                                    task_text="pick", init_index=job["init"][1] if job["init"][0] == "bench" else None,
                                    settled_pose_sha256="pose", settled_obs_sha256="obs", trajectory_sha256="same"))

    monkeypatch.setattr(evaluate, "collect_evaluation_local", collect)
    arms = ("tiny:base.pt", "dsrl:tiny:base.pt@noise.pt")
    evaluate.main(["--policy", *arms, "--protocol", "dev", "--dev-limit", "1",
                   "--out", str(tmp_path), "--wandb", "disabled"])
    dev = evaluation_jobs("dev")
    assert batches == [[(spec, dict(dev[i], _fingerprint=True, replicate=0, _eval=True, sde=None, _verify_noise=False)) for spec in arms]
                       for i in (0, 200)]
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["paired"][f"{arms[0]} vs {arms[1]}"]["trajectories"] == dict(compared=2, identical=2)
