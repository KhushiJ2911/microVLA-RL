from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import evaluate
from methods import grpo
from core import rollout
from infra.modal_posttrain import build_rollout_pack
from core.policies import FLOW_SDE, SDE_FIELDS, gaussian_logprob, load_policy, read_tiny
from core.protocols import evaluation_jobs, training_jobs
from core.rollout import _Trace, _decide, chunk_seed, job_key, trajectory_bytes
from test_posttrain import synthetic_replay  # noqa: F401
from test_sft import demo_cache  # noqa: F401


def observations(data):
    return [{k: data[k][i] for k in ("images", "state", "tokens")} for i in range(len(data["state"]))]


def test_euler_identity_and_sde_replay(synthetic_replay):
    base, _, _, data = synthetic_replay
    policy = load_policy(f"tiny:{base}", "cpu")
    batch = policy.collate(observations(data))
    generator = torch.Generator().manual_seed(17)
    noise = policy.sample_noise(len(data["state"]), generator)
    original = policy.adapter.predict_action_chunk({"tiny_inputs": tuple(batch.values())}, noise=noise, num_steps=10)
    proposal, action = policy.act(batch, noise=noise, sde=None)
    torch.testing.assert_close(proposal, original, rtol=0, atol=0)
    np.testing.assert_array_equal(action, policy.act(batch, noise=noise)[1])

    seeds = [7, 41, 31]
    generators = [torch.Generator().manual_seed(s) for s in seeds]
    hybrid, _, record = policy.act(batch, noise=noise, generator=generators, sde=FLOW_SDE)
    assert set(record) == set(SDE_FIELDS)
    assert all(record[k].dtype == torch.float32 for k in SDE_FIELDS if k != "t_index")
    assert torch.all((record["t_index"] >= 1) & (record["t_index"] <= 9))
    torch.testing.assert_close(record["s2"], 0.009 * (10 - record["t_index"]) / record["t_index"])
    logp, kl = policy.logprob(batch, record)
    torch.testing.assert_close(logp, record["logp_old"], atol=1e-5, rtol=0)
    torch.testing.assert_close(kl, torch.zeros_like(kl), atol=1e-10, rtol=0)
    assert not torch.equal(hybrid, proposal)
    with torch.no_grad():
        shuffled = [2, 0, 1]
        reordered_batch = {k: v[shuffled] for k, v in batch.items()}
        _, _, shuffled_record = policy.act(reordered_batch, noise=noise[shuffled], sde=FLOW_SDE,
                                           generator=[torch.Generator().manual_seed(seeds[i]) for i in shuffled])
        for key in SDE_FIELDS:
            torch.testing.assert_close(shuffled_record[key], record[key][shuffled])


def test_cpu_flow_sde_uses_fp32_euler_updates_at_unselected_steps(synthetic_replay, monkeypatch):
    base, _, _, data = synthetic_replay
    policy = load_policy(f"tiny:{base}", "cpu")
    batch = policy.collate(observations(data)[:1])
    generator = torch.Generator().manual_seed(17)
    noise = policy.sample_noise(1, generator)
    cached_velocity = policy.model.cached_velocity
    calls = []

    def trace(x, t, *prefix):
        velocity = cached_velocity(x, t, *prefix)
        calls.append((x.clone(), t.clone(), velocity.clone(), torch.is_autocast_enabled("cpu")))
        return velocity

    monkeypatch.setattr(policy.model, "cached_velocity", trace)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        euler, _ = policy.act(batch, noise=noise)
        hybrid, _, record = policy.act(batch, noise=noise, generator=generator, sde=FLOW_SDE)

    n = policy.flow_steps
    assert len(calls) == 2 * n
    assert all(x.dtype == t.dtype == v.dtype == torch.float32 and not amp for x, t, v, amp in calls)
    euler_path, hybrid_path = calls[:n], calls[n:]
    selected = record["t_index"].item()
    for i, ((x_euler, t_euler, v_euler, _), (x_hybrid, t_hybrid, v_hybrid, _)) in enumerate(
            zip(euler_path, hybrid_path, strict=True)):
        next_euler = euler_path[i + 1][0] if i + 1 < n else euler
        next_hybrid = hybrid_path[i + 1][0] if i + 1 < n else hybrid
        assert torch.equal(next_euler, x_euler - v_euler / n)
        if i == selected:
            assert torch.equal(next_hybrid, record["y"])
        else:
            assert torch.equal(t_euler, t_hybrid)
            assert torch.equal(next_hybrid, x_hybrid - v_hybrid / n)
        if i <= selected:
            assert torch.equal(x_euler, x_hybrid)


@pytest.mark.parametrize("rewards,expected", [
    ([1, 1, 1, 1], [0, 0, 0, 0]), ([0, 0, 0, 0], [0, 0, 0, 0]),
    ([1, 0, 1, 0], [1, -1, 1, -1]), ([1, 0, 0, 0], [3**0.5, -3**-.5, -3**-.5, -3**-.5]),
])
def test_group_advantages(rewards, expected):
    np.testing.assert_allclose(grpo.group_advantages(rewards), expected, atol=5e-6)


def test_gaussian_logprob_sums_all_112_coordinates():
    y = torch.full((1, 16, 7), 2.)
    result = gaussian_logprob(y, torch.zeros_like(y), torch.tensor([4.]))
    assert result.item() == pytest.approx(-112 / 2 * (1 + np.log(8 * np.pi)))


def test_manifest_allocation_and_disjoint_seeds():
    first, second = (training_jobs(i, 13) for i in range(2))
    assert first == training_jobs(0, 13)
    counts = Counter(job["task_id"] for job in first if job["replica_id"] == 0)
    assert counts == {0: 12, 1: 12, 2: 12, 3: 12, 4: 30, 5: 30, 6: 12, 7: 12, 8: 30, 9: 30}
    assert len({job_key("tiny:model", job) for job in first}) == len(first) == 768
    for block in np.array(first, dtype=object).reshape(-1, 4):
        assert len({job["group_id"] for job in block}) == len({job["reset_seed"] for job in block}) == 1
        assert len({chunk_seed(job, 0) for job in block}) == 4
    dev, test = evaluation_jobs("dev"), evaluation_jobs("test")
    reserved = {seed for job in dev for kind, seed in [job["init"]] if kind == "random"}
    resets = [{job["reset_seed"] for job in batch} for batch in (first, second, training_jobs(-1, 13))]
    assert len(dev) == 240 and len(test) == 300 and len(reserved) == 40
    assert all(not x & y for i, x in enumerate(resets + [reserved]) for y in (resets + [reserved])[i + 1:])
    assert {job["init"] for job in test} == {("bench", i) for i in range(20, 50)}
    assert all("sde" not in job and job["noise_seed"] == 0 for job in dev + test)
    assert job_key("tiny:model", dev[0]) != job_key("tiny:model", dict(dev[0], sde=FLOW_SDE))


@torch.inference_mode()
def test_batched_decisions_record_each_replica(synthetic_replay, monkeypatch):
    base, _, _, data = synthetic_replay
    policy = load_policy(f"tiny:{base}", "cpu")
    monkeypatch.setattr(policy, "observe", lambda obs, _: obs)
    jobs = training_jobs(-1, 0, 1, 1, tasks=[0])[:2]
    traces = [_Trace(job, record=True) for job in jobs]
    for trace in traces:
        trace.obs, trace.text, trace.limit = observations(data)[0], "pick", 220
        trace.pose_hash = "poses"
    prepared, proposals, actions, records = _decide(policy, traces)
    fingerprints = set()
    for i, trace in enumerate(traces):
        trace.accept(prepared[i], proposals[i], actions[i], (None, 2, i == 0, True), records[i])
        row, shard = trace.finish(policy)
        fingerprints.add(row["settled_obs_sha256"])
        assert shard["group_id"].item() == jobs[i]["group_id"]
        assert shard["replica_id"].item() == i and shard["reset_seed"].item() == jobs[i]["reset_seed"]
        assert shard["behavior_sha256"].item() == policy.checkpoint_sha256
        assert shard["chunk_seed"].item() == chunk_seed(jobs[i], 0)
        assert set(SDE_FIELDS) <= set(shard)
        assert shard["reward"].item() == (i == 0)
        np.testing.assert_array_equal(shard["executed_actions"][0, :2], actions[i, :2])
        assert not shard["executed_actions"][0, 2:].any()
    assert len(fingerprints) == 1


@pytest.fixture
def grouped_replay(tmp_path, synthetic_replay):
    base, _, _, data = synthetic_replay
    spec = f"tiny:{base}"
    policy = load_policy(spec, "cpu")
    folder = tmp_path / "grouped"
    folder.mkdir()
    for replica in range(4):
        seeds = list(range(135 * replica, 135 * (replica + 1)))
        repeated = {key: np.concatenate([value] * 45) for key, value in data.items()}
        _, _, record = policy.act(policy.collate(observations(repeated)), sde=FLOW_SDE,
                                  generator=[torch.Generator().manual_seed(seed) for seed in seeds])
        shard = dict(repeated, **{k: t.numpy() for k, t in record.items()},
                     done=np.array([False] * 134 + [True]), reward=np.array([0] * 134 + [int(replica < 2)]),
                     group_id="0:0:7", reset_seed=7, replica_id=replica,
                     settled_pose_sha256="pose", settled_obs_sha256="observation",
                     behavior_sha256=policy.checkpoint_sha256, chunk_seed=np.array(seeds, dtype=np.uint64))
        (folder / f"{replica}.npz").write_bytes(trajectory_bytes(shard))
    return spec, folder


def test_grpo_three_minibatches_and_pack(tmp_path, grouped_replay, demo_cache):
    from zipfile import ZipFile

    spec, folder = grouped_replay
    cache, _ = demo_cache
    pack = tmp_path / "pack.zip"
    rft = build_rollout_pack([folder], "rft", pack)
    assert rft["rollout_episodes"] == 2 and rft["kept_decisions"] == 270
    stats = build_rollout_pack([folder], "grpo", pack)
    assert stats["rollout_episodes"] == 4 and stats["kept_decisions"] == 540
    with ZipFile(pack) as archive:
        archive.extractall(tmp_path / "packed")
    ids = grpo.main(["--check", "--base", spec, "--rollouts", str(tmp_path / "packed")])
    assert ids["ratio_max_error"] <= 1e-3 and ids["replay_kl_max"] < 1e-8
    assert ids["mixed_groups/task_0"] == 1
    assert ids["checked_decisions"] == 512
    assert set(ids["replay_by_time"]) == {f"{time:g}" for time in FLOW_SDE["times"]}
    assert all(per_time["ratio_max_error"] <= 1e-3 and per_time["kl_max"] <= 1e-6
               for per_time in ids["replay_by_time"].values())
    args = SimpleNamespace(base=spec, device="cpu", seed=0, rollouts=[folder], demo_cache=cache,
                           steps=3, grpo_rollout_batch=180, out=tmp_path / "trained", wandb="disabled")
    trained, _ = read_tiny(grpo.train(args))
    base, _ = read_tiny(spec[5:])
    assert trained["step"] == 3 and "ema" not in trained
    assert not torch.equal(base["model"]["action_out.weight"], trained["model"]["action_out.weight"])
    torch.testing.assert_close(base["model"]["vision.patch.weight"], trained["model"]["vision.patch.weight"],
                               rtol=0, atol=0)
    assert not trained["meta"]["grpo"]["early_stop"]
    assert trained["meta"]["grpo"]["action_prefix_rms"] > 0
    assert trained["meta"]["grpo"]["actor_grad_norm"] > 0
    assert trained["meta"]["grpo"]["demo_grad_norm"] > 0
    metrics = trained["meta"]["grpo"]
    for time, kl in metrics["kl_by_time"].items():
        t = float(time)
        s2 = FLOW_SDE["sigma_scale"] ** 2 / 10 * t / (1 - t)
        assert metrics["mean_displacement_sq_by_time"][time] == pytest.approx(2 * s2 * kl, rel=1e-6)


def test_replay_rejects_a_bad_ratio_at_one_injection_time(grouped_replay):
    spec, folder = grouped_replay
    for path in folder.glob("*.npz"):
        with np.load(path) as data:
            shard = dict(data)
        shard["logp_old"][shard["t_index"] == 9] += .01
        path.write_bytes(trajectory_bytes(shard))
    with pytest.raises(ValueError, match="Flow-SDE replay gate failed"):
        grpo.main(["--check", "--base", spec, "--rollouts", str(folder)])


def test_grpo_overshoot_keeps_last_accepted_update(tmp_path, grouped_replay):
    spec, folder = grouped_replay
    args = SimpleNamespace(base=spec, device="cpu", seed=0, rollouts=[folder], demo_cache=None, demo_frac=0.,
                           steps=1, grpo_rollout_batch=48, out=tmp_path / "first", wandb="disabled")
    first, _ = read_tiny(grpo.train(args))
    threshold = first["meta"]["grpo"]["kl"] * 1.01
    args.out, args.steps, args.grpo_kl_max = tmp_path / "rejected", 2, threshold
    rejected, _ = read_tiny(grpo.train(args))
    assert rejected["step"] == 1
    assert rejected["meta"]["grpo"]["last_candidate_kl"] > threshold
    assert rejected["meta"]["grpo"]["stop_reason"] == "kl_overshoot"
    torch.testing.assert_close(rejected["model"], first["model"], rtol=0, atol=0)


@pytest.mark.parametrize(("passes", "steps", "cap", "kls", "sizes", "reason", "accepted"), [
    (1, 400, 400, [.001, .002, .003], [4, 4, 1], None, 3),
    (3, 400, 2, [.001, .002], [4, 4], None, 2),
    (3, 400, 4, [.001] * 4, [4, 4, 1, 4], None, 4),
    (3, 5, 400, [.001] * 5, [4, 4, 1, 4, 4], None, 5),
    (2, 400, 400, [.001] * 6, [4, 4, 1, 4, 4, 1], None, 6),
    (2, 400, 400, [.001] * 5 + [.01], [4, 4, 1, 4, 4, 1], "kl_target_reached", 6),
    (2, 400, 400, [.001] * 5 + [.025], [4, 4, 1, 4, 4, 1], "kl_overshoot", 5),
    (3, 400, 400, [.02], [4], "kl_target_reached", 1),
    (3, 400, 400, [.025], [4], "kl_overshoot", 0),
])
def test_grpo_shuffled_pass_and_kl_stop(passes, steps, cap, kls, sizes, reason, accepted, capsys, monkeypatch):
    param = torch.nn.Parameter(torch.zeros(()))
    batches, demo_sizes, clips, before_update = [], [], [], []
    behavior_logp = torch.arange(9) / 100

    def batch(_policy, indices):
        batches.append(indices.tolist())
        before_update.append(param.item())
        return None, {"logp_old": behavior_logp[indices]}, torch.ones(len(indices)), []

    def demo_sample(count, _rng):
        demo_sizes.append(count)
        return [(None, np.zeros(1), None)] * count

    clip = torch.nn.utils.clip_grad_norm_

    def clip_grad_norm(params, max_norm):
        clips.append(max_norm)
        return clip(params, max_norm)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip_grad_norm)
    replay = SimpleNamespace(ends=[9], batch=batch)
    policy = SimpleNamespace(device=torch.device("cpu"), collate=lambda _: {}, loss=lambda *a, **kw: param.square(),
                             logprob=lambda _, record: (param.expand_as(record["logp_old"]), param.square()))
    demo = SimpleNamespace(sample=demo_sample)
    audit = SimpleNamespace(candidate=lambda _: {"kl": next(candidates)})
    candidates = iter(kls)
    args = SimpleNamespace(steps=steps, max_minibatches=cap, grpo_rollout_batch=4, grpo_demo_batch=3,
                           **({"grpo_passes": passes} if passes > 1 else {}))
    result = grpo.optimize(policy, replay, demo, audit, [param], args, np.random.default_rng(7), None)

    assert list(map(len, batches)) == sizes
    rng = np.random.default_rng(7)
    expected = np.concatenate([rng.permutation(9) for _ in range(passes)])
    assert sum(batches, []) == expected[:sum(sizes)].tolist()
    assert demo_sizes == [3] * len(sizes)
    assert clips == [1.] * len(sizes)
    assert result["accepted_steps"] == accepted and result["stop_reason"] == reason
    assert result["passes_completed"] == accepted // 3
    assert result["total_decisions_drawn"] == sum(sizes)
    assert result["unique_decisions_drawn"] == min(9, sum(sizes))
    assert result["unique_accepted_decisions"] == min(9, sum(sizes[:accepted]))
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    for log, indices, current in zip(logs, batches, before_update, strict=True):
        assert log["actor_loss"] == pytest.approx(-(current - behavior_logp[indices]).exp().mean().item())
    assert logs[-1]["accepted"] == (accepted == len(sizes))
    assert logs[-1]["passes_completed"] == result["passes_completed"]
    if reason == "kl_overshoot":
        assert param.item() == before_update[-1]
    assert (param.item() != 0) == bool(accepted)


def test_grpo_rejects_nonfinite_gradient(tmp_path, grouped_replay, monkeypatch):
    spec, folder = grouped_replay
    policy = load_policy(spec, "cpu")
    policy.model.action_out.weight.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    monkeypatch.setattr(grpo, "load_policy", lambda *_: policy)
    args = SimpleNamespace(base=spec, device="cpu", seed=0, rollouts=[folder], demo_cache=None, demo_frac=0.,
                           steps=1, out=tmp_path / "rejected", wandb="disabled")
    rejected, _ = read_tiny(grpo.train(args))
    original, _ = read_tiny(spec[5:])
    assert rejected["step"] == 0 and rejected["meta"]["grpo"]["stop_reason"] == "nonfinite_grad"
    torch.testing.assert_close(rejected["model"], original["model"], rtol=0, atol=0)


def test_dev_gate_runs_euler_and_sde_together(tmp_path, monkeypatch):
    jobs = evaluation_jobs("dev")
    seen, loaded = [], []

    def load(spec, *_args, **_kwargs):
        loaded.append(spec)
        return spec

    def episode(spec, _env, job, *_args, **_kwargs):
        seen.append((spec, bool(job["sde"]), chunk_seed(job, 0)))
        return dict(job, checkpoint_sha256=None, task_text="pick",
                    init_index=job["init"][1] if job["init"][0] == "bench" else None,
                    success=not job["sde"], settled_pose_sha256="poses", settled_obs_sha256="obs"), None

    monkeypatch.setattr(rollout, "load_policy", load)
    monkeypatch.setattr(rollout, "run_episode", episode)
    monkeypatch.setattr(rollout.envs, "make_env", lambda *_: SimpleNamespace(close=lambda: None))
    args = ["--protocol", "dev", "--out", str(tmp_path), "--wandb", "disabled"]
    with pytest.raises(SystemExit, match="Zero-update SDE gate failed"):
        evaluate.main([*args, "--compare-sde", "--policy", "mock:v1"])
    gate = json.loads((tmp_path / "zero-update.json").read_text())
    assert gate["zero_update_gate"] == dict(euler_minus_sde=1., recalibrate=True)
    assert gate["paired"]["mock:v1 vs mock:v1 [SDE]"]["table"]["only_a"] == len(jobs) == 240
    assert loaded == ["mock:v1"]
    assert seen == [("mock:v1", sde, chunk_seed(job, 0)) for job in jobs for sde in (False, True)]
    assert gate["settled_jobs_checked"] == gate["co_located_jobs"] == 240
    assert gate["settled_mismatches"] == 0
    seen.clear()
    with pytest.raises(SystemExit, match="Zero-update SDE gate failed"):
        evaluate.main([*args, "--compare-sde", "--noise-replicates", "2", "--policy", "mock:v1"])
    repeated = json.loads((tmp_path / "zero-update.json").read_text())
    assert repeated["zero_update_gate"] == gate["zero_update_gate"]
    assert repeated["paired"]["mock:v1 vs mock:v1 [SDE]"]["complete_pairs"] == 480
    assert len(seen) == 480
    seen.clear()
    evaluate.main([*args, "--policy", "mock:v1", "mock:grpo"])
    assert seen == [(spec, False, chunk_seed(job, 0)) for job in jobs for spec in ("mock:v1", "mock:grpo")]
    seen.clear()
    evaluate.main([*args, "--policy", "mock:v1", "mock:grpo"])
    assert not seen
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["strata"]["random"]["arms"]["mock:grpo"]["episodes"] == 40
    assert json.loads((tmp_path / "zero-update.json").read_text()) == repeated
