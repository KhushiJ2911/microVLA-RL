"""Stage 2 CPU fixtures. The suite needs no simulator, checkpoints, credentials or .git."""
import asyncio
from collections import Counter
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import protocols as p, stage2_evidence as gates, stage2_layout, stage2_protocol as s
from core.stage2_data import recording_index
from core.stage2_evaluate import bundles_for
from core.update_audit import optimizer_candidate
from infra import spend
from methods import ppo
from methods.grpo import check_replay, group_advantages
from methods.recap import Episode, grouped_folds
from methods.stage2_online import actor_batches, weights_hash
from scripts import stage2_runner as runner


def settled_row(flags="1", main="2", full="a"):
    return dict(host_cpu=dict(flags_sha256=flags * 64), settled_pose_sha256="b" * 64,
                settled_obs_sha256=full * 64, settled_obs_components={
                    "observation.state": "3" * 64, "observation.images.image": main * 64,
                    "observation.images.image2": "4" * 64})


def test_ppo_group_folds_and_training_only_transform():
    episodes = [Episode("", task, task * 20 + start, p.V1_SHA256, False, 1, 1, 220)
                for task in p.TASKS for start in range(20) for _ in range(4)]
    folds = grouped_folds(episodes, 100, folds=5)
    for task in p.TASKS:
        assert Counter(folds[80 * task:80 * (task + 1)]) == dict.fromkeys(range(5), 16)
    assert (folds.reshape(-1, 4) == folds[::4, None]).all()
    rng = np.random.default_rng(42)
    features = np.column_stack([rng.normal(size=len(episodes)), np.ones(len(episodes))])
    targets = (features[:, 0] > 0).astype(int)
    predicted, report = ppo.cross_fit(features, targets, folds)
    changed = targets.copy()
    changed[folds == 0] ^= 1
    independent, updated = ppo.cross_fit(features, changed, folds)
    assert np.array_equal(predicted[folds == 0], independent[folds == 0])
    assert report["folds"][0]["head_sha256"] == updated["folds"][0]["head_sha256"]
    assert all(row["variable_features"] == 1 for row in report["folds"])
    assert report["brier"] < report["prevalence_brier"]
    assert report["solves"] == 5 and report["predictions"] == len(episodes)
    with pytest.raises(ValueError, match="coverage"):
        ppo.cross_fit(features, targets, np.zeros_like(folds))


@pytest.mark.parametrize(("kind", "reward", "expected"), [
    ("success", 1, [.765, .7]),
    ("failure", 0, [-.185, -.3]),
    ("timeout", 0, [-.185, -.3]),
], ids=("success", "failure", "timeout"))
def test_gae_success_failure_timeout(kind, reward, expected):
    # A 220-step timeout has 44 replans. Its last delta has no value bootstrap.
    prefix = 42 if kind == "timeout" else 0
    values = [.1] * prefix + [.2, .3]
    rewards = [0] * (prefix + 1) + [reward]
    dones = [False] * (prefix + 1) + [True]
    np.testing.assert_allclose(ppo.terminal_gae(rewards, dones, values)[-2:], expected)
    with pytest.raises(ValueError, match="complete episode"):
        ppo.terminal_gae([0, reward], [False, False], [.2, .3])


def test_grpo_binary_groups_and_full_draw_across_passes():
    rewards = [[0, 0, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0], [0, 1, 1, 0]]
    stats = group_advantages(rewards)
    np.testing.assert_array_equal(stats[:2], 0)
    np.testing.assert_allclose(stats[2], np.array([.75, -.25, -.25, -.25]) / (np.sqrt(.1875) + 1e-6), rtol=1e-6)
    np.testing.assert_allclose(stats[3], np.array([-.5, .5, .5, -.5]) / (.5 + 1e-6), rtol=1e-6)
    batches = actor_batches(50, np.random.default_rng(11))
    draws = np.concatenate([next(batches), next(batches), next(batches)])
    assert len(draws) == 3 * 48
    assert set(draws[:50]) == set(draws[50:100]) == set(range(50))


def budget(**updates):
    return dict(dict(attempted_steps=200, accepted_steps=200, gpu_seconds=1799., gpu="L4", worker_entries=1,
                     rollout_draws=9600, demo_draws=3200, stop_reason="complete"), **updates)


def test_exact_budget_short_fit_and_gpu_overrun():
    gates.exact_budget(budget(gpu_seconds=1800.), previous_seconds=1800.)
    for metrics, previous, message in (
        (budget(accepted_steps=199), 500, "200 accepted"),
        (budget(attempted_steps=True), 500, "200 accepted"),
        (budget(gpu_seconds=1800.01), 0, "L4 budget"),
        (budget(gpu_seconds=1799), 1802, "L4 budget"),
        (budget(gpu_seconds=float("nan")), 0, "L4 budget"),
        (budget(demo_draws=3199), 0, "full draws"),
    ):
        with pytest.raises(gates.GateError, match=message):
            gates.exact_budget(metrics, previous_seconds=previous)


def test_round_two_behavior_is_the_seed_and_config_specific_ema():
    config = s.fit_config("ppo", 0, 1e-6, 2)
    behavior = "a" * 64
    parent = dict(checkpoint_sha256=behavior, inputs={"config": dict(config, round=1)})
    recording = dict(behavior_sha256=behavior, sampler="flow-sde", producer="ppo")
    gates.behavior_identity(config, behavior, behavior, recording, parent)
    for actor, record, previous in ((p.V1_SHA256, recording, parent),
                                     (behavior, dict(behavior_sha256=p.V1_SHA256), parent),
                                     (behavior, recording, dict(parent, inputs={"config": dict(config, round=1, seed=1)}))):
        with pytest.raises(gates.GateError, match="identity"):
            gates.behavior_identity(config, behavior, actor, record, previous)


def fixture_replay():
    times = {f"{i / 10:g}": 50 if i < 9 else 112 for i in range(1, 10)}
    coverage = {str(task): {key: 5 + (int(task < 2) if key == "0.9" else 0)
                            for key in times} for task in p.TASKS}
    for task in p.TASKS:
        coverage[str(task)]["0.9"] += 6
    return dict(replay_by_time={key: dict(decisions=n, ratio_max_error=0., kl_max=0.) for key, n in times.items()},
                audit_task_time_counts=coverage, checked_decisions=512, ratio_max_error=0., kl_max=0.)


def test_replay_ratio_low_time_and_audit_admission():
    good = fixture_replay()
    gates.check_replay_gate(good)
    good["replay_by_time"]["0.1"]["ratio_max_error"] = .0011
    good["ratio_max_error"] = .0011
    with pytest.raises(gates.GateError, match="replay"):
        gates.check_replay_gate(good)

    class Audit:
        coverage = {"0": {"0.1": 1}}
        by_time = staticmethod(lambda values, times, aggregate: {"0.1": aggregate(values)})

        @staticmethod
        def likelihoods():
            return torch.tensor([.0011]), torch.tensor([0.]), torch.tensor([9]), torch.tensor([1.])

    with pytest.raises(ValueError, match="replay gate failed"):
        check_replay(Audit())


def test_dense_admission_checks_scoring_siblings_and_charged_shaping():
    sha = "a" * 64
    config = s.fit_config(s.PPO_DENSE, 0, 1e-6, 1)
    assignments = [dict(task=t, reset=20 * t + r, fold=r % 5, decisions=1)
                   for t in p.TASKS for r in range(20) for _ in range(4)]
    resets = {str(i): item["reset"] for i, item in enumerate(assignments)}
    recording = dict(behavior_sha256=p.V1_SHA256, sampler="flow-sde", producer="v1", progress_sha256=s.PROGRESS_SHA256,
                     episodes=800, decisions=800, shard_order=list(resets), resets=resets)
    demos = dict(demo_pack_sha256=sha, demo_episode_ids=[0], demo_cache_admission="content")
    expected = dict(config=config, recording=recording, demos=demos, gate_pack_sha256=sha, source_sha256=sha,
                    gate_keys_sha256=sha, behavior_sha256=p.V1_SHA256, actor_sha256=p.V1_SHA256)
    folds = [dict(fold=i, held_out=160, train=640, head_sha256=sha, mse=1.2, mean_baseline_mse=1.1)
             for i in range(5)]
    critic = dict(reward_mode="dense", progress_sha256=s.PROGRESS_SHA256, shaping_seconds=1.,
                  episode_folds=assignments, fold_sha256=p.manifest_sha256(dict(episodes=assignments)),
                  increments=[dict(task=t, decision=0, count=80, terminal_count=80,
                                   mean_increment=-.2, mean_terminal_increment=-.2) for t in p.TASKS],
                  folds=folds, predictions=800, features=800, feature_passes=1, solves=5, dimensions=3,
                  mse=1.2, mean_baseline_mse=1.1, raw_advantage_sd=.4, prediction_sha256=sha,
                  feature_sha256=sha, phi_sha256=sha, reward_sha256=sha, target_sha256=sha,
                  raw_advantage_sha256=sha, advantage_sha256=sha)
    metrics = budget(**demos, replay=fixture_replay(), decisions=800, unique_decisions=800, effective_passes=12.,
                     cumulative_gpu_seconds=1799., audit_decision_indices_sha256=sha, critic=critic,
                     initialization=dict(method=s.PPO_DENSE, reference_weights_sha256=sha,
                                         initialized_weights_sha256=sha, actions_bit_identical=True, gate_keys_sha256=sha),
                     movement=dict(decisions=64, raw_mean_abs_action_delta_vs_v1=.1, ema_mean_abs_action_delta_vs_v1=.01,
                                   finite_commands=True, raw=dict(v1_delta=.1, parent_delta=.1),
                                   ema=dict(v1_delta=.01, parent_delta=.01)),
                     worker_source_sha256=sha, worker_sources={"methods.progress": s.PROGRESS_SHA256},
                     updates=[dict(step=i + 1, accepted=True, kl=.001) for i in range(200)])

    def admit(**updates):
        gates.admitted_round(dict(inputs=expected, metrics=metrics | updates, status="admitted",
                                  checkpoint_sha256=sha), expected)

    admit()
    for count in (None, True, 0, 4):
        with pytest.raises(gates.GateError, match="worker entry count"):
            admit(worker_entries=count)
    with pytest.raises(gates.GateError, match="approved worker source"):
        admit(worker_source_sha256="b" * 64)
    for change in (dict(reward_mode="sparse", brier=.5), dict(progress_sha256=sha), dict(mse=3.),
                   dict(shaping_seconds=0.), dict(shaping_seconds=1800.), dict(phi_sha256=None),
                   dict(feature_passes=2), dict(solves=4), dict(predictions=799), dict(raw_advantage_sd=0.)):
        with pytest.raises(gates.GateError):
            admit(critic=critic | change)
    with pytest.raises(gates.GateError):
        admit(worker_sources={"methods.progress": sha})
    with pytest.raises(gates.GateError, match="200 accepted"):
        admit(accepted_steps=199)
    # Preserve fold sizes and recompute the digest so only the split siblings betray leakage.
    assignments[0]["fold"], assignments[4]["fold"] = 1, 0
    with pytest.raises(gates.GateError, match="held-out"):
        admit(critic=dict(critic, fold_sha256=p.manifest_sha256(dict(episodes=assignments))))


def test_kl_rollback_discards_candidate_and_fit_never_publishes(tmp_path, monkeypatch, fake_receipt):
    from contextlib import contextmanager, nullcontext
    from infra import modal_stage2 as fit_module

    model = torch.nn.Linear(1, 1, bias=False)
    ema = model.weight.detach().clone()
    before = weights_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    model.weight.grad = torch.ones_like(model.weight)
    diagnostics, stop = optimizer_candidate(optimizer, list(model.parameters()), .02, lambda: {"kl": .021})
    assert diagnostics["kl"] == .021 and stop == "kl_overshoot"
    assert weights_hash(model) == before and torch.equal(model.weight, ema)
    metrics = budget(accepted_steps=5, attempted_steps=6, stop_reason=stop, worker_entries=2)
    metrics["error"] = "KL rejection and short fit"

    class Remote:
        @staticmethod
        def remote(inputs, limit, sources, entry):
            return metrics, None

    class App:
        name = "test-stage2"

        def __init__(self, name):
            pass

        def function(self, **kwargs):
            return lambda worker: Remote()

        def run(self):
            return nullcontext()

    @contextmanager
    def reservation(*args, **kwargs):
        yield fake_receipt

    monkeypatch.setattr(fit_module, "modal", SimpleNamespace(App=App, enable_output=nullcontext))
    monkeypatch.setattr(fit_module, "reserve", reservation)
    monkeypatch.setattr(fit_module, "training_image_for", lambda *args: None)
    monkeypatch.setattr(fit_module, "worker_sources", lambda: {})
    monkeypatch.setattr(fit_module, "approved_worker_sources", lambda _: {})
    inputs = dict(config=s.fit_config("grpo", 100, 1e-6, 1), behavior_sha256=p.V1_SHA256,
                  actor_sha256=p.V1_SHA256, recording=dict(behavior_sha256=p.V1_SHA256, sampler="flow-sde", producer="v1"))
    out = tmp_path / "fit"
    receipt = fit_module.fit(out, inputs, {}, parent=None, spend_cap=1, source_files={})
    assert receipt["status"] == "failed" and receipt["checkpoint_sha256"] is None
    assert receipt["metrics"]["worker_entries"] == 2
    assert receipt["metrics"]["charged_seconds"] == s.ROUND_SECONDS + metrics["gpu_seconds"]
    assert fit_module.fit(out, inputs, {}, parent=None, spend_cap=1, source_files={}) == receipt
    fake_receipt.assert_called_once_with(receipt["metrics"]["charged_seconds"] * fit_module.RATE)
    assert s.read_sealed(out / "training.json") == receipt
    assert not (out / "latest.pt").exists()
    fake_receipt.succeeded.assert_not_called()


def test_zero_step_a8_requires_integer_counts_and_accepts_discordance():
    summary = dict(planned_starts=200, valid_starts=200, voided_starts=0,
                   arms={arm: dict(episodes=200, successes=148) for arm in ("v1", "ppo:zero")},
                   paired={"ppo:zero vs v1": dict(complete_pairs=200, incomplete_pairs=0,
                                                  table=dict(both_succeed=147, only_a=1, only_b=1, both_fail=51))})
    assert gates.zero_parity(summary, "v1", "ppo:zero")["discordant_starts"] == 2
    pair = summary["paired"]["ppo:zero vs v1"]
    for key, invalid in (("complete_pairs", 200.), ("incomplete_pairs", False)):
        with pytest.raises(gates.GateError, match="A8"):
            gates.zero_parity(dict(summary, paired={"ppo:zero vs v1": dict(pair, **{key: invalid})}), "v1", "ppo:zero")
    pair["table"]["only_b"] = 2
    with pytest.raises(gates.GateError, match="A8"):
        gates.zero_parity(summary, "v1", "ppo:zero")


def test_movement_and_collapse_boundary():
    positive = dict(decisions=64, raw_mean_abs_action_delta_vs_v1=.01, ema_mean_abs_action_delta_vs_v1=.001,
                    finite_commands=True, raw=dict(v1_delta=.01, parent_delta=.01),
                    ema=dict(v1_delta=.001, parent_delta=.001))
    gates.movement(positive)
    with pytest.raises(gates.GateError, match="zero movement"):
        gates.movement(dict(positive, ema_mean_abs_action_delta_vs_v1=0., ema=dict(parent_delta=.001, v1_delta=0.)))
    zero = dict(decisions=64, raw_mean_abs_action_delta_vs_v1=0., ema_mean_abs_action_delta_vs_v1=0.,
                zero_update_bit_identical=True, initial_weights_sha256="a" * 64, deployed_weights_sha256="a" * 64)
    gates.movement(zero, zero=True)
    with pytest.raises(gates.GateError, match="commands"):
        gates.movement(dict(zero, zero_update_bit_identical=False), zero=True)
    summary = dict(planned_starts=100, valid_starts=100, voided_starts=0,
                   arms=dict(v1=dict(episodes=100, successes=74), ppo=dict(episodes=100, successes=64)))
    assert gates.collapse(summary, "ppo")["passed"]
    summary["arms"]["ppo"]["successes"] -= 1
    with pytest.raises(gates.GateError, match="collapse"):
        gates.collapse(summary, "ppo")


def test_flow_parent_movement_and_finite_commands():
    from methods.stage2_online import flow_movement

    gate = SimpleNamespace(reference=torch.zeros(1), actions=lambda policy: (torch.tensor([policy]), torch.ones(1)))
    motion = flow_movement(gate, 1., 3., 2.)
    assert motion["raw"] == dict(v1_delta=3., parent_delta=2.)
    assert motion["ema"] == dict(v1_delta=2., parent_delta=1.)
    gates.movement(dict(motion, decisions=64))
    with pytest.raises(gates.GateError, match="zero movement"):
        gates.movement(dict(flow_movement(gate, 1., 3., 1.), decisions=64))
    for variant in (dict(finite_commands=False), dict(raw=dict(v1_delta=3., parent_delta=float("nan")))):
        with pytest.raises(gates.GateError, match="commands"):
            gates.movement(dict(motion, decisions=64, **variant))
    gate.actions = lambda policy: (torch.ones(1), torch.tensor([float("inf") if policy == 2 else 0.]))
    for raw, ema in ((2., 3.), (3., 2.)):
        with pytest.raises(gates.GateError, match="executable commands"):
            flow_movement(gate, 1., raw, ema)


def test_broken_group_is_rejected():
    episodes = [Episode(f"{task}-{group}-{replica}.npz", task, 1000 + task * 20 + group, p.V1_SHA256,
                        bool(replica % 2), 2, 10, 220)
                for task in p.TASKS for group in range(20) for replica in range(4)]
    receipt = dict(sampler="flow-sde", sha256="a" * 64, progress_sha256=s.PROGRESS_SHA256,
                   shard_sha256={ep.shard: "b" * 64 for ep in episodes})
    lock = dict(protocol="stage1-pool-v1", sha256="c" * 64, jobs=[dict(task_id=ep.task, reset_seed=ep.reset, replica_id=i % 4)
                                       for i, ep in enumerate(episodes)])
    assert recording_index(episodes, receipt, lock)["episodes"] == 800
    with pytest.raises(ValueError, match="four-replica"):
        recording_index(episodes[:-1], receipt, lock)


def test_final_lock_excludes_all_stage1_and_phase1_resets(tmp_path):
    phase_one = tmp_path / "phase1"
    test_reset = 2**32 - 1
    for arm, rounds in (("grpo", 3), ("rft", 2)):
        for index in range(rounds):
            path = phase_one / arm / f"round-{index:03d}" / "manifest.json"
            p.write_manifest(path, [{"init": ["random", test_reset - index], "reset_seed": test_reset - index}])
    _, _, source = p.phase_one_sources(phase_one)
    fresh = [tmp_path / f"fresh-{n}.json" for n in (600, 75)]
    for i, path in enumerate(fresh, 10):
        p.write_manifest(path, dict(jobs=[dict(init=["random", test_reset - i])], source_manifests=source))
    historical = p.stage_exclusions(phase_one, *fresh)
    stage1 = p.stage_locks(*historical, p.FINAL_PER_TASK)
    folder = tmp_path / "stage1"
    folder.mkdir()
    p.write_stage_locks(folder, stage1)
    exclusions = s.prior_exclusions(folder, phase_one, *fresh)
    out = tmp_path / "stage2"
    s.write_locks(out, exclusions)
    locked = s.read_locks(out, exclusions)

    def resets(value):
        return {job["init"][1] for job in value["jobs"]}

    final = resets(locked["final"])
    assert len(final) == 800 and len(p.stage_audit_starts(locked["final"])) == 40
    assert Counter(job["task_id"] for job in locked["final"]["jobs"]) == dict.fromkeys(p.TASKS, 80)
    pool = stage1["pools"]["pools"][str(s.PILOT)]
    chosen = set(pool["round_one_group_ids"])
    euler = s.round1_lock(pool, "euler")
    assert euler["jobs"] == [job for job in pool["jobs"] if job["group_id"] in chosen]
    assert all(job["record_images"] and "sde" not in job for job in p.stage_collection_jobs(euler, "euler"))
    flow = s.round1_lock(pool, "flow-sde")
    assert flow["jobs"] == euler["jobs"] and flow["source_lock_sha256"] == pool["sha256"]
    original = [j for j in p.stage_collection_jobs(pool, "flow-sde") if j["group_id"] in chosen]
    fresh = p.stage_collection_jobs(flow, "flow-sde", producer="v1")
    for old, new in zip(original, fresh, strict=True):
        assert new == dict({k: v for k, v in old.items() if k not in ("video", "_failure_video")}, _verify_noise=True)
        assert new["_progress"] and new["sde"] == p.stage_sde_settings()
    for sampler, producer in (("euler", "v1"), ("flow-sde", "ppo")):
        with pytest.raises(ValueError, match="locked sampler"):
            p.stage_collection_jobs(flow, sampler, producer=producer)
    assert final.isdisjoint(historical[0])
    for value in [stage1["practice"], stage1["final"], *stage1["pools"]["pools"].values(),
                  locked["practice"], *locked["round2"]["pools"].values()]:
        assert final.isdisjoint(resets(value))
    assert resets(stage1["pools"]["pools"]["6"]) <= set(exclusions["excluded_resets"])
    altered = dict(locked["final"], jobs=[dict(locked["final"]["jobs"][0], init=["random", test_reset]),
                                         *locked["final"]["jobs"][1:]])
    (out / "final.json").write_bytes(p.manifest_bytes(p.seal_manifest(**{k: v for k, v in altered.items()
                                                                       if k != "sha256"})))
    with pytest.raises(ValueError, match="exclusions"):
        s.read_locks(out, exclusions)


def test_locks_phase_reseals_only_source_changes(tmp_path, monkeypatch):
    exclusions = p.seal_manifest(excluded_resets=[])
    directory = tmp_path / "locks"
    before = s.write_locks(directory, exclusions)
    source = tmp_path / "generator.py"
    source.write_bytes(Path(s.__file__).read_bytes() + b"\n# source-only edit\n")
    monkeypatch.setattr(s, "__file__", str(source))
    monkeypatch.setattr(s, "prior_exclusions", lambda *args: exclusions)
    monkeypatch.setattr(runner, "LOCKS", directory)
    monkeypatch.setattr(runner, "EXCLUSIONS", tmp_path / "exclusions.json")
    obj = runner.Runner.__new__(runner.Runner)
    obj.stage1 = tmp_path
    obj.args = SimpleNamespace(recap_run=None, fresh_600=None, fresh_75=None)
    obj.artifacts = set()
    with pytest.raises(ValueError, match="generator"):
        s.read_locks(directory, exclusions)
    asyncio.run(obj.make_locks())
    after = obj.locks()

    def jobs(locks):
        pools = {seed: pool["jobs"] for seed, pool in locks["round2"]["pools"].items()}
        return p.manifest_bytes([locks["practice"]["jobs"], pools, locks["final"]["jobs"]])

    assert jobs(before) == jobs(after)
    assert before["final"]["audit_starts"] == after["final"]["audit_starts"]
    for record in (*after.values(), *after["round2"]["pools"].values()):
        assert record["generator_sha256"] == p.manifest_sha256(dict(source_sha256=s.digest(source),
                                                                    render_env=s.RENDER_ENV))
        assert record["sha256"] == p.manifest_sha256(record)
    monkeypatch.setitem(s.RENDER_ENV, "LP_NATIVE_VECTOR_WIDTH", "fixture")
    with pytest.raises(ValueError, match="generator"):
        s.read_locks(directory, exclusions)
    resealed = s.write_locks(directory, exclusions)
    assert jobs(resealed) == jobs(before)
    assert all(resealed[name]["sha256"] != after[name]["sha256"] for name in after)


def test_lock_reseal_refuses_changed_jobs_metadata_or_sidecar_before_writing(tmp_path, monkeypatch):
    exclusions = p.seal_manifest(excluded_resets=[])
    s.write_locks(tmp_path, exclusions)
    original = {path: path.read_bytes() for path in tmp_path.iterdir()}
    monkeypatch.setattr(s, "__file__", __file__)
    for module, name, value in ((s, "SEEDS", tuple(reversed(s.SEEDS))),
                                (s, "FINAL_PER_TASK", s.FINAL_PER_TASK - 1),
                                (p, "STAGE_AUDIT_PER_TASK", p.STAGE_AUDIT_PER_TASK - 1)):
        with monkeypatch.context() as change:
            change.setattr(module, name, value)
            with pytest.raises(ValueError, match="jobs or lock metadata"):
                s.write_locks(tmp_path, exclusions)
        assert {path: path.read_bytes() for path in tmp_path.iterdir()} == original
    (tmp_path / "locks.sha256").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="sidecar"):
        s.write_locks(tmp_path, exclusions)


def final_fixture():
    sha = "a" * 64
    arms = [dict(arm=label, sha256=p.V1_SHA256 if label == "v1" else sha, spec=f"tiny:{label}",
                 training_sha256=sha) for label in s.FINAL_ARMS]
    for arm in arms:
        method = arm["arm"].partition(":")[0]
        if method in s.EULER_METHODS:
            keys = ("base", "actor") if method == "dsrl" else ("base", "actor", "twin_q", "target_q")
            arm.update(method=method, bundle_components=dict.fromkeys(keys, sha))
        if arm["arm"].partition(":")[0] in s.ANCHORS:
            arm["stage1"] = dict.fromkeys(("selection_sha256", "pool_sha256", "demo_pack_sha256",
                                           "practice_sha256", "gate_sha256"), sha)
        if arm["arm"].startswith(s.DENSE + ":"):
            arm.update(display_label=s.DENSE_LABEL, stage1_practice_sha256=sha, practice_gates=dict(collapse=True),
                       action_gate=dict(zero_update_bit_identical=True, label_flip_passed=False))
    practice = {}
    for seed in s.SEEDS:
        scoped = [arm for arm in arms if arm["arm"] == "v1" or arm["arm"].endswith(f":{seed}")]
        practice[seed] = dict(checkpoints=scoped, planned_starts=100, valid_starts=100, voided_starts=0,
                              arms={arm["arm"]: dict(episodes=100, successes=80) for arm in scoped})
    return arms, practice


def test_all_46_arms_and_stage1_anchor_admission():
    arms, practices = final_fixture()
    gates.final_admission(arms, practices)
    jobs = [dict(task_id=0, init=["random", 42], noise_seed=43)]
    bundle, = bundles_for(jobs, arms, {(0, 42)}, final=True)
    assert len(bundle) == 46 and all(":100" not in arm["arm"] for arm in arms)
    assert all(job["_strict_success"] and job["video"] and job["sde"] is None for _, job in bundle)
    assert {job["noise_seed"] for _, job in bundle} == {43}
    with pytest.raises(gates.GateError, match="every analysis practice receipt"):
        gates.final_admission(arms, {})
    for label in ("rft:0", "sft:0", "recap-dense:0", "ppo-dense:0"):
        with pytest.raises(gates.GateError, match="45 seeded arms"):
            gates.final_admission([arm for arm in arms if arm["arm"] != label], practices)
    for method in s.ANCHORS:
        anchor = next(arm for arm in arms if arm["arm"] == f"{method}:0")
        lineage = anchor.pop("stage1")
        with pytest.raises(gates.GateError, match="missing Stage 1 admission"):
            gates.final_admission(arms, practices)
        anchor["stage1"] = lineage


@pytest.fixture
def stage2_claims(monkeypatch):
    from infra import modal_app

    values = {}

    def put(key, value, *, skip_if_exists):
        assert skip_if_exists and value
        if key in values:
            return False
        values[key] = value
        return True

    calls = SimpleNamespace(id="fc-original")
    monkeypatch.setattr(modal_app, "stage2_attempts", lambda **_: SimpleNamespace(put=put, get=values.get))
    monkeypatch.setattr(modal_app.modal, "current_function_call_id", lambda: calls.id)
    return calls


@pytest.mark.parametrize("kind", ["collection", "evaluation", "fit", "recap-dense"])
def test_stage2_bounded_restarts_are_scoped_to_submission_and_run(stage2_claims, kind):
    from infra.modal_app import claim_stage2_entry

    key = (kind, "run-1", "shard")
    assert claim_stage2_entry(key) == 1
    stage2_claims.id = "fc-duplicate"
    with pytest.raises(RuntimeError, match="Duplicate Stage 2 submission"):
        claim_stage2_entry(key)
    stage2_claims.id = "fc-original"
    assert claim_stage2_entry(key) == 2
    assert claim_stage2_entry(key) == 3
    with pytest.raises(RuntimeError, match="exceeds 3 entries"):
        claim_stage2_entry(key)
    assert claim_stage2_entry((kind, "run-2", "shard")) == 1


@pytest.mark.parametrize("kind", ["collection", "evaluation", "fit", "recap-dense"])
def test_stage2_interruption_during_source_verification_consumes_entry(monkeypatch, stage2_claims, kind):
    from core import stage_test_evidence
    from infra import modal_app, modal_stage2

    class Preempted(BaseException):
        pass

    key = (kind, "fixture")
    events = []
    claim = modal_app.claim_stage2_entry

    def counted(entry):
        assert entry == key
        events.append("claim")
        return claim(entry)

    def interrupt(files):
        events.append("verify")
        raise Preempted

    worker = modal_stage2 if kind == "fit" else modal_app
    monkeypatch.setattr(worker, "pin_stage2_cpu_env", lambda: events.append("pin"))
    monkeypatch.setattr(worker, "claim_stage2_entry", counted)
    monkeypatch.setattr(worker, "time", SimpleNamespace(perf_counter=lambda: events.append("timer")))
    monkeypatch.setattr(stage_test_evidence, "verify_worker_source", interrupt)
    monkeypatch.setattr(modal_stage2, "verify_worker_source", interrupt)
    # These Torch-dependent imports must still be deferred when verification is interrupted.
    monkeypatch.setitem(sys.modules, "core.rollout", None)
    monkeypatch.setitem(sys.modules, "infra.modal_posttrain", None)
    dense = dict(stage2_dense=True, source_files={}, worker_entry=list(key))
    invoke = {
        "collection": lambda: modal_app.rollout_shard("tiny:actor", [], False, entry_key=key, source_files={}),
        "evaluation": lambda: modal_app.evaluation_shard({}, [], None, source_files={}, entry_key=key),
        "fit": lambda: modal_stage2.fit_worker({}, 120, {}, key),
        "recap-dense": lambda: modal_app.stage2_dense_worker(dense, "dense", "L4", False, False),
    }[kind]
    for _ in range(modal_app.MAX_ENTRIES):
        with pytest.raises(Preempted):
            invoke()
        assert events[:2] == ["pin", "claim"] and events[-1] == "verify"
        events.clear()
    with pytest.raises(RuntimeError, match="exceeds 3 entries"):
        invoke()
    assert events == ["pin", "claim"]


def test_stage2_shard_requires_consistent_entry_counts():
    from infra.modal_app import stage2_shard_entries

    first = (dict(worker_entries=1), None, None)
    assert stage2_shard_entries([first]) == 1
    for invalid in ({}, dict(worker_entries=True), dict(worker_entries=0), dict(worker_entries=4),
                    dict(worker_entries=2)):
        with pytest.raises(ValueError, match="worker entry count"):
            stage2_shard_entries([first, (invalid, None, None)])


@pytest.mark.parametrize("interrupted", [False, True])
def test_collection_restart_retains_reservation_and_overruns(tmp_path, monkeypatch, stage2_claims, interrupted):
    from contextlib import nullcontext
    from decimal import Decimal
    from core import rollout, stage_test_evidence
    from core.stage2_collection import ExactGroups
    from infra import modal_app

    spec = "tiny:mock"
    jobs = [dict(suite=p.SUITE, task_id=0, init=["random", 23], noise_seed=i, group_id="g", replica_id=i)
            for i in range(4)]
    keys = {rollout.job_key(spec, job) for job in jobs}
    exact = ExactGroups(tmp_path)
    submitted, returned = exact.paths(keys)
    entry = ("collection", "source", str(submitted))
    config = modal_app.RolloutConfig()
    duration = 2000. if interrupted else 60.

    def run(job, record, success_only):
        return dict(job, policy_spec=spec, checkpoint_sha256=p.V1_SHA256, success=True), b"episode", None

    def responses(calls, *, order_outputs):
        assert submitted.is_file()
        with pytest.raises(InterruptedError):
            modal_app.rollout_shard(spec, jobs, True, entry_key=entry, source_files={})
        monkeypatch.setattr(stage_test_evidence, "verify_worker_source", lambda _: "source")
        outputs, _, renderer = modal_app.rollout_shard(spec, jobs, True, entry_key=entry, source_files={})
        yield outputs, duration, renderer
        if interrupted:
            raise RuntimeError("lost app after return")

    def preempt(files):
        raise InterruptedError

    monkeypatch.setattr(stage_test_evidence, "verify_worker_source", preempt)
    monkeypatch.setattr(modal_app, "pin_stage2_cpu_env", lambda: None)
    monkeypatch.setattr(modal_app, "stage2_cpu_runtime", lambda: {})
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.delenv("MICROVLA_ROLLOUT_COST_FLOOR", raising=False)
    monkeypatch.setattr(spend, "metered_cost", lambda *, per_app: (Decimal(5), {}))
    app_id = "ap-" + "C" * 22
    monkeypatch.setattr(modal_app.modal, "App", lambda name: SimpleNamespace(name=name, run=nullcontext, app_id=app_id))
    monkeypatch.setattr(modal_app, "_rollout_runtime", lambda *_: ("cpu", None, {}))
    monkeypatch.setattr(rollout, "Runner", lambda *a, **kw: SimpleNamespace(run=run, close=lambda: None))
    with rollout.Results(tmp_path) as results:
        with pytest.raises(RuntimeError, match="lost app") if interrupted else nullcontext():
            modal_app._collect_waves(results, [((), keys)], lambda _: SimpleNamespace(starmap=responses),
                                     {spec: (spec, p.V1_SHA256)}, config, True, 10, 1, exact=exact)
        exact.recover(results, complete=True)
    rows = [item["row"] for item in s.read_sealed(returned)["entries"]]
    assert len(rows) == 4 and all(row["worker_entries"] == 2 for row in rows)
    cost = 2 * duration * config.hourly_cost / 3600
    assert sum(row["modal_cost"] for row in rows) == pytest.approx(cost)
    reservation, = json.loads(spend.ledger_path().read_bytes())["pending"].values()
    assert reservation["app_id"] == app_id
    assert reservation["complete"] is not interrupted
    assert float(reservation["measured"]) == cost
    assert float(reservation["dollars"]) == max(cost, modal_app.rollout_reservation(config, 1))


@pytest.mark.parametrize("success", [False, True])
def test_evaluation_smoke_admission_and_final_refusals(tmp_path, monkeypatch, success, stage2_claims, fake_receipt):
    """Exercise the runner, dispatcher, journal and video checks with a synthetic Modal response."""
    from contextlib import nullcontext
    from hashlib import sha256
    from core import rollout, stage2_evaluate as ev, stage_test_evidence
    from core.stage_test_evidence import source_tree_hash
    from infra import modal_app
    from scripts import stage2_jobs

    monkeypatch.setattr(stage2_layout, "REGISTRY", tmp_path)
    monkeypatch.setattr(runner, "RUN", tmp_path)
    monkeypatch.setattr(runner, "ADMISSION", tmp_path / "admission.json")
    monkeypatch.setattr(stage2_jobs, "publish", lambda *args, **kwargs: None)
    manifest = {"fixture.py": "a" * 64}
    source = source_tree_hash(manifest=manifest)
    monkeypatch.setattr(p, "V1_SHA256", sha256(b"v1").hexdigest())
    locks = s.generate_locks(p.seal_manifest(excluded_resets=[]))
    practice, final = locks["practice"], locks["final"]
    p.write_manifest(tmp_path / "locks/practice.json", practice)
    arms, practices = final_fixture()
    for arm in arms:
        path = tmp_path / arm["arm"]
        path.write_bytes(arm["arm"].encode())
        kind = ("stage2-euler" if arm.get("method") in s.EULER_METHODS else
                "recap" if arm["arm"].startswith(s.DENSE + ":") else "tiny")
        arm.update(spec=f"{kind}:{path}", sha256=s.digest(path))
    practices = {seed: p.seal_manifest(**summary) for seed, summary in practices.items()}
    obj = runner.Runner.__new__(runner.Runner)
    obj.source, obj.artifacts = source, set()
    obj.locks = lambda: locks
    obj.final_evidence = lambda: (p.seal_manifest(arms=arms), p.seal_manifest(stage=2), practices)
    smoke = tmp_path / ev.EVALUATION_SMOKE
    submitted = []

    async def step(name, kind, out, parameters, outputs, **kwargs):
        assert out == smoke and "audit-videos/selection.json" in outputs
        stage2_jobs.execute(kind, out, parameters, 10, 1, source_files=manifest)

    def responses(calls, *, order_outputs):
        (mounted, bundles, config, sources, entry), = calls
        bundle, = bundles
        assert len(bundle) == 46 and sources == manifest and not order_outputs
        assert config == modal_app.RolloutConfig(memory=12288)
        assert entry[0] == "evaluation" and (smoke / "start-attempts" / f"{entry[2]}.json").is_file()
        submitted.append(len(bundle))
        outputs = []
        for (spec, job), arm in zip(bundle, arms, strict=True):
            assert mounted[spec][1:] == (arm["sha256"], arm["sha256"])
            assert job["init"] == practice["jobs"][0]["init"]
            assert job["video"] and job["_strict_success"] and job["_deployment_metrics"]
            video = spec.encode()
            edit = ev.edit_draw(ev.edit_seed(ev.chunk_seed(job, 0)))
            deployment = dict(prefix_passes=1, expert_calls=1, noise_head_calls=0, editor_calls=0, q_scores=0,
                              edit_wins=0, edit_winners=[False], edit_noise_sha256=[sha256(edit.numpy().tobytes()).hexdigest()],
                              allocated_worker_seconds=1., decision_latency_s=[.01])
            row = dict(job, arm=job["_arm"], method=job["_method"], policy=job["_method"], policy_spec=spec,
                       bundle_components=arm.get("bundle_components"), start=job["init"][1], device="cpu",
                       checkpoint_sha256=arm["sha256"], mounted_checkpoint_sha256=arm["sha256"],
                       worker_source_sha256=source, worker_arm_seconds=1.,
                       success=success, persistent_success=success, strict_success=success,
                       success_trace=[True] * 10 if success else [],
                       policy_calls=1, wall_time_s=1.,
                       deployment=deployment, shard_id="one", noise_sha256=["noise"],
                       **settled_row(), first_frame_sha256="f" * 64,
                       worker_peak_rss_kib=8000000, worker_elapsed_s=46.)
            outputs.append((row, None, video))
        assert bundle[0][1]["_strict_diagnostic"]
        with monkeypatch.context() as worker:
            assert modal_app.claim_stage2_entry(entry) == 1  # Preempted before returning any rows.
            worker.setattr(modal_app, "_rollout_runtime", lambda *_: ("cpu", None, {}))
            worker.setattr(modal_app, "pin_stage2_cpu_env", lambda: None)
            worker.setattr(modal_app, "stage2_cpu_runtime", lambda: {})
            worker.setattr(stage_test_evidence, "verify_worker_source", lambda files: source_tree_hash(manifest=files))
            worker.setattr(rollout, "evaluation_runner", lambda *a, **kw: nullcontext(lambda _: outputs))
            outputs, _, _ = modal_app.evaluation_shard(mounted, bundles, config, sources, entry)
        for row, _, _ in outputs:
            row.update(worker_peak_rss_kib=8000000, worker_elapsed_s=46.)
        yield outputs, 46., {}
        assert len((smoke / "commits/results.jsonl").read_bytes().splitlines()) == 1

    def build(app, root, checkpoint, config, **options):
        assert options["worker"] is modal_app.evaluation_shard
        assert options["timeout"] == modal_app.STAGE_EVALUATION_TIMEOUT
        assert {path for path, _ in options["files"]} == {tmp_path / arm["arm"] for arm in arms}
        return SimpleNamespace(starmap=responses)

    obj.step = step
    monkeypatch.setattr(modal_app, "microvla_root", lambda: tmp_path)
    monkeypatch.setattr(modal_app, "rollout_function", build)
    monkeypatch.setattr(modal_app.modal, "enable_output", nullcontext)
    monkeypatch.setattr(modal_app.modal, "App", lambda name: SimpleNamespace(name=name, run=nullcontext))
    charges = []
    fake_receipt.succeeded.side_effect = charges.append
    monkeypatch.setattr(spend, "reserve", lambda *a, **kw: nullcontext(fake_receipt))
    options = dict(source_sha256=source, source_files=manifest, practices=practices, spend_cap=10, max_containers=1)
    with pytest.raises(ValueError, match="requires a passing evaluation smoke"):
        ev.evaluate(tmp_path / "final", final, arms, **options)
    with pytest.raises(ValueError, match="locked Stage 2 practice"):
        ev.evaluate(smoke, final, arms, gate=ev.EVALUATION_SMOKE, **options)
    assert not submitted
    asyncio.run(obj.admission())
    asyncio.run(obj.admission())
    receipt = s.read_sealed(smoke / "summary.json")
    assert s.read_sealed(runner.ADMISSION)["evaluation_smoke_sha256"] == receipt["sha256"]
    gate = receipt["gates"][ev.EVALUATION_SMOKE]
    assert gate["passed"] and gate["completed"] and gate["episodes"] == 46
    assert gate["scored_holds"] == (46 if success else 0)
    probe = gate["strict_diagnostic"]
    assert probe["success_trace"] == [True] * 10 and probe["strict_success"] and not probe["contact_strict_success"]
    assert probe["worker"] == receipt["worker"] and probe["worker_source_sha256"] == source
    clip = smoke / "strict-diagnostic/audit-videos/episode-0001.mp4"
    assert s.digest(clip) == probe["video_sha256"] == s.digest(smoke / "strict-diagnostic/commits/videos/hold.mp4")
    import av

    with av.open(str(clip)) as video:
        assert len(list(video.decode(video=0))) == 10
    original = clip.read_bytes()
    clip.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="damaged published"):
        asyncio.run(obj.final())
    clip.write_bytes(original)
    first = json.loads((smoke / "results.jsonl").read_bytes().splitlines()[0])
    for change in (None, dict(strict_success=False), dict(contact_strict_success=True), dict(success_trace=[]),
                   dict(shard_id="other"), dict(worker={}), dict(worker_source_sha256="different")):
        altered = dict(first, strict_diagnostic=None if change is None else first["strict_diagnostic"] | change)
        with pytest.raises(ValueError, match="strict diagnostic"):
            ev.stage2_diagnostic.evidence(smoke, altered, receipt["run_id"])
    assert gate["elapsed_s"] == 46 and gate["peak_rss_kib"] == 8000000
    returned, = (smoke / "start-attempts/returned").glob("*.json")
    assert all(row["worker_entries"] == 2 for row in s.read_sealed(returned)["rows"])
    cost = 2 * 46 * modal_app.RolloutConfig(memory=12288).hourly_cost / 3600
    assert gate["estimated_cost_usd"] == pytest.approx(cost)
    assert charges == pytest.approx([cost])
    assert len(list((smoke / "commits/videos").glob("*.mp4"))) == 46
    audit = s.read_sealed(smoke / "audit-videos/selection.json")
    flagged = [entry for entry in audit["episodes"] if entry["method"] == s.DENSE]
    assert len(flagged) == (len(s.SEEDS) if success else 0)
    assert all(entry["display_label"] == s.DENSE_LABEL and entry["arm_label"] == s.display_arm(entry["arm"])
               for entry in flagged)
    assert receipt["arm_labels"]["recap-dense:0"] == f"{s.DENSE_LABEL}:0"
    report = ev.stage_audit.audit_report(
        smoke, [json.loads(line) for line in (smoke / "results.jsonl").read_bytes().splitlines()],
        {ev.start_key(practice["jobs"][0])}, receipt["run_id"], receipt["results_sha256"],
        ev.stage_audit.MAX_PER_METHOD, ev.stage_audit.DEFAULT_SEED, methods=ev.AUDIT_METHODS)
    assert report["method_labels"][s.DENSE] == s.DENSE_LABEL
    assert report["selected_per_method"][s.DENSE] == len(flagged)
    for changed, digest in ((arms[::-1], source), (arms, "different")):
        with pytest.raises(ValueError, match="stale"):
            ev.require_evaluation_smoke(smoke, practice, changed, digest)
    failed = p.seal_manifest(**dict(receipt, gates={ev.EVALUATION_SMOKE: dict(gate, passed=False)}))
    (smoke / "summary.json").write_bytes(p.manifest_bytes(failed))
    with pytest.raises(ValueError, match="stale"):
        asyncio.run(obj.final())
    (smoke / "summary.json").write_bytes(p.manifest_bytes(receipt))
    next((smoke / "commits/videos").glob("*.mp4")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="damaged"):
        ev.evaluate(tmp_path / "final", final, arms, **options)
    assert submitted == [46] and not (tmp_path / "final").exists()


def test_single_touch_return_repair_conflicts_and_ambiguity(tmp_path):
    from core.rollout import Results, job_key
    from core.stage2_collection import ExactStarts

    job = dict(suite=p.SUITE, task_id=1, init=["random", 23], noise_seed=7, video=False)
    bundle = [(arm, dict(job, _arm=arm)) for arm in ("v1", "rft:0", "sft:0")]
    keys = {job_key(*item) for item in bundle}
    outputs = [(dict(job, arm=spec, policy_spec=spec, checkpoint_sha256="a" * 64, success=True,
                     shard_id="same", host_cpu="cpu"), None, None) for spec, _ in bundle]
    exact = ExactStarts(tmp_path, "run", [bundle])
    submitted, returned = exact.paths(keys)
    exact.submit(keys)
    with Results(tmp_path / "commits", unique=True) as results:
        with pytest.raises(ValueError, match="Ambiguous"):
            exact.recover(results)
        assert submitted.exists() and not returned.exists()
        exact.receive(results, outputs)
        sealed = returned.read_bytes()
        results.commit(outputs[0][0])
    with Results(tmp_path / "commits", unique=True) as results:
        digest = exact.recover(results)
        assert set(results.rows) == keys and exact.recover(results, complete=True) == digest
        assert len(results.path.read_bytes().splitlines()) == len(bundle)
        original = results.path.read_bytes()
        changed = dict(outputs[0][0], success=False)
        with pytest.raises(ValueError, match="Duplicate"):
            results.commit(changed)
        journal = results.path
    conflict = (json.dumps(changed) + "\n").encode()
    journal.write_bytes(original + conflict)
    with pytest.raises(ValueError, match="Duplicate"), Results(tmp_path / "commits", unique=True):
        pytest.fail("Duplicate journal loaded")
    journal.write_bytes(conflict)
    with Results(tmp_path / "commits", unique=True) as results:
        with pytest.raises(ValueError, match="Conflicting"):
            exact.recover(results)
        results.path.write_bytes(original)
        with pytest.raises(ValueError, match="duplicate"):
            exact.receive(results, outputs)
        assert returned.read_bytes() == sealed
        with pytest.raises(ValueError, match="reconciliation"):
            exact.recover(results)


def test_completed_final_rechecks_sealed_returns_before_analysis(tmp_path, monkeypatch):
    from hashlib import sha256
    from core import stage2_evaluate as ev
    from core.rollout import Results, job_key
    from core.stage2_collection import ExactStarts

    analysis = import_module("experiments.05_comparison.stage2_analysis")
    final = tmp_path / "final"
    monkeypatch.setattr(runner, "RUN", tmp_path)
    monkeypatch.setattr(runner, "ADMISSION", tmp_path / "admission.json")
    job = dict(suite=p.SUITE, task_id=1, init=["random", 23], noise_seed=7)
    lock = p.seal_manifest(protocol="stage2-final-v1", jobs=[job])
    arms = [dict(arm="v1", spec="tiny:base", sha256="a" * 64)]
    admission = p.seal_manifest(arms=arms, lock_sha256=lock["sha256"], source_sha256="source",
                                selection_sha256="selection", evaluation_smoke_sha256="smoke", practice={})
    p.write_manifest(runner.ADMISSION, admission)
    p.write_manifest(final / "lock.json", lock)
    p.write_manifest(final / "arms.json", arms)
    run = dict(protocol=lock["protocol"], noise_streams=ev.NOISE_STREAMS, starts_per_task=s.FINAL_PER_TASK,
               arms_sha256=s.digest(final / "arms.json"), lock_sha256=lock["sha256"], source_sha256="source",
               selection_sha256="selection", evaluation_smoke_sha256="smoke", practice={})
    run_id = sha256(p.manifest_bytes(run)).hexdigest()
    p.write_manifest(final / "run-id.json", dict(run, run_id=run_id))
    bundles = ev.bundles_for(lock["jobs"], arms, set(), final=True)
    exact = ExactStarts(final, run_id, bundles)
    keys = {job_key(*item) for item in bundles[0]}
    exact.submit(keys)
    row = dict(job, arm="v1", policy_spec="tiny:base", checkpoint_sha256=arms[0]["sha256"], success=False,
               shard_id="shard", host_cpu="cpu")
    with Results(final / "commits", unique=True) as results:
        exact.receive(results, [(row, None, None)])
        returns = exact.recover(results)
    published = json.dumps(row).encode() + b"\n"
    (final / "results.jsonl").write_bytes(published)
    summary = p.seal_manifest(run_id=run_id, checkpoints=arms, lock_sha256=lock["sha256"], worker_source_sha256="source",
                              results_sha256=sha256(published).hexdigest(), returns_sha256=returns)
    p.write_manifest(final / "summary.json", summary)
    obj = runner.Runner.__new__(runner.Runner)
    obj.locks = lambda: {"final": lock}
    obj.verify_completed_final()
    _, returned = exact.paths(keys)
    # Even re-sealing an otherwise matching bundle must break the pinned aggregate.
    returned.write_bytes(p.manifest_bytes(p.seal_manifest(run_id=run_id, rows=[row], extra=True)))
    for verify in (obj.verify_completed_final, lambda: analysis.report(final, lock, admission)):
        with pytest.raises(ValueError, match="final return bundles"):
            verify()
    returned.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Invalid sealed receipt"):
        obj.verify_completed_final()
    assert (final / "results.jsonl").read_bytes() == published


def test_evaluation_smoke_requires_complete_measured_worker(tmp_path, monkeypatch):
    from core import stage2_evaluate as ev
    from infra.modal_app import STAGE_EVALUATION_TIMEOUT

    job = dict(task_id=0, init=["random", 42], noise_seed=43)
    rows = [dict(job, arm=label, start=42, voided=False, strict_success=False, video_sha256="video",
                 success=False, persistent_success=False, success_trace=[],
                 worker_peak_rss_kib=8000000, worker_elapsed_s=300., modal_cost=.01) for label in s.FINAL_ARMS]
    assert not ev.smoke_measurements(rows, job)["passed"]
    options = dict(out=tmp_path, run_id="run")
    with pytest.raises(ValueError, match="strict diagnostic"):
        ev.smoke_measurements(rows, job, **options)
    monkeypatch.setattr(ev.stage2_diagnostic, "evidence", lambda *a, **kw: dict(strict_success=True))
    assert ev.smoke_measurements(rows, job, **options)["passed"]
    assert not ev.smoke_measurements(rows[:-1], job, **options)["passed"]
    for changes in (dict(worker_peak_rss_kib=12288 * 1024 + 1), dict(worker_elapsed_s=STAGE_EVALUATION_TIMEOUT + 1),
                    dict(modal_cost=0), dict(voided=True), dict(video_sha256=None), dict(strict_success=None),
                    dict(success=True, success_trace=[True] * 9, persistent_success=True)):
        assert not ev.smoke_measurements([dict(row, **changes) for row in rows], job, **options)["passed"]


def test_final_pairing_checks_noise_and_hashes_across_all_46_arms():
    from core.evaluate import stage_void_reasons

    rows = [dict(arm=arm, shard_id="one container", host_cpu={"model_name": "example"},
                 settled_pose_sha256="pose", settled_obs_sha256="obs", first_frame_sha256="frame",
                 noise_sha256=["first", "second"] if i else ["first"], policy_calls=2 if i else 1)
            for i, arm in enumerate(s.FINAL_ARMS)]
    assert stage_void_reasons(rows) == []
    rows[-1]["noise_sha256"][1] = "different"
    rows[-1]["settled_obs_sha256"] = "different"
    assert stage_void_reasons(rows) == ["settled_obs_sha256", "noise_sha256"]


def test_final_fit_appendix_counts_all_stage2_deliveries():
    analysis = import_module("experiments.05_comparison.stage2_analysis")
    pilot = {"ppo:zero": dict(round0=1), "ppo-100-1e-06": dict(round1=2, round2=1)}
    arms = [dict(arm="v1"), dict(arm="sft:0"), dict(arm="rft:0"),
            dict(arm="ppo:0", method="ppo", worker_entries=dict(round1=1, round2=3)),
            dict(arm="recap-dense:0", method=s.DENSE, worker_entries=dict(fit=2))]
    appendix = analysis.fit_appendix(dict(arms=arms, pilot_worker_entries=pilot))
    assert appendix == dict(fits=6, redelivered_fits=3, redeliveries=4,
                            worker_entries={**pilot, "ppo:0": dict(round1=1, round2=3),
                                            f"{s.DENSE_LABEL}:0": dict(fit=2)})


def test_host_appendix_counts_imported_anchors_once_per_evaluation(tmp_path):
    from infra import stage2_host

    step = tmp_path / "final"
    arms = [dict(arm=label) for label in ("v1", "sft:0", "sft:1", "rft:0", "rft:1")]
    arms.append(dict(arm="trial:0", method="ppo"))
    request = p.seal_manifest(kind="evaluate", parameters=dict(arms=arms))
    p.write_manifest(step / "request.json", request)
    app = dict(app_id="ap-" + "A" * 22, name="microvla-s2-final", reservation="hold")
    with pytest.raises(spend.HostInterrupted), stage2_host.attempt_scope(step, request):
        stage2_host.remember_app(**app)
        stage2_host.client_error(TimeoutError("offline"))
    interrupted = s.read_sealed(step / "host-1.json")
    p.write_manifest(step / "host-1-stopped.json", p.seal_manifest(
        interrupted_sha256=interrupted["sha256"], app_id=app["app_id"], state="stopped"))
    with stage2_host.attempt_scope(step, request):
        pass
    p.write_manifest(step / "complete.json", p.seal_manifest(
        request_sha256=request["sha256"], files={str(path): s.digest(path) for path in step.glob("host-*.json")}))
    appendix = import_module("experiments.05_comparison.stage2_analysis").host_appendix(tmp_path)
    assert appendix["host_interruptions"] == 1
    assert appendix["host_by_method"] == {
        method: dict(evaluate=dict(steps=1, attempts=2, interruptions=1)) for method in ("v1", "sft", "rft", "ppo")}


def test_final_analysis_holm_family_with_one_voided_start():
    analysis = import_module("experiments.05_comparison.stage2_analysis")
    rows = []
    expected = {(task, reset) for task in range(10) for reset in range(41, 121)}
    for task, reset in sorted(expected):
        for index, label in enumerate(s.FINAL_ARMS):
            success = reset % 2 == 0 if label == "expo:0" else (reset % 4 == 0 if label == "expo-ft:0" else
                                                                (index + task) % 4 < 2)
            rows.append(dict(arm=label, task_id=task, start=reset, success=success,
                             voided=(task, reset, index) == (0, 41, 0), settled_pose_sha256="pose",
                             settled_obs_sha256="obs", first_frame_sha256="frame"))
    report = analysis.analyze(rows, expected, replicates=24)
    comparisons = report["comparisons"]
    assert report["voided_starts"] == 1 and report["valid_starts_per_task"]["0"] == 79
    assert len(rows) == report["planned_rows"] == 36800 and sum(row["arm"] == "v1" for row in rows) == 800
    assert len(comparisons) == 24
    assert [(row["method"], row["comparator"]) for row in comparisons[:6]] == list(analysis.FAMILY)
    assert analysis.FAMILY[-1] == ("ppo-dense", "ppo")
    assert [(row["method"], row["comparator"]) for row in comparisons[6:]] == list(analysis.DESCRIPTIVE)
    for seed in s.SEEDS:
        paired = comparisons[5]["per_seed"][str(seed)]
        dense, sparse = [s.FINAL_ARMS.index(f"{method}:{seed}") for method in s.PPO_METHODS[::-1]]
        assert paired["only_method"] == sum((dense + task) % 4 < 2 <= (sparse + task) % 4
                                            for task, reset in expected if (task, reset) != (0, 41))
        assert sum(paired[k] for k in ("both_succeed", "only_method", "only_comparator", "both_fail")) == 799
    assert all(row["family"] == "descriptive" and "p_holm" not in row and len(row["bootstrap_ci95_pp"]) == 2
               for row in comparisons[6:])
    assert all(row["method_label"] == s.DENSE_LABEL for row in comparisons if row["method"] == s.DENSE)
    ft = next(row for row in comparisons if (row["method"], row["comparator"]) == ("expo-ft", "expo"))
    assert ft["per_seed"]["0"]["only_method"] == 0 and ft["per_seed"]["0"]["only_comparator"] == 200
    assert ft["per_seed"]["0"]["both_succeed"] == 200 and ft["per_seed"]["0"]["both_fail"] == 399
    ranked = sorted(comparisons[:6], key=lambda row: row["p"])
    previous = 0
    for rank, row in enumerate(ranked):
        previous = min(1., max(previous, (6 - rank) * row["p"]))
        assert row["p_holm"] == previous and row["df"] == 4 and len(row["per_seed"]) == 5
    with pytest.raises(ValueError, match="Incomplete"):
        analysis.analyze(rows[:-1], expected, replicates=5)


def test_runner_requires_reviews_and_rejects_changed_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "STATE", tmp_path)
    with pytest.raises(runner.PhaseOrderError, match="preflight"):
        runner.check_predecessors(tmp_path, "smoke")
    obj = runner.Runner.__new__(runner.Runner)
    with pytest.raises(runner.PhaseOrderError, match="review"):
        asyncio.run(obj.pilot())
    for phase in ("preflight", "locks", "smoke"):
        p.write_manifest(tmp_path / f"{phase}.done", p.seal_manifest(phase=phase, files={}))
    runner.check_predecessors(tmp_path, "pilot")
    evidence = tmp_path / "evidence.json"
    p.write_manifest(evidence, {"passed": True})
    request = p.seal_manifest(config={"lr": 1e-6})
    commit = tmp_path / "commit.json"
    runner.save_commit(commit, request, [evidence])
    runner.verify_commit(commit, request, [evidence])
    with pytest.raises(ValueError, match="changed"):
        runner.verify_commit(commit, p.seal_manifest(config={"lr": 3e-6}), [evidence])
    evidence.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        runner.verify_commit(commit, request, [evidence])


def test_runner_smoke_trials_are_counted_before_other_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "STATE", tmp_path)
    monkeypatch.setattr(runner, "RUN", tmp_path)
    obj = runner.Runner.__new__(runner.Runner)
    obj.v1 = {"arm": "v1"}
    obj.base = tmp_path
    obj.demos = tmp_path
    obj.token = "fixture"
    obj.slots = asyncio.Semaphore(3)
    obj.artifacts = set()
    collected = []

    async def collect(seed, sampler):
        collected.append((seed, sampler))

    def verify(seed):
        assert sorted(collected) == [(seed, "euler"), (seed, "flow-sde")]

    obj.verify_round1 = verify
    obj.zero_timings = lambda: p.seal_manifest(timings="measured")
    calls = []
    obj.locks = lambda: {"practice": {}}
    obj.s1_selection = lambda: {"demo_pack_sha256": "a" * 64}
    obj.online_arm = lambda method, seed, lr, **options: dict(arm=method)

    async def noop(*args, **kwargs):
        pass

    async def workflows(seed, trials, *, earlier=()):
        assert replay_checked
        calls.extend((method, seed, lr) for method, lr in trials)
        for method, lr in trials:
            p.write_manifest(obj.trial_dir(method, seed, lr) / "collection/storage.json",
                             p.seal_manifest(retained_bytes=100))
        if earlier:
            assert earlier == [(method, s.METHOD_RATES[method][0]) for method in s.METHODS]

    async def review(name, *args):
        files = args[-1]
        assert tmp_path / "zero-timings.json" in files
        assert tmp_path / "recordings/v1-flow-sde-100/stage1-identity.json" in files
        resources = s.read_sealed(tmp_path / "smoke-resources.json")
        assert resources["projected_remaining_collection_bytes"] == 42 * 100 + 5 * (100 + 70)
        assert tmp_path / "cross-worker-replay/replay.json" in files
        assert f"all {len(s.METHODS)} first fits" in args[0]
        assert {path.parent.parent.name for path in files if path.parts[-2:] == ("round-2", "training.json")} == {
            s.fit_name(method, 100, s.METHOD_RATES[method][0]) for method in s.METHODS}
        calls.append(("review", name))
        (tmp_path / "smoke.reviewed.json").touch()

    replay_checked = []

    async def replay():
        replay_checked.append(True)

    obj.cross_worker_replay = replay
    obj.step = obj.import_pool = obj.fit = obj.evaluation = noop
    obj.collect_round1 = collect
    obj.workflows, obj.review = workflows, review
    p.write_manifest(tmp_path / "recordings/v1-euler-100/storage.json", p.seal_manifest(retained_bytes=100))
    p.write_manifest(tmp_path / "recordings/v1-flow-sde-100/storage.json", p.seal_manifest(retained_bytes=70))

    async def phases():
        await obj.smoke()
        await obj.pilot()

    asyncio.run(phases())
    assert len(calls) == 19
    assert set(calls[:6]) == {(method, 100, s.METHOD_RATES[method][0]) for method in s.METHODS}
    assert calls[6] == ("review", "smoke")
    assert set(calls[7:]) == {(method, 100, lr) for method in s.METHODS for lr in s.METHOD_RATES[method][1:]}


def test_zero_timings_require_measured_full_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUN", tmp_path)
    monkeypatch.setattr(runner, "STATE", tmp_path)
    obj = runner.Runner.__new__(runner.Runner)
    obj.source = "a" * 64
    receipts = {}
    for method in s.METHODS:
        rate = s.METHOD_RATES[method][0]
        replay = ["singleton_replay", "export_reload_gate"] if method in s.EULER_METHODS else ["flow_replay"]
        names = ["setup", "shard_verification", *replay, "demos", "export_reload_gate", "return"]
        progress = [dict(phase=name, elapsed_s=i * 10.) for i, name in enumerate(names)]
        phases = gates.zero_phase_seconds(method, progress, complete=True)
        metrics = dict(gpu="L4", gpu_seconds=s.ZERO_SECONDS - 1., journal_seconds=1., worker_source_sha256=obj.source,
                       zero_seconds=phases, zero_progress=progress, journal_commits=len(progress))
        receipts[obj.trial_dir(method, s.PILOT, rate)] = p.seal_manifest(
            inputs=dict(config=s.fit_config(method, s.PILOT, rate, 0), source_sha256=obj.source), metrics=metrics)
    obj.round_receipt = lambda directory, number: receipts[directory]
    report = obj.zero_timings()
    assert report["methods"]["expo-ft"]["remaining_seconds"] == 1
    assert report["methods"]["expo-ft"]["phases"]["export_reload_gate"] == 20
    assert report["methods"]["ppo"]["phases"]["flow_replay"] == 10
    (tmp_path / "smoke.reviewed.json").touch()
    p.write_manifest(tmp_path / "zero-timings.json", report)
    metrics["gpu_seconds"] = s.ZERO_SECONDS + 1.
    with pytest.raises(ValueError, match="zero-step timing"):
        asyncio.run(obj.pilot())
    metrics["gpu_seconds"] = s.ZERO_SECONDS - 1.
    for change in (dict(zero_progress=progress[:-1]), dict(journal_commits=1), dict(journal_seconds=float("nan")),
                   dict(worker_source_sha256="other"), dict(zero_progress=progress[::-1])):
        with monkeypatch.context() as patch:
            for key, value in change.items():
                patch.setitem(metrics, key, value)
            with pytest.raises(ValueError, match="zero-step timing"):
                asyncio.run(obj.pilot())
    phases.pop("singleton_replay")
    with pytest.raises(ValueError, match="zero-step timing"):
        obj.zero_timings()
    assert s.ZERO_SECONDS == 600 and s.ROUND_SECONDS == 1800 and s.SETTINGS["full_seconds"] == 3600


def test_runner_failure_seals_seed_config_and_source(tmp_path, monkeypatch, stage_failure_path):
    failure = tmp_path / "stage2/failure.json"
    monkeypatch.setattr(runner, "FAILURE", failure)
    state = tmp_path / "steps/grpo-100"
    receipt = tmp_path / "fit/training.json"
    p.write_manifest(receipt, p.seal_manifest(status="failed", metrics={"accepted_steps": 5}))
    p.write_manifest(state / "failure-context.json", dict(seed=100, config={"lr": 1e-6},
                                                         source_receipt=str(receipt)))
    monkeypatch.setenv("MICROVLA_STAGE2_STATE", str(state))
    with runner.failure_scope("smoke"):
        spend.record_failure("short fit")
        spend.record_failure("secondary error")
        with pytest.raises(spend.SpendRefused, match="Stage 2"):
            spend.assert_no_failure()
        record = json.loads(failure.read_bytes())
        assert record["phase"] == "smoke" and record["seed"] == 100 and record["error"] == "short fit"
        assert record["source_receipt_sha256"] == s.digest(receipt)
        assert record["measurements"]["metrics"]["accepted_steps"] == 5
        failure.rename(failure.with_name("archived.json"))
        spend.assert_no_failure()
    assert not stage_failure_path.exists()


def test_launchers_guard_stage2_destinations(tmp_path, monkeypatch, stage_failure_path):
    from core import evaluate
    from infra import modal_app, modal_cache_check, modal_posttrain, modal_power, modal_progress, modal_tests
    from scripts import collect_pool, posttrain, rl_loop

    monkeypatch.delenv("MICROVLA_STAGE2_STEP", raising=False)
    monkeypatch.delenv("MICROVLA_STAGE1_STEP", raising=False)
    protected = tmp_path / "runs/stage2"
    monkeypatch.setattr(stage2_layout, "RUN", protected)
    out = str(protected / "unsafe")
    argv = ["--base", "tiny:does-not-exist", "--out", out]
    for launch in (lambda: evaluate.main(["--policy", "tiny:no", "--out", out]),
                   lambda: posttrain.main([*argv, "--mode", "rft", "--steps", "1"]),
                   lambda: modal_posttrain.main([*argv, "--mode", "rft", "--steps", "1"]),
                   lambda: rl_loop.run_loop(SimpleNamespace(out=Path(out))),
                   lambda: modal_app.main("tiny:no", out),
                   lambda: modal_power.write_report(out, 0),
                   lambda: modal_power.main(["--out", out, "--spend-cap", "1"]),
                   lambda: modal_progress.main(["--out", out, "--spend-cap", "1"]),
                   lambda: p.main(["stage-lock", "--stage", "1", "--out", out]),
                   lambda: p.stage_cli(["stage-lock", "--stage", "1", "--out", str(stage2_layout.REGISTRY / "bad")])):
        with pytest.raises(ValueError, match="stage2_run"):
            launch()
    monkeypatch.setenv("MICROVLA_STAGE1_STEP", "fixture")
    for launch in (lambda: evaluate.main(["--policy", "tiny:no", "--out", out]),
                   lambda: modal_posttrain.main([*argv, "--mode", "rft", "--steps", "1"]),
                   lambda: modal_tests.cli(["--stage1-report", out, "--spend-cap", "1"]),
                   lambda: collect_pool.main([*argv, "--practice", "--locks", "no"]),
                   lambda: modal_cache_check.main(["--v1", "no", "--out", out, "--spend-cap", "1"])):
        with pytest.raises(ValueError, match="stage2_run"):
            launch()
    assert not protected.exists() and not stage_failure_path.exists()
    link = tmp_path / "alias"
    link.symlink_to(protected, target_is_directory=True)
    with pytest.raises(ValueError, match="stage2_run"):
        stage2_layout.check_destination(link / "unsafe")
    with pytest.raises(ValueError, match="stage2_run"):
        stage2_layout.check_destination(out, stage2=True)


def test_stage1_work_still_records_failure(tmp_path, monkeypatch, stage_failure_path):
    def fail(*args):
        raise ValueError("broken exclusions")

    monkeypatch.setattr(p, "stage_exclusions", fail)
    with pytest.raises(ValueError, match="broken exclusions"):
        p.main(["stage-lock", "--stage", "1", "--out", str(tmp_path / "locks")])
    assert json.loads(stage_failure_path.read_bytes())["error"] == "broken exclusions"


def test_stage1_argument_errors_still_record_failure(tmp_path, monkeypatch):
    from infra import modal_power, modal_progress, modal_tests

    for i, launch in enumerate((lambda: p.main(["verify", "--stage", "1"]),
                                lambda: p.main(["stage-lock", "--stage", "2", "--out", "unused"]),
                                lambda: modal_power.main(["--out", "unused"]),
                                lambda: modal_progress.main(["--spend-cap", "bad"]),
                                lambda: modal_tests.cli(["--stage1-report", "unused", "--spend-cap", "bad"]),
                                lambda: modal_tests.cli(["--stage1-report", "unused", "--stage2-report", "other",
                                                         "--spend-cap", "1"]))):
        marker = tmp_path / f"failure-{i}.json"
        monkeypatch.setattr(spend, "DEFAULT_STAGE_FAILURE", marker)
        with pytest.raises(SystemExit) as failure:
            launch()
        assert failure.value.code == 2 and json.loads(marker.read_bytes())["status"] == 2


def test_managed_stage1_parse_errors_record_before_dispatch(tmp_path, monkeypatch):
    from core import evaluate
    from scripts import collect_pool
    from infra import modal_posttrain

    monkeypatch.setenv("MICROVLA_STAGE1_STEP", "managed")
    for module in (evaluate, collect_pool, modal_posttrain):
        marker = tmp_path / f"{module.__name__}.json"
        monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(marker))
        with pytest.raises(SystemExit) as error:
            module.main(["--spend-cap", "invalid"])
        record = json.loads(marker.read_bytes())
        assert record["status"] == error.value.code == 2 and record["step"] == "managed"


def test_dense_fit_refuses_to_write_to_stage1(tmp_path, monkeypatch):
    from infra.modal_posttrain import run_modal_posttrain

    out = tmp_path / "runs/stage1/recap-dense-0"
    monkeypatch.setenv("MICROVLA_STAGE2_STEP", "fixture")
    with pytest.raises(ValueError, match="Stage 2 destinations"):
        run_modal_posttrain(SimpleNamespace(out=out), stage2_dense={})
    assert not out.parent.exists()


def test_runner_generated_practice_request_reaches_dispatcher(tmp_path, monkeypatch):
    from core import stage2_evaluate
    from scripts import stage2_jobs

    monkeypatch.setattr(runner, "RUN", tmp_path)
    monkeypatch.setattr(runner, "STATE", tmp_path / "state")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    obj = runner.Runner.__new__(runner.Runner)
    obj.source, obj.token, obj.phase, obj.py = "fixture-source", "fixture", "smoke", "unused"
    obj.args = SimpleNamespace(max_containers=1)
    obj.artifacts = set()
    obj.locks = lambda: {"practice": {"protocol": "stage2-practice-v1"}}
    summary = p.seal_manifest(valid_starts=200)
    v1 = dict(spec=f"tiny:{tmp_path / 'v1.pt'}", sha256=p.V1_SHA256)
    samplers = [dict(v1, arm="v1-euler"), dict(v1, arm="v1-flow-sde", sampler="flow-sde")]
    published = []

    def evaluate(out, lock, arms, **options):
        assert arms == samplers
        assert options["practices"] == {} and options["gate"] == "sampler"
        p.write_manifest(out / "summary.json", summary)
        return summary, None

    async def subprocess(*command, **options):
        request = Path(command[command.index("--request") + 1])
        job = s.read_sealed(request)
        assert job["parameters"]["practices"] is None
        with stage2_jobs.stage2_host.attempt_scope(request.parent, job):
            stage2_jobs.execute(job["kind"], Path(job["out"]), job["parameters"], 1., 1)
        return SimpleNamespace(wait=success)

    async def success():
        return 0

    monkeypatch.setattr(stage2_evaluate, "evaluate", evaluate)
    monkeypatch.setattr(stage2_jobs, "publish",
                        lambda out, events, config, cap, **kw: published.append(config["arm_labels"]))
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", subprocess)
    monkeypatch.setattr(runner, "save_commit", lambda *args: None)
    monkeypatch.setattr(obj, "summary", lambda name: s.read_sealed(tmp_path / name / "summary.json"))
    observed = asyncio.run(obj.evaluation("sampler-parity", samplers, gate="sampler"))
    assert observed == summary
    assert published == [["v1-euler", "v1-flow-sde"]]


@pytest.fixture
def fit_volume(tmp_path, monkeypatch):
    from infra import modal_stage2 as fit

    root = tmp_path / "journal"
    root.mkdir()
    files = {}

    def commit():
        files.update({"/" + str(path.relative_to(root)): path.read_bytes() for path in root.glob("*/*.json")})

    monkeypatch.setattr(fit, "JOURNAL_ROOT", root)
    monkeypatch.setattr(fit, "JOURNALS", SimpleNamespace(
        commit=commit, read_file=lambda name: [files[name]],
        listdir=lambda folder: [SimpleNamespace(path=name) for name in files if name.startswith(folder + "/")]))
    return files


@pytest.mark.parametrize("stale", [False, True])
def test_fit_restarts_fresh_and_only_returning_journal_is_admitted(
        tmp_path, monkeypatch, stage2_claims, fit_volume, fake_receipt, stale):
    from contextlib import nullcontext
    from infra import modal_stage2 as fit
    from methods import stage2_online

    class Preempted(BaseException):
        pass

    clock = SimpleNamespace(now=0.)
    paths, submissions, reservations = [], [], []
    config = s.fit_config("grpo", s.PILOT, s.RATES[0], 1)
    inputs = dict(source_sha256="approved", config=config, behavior_sha256=p.V1_SHA256, actor_sha256=p.V1_SHA256,
                  recording=dict(behavior_sha256=p.V1_SHA256, producer="v1", sampler="flow-sde", shard_order=["b", "a"]))
    original = p.manifest_bytes(inputs)
    out = tmp_path / "round-1"

    def train(request, assets, output, started, limit, metrics, *, record_event, record_phase):
        entry = len(paths) + 1
        assert record_phase is None and p.manifest_bytes(request) == original
        assert started == clock.now - 1 and limit == s.ROUND_SECONDS  # Initial journal commit.
        assert not output.exists() and output not in paths and f"entry-{entry}-" in output.parent.name
        assert metrics["worker_entries"] == entry and metrics["journal_commits"] == 1
        assert "updates" not in metrics
        paths.append(output)
        clock.now += 1700 if entry < 3 else 10
        event = dict(step=1, accepted=True, loss=float(entry))
        record_event(event)
        metrics["updates"] = [event]
        output.write_bytes(f"checkpoint-{entry}".encode())
        if entry == 1:
            raise Preempted

    commit = fit.JOURNALS.commit

    def interrupt_after_commit():
        clock.now += 1
        commit()
        if len(fit_volume) == 2 and any(json.loads(data)["complete"] for data in fit_volume.values()):
            raise Preempted  # Even a completed journal cannot substitute for a return.

    def remote(*args):
        submissions.append(args)
        for _ in range(2):
            with pytest.raises(Preempted):
                fit.fit_worker(*args)
        result = fit.fit_worker(*args)
        if stale:
            prefix = f"/{args[-1][1]}/"
            fit_volume[prefix + "entry-3.json"] = fit_volume[prefix + "entry-2.json"]
        return result

    def function(**options):
        assert options["retries"] == 0 and options["single_use_containers"] and options["max_containers"] == 1
        assert options["timeout"] == s.ROUND_SECONDS
        return lambda _: SimpleNamespace(remote=remote)

    def reserve(cap, estimate, **kwargs):
        reservations.append(estimate)
        return nullcontext(fake_receipt)

    app = SimpleNamespace(name="fixture", run=nullcontext, function=function)
    monkeypatch.setattr(fit, "modal", SimpleNamespace(App=lambda _: app, enable_output=nullcontext))
    monkeypatch.setattr(fit, "reserve", reserve)
    monkeypatch.setattr(fit, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(fit.JOURNALS, "commit", interrupt_after_commit)
    monkeypatch.setattr(fit, "worker_sources", dict)
    monkeypatch.setattr(fit, "approved_worker_sources", lambda _: {})
    monkeypatch.setattr(fit, "training_image_for", lambda *_: None)
    monkeypatch.setattr(fit, "verify_worker_source", lambda _: "approved")
    monkeypatch.setattr(fit, "pin_stage2_cpu_env", lambda: None)
    monkeypatch.setattr(fit, "stage2_cpu_runtime", dict)
    monkeypatch.setattr(stage2_online, "train_round", train)
    monkeypatch.setattr(gates, "admitted_round", lambda *args, **kwargs: None)
    receipt = fit.fit(out, inputs, {}, parent=None, spend_cap=10, source_files={})
    assert receipt == s.read_sealed(out / "training.json") and len(submissions) == 1
    metrics = receipt["metrics"]
    assert metrics["worker_entries"] == 3 and metrics["journal_commits"] == 3
    assert metrics["journal_seconds"] == 3
    assert metrics["gpu_seconds"] == metrics["cumulative_gpu_seconds"] == 13
    assert metrics["charged_seconds"] == 2 * s.ROUND_SECONDS + 13
    started = s.read_sealed(out / "started.json")
    assert started["allocation_seconds"] == 3 * s.ROUND_SECONDS
    assert reservations == [3 * s.ROUND_SECONDS * fit.RATE * fit.MARGIN]
    if stale:
        assert receipt["status"] == "failed" and "Incomplete Stage 2 update journal" in receipt["failure"]
        assert not (out / "latest.pt").exists()
        fake_receipt.succeeded.assert_not_called()
        return
    assert receipt["status"] == "admitted" and (out / "latest.pt").read_bytes() == b"checkpoint-3"
    fake_receipt.succeeded.assert_called_once_with(metrics["charged_seconds"] * fit.RATE)
    names = [f"/{started['worker_entry'][1]}/entry-{n}.json" for n in (1, 2, 3)]
    records = [json.loads(fit_volume[name]) for name in names]
    assert [record["complete"] for record in records] == [False, True, True]
    assert [record["updates"][0]["loss"] for record in records] == [1., 2., 3.]
    assert metrics["journal_sha256"] == records[2]["sha256"]
    with pytest.raises(gates.GateError, match="disagrees"):
        fit.verify_returned_journal(started, dict(metrics, updates=records[1]["updates"]))
    del fit_volume[names[2]]
    with pytest.raises(gates.GateError, match="Incomplete"):
        fit.verify_returned_journal(started, metrics)
    with pytest.raises(RuntimeError, match="exceeds 3 entries"):
        fit.fit_worker(*submissions[0])


def test_dense_fit_restarts_without_partial_checkpoint(monkeypatch, stage2_claims):
    from core import stage_test_evidence
    from infra import modal_app, modal_posttrain
    from scripts import posttrain

    class Preempted(BaseException):
        pass

    paths = []

    def fail_gate(args):
        assert args.seed == 0 and not args.resume and not args.out.exists()
        assert f"entry-{len(paths) + 1}-" in args.out.parent.name
        paths.append(args.out)
        if len(paths) == 1:
            args.out.mkdir()
            (args.out / "latest.pt").write_bytes(b"partial")
            raise Preempted
        raise posttrain.GateFailure(args.out, "fixture", {}, 0)

    monkeypatch.setattr(modal_app, "pin_stage2_cpu_env", lambda: None)
    monkeypatch.setattr(modal_app, "stage2_cpu_runtime", dict)
    monkeypatch.setattr(stage_test_evidence, "verify_worker_source", lambda _: "source")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "L4")
    monkeypatch.setattr(posttrain, "train", fail_gate)
    settings = dict(mode="recap-dense", seed=0, stage2_dense=True, source_files={}, stage2_asset_digests={},
                    worker_entry=["recap-dense", "fixture"])
    with pytest.raises(ValueError, match="requires a claimed worker entry"):
        modal_posttrain.train_on_gpu(settings, "dense", "L4", False, False)
    with pytest.raises(Preempted):
        modal_app.stage2_dense_worker(settings, "dense", "L4", False, False)
    result = modal_app.stage2_dense_worker(settings, "dense", "L4", False, False)
    assert result[0] is None and len(set(paths)) == 2
    assert result[-1]["worker_entries"] == 2 and result[-1]["worker_source_sha256"] == "source"
    assert modal_app.fit_charge_seconds(result[-1], result[3], 3600) == 3600 + result[3]
    with pytest.raises(ValueError, match="fit duration"):
        modal_app.fit_charge_seconds(result[-1], -1, 3600)


def test_hard_zero_timeout_recovers_only_durable_phase_boundaries(tmp_path, monkeypatch, fake_receipt, fit_volume):
    from contextlib import nullcontext
    from infra import modal_stage2 as fit
    from methods import stage2_online

    class WorkerKilled(BaseException):
        pass

    submissions = []
    monkeypatch.setattr(fit, "claim_stage2_entry", lambda _: 1)
    monkeypatch.setattr(fit, "verify_worker_source", lambda _: "source")
    monkeypatch.setattr(fit, "worker_sources", dict)
    monkeypatch.setattr(fit, "approved_worker_sources", lambda _: {})
    monkeypatch.setattr(fit, "training_image_for", lambda *_: None)
    monkeypatch.setattr(fit, "pin_stage2_cpu_env", lambda: None)
    monkeypatch.setattr(fit, "stage2_cpu_runtime", dict)
    fake_receipt.succeeded.side_effect = lambda _: pytest.fail("released")
    monkeypatch.setattr(fit, "reserve", lambda *a, **kw: nullcontext(fake_receipt))

    def interrupted(*args, record_phase, **kwargs):
        record_phase("shard_verification")
        record_phase("singleton_replay")
        raise WorkerKilled

    def remote(*args):
        submissions.append(args)
        with pytest.raises(WorkerKilled):
            fit.fit_worker(*args)
        raise TimeoutError("hard timeout")

    def function(**kwargs):
        assert kwargs["timeout"] == s.ZERO_SECONDS and kwargs["retries"] == 0
        return lambda _: SimpleNamespace(remote=remote)

    app = SimpleNamespace(name="fixture", run=nullcontext, function=function)
    monkeypatch.setattr(fit, "modal", SimpleNamespace(App=lambda _: app, enable_output=nullcontext))
    monkeypatch.setattr(stage2_online, "train_round", interrupted)
    config = s.fit_config("expo", s.PILOT, s.METHOD_RATES["expo"][0], 0)
    inputs = dict(config=config, source_sha256="source", behavior_sha256=p.V1_SHA256, actor_sha256=p.V1_SHA256,
                  recording=dict(sampler="euler", producer="v1", behavior_sha256=p.V1_SHA256))
    out = tmp_path / "round-0"
    with pytest.raises(TimeoutError):
        fit.fit(out, inputs, {}, parent=None, spend_cap=10, source_files={})
    evidence = s.read_sealed(out / "zero-interruption.json")
    assert evidence["last_phase"] == "singleton_replay" and evidence["journal_entry"] == 1
    assert evidence["reserved_worker_seconds"] == 3 * s.ZERO_SECONDS
    assert set(evidence["zero_seconds"]) == {"setup", "shard_verification"}
    assert all(seconds > 0 for seconds in evidence["zero_seconds"].values())
    assert evidence["started_sha256"] == s.read_sealed(out / "started.json")["sha256"]
    assert not (out / "training.json").exists() and not (out / "latest.pt").exists()
    with pytest.raises(gates.GateError, match="full allowance stays charged"):
        fit.fit(out, inputs, {}, parent=None, spend_cap=10, source_files={})
    assert len(submissions) == 1
    fit_volume[next(iter(fit_volume))] = b"{}"
    with pytest.raises(gates.GateError, match="Incomplete Stage 2 update journal"):
        fit.recover_zero_timing(out, s.read_sealed(out / "started.json"))


def test_durable_fit_journal_recovers_without_dict_and_reports_gaps(tmp_path, monkeypatch, capsys, fit_volume):
    from infra import modal_app, modal_stage2
    from scripts import stage2_jobs

    monkeypatch.setattr(modal_app, "stage2_attempts", lambda **kw: pytest.fail("expired Dict read"))
    key = ["fit", "fixture"]
    config = dict(max_attempts=3)
    start = p.seal_manifest(worker_entry=key, inputs=dict(config=config))
    out = tmp_path / "fits/trial/round-1"
    p.write_manifest(out / "started.json", start)
    with pytest.raises(gates.GateError, match="Incomplete Stage 2 update journal"):
        stage2_jobs.upload_saved(tmp_path)
    events = [dict(step=1, loss=.5), dict(step=2, loss=.2)]
    modal_stage2.commit_events(key, 1, [dict(step=1, loss=.01)], complete=True)
    modal_stage2.commit_events(key, 2, events)
    assert modal_stage2.interrupted_journal(start)["updates"] == events
    assert "Recovered 2 acknowledged updates" in capsys.readouterr().err
    modal_stage2.commit_events(key, 2, [events[1]])
    with pytest.raises(gates.GateError, match="Incomplete Stage 2 update journal"):
        modal_stage2.interrupted_journal(start)


def test_returned_journal_access_refusal_does_not_retry_or_fail_training(monkeypatch, fit_volume):
    from unittest.mock import Mock
    from infra import modal_stage2 as fit

    read = Mock(side_effect=PermissionError("volume access denied"))
    monkeypatch.setattr(fit.JOURNALS, "read_file", read)
    with pytest.raises(fit.JournalUnavailable, match="access denied"):
        fit.verify_returned_journal(dict(worker_entry=["fit", "fixture", 1]), dict(worker_entries=1))
    read.assert_called_once_with("/fixture/entry-1.json")


def test_attempt_telemetry_is_separate_from_published_fit(tmp_path, monkeypatch, fit_volume):
    from core import stage_wandb
    from infra import modal_stage2 as fit
    from scripts import stage2_jobs

    uploads = {}
    reads = []

    def upload(payload, directory, mode):
        assert mode == "online" and directory not in uploads
        uploads[directory] = payload

    def read(name):
        reads.append(name)
        return [fit_volume[name]]

    def start(out, attempt, round_number):
        key = ["fit", f"round-{round_number}-attempt-{attempt}", attempt]
        config = dict(round=round_number, max_attempts=3, method="ppo")
        folder = out / f"host-{attempt}"
        p.write_manifest(folder / "started.json", p.seal_manifest(
            inputs=dict(config=config), worker_entry=key, host_attempt=attempt, allocation_seconds=90))
        return folder, key

    monkeypatch.setattr(stage_wandb, "upload", upload)
    monkeypatch.setattr(fit.JOURNALS, "read_file", read)
    trial = tmp_path / "fits/trial"
    zero, key = start(trial / "round-0", 1, 0)
    fit.commit_events(key, 1, [], zero_progress=[
        dict(phase="setup", elapsed_s=0.), dict(phase="shard_verification", elapsed_s=2.)])
    out = trial / "round-1"
    first, key = start(out, 1, 1)
    fit.commit_events(key, 1, [dict(step=1, loss=.1)], complete=True)
    second, key = start(out, 2, 1)
    fit.commit_events(key, 2, [dict(step=1, loss=.2)])
    winner, _ = start(out, 3, 1)
    receipt = p.seal_manifest(host_attempt=3, metrics=dict(updates=[dict(step=1, loss=.3)]))
    p.write_manifest(winner / "training.json", receipt)
    for name in ("started.json", "training.json"):
        (out / name).hardlink_to(winner / name)

    stage2_jobs.upload_saved(tmp_path)
    stage2_jobs.upload_saved(tmp_path)
    assert set(uploads) == {zero, first, second, out}
    assert len({payload["identity"]["id"] for payload in uploads.values()}) == 4
    assert not any("attempt-3" in name for name in reads)
    assert s.read_sealed(zero / "zero-interruption.json")["zero_seconds"] == {"setup": 2.}
    assert not (zero.parent / "zero-interruption.json").exists()
    for folder, loss in ((first, .1), (second, .2)):
        payload = s.read_sealed(folder / "wandb-recovery.json")
        assert uploads[folder] == payload and payload["events"][1]["loss"] == loss
        assert payload["config"]["interrupted"] and folder.name == f"host-{payload['config']['host_attempt']}"
        for name in ("training.json", "latest.pt", "wandb-payload.json", "wandb.done"):
            assert not (folder / name).exists()
    assert uploads[out]["events"][1]["loss"] == .3
    assert uploads[out]["config"]["training_sha256"] == receipt["sha256"]
    assert not (out / "wandb-recovery.json").exists()


def test_unresolved_fit_retains_reservation_and_refuses_resubmission(tmp_path, monkeypatch, fake_receipt):
    from contextlib import contextmanager, nullcontext
    from unittest.mock import Mock

    from infra import modal_stage2 as fit

    remote = Mock(side_effect=RuntimeError("unreconciled worker re-entry"))
    reservations = []

    @contextmanager
    def reserve(*args, **kwargs):
        reservations.append(args)
        yield fake_receipt

    app = SimpleNamespace(name="fixture", run=nullcontext, function=lambda **_: lambda _: SimpleNamespace(remote=remote))
    monkeypatch.setattr(fit, "modal", SimpleNamespace(App=lambda _: app, enable_output=nullcontext))
    monkeypatch.setattr(fit, "reserve", reserve)
    monkeypatch.setattr(fit, "worker_sources", dict)
    monkeypatch.setattr(fit, "approved_worker_sources", lambda _: {})
    monkeypatch.setattr(fit, "training_image_for", lambda *_: None)
    inputs = dict(config=s.fit_config("ppo", s.PILOT, s.RATES[0], 1), behavior_sha256=p.V1_SHA256,
                  actor_sha256=p.V1_SHA256, recording=dict(behavior_sha256=p.V1_SHA256, sampler="flow-sde", producer="v1"))
    with monkeypatch.context() as patch:
        def refuse():
            assert (tmp_path / "started.json").exists()
            raise spend.SpendRefused("sibling failed")

        patch.setattr(spend, "assert_no_failure", refuse)
        with pytest.raises(spend.SpendRefused, match="sibling failed"):
            fit.fit(tmp_path, inputs, {}, parent=None, spend_cap=1, source_files={})
        archived, = (tmp_path / "unsent").glob("*/started.json")
        assert s.read_sealed(archived)["inputs"] == inputs and not (tmp_path / "started.json").exists()
        remote.assert_not_called()
        reservations.clear()
    with pytest.raises(RuntimeError, match="unreconciled"):
        fit.fit(tmp_path, inputs, {}, parent=None, spend_cap=1, source_files={})
    with pytest.raises(gates.GateError, match="full allowance stays charged"):
        fit.fit(tmp_path, inputs, {}, parent=None, spend_cap=1, source_files={})
    assert len(reservations) == remote.call_count == 1
    fake_receipt.assert_not_called()
    fake_receipt.succeeded.assert_not_called()


@pytest.mark.parametrize("scenario,expected", [
    ("lost", 2), ("gate", 1), ("worker", 1), ("exhaust", 3),
    ("journal", 1), ("pending", 1), ("teardown", 1), ("mismatch", 1),
])
def test_runner_host_fit_reconciliation(tmp_path, monkeypatch, fit_volume, stage2_claims, scenario, expected):
    from contextlib import contextmanager, nullcontext
    from decimal import Decimal
    from infra import modal_stage2 as fit, stage2_host
    from scripts import stage2_jobs

    out, state = tmp_path / "round-1", tmp_path / "state"
    step = state / "steps/trial"
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "RUN", tmp_path)
    monkeypatch.setattr(runner, "STATE", state)
    monkeypatch.setattr(runner, "FAILURE", tmp_path / "failure.json")
    monkeypatch.setattr(stage2_layout, "RUN", tmp_path)
    monkeypatch.setattr(stage2_jobs, "STATE", state)
    monkeypatch.setattr(stage2_jobs, "approved_source", lambda *_: {})
    monkeypatch.setattr(stage2_jobs, "publish", lambda *args, **kwargs: None)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("CAP", "100")
    monkeypatch.setattr(spend, "metered_cost", lambda *, per_app: (Decimal(0), {}))
    monkeypatch.setattr(fit, "worker_sources", dict)
    monkeypatch.setattr(fit, "approved_worker_sources", lambda _: {})
    monkeypatch.setattr(fit, "training_image_for", lambda *_: None)
    monkeypatch.setattr(fit, "interrupted_journal", lambda *_: pytest.fail("read lost metrics"))
    admissions = []
    monkeypatch.setattr(gates, "admitted_round", lambda result, *args, **kwargs: admissions.append(result))
    monkeypatch.setattr(fit, "time", SimpleNamespace(sleep=lambda _: None))
    inputs = dict(config=s.fit_config("ppo", s.PILOT, s.RATES[0], 1), source_sha256="approved",
                  behavior_sha256=p.V1_SHA256, actor_sha256=p.V1_SHA256,
                  recording=dict(behavior_sha256=p.V1_SHA256, sampler="flow-sde", producer="v1", shard_order=[2, 1]))
    calls, checked, reads = [], [], []

    def read(name):
        reads.append(name)
        if scenario in ("journal", "mismatch") and len(reads) == 1:
            def partial():
                yield b"discard partial bytes"
                raise TimeoutError("journal download")
            return partial()
        if scenario == "pending" and len(reads) <= fit.JOURNAL_READS:
            raise fit.modal.exception.ConnectionError("journal unavailable")
        return [fit_volume[name]]

    def remote(request, limit, sources, key):
        attempt = len(calls) + 1
        assert request == inputs and key[-1] == attempt and limit == s.ROUND_SECONDS
        assert len(checked) == attempt - 1 and not (out / "latest.pt").exists()
        assert not reads and not runner.FAILURE.exists()
        stage2_claims.id = f"fc-{attempt}"
        assert fit.claim_stage2_entry(key) == 1
        calls.append(key)
        if scenario == "worker":
            def worker():
                raise TimeoutError("worker timeout")
            stage2_host.protect_worker(worker)()
        if scenario == "gate":
            return dict(worker_entries=1, gpu_seconds=1., error="connection lost", error_type="GateError"), None
        digest = fit.commit_events(key, 1, [], complete=True)
        if (scenario == "lost" and attempt == 1) or scenario == "exhaust":
            raise fit.modal.exception.ConnectionError("temporary DNS outage")
        if scenario == "mismatch":
            digest = "0" * 64
        return dict(worker_entries=1, gpu_seconds=1., worker_sources={}, worker_source_sha256="approved",
                    journal_sha256=digest, updates=[]), b"new checkpoint"

    @contextmanager
    def app_run():
        yield
        if scenario == "teardown":
            assert s.read_sealed(out / "host-1/returned.json")["metrics"]["journal_sha256"]
            assert (out / "host-1/returned.pt").read_bytes() == b"new checkpoint"
            raise TimeoutError("disconnect")

    def app(name):
        return SimpleNamespace(name=name, run=app_run, app_id="ap-" + str(len(calls) + 1) * 22,
                               function=lambda **kwargs: lambda worker: SimpleNamespace(remote=remote))

    def info(*args):
        attempt = len(calls)
        record = s.read_sealed(step / f"host-{attempt}.json")
        assert record["status"] == "interrupted" and record["error"] == "temporary DNS outage" and record["time"]
        assert args == ("app", "info", record["app_id"], "--json")
        assert record["app_id"] == "ap-" + str(attempt) * 22
        checked.append(attempt)
        return json.dumps(dict(app_id=record["app_id"], description=record["apps"][-1]["name"],
                               lifecycle=dict(state="stopped")))

    async def subprocess(*command, env, **kwargs):
        async def wait():
            with monkeypatch.context() as child:
                for name in ("STEP", "STATE", "PHASE", "FAILURE"):
                    child.setenv(f"MICROVLA_STAGE2_{name}", env[f"MICROVLA_STAGE2_{name}"])
                try:
                    stage2_jobs.main(command[3:])
                except spend.HostInterrupted:
                    return stage2_host.INTERRUPTED_EXIT
                except (gates.GateError, RuntimeError, TimeoutError):
                    assert scenario in ("worker", "gate", "pending", "teardown", "mismatch")
                    return 1
                return 0
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(fit.JOURNALS, "read_file", read)
    monkeypatch.setattr(fit.modal, "App", app)
    monkeypatch.setattr(fit.modal, "enable_output", nullcontext)
    monkeypatch.setattr(spend, "modal_output", info)
    monkeypatch.setattr(spend, "active_apps", list)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", subprocess)
    obj = runner.Runner.__new__(runner.Runner)
    obj.source, obj.token, obj.phase, obj.py = "approved", "test", "smoke", "unused"
    obj.args, obj.artifacts = SimpleNamespace(max_containers=1), set()

    def run_step():
        asyncio.run(obj.step("trial", "fit", out, dict(inputs=inputs, parent=None, assets={}),
                             ["training.json", "started.json", "latest.pt"], source_receipt="training.json"))

    with runner.failure_scope("smoke"):
        with nullcontext() if scenario in ("lost", "journal") else pytest.raises(RuntimeError):
            run_step()
        if scenario in ("pending", "teardown"):
            folder = out / "host-1"
            before_resume = fit.JOURNAL_READS if scenario == "pending" else 0
            assert len(reads) == before_resume and not checked and not admissions
            assert not list(step.glob("host-*.json"))
            for directory in (folder, out):
                assert not (directory / "training.json").exists() and not (directory / "latest.pt").exists()
            saved = s.read_sealed(folder / "returned.json")
            assert saved["started_sha256"] == s.read_sealed(folder / "started.json")["sha256"]
            assert (folder / "returned.pt").read_bytes() == b"new checkpoint"
            (folder / "returned.pt").write_bytes(b"changed")
            runner.FAILURE.unlink()
            with pytest.raises(RuntimeError):
                run_step()
            assert len(reads) == before_resume and not admissions and not list(step.glob("host-*.json"))
            (folder / "returned.pt").write_bytes(b"new checkpoint")
            runner.FAILURE.unlink()  # Normal operator resume after the client outage.
            run_step()
            assert s.read_sealed(out / "training.json")["metrics"] == saved["metrics"]
    assert len(calls) == len(set(calls)) == expected
    holds = json.loads(spend.ledger_path().read_bytes())["pending"]
    assert len(holds) == expected
    for attempt in checked:
        receipt = s.read_sealed(step / f"host-{attempt}.json")
        hold = holds[receipt["apps"][-1]["reservation"]]
        assert not hold["complete"] and float(hold["dollars"]) == fit.MAX_ENTRIES * s.ROUND_SECONDS * fit.RATE * fit.MARGIN
        assert s.read_sealed(step / f"host-{attempt}-stopped.json")["interrupted_sha256"] == receipt["sha256"]
        assert s.read_sealed(out / f"host-{attempt}/started.json")["worker_entry"] == list(calls[attempt - 1])
    if scenario in ("journal", "pending", "teardown", "mismatch"):
        count = before_resume + 1 if scenario in ("pending", "teardown") else 2
        assert reads == [f"/{fit.journal_path(calls[0], 1)}"] * count and not checked
        receipt = s.read_sealed(out / "training.json")
        if scenario == "mismatch":
            assert not admissions and receipt["status"] == "failed" and "disagrees" in receipt["failure"]
            assert not (out / "latest.pt").exists() and (step / "host-1-failed.json").exists()
        else:
            assert admissions == [receipt] and receipt["status"] == "admitted" and not runner.FAILURE.exists()
            assert (out / "latest.pt").read_bytes() == b"new checkpoint"
            app, = s.read_sealed(step / "host-1.json")["apps"]
            assert holds[app["reservation"]]["complete"] is (scenario == "journal")
    elif scenario == "lost":
        assert checked == [1] and not runner.FAILURE.exists()
        assert reads == [f"/{fit.journal_path(calls[1], 1)}"] and len(fit_volume) == 2
        assert (out / "latest.pt").read_bytes() == b"new checkpoint"
        assert s.read_sealed(out / "training.json")["host_attempt"] == 2
        appendix = import_module("experiments.05_comparison.stage2_analysis").host_appendix(state / "steps")
        assert appendix["host_by_method"]["ppo"]["fit"] == dict(steps=1, attempts=2, interruptions=1)
    else:
        assert runner.FAILURE.exists() and not (out / "latest.pt").exists() and not reads
        assert checked == ([1, 2, 3] if scenario == "exhaust" else [])
        if scenario in ("worker", "gate"):
            assert s.read_sealed(step / "host-1-failed.json")["status"] == "failed"
            with pytest.raises(ValueError, match="Cannot retry"):
                stage2_host.next_attempt(step, s.read_sealed(step / "request.json"), reconcile=True)
        if scenario == "gate":
            assert s.read_sealed(out / "training.json")["status"] == "failed"


def test_host_wait_requires_positive_stop_and_rechecks_after_stop(monkeypatch):
    from infra import stage2_host

    clock = SimpleNamespace(now=0)
    app = dict(app_id="ap-" + "X" * 22, name="microvla-s2-fixture")
    commands = []

    def command(*args):
        commands.append(args)
        if len(commands) == 1:
            raise OSError("offline")
        if args[1] == "stop":
            return ""
        state = "stopped" if len(commands) >= 6 else "ephemeral"
        return json.dumps(dict(app_id=app["app_id"], description=app["name"], lifecycle=dict(state=state)))

    monkeypatch.setattr(stage2_host, "time", SimpleNamespace(monotonic=lambda: clock.now,
                        sleep=lambda seconds: setattr(clock, "now", clock.now + seconds)))
    monkeypatch.setattr(stage2_host, "WAIT_SECONDS", 15)
    monkeypatch.setattr(spend, "modal_output", command)
    monkeypatch.setattr(spend, "active_apps", list)
    assert stage2_host.wait_stopped(app)["stop_requested"]
    assert commands[-2:] == [("app", "stop", app["app_id"], "--yes"), ("app", "info", app["app_id"], "--json")]
    monkeypatch.setattr(spend, "active_apps", lambda: [(app["name"], app["app_id"])])
    with pytest.raises(RuntimeError, match="Cannot verify stopped"):
        stage2_host.wait_stopped(app)
    with pytest.raises(ValueError, match="identity mismatch"):
        stage2_host.wait_stopped(dict(app, app_id="ap-" + "Y" * 22))
    assert commands[-1][1] == "info"


def test_host_error_boundary():
    import socket
    from infra import modal_app, stage2_host
    from grpclib import GRPCError, Status

    errors = modal_app.modal.exception
    for error in (errors.ClientClosed(), errors.ConnectionError(), TimeoutError(), socket.gaierror(socket.EAI_AGAIN, ""),
                  GRPCError(Status.UNAVAILABLE), GRPCError(Status.DEADLINE_EXCEEDED)):
        assert stage2_host.transient(error)
    remote = TimeoutError()
    remote.__line_cache__ = {}
    for error in (errors.FunctionTimeoutError(), remote, stage2_host.WorkerError("timeout"),
                  spend.SpendBusy("cap"), GRPCError(Status.INTERNAL), OSError("offline"),
                  gates.GateError("UNAVAILABLE"), RuntimeError("Temporary failure in name resolution")):
        assert not stage2_host.transient(error)


def test_host_refusals_resume_same_attempt_without_retry(tmp_path, monkeypatch, fake_receipt):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from infra import modal_app, stage2_host

    step, out = tmp_path / "step", tmp_path / "out"
    request = p.seal_manifest(kind=s.DENSE, out=str(out))
    worker = Mock()
    fake_receipt.key = "reservation"
    app = SimpleNamespace(app_id="ap-" + "A" * 22, name="microvla-s2-trial", run=nullcontext)
    for error in (spend.SpendRefused("cap"), spend.SpendBusy("busy"), TimeoutError("local guard")):
        with pytest.raises(type(error)), stage2_host.attempt_scope(step, request):
            if type(error) is spend.SpendRefused:
                raise error  # Before app setup.
            with stage2_host.run(fake_receipt, app), monkeypatch.context() as patch:
                started = stage2_host.staging(out) / "started.json"
                p.write_manifest(started, p.seal_manifest(host_attempt=stage2_host.number()))
                patch.setattr(spend, "assert_no_failure", Mock(side_effect=error))
                modal_app.submit_stage2_fit(worker, started)
        assert not list(step.glob("host-*.json"))
        assert stage2_host.next_attempt(step, request, reconcile=True) == 1
    worker.remote.assert_not_called()
    archived = list((out / "host-1/unsent").glob("*/started.json"))
    assert len(archived) == 2 and not started.exists()
    assert all(s.read_sealed(path)["host_attempt"] == 1 for path in archived)
    with stage2_host.attempt_scope(step, request), stage2_host.run(fake_receipt, app):
        p.write_manifest(started, p.seal_manifest(host_attempt=stage2_host.number()))
        modal_app.submit_stage2_fit(worker, started)
    worker.remote.assert_called_once_with()
    assert stage2_host.require_completed(step, request) == 1


def test_dense_final_guard_only_archives_provably_unsent_fit(tmp_path, stage_failure_path):
    from unittest.mock import Mock
    from infra.modal_app import submit_stage2_fit

    worker = Mock()
    started = tmp_path / "recap-dense/seed-0/started.json"
    attempt = p.seal_manifest(worker_entry=[s.DENSE, "key"], inputs={}, allocation_seconds=3600)
    p.write_manifest(started, attempt)
    stage_failure_path.parent.mkdir(parents=True, exist_ok=True)
    stage_failure_path.touch()
    with pytest.raises(spend.SpendRefused):
        submit_stage2_fit(worker, started, {}, "seed-0", "L4", True, True)
    worker.remote.assert_not_called()
    archived, = (started.parent / "unsent").glob("*/started.json")
    assert not started.exists() and s.read_sealed(archived) == attempt
    stage_failure_path.unlink()
    p.write_manifest(started, attempt)
    worker.remote.side_effect = spend.SpendRefused("remote exception")
    with pytest.raises(spend.SpendRefused, match="remote exception"):
        submit_stage2_fit(worker, started, {}, "seed-0", "L4", True, True)
    assert s.read_sealed(started) == attempt


def test_collection_claims_bind_approved_source_and_submission_path(tmp_path, monkeypatch, stage2_claims):
    from core.rollout import Results
    from core.stage2_collection import ExactGroups
    from core.stage_test_evidence import source_tree_hash
    from infra import modal_app

    spec = "tiny:mock"
    jobs = [dict(suite=p.SUITE, task_id=0, init=["random", 23], noise_seed=i, group_id="g", replica_id=i)
            for i in range(4)]

    def submit(results, shards, *args, exact, **kwargs):
        (call, keys), = shards
        entry, manifest = call[-2:]
        assert entry == ("collection", source_tree_hash(manifest=manifest), str(exact.paths(keys)[0]))
        assert modal_app.claim_stage2_entry(entry) == 1

    monkeypatch.setattr(modal_app, "_collect_waves", submit)
    monkeypatch.setattr(modal_app, "_mount_policies", lambda *args: (
        {spec: (spec, p.V1_SHA256, p.V1_SHA256)}, {spec: p.V1_SHA256}, []))

    def collect(out, manifest):
        with Results(out) as results:
            modal_app.collect_modal(results, spec, jobs, shard_size=4, exact=ExactGroups(out), source_files=manifest)

    first = {"core/stage2_protocol.py": s.digest(s.__file__)}
    second = {**first, "tests/test_stage2.py": s.digest(__file__)}
    collect(tmp_path, first)
    collect(tmp_path, second)
    collect(tmp_path / "other", second)
    stage2_claims.id = "fc-duplicate"
    with pytest.raises(RuntimeError, match="Duplicate Stage 2 submission"):
        collect(tmp_path, second)
    with pytest.raises(ValueError, match="approved source"):
        collect(tmp_path, None)


def test_stop_during_journaling_archives_unsent_wave(tmp_path, monkeypatch, stage_failure_path, fake_receipt):
    from contextlib import nullcontext
    from core.rollout import Results
    from core.stage2_collection import ExactGroups
    from infra import modal_app

    exact = ExactGroups(tmp_path)
    original = exact.submit
    groups = [{(group, replica) for replica in range(4)} for group in range(2)]

    def submit(keys):
        original(keys)
        stage_failure_path.parent.mkdir(parents=True, exist_ok=True)
        stage_failure_path.touch()

    monkeypatch.setattr(exact, "submit", submit)
    monkeypatch.setattr(spend, "reserve", lambda *a, **kw: nullcontext(fake_receipt))
    monkeypatch.setattr(modal_app, "modal", SimpleNamespace(
        App=lambda name: SimpleNamespace(name=name, run=nullcontext)))
    remote = SimpleNamespace(starmap=lambda *a, **kw: pytest.fail("wave submitted"))
    with Results(tmp_path) as results:
        with pytest.raises(spend.SpendRefused):
            modal_app._collect_waves(results, [((), keys) for keys in groups], lambda _: remote, {},
                                     modal_app.RolloutConfig(), True, 1, 2, exact=exact)
        exact.recover(results)
        assert len(list((exact.directory / "unsent").glob("*/*.json"))) == 2
        for keys in groups:
            original(keys)
        with pytest.raises(ValueError, match="Unaccounted"):
            exact.recover(results)


def test_partial_journal_is_unsent_but_remote_error_stays_unresolved(tmp_path, monkeypatch, stage_failure_path,
                                                                    fake_receipt):
    from contextlib import nullcontext
    from core.rollout import Results
    from core.stage2_collection import ExactGroups
    from infra import modal_app, stage2_host

    step = tmp_path / "step"
    request = p.seal_manifest(kind="collect", out=str(tmp_path))
    exact = ExactGroups(tmp_path)
    original = exact.submit
    groups = [{(i, replica) for replica in range(4)} for i in range(2)]
    monkeypatch.setattr(spend, "reserve", lambda *a, **kw: nullcontext(fake_receipt))
    fake_receipt.key = "reservation"
    monkeypatch.setattr(modal_app.modal, "App", lambda name: SimpleNamespace(
        name=name, run=nullcontext, app_id="ap-" + "A" * 22))

    def submit(keys):
        if keys == groups[1]:
            raise OSError("journal unavailable")
        original(keys)

    def remote(*args, **kwargs):
        raise RuntimeError("unknown submission outcome")

    with Results(tmp_path) as results:
        def wave():
            modal_app._collect_waves(results, [((), keys) for keys in groups],
                                     lambda _: SimpleNamespace(starmap=remote), {},
                                     modal_app.RolloutConfig(), True, 1, 2, exact=exact)

        monkeypatch.setattr(exact, "submit", submit)
        with pytest.raises(OSError, match="journal unavailable"), stage2_host.attempt_scope(step, request):
            wave()
        assert stage2_host.next_attempt(step, request, reconcile=True) == 1
        assert len(list((exact.directory / "unsent").glob("*/*.json"))) == 1
        exact.recover(results)
        monkeypatch.setattr(exact, "submit", original)
        with pytest.raises(RuntimeError, match="unknown submission outcome"), stage2_host.attempt_scope(step, request):
            wave()
        with pytest.raises(ValueError, match="Unaccounted"):
            exact.recover(results)


@pytest.mark.parametrize("kind", ["collect", "evaluate"])
def test_host_wave_retries_only_unreturned_submissions(tmp_path, monkeypatch, stage2_claims, kind):
    from contextlib import nullcontext
    from decimal import Decimal
    from core import rollout, stage_test_evidence
    from core.stage2_collection import ExactGroups, ExactStarts
    from infra import modal_app, stage2_host

    step, out = tmp_path / "step", tmp_path / "out"
    request = p.seal_manifest(kind=kind, out=str(out))
    checkpoint = tmp_path / "model"
    checkpoint.write_bytes(b"fixture")
    spec, digest = f"tiny:{checkpoint}", s.digest(checkpoint)
    manifest = {"fixture.py": "a" * 64}
    source = stage_test_evidence.source_tree_hash(manifest=manifest)
    jobs = [dict(suite=p.SUITE, task_id=0, init=["random", group], group_id=group, replica_id=replica,
                 noise_seed=replica, video=False, _arm="v1") for group in (11, 12) for replica in range(4)]
    bundles = [[(spec, job)] for job in jobs[::4]]
    evaluation = kind == "evaluate"
    submitted = []

    def stream(calls, *, order_outputs):
        attempt = stage2_host.number()
        claims = [call[-1] if evaluation else call[-2] for call in calls]
        submitted.append(claims)
        stage2_claims.id = f"fc-{attempt}"
        for key in claims:
            assert key[-1] == attempt and modal_app.claim_stage2_entry(key) == 1
        policy, batch = calls[0][:2]
        if evaluation:
            policy, job = batch[0][0]
            batch = [job]
        outputs = [(dict(job, policy_spec=policy, checkpoint_sha256=digest, success=False, arm="v1",
                         worker_entries=1, worker_source_sha256=source, host_cpu={"model": "fixture"},
                         shard_id=str(attempt)), None if evaluation else b"episode", None) for job in batch]
        yield outputs, 1., {}
        if attempt == 1:
            raise TimeoutError("client stream")

    def app(name):
        return SimpleNamespace(name=name, run=nullcontext, app_id="ap-" + str(stage2_host.number()) * 22)

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("MICROVLA_STAGE2_STEP", "microvla-s2-wave")
    monkeypatch.setattr(spend, "metered_cost", lambda *, per_app: (Decimal(0), {}))
    monkeypatch.setattr(modal_app.modal, "App", app)
    monkeypatch.setattr(modal_app.modal, "enable_output", nullcontext)
    monkeypatch.setattr(modal_app, "microvla_root", lambda: tmp_path)
    monkeypatch.setattr(modal_app, "rollout_function", lambda *args, **kwargs: SimpleNamespace(starmap=stream))
    monkeypatch.setattr(stage2_host, "wait_stopped", lambda app: dict(app_id=app["app_id"], state="stopped"))
    exact = ExactStarts(out, "run", bundles) if evaluation else ExactGroups(out)

    def collect():
        options = dict(source_files=manifest, spend_cap=10, max_containers=2, original=True, exact=exact)
        with spend.stage_step(), stage2_host.attempt_scope(step, request), rollout.Results(out, unique=evaluation) as results:
            if evaluation:
                exact.recover(results)
                modal_app.collect_evaluation_modal(results, bundles, 1, stage=True, expected_digests={spec: digest},
                                                   **options)
            else:
                modal_app.collect_modal(results, spec, jobs, record=True, shard_size=4, expected_sha256=digest, **options)
            exact.recover(results, complete=True)
            assert len(results.rows) == (2 if evaluation else 8)
            assert len(results.path.read_bytes().splitlines()) == len(results.rows)

    with pytest.raises(spend.HostInterrupted):
        collect()
    assert not spend.stage_failure_record() and len(list(exact.directory.glob("*.json"))) == 2
    with pytest.raises(FileNotFoundError):
        stage2_host.next_attempt(step, request)
    assert len(list(exact.directory.glob("*.json"))) == 2
    assert stage2_host.next_attempt(step, request, reconcile=True) == 2
    with pytest.raises(ValueError, match="Missing or conflicting"):
        stage2_host.require_completed(step, request)
    assert len(list(exact.directory.glob("*.json"))) == 1
    collect()
    assert [len(wave) for wave in submitted] == [2, 1]
    assert submitted[0][1][:-1] == submitted[1][0][:-1]
    holds = json.loads(spend.ledger_path().read_bytes())["pending"]
    assert sorted(entry["complete"] for entry in holds.values()) == [False, True]


def test_exact_group_recovers_partial_commit_and_rejects_uncounted_attempt(tmp_path):
    from core.rollout import Results, job_key
    from core.stage2_collection import ExactGroups

    exact = ExactGroups(tmp_path)
    rows = [dict(policy_spec="tiny:checkpoint", checkpoint_sha256="a" * 64, suite=p.SUITE, task_id=0,
                 init=["random", 41], noise_seed=i, success=False) for i in range(4)]
    keys = {job_key(row["policy_spec"], row) for row in rows}
    with Results(tmp_path) as results:
        exact.submit(keys)
        exact.receive(results, [(row, b"episode", None) for row in rows])
        for row in rows[:2]:
            results.commit(dict(row))
    with Results(tmp_path) as results:
        exact.recover(results)
        assert results.rows.keys() == keys
        exact.recover(results, complete=True)
        exact.submit({job_key(row["policy_spec"], dict(row, init=["random", 42])) for row in rows})
        with pytest.raises(ValueError, match="Unaccounted"):
            exact.recover(results)
        results.commit(dict(rows[0]), b"episode")
        with pytest.raises(ValueError, match="Duplicate"):
            exact.recover(results)


def test_rollout_mounted_hash_checked_before_episode(monkeypatch):
    from core import rollout

    original, mounted = "a" * 64, "b" * 64
    monkeypatch.setattr(rollout, "load_policy", lambda *_args, **_kwargs: SimpleNamespace(checkpoint_sha256=mounted))
    with pytest.raises(ValueError, match="Worker-loaded checkpoint"):
        rollout.Runner("tiny:mount.pt", "cpu", base_sha256=original, mounted_sha256=original)
    worker = rollout.Runner("tiny:mount.pt", "cpu", base_sha256=original, mounted_sha256=mounted)
    assert worker.policy.checkpoint_sha256 == original and worker.policy.mounted_checkpoint_sha256 == mounted


def test_preflight_requires_sft_and_every_gate_shard_before_submission(tmp_path):
    from core.stage2_data import check_stage1_snapshot

    files = [tmp_path / f"{recipe}-{seed}" / name for seed in s.SEEDS for recipe in s.ANCHORS.values()
             for name in ("latest.pt", "training.json")]
    files.extend(tmp_path / f"practice-{seed}/summary.json" for seed in s.SEEDS)
    files.extend(tmp_path / f"pool-{seed}" / name for seed in (s.PILOT, *s.SEEDS)
                 for name in ("manifest.json", "collection.json", "results.jsonl", "collection-manifest.json"))
    gate = tmp_path / "gate-decisions"
    files.extend(gate / name for name in ("manifest.json", "collection.json", "results.jsonl",
                                          "shards/first.npz", "shards/last.npz"))
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    receipt = gate / "collection-manifest.json"
    p.write_manifest(receipt, p.seal_manifest(episodes=2, shard_sha256={"first.npz": "a" * 64, "last.npz": "b" * 64}))
    check_stage1_snapshot(tmp_path)
    obj = runner.Runner.__new__(runner.Runner)
    obj.args = SimpleNamespace(stage1_run=tmp_path)
    obj.step = lambda *args, **kwargs: pytest.fail("submitted preflight with missing inputs")
    for path in [*files, receipt]:
        saved = path.rename(path.with_suffix(".absent"))
        with pytest.raises(ValueError, match="Missing Stage 1 snapshot"):
            asyncio.run(obj.preflight())
        saved.rename(path)


def test_snapshot_checks_recording_and_each_seed_lineage(tmp_path, monkeypatch):
    from core import stage2_data as data

    locks = dict(practice={}, pools=dict(pools={str(seed): seed for seed in (s.PILOT, *s.SEEDS)}))
    monkeypatch.setattr(data, "stage_recording", lambda *args: ([], {"sha256": "gate"}))
    pools, anchors = [], []

    def pool(directory, seed):
        assert directory == tmp_path / f"pool-{seed}"
        pools.append(seed)
        return seed

    monkeypatch.setattr(data, "round1_index", pool)
    monkeypatch.setattr(data, "import_anchor", lambda root, locks, selection, seed, index, method:
                        anchors.append((seed, index, method)))
    with pytest.raises(ValueError, match="gate recording"):
        data.verify_stage1_snapshot(tmp_path, locks, dict(gate_recording_sha256="other"))
    data.verify_stage1_snapshot(tmp_path, locks, dict(gate_recording_sha256="gate"))
    assert pools == [s.PILOT, *s.SEEDS]
    assert anchors == [(seed, seed, method) for seed in s.SEEDS for method in s.ANCHORS]


def test_stage1_inventory_refuses_coherent_replacement_and_changed_bytes(tmp_path, monkeypatch):
    from core import stage2_data as data

    registry = tmp_path / "registry"
    root = tmp_path / "snapshot"
    monkeypatch.setattr(s, "SEEDS", (0,))
    paths = [registry / "locks/locks.sha256", *(registry / "locks" / f"{key}.json" for key in p.STAGE_RNG),
             root / "practice-0/summary.json", *(root / f"{recipe}-0" / name for recipe in s.ANCHORS.values()
                                                for name in ("training.json", "latest.pt"))]
    for folder in (root / "gate-decisions", root / "pool-100", root / "pool-0"):
        shard = folder / "shards/x.npz"
        p.write_manifest(shard, {"episode": 1})
        p.write_manifest(folder / "collection-manifest.json", p.seal_manifest(shard_sha256={shard.name: s.digest(shard)}))
        paths.extend(folder / name for name in ("manifest.json", "collection.json", "results.jsonl"))
    for path in paths:
        p.write_manifest(path, {})
    selection = registry / "selection.json"
    s.pin(selection, p.seal_manifest(stage=1))
    inventory = data.stage1_inventory(root, registry)
    data.recheck_inventory(inventory)
    for path in [*paths, root / "gate-decisions/shards/x.npz", root / "pool-0/shards/x.npz"]:
        before = path.read_bytes()
        path.write_bytes(b"replacement")
        with pytest.raises(ValueError, match="snapshot changed"):
            data.recheck_inventory(inventory, path.parent)
        path.write_bytes(before)
    selection.write_bytes(p.manifest_bytes(p.seal_manifest(stage=1, replaced=True)))
    selection.with_suffix(".sha256").write_text(s.digest(selection) + "\n")
    assert s.read_pin(selection)["replaced"]
    with pytest.raises(ValueError, match="snapshot changed"):
        data.recheck_inventory(inventory)


def test_stage1_frozen_selection_refuses_other_grid_rate(tmp_path, monkeypatch):
    from core import stage_evidence

    obj = runner.Runner.__new__(runner.Runner)
    obj.stage1 = tmp_path
    locks = dict(practice={"sha256": "p"})
    monkeypatch.setattr(p, "stage_lock_file_digests", lambda _: {})
    for rate in (3e-5, 1e-4):
        selection = p.seal_manifest(stage=1, pilot_seed=s.PILOT, practice_lock_sha256="p", lock_file_sha256={},
                                    learning_rates={"rft": rate, "sft-continue": 1e-4},
                                    **dict.fromkeys(stage_evidence.COMMON_DIGESTS, "a" * 64))
        monkeypatch.setattr(s, "read_pin", lambda _: selection)
        if rate == 3e-5:
            assert obj.s1_selection(locks) == selection
        else:
            with pytest.raises(ValueError, match="frozen Stage 1"):
                obj.s1_selection(locks)


@pytest.fixture
def round1_indices(monkeypatch):
    from core.rollout import chunk_seed

    monkeypatch.setattr(s, "EPISODES", 4)
    jobs = [dict(suite=p.SUITE, group_id="selected", task_id=0, reset_seed=42, init=["random", 42],
                 replica_id=i, noise_seed=i) for i in range(4)]
    lock = p.seal_manifest(seed=0, jobs=jobs, round_one_group_ids=["selected"])
    rows = [dict(task=0, group="selected", reset=42, replica=i, noise_seed=i, **settled_row(),
                 chunks=[chunk_seed(job, j) for j in range(2)])
            for i, job in enumerate(jobs)]
    common = dict(sampler="flow-sde", behavior_sha256=p.V1_SHA256, progress_sha256=s.PROGRESS_SHA256,
                  episodes=4, decisions=8)
    pool = p.seal_manifest(manifest_sha256=lock["sha256"], **common,
                           pairing=[{k: v for k, v in dict(row, settled_obs_sha256="c" * 64).items()
                                     if k not in ("host_cpu", "settled_obs_components")} for row in rows])
    flow = p.seal_manifest(manifest_sha256=s.round1_lock(lock, "flow-sde")["sha256"], **common,
                           producer="v1", pairing=rows)
    euler = p.seal_manifest(manifest_sha256=s.round1_lock(lock, "euler")["sha256"], sampler="euler", producer="v1",
                            behavior_sha256=p.V1_SHA256, decisions=4,
                            pairing=[dict(row, chunks=row["chunks"][:1]) for row in rows])
    return lock, pool, flow, euler


def test_round1_flow_identity_only_allows_observation_drift(round1_indices):
    from core.stage2_data import round1_identity

    lock, pool, flow, _ = round1_indices
    report = round1_identity(pool, flow, lock)
    assert report["sha256"] == p.manifest_sha256(report)
    assert report["settled_obs_mismatches"] == report["replicas"] == 4
    assert report["pool_sha256"] == pool["sha256"] and report["flow_sha256"] == flow["sha256"]
    same = p.seal_manifest(**dict(pool, pairing=flow["pairing"]))
    assert round1_identity(same, flow, lock)["settled_obs_mismatches"] == 0
    for change in (dict(task=1), dict(reset=12), dict(replica=1), dict(group="other"), dict(noise_seed=5),
                   dict(settled_pose_sha256="d" * 64), dict(settled_obs_sha256="invalid")):
        for index in (pool, flow):
            rows = [dict(index["pairing"][0], **change), *index["pairing"][1:]]
            altered = p.seal_manifest(**dict(index, pairing=rows))
            with pytest.raises(ValueError, match="identity"):
                round1_identity(altered if index is pool else pool, altered if index is flow else flow, lock)
    with pytest.raises(ValueError):
        round1_identity(pool, p.seal_manifest(**dict(flow, pairing=flow["pairing"][:-1])), lock)


def test_round1_cross_sampler_realized_pairing(round1_indices):
    from core.stage2_data import round1_pairing

    lock, pool, flow, euler = round1_indices
    report = round1_pairing(flow, euler, lock)
    assert report["common_chunks"] == report["replicas"] == 4
    assert report["cross_host_render_differences"] == 0 and not report["cross_host_render_pairs"]
    with pytest.raises(ValueError, match="Round-one"):
        round1_pairing(pool, euler, lock)
    tail = [dict(row, chunks=[row["chunks"][0], 1]) for row in flow["pairing"]]
    with pytest.raises(ValueError, match="chunk keys"):
        round1_pairing(p.seal_manifest(**dict(flow, pairing=tail)), euler, lock)
    with pytest.raises(ValueError, match="Round-one"):
        round1_pairing(p.seal_manifest(**dict(flow, pairing=euler["pairing"])), euler, lock)
    for change in (dict(replica=1), dict(group="other"), dict(noise_seed=5), dict(chunks=[1]),
                   dict(settled_pose_sha256="d" * 64), dict(settled_obs_sha256="c" * 64)):
        altered = [dict(euler["pairing"][0], **change), *euler["pairing"][1:]]
        with pytest.raises(ValueError, match="Round-one"):
            round1_pairing(flow, p.seal_manifest(**dict(euler, pairing=altered)), lock)


def test_round1_only_cross_host_main_camera_drift_is_sealed(round1_indices):
    from core.stage2_data import round1_pairing

    lock, _, flow, euler = round1_indices

    def compare(change):
        rows = [euler["pairing"][0] | change, *euler["pairing"][1:]]
        return round1_pairing(flow, p.seal_manifest(**dict(euler, pairing=rows)), lock)

    changed = settled_row(flags="5", main="6", full="7")
    report = compare(changed)
    assert report["cross_host_render_differences"] == 1
    assert report["cross_host_render_pairs"] == [dict(flags_sha256=["1" * 64, "5" * 64], count=1)]
    assert report["sha256"] == p.manifest_sha256(report)
    assert compare(settled_row(flags="5"))["cross_host_render_differences"] == 0
    for invalid in (settled_row(main="6", full="7"), settled_row(main="6"), settled_row(flags="5", full="7"),
                    dict(changed, host_cpu={}), dict(changed, host_cpu=dict(flags_sha256="missing")),
                    dict(changed, settled_pose_sha256="8" * 64), dict(changed, settled_obs_components={}),
                    dict(changed, settled_obs_sha256="bad")):
        with pytest.raises(ValueError, match="Round-one"):
            compare(invalid)
    for key in ("observation.state", "observation.images.image2", "extra"):
        for base in (changed, settled_row(flags="5")):
            corrupted = base["settled_obs_components"] | {key: "9" * 64}
            with pytest.raises(ValueError, match="Round-one"):
                compare(dict(base, settled_obs_components=corrupted))


def test_stage2_repeated_v1_and_colocated_sampler_pairing():
    from core.stage2_evaluate import pairing_reasons

    left = dict(settled_row(), first_frame_sha256="a" * 64, shard_id="one", method="v1",
                policy_calls=1, noise_sha256=["noise"])
    right = dict(left, **settled_row(flags="5", main="6", full="7"), first_frame_sha256="b" * 64)
    differences = Counter()
    gates.compare_settled((left, right), differences, evaluation=True)
    assert differences == {("1" * 64, "5" * 64): 1}
    with pytest.raises(ValueError, match="observations"):
        gates.compare_settled((left, dict(left, first_frame_sha256="b" * 64)), differences, evaluation=True)
    with pytest.raises(ValueError, match="shard"):
        pairing_reasons([left, right], {})
    assert not pairing_reasons([left, left.copy()], {})
    for key in left["settled_obs_components"]:
        altered = dict(left, settled_obs_components=left["settled_obs_components"] | {key: "0" * 64})
        assert pairing_reasons([left, altered], {}) == ["settled_obs_components"]


def test_round1_seed_preparation_and_fit_mount_verified_stage2_shards(tmp_path, monkeypatch, round1_indices):
    lock, pool, flow, euler = round1_indices
    monkeypatch.setattr(runner, "RUN", tmp_path)
    monkeypatch.setattr(runner, "SELECTION", tmp_path / "selection.json")
    s.pin(runner.SELECTION, p.seal_manifest(stage=2))
    obj = runner.Runner.__new__(runner.Runner)
    obj.source, obj.artifacts = "fixture", set()
    obj.base = tmp_path / "v1.pt"
    obj.base.touch()
    obj.demos = tmp_path / "demos"
    obj.s1_locks = lambda: {"pools": {"pools": {"0": lock}}}
    obj.locks = lambda: dict.fromkeys(s.GENERATOR, {})
    obj.round_receipt = lambda *_: {}
    obj.anchor = lambda seed, method: (method, obj.stage1_pool(seed))
    p.write_manifest(tmp_path / "gate-decisions/gate.json", p.seal_manifest(
        gate_pack_sha256="pack", gate_keys_sha256="keys", gate_recording_sha256="gate"))
    p.write_manifest(tmp_path / "imports/demos/demos.json", p.seal_manifest())
    indices = {"flow-sde": flow, "euler": euler}
    collected, fitted = [], []

    async def import_pool(seed):
        p.write_manifest(tmp_path / f"imports/pool-{seed}/index.json", pool)

    async def step(name, kind, out, args, *_, **kwargs):
        if kind == "collect":
            sampler = args["sampler"]
            assert args["producer"] == "v1" and args["behavior"] == p.V1_SHA256
            assert args["lock"] == s.round1_lock(lock, sampler)
            assert out == tmp_path / f"recordings/v1-{sampler}-0"
            p.write_manifest(out / "index.json", indices[sampler])
            collected.append(sampler)
        else:
            assert kind == "fit"
            inputs = args["inputs"]
            method = inputs["config"]["method"]
            sampler = "flow-sde" if method in s.FLOW_METHODS else "euler"
            assert inputs["recording"]["manifest_sha256"] == indices[sampler]["manifest_sha256"]
            assert inputs["round1_pairing_sha256"] == pairing["sha256"]
            assert args["assets"]["rollouts"] == str(tmp_path / f"recordings/v1-{sampler}-0/shards")
            fitted.append(method)

    obj.import_pool, obj.step = import_pool, step
    assert asyncio.run(obj.prepare_seed(0)) == [(method, pool) for method in s.ANCHORS]
    assert sorted(collected) == ["euler", "flow-sde"]
    identity = s.read_sealed(tmp_path / "recordings/v1-flow-sde-0/stage1-identity.json")
    pairing = s.read_sealed(tmp_path / "recordings/v1-euler-0/round1-pairing.json")
    assert identity["seed"] == 0 and identity["settled_obs_mismatches"] == 4
    assert pairing["stage1_identity_sha256"] == identity["sha256"]
    for method in s.METHODS:
        asyncio.run(obj.fit(method, 0, s.METHOD_RATES[method][0], 1))
    assert fitted == list(s.METHODS)


def test_stage2_worker_modules_defer_torch_and_numpy():
    import subprocess

    # This pytest module already imported both libraries. Check worker startup in a fresh interpreter.
    probe = """
import os, sys
from infra import modal_app, modal_render_probe, modal_stage2, modal_stage2_power, modal_stage2_replay, modal_tests, modal_wandb
from infra import modal_torch_cpu_probe
loaded = {"torch", "numpy"}.intersection(sys.modules)
if loaded:
    raise RuntimeError(f"Imported before Stage 2 CPU pin: {sorted(loaded)}")
os.environ.pop("NPY_DISABLE_CPU_FEATURES", None)
modal_app.pin_stage2_cpu_env()
assert "numpy" not in sys.modules
pin = os.environ["NPY_DISABLE_CPU_FEATURES"]
from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
targets = "AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
assert pin == " ".join(name for name in targets.split() if name in __cpu_dispatch__)
assert not any(__cpu_features__[name] for name in pin.split())
assert modal_app.stage2_cpu_runtime()["env"]["NPY_DISABLE_CPU_FEATURES"] == pin
"""
    subprocess.run([sys.executable, "-c", probe], cwd=Path(__file__).resolve().parents[1], check=True)


def test_pin_stage2_cpu_env_restores_overrides_and_missing_keys(monkeypatch):
    from numpy._core._multiarray_umath import __cpu_dispatch__
    from core.common import numpy_limit
    from infra.modal_app import RENDER_ENV, STAGE2_CPU_ENV, pin_stage2_cpu_env, render_metadata

    monkeypatch.setitem(RENDER_ENV, "LP_NATIVE_VECTOR_WIDTH", "128")
    for key in STAGE2_CPU_ENV | RENDER_ENV:
        monkeypatch.setenv(key, "overridden")
    monkeypatch.setenv("GALLIUM_OVERRIDE_CPU_CAPS", "avx")
    monkeypatch.delenv("MKL_NUM_THREADS")
    for name in ("torch", "numpy", "mujoco", "OpenGL.EGL", "robosuite"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    pin_stage2_cpu_env()
    expected = dict(STAGE2_CPU_ENV, NPY_DISABLE_CPU_FEATURES=numpy_limit(__cpu_dispatch__))
    assert {key: os.environ[key] for key in STAGE2_CPU_ENV} == expected
    assert render_metadata() == dict(render_env=RENDER_ENV, effective_render_env=RENDER_ENV)
    assert "torch" not in sys.modules
    monkeypatch.setitem(sys.modules, "OpenGL.EGL", object())
    with pytest.raises(RuntimeError, match="EGL import"):
        pin_stage2_cpu_env()


def test_stage2_numpy_pin_filters_targets_and_rejects_late_pin(monkeypatch):
    from core.common import numpy_limit
    from infra.modal_app import pin_stage2_cpu_env

    assert numpy_limit(["SSE42", "AVX512_ICL", "AVX512F", "AVX512_SPR"]) == "AVX512F AVX512_ICL"
    monkeypatch.delitem(sys.modules, "torch")
    monkeypatch.setenv("NPY_DISABLE_CPU_FEATURES", "unchanged")
    with pytest.raises(RuntimeError, match="numpy is already imported"):
        pin_stage2_cpu_env()
    assert os.environ["NPY_DISABLE_CPU_FEATURES"] == "unchanged"


def test_pin_stage2_cpu_env_refuses_loaded_torch_before_mutation(monkeypatch):
    from infra.modal_app import pin_stage2_cpu_env

    monkeypatch.setitem(sys.modules, "torch", object())
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    with pytest.raises(RuntimeError, match="torch is already imported"):
        pin_stage2_cpu_env()
    assert os.environ["OMP_NUM_THREADS"] == "8"


def test_render_probe_pairs_same_host_and_refuses_incomplete_results(monkeypatch):
    from hashlib import sha256
    from scripts import render_probe as probe

    monkeypatch.setattr(probe, "N", 2)
    starts = [dict(task_id=i, reset_seed=100 + i) for i in range(probe.K)]

    def worker(index, flags, baseline, other):
        host = dict(flags=flags.split(), flags_sha256=sha256(flags.encode()).hexdigest())
        runtime = dict(version="2.0", dispatch=["AVX", "AVX2", "AVX512F"], enabled_features=flags.upper().split())
        variants = []
        for i, value in enumerate((baseline, other, baseline)):
            rows = [dict(job, settled_obs_sha256=value * 64, settled_pose_sha256="0" * 64,
                         raw_components_sha256={"camera": baseline * 64}) for job in starts]
            variants.append(dict(env={}, dispatch_env=probe.variant_env(i, {}, runtime["dispatch"]),
                                 numpy=runtime, host_cpu=host, rows=rows, renderer="llvmpipe", gl_version="Mesa"))
        return dict(index=index, source_sha256="approved", seconds=10, variants=variants)

    results = [worker(1, "avx avx2", "a", "b"), worker(0, "avx", "b", "a")]
    report = probe.summarize(results, starts, "approved")
    baseline, numpy_only, combined = report["variants"]
    # Swapping observations preserves the set of hashes but changes both paired returns.
    assert numpy_only["starts"][0]["distinct_hashes"] == baseline["starts"][0]["distinct_hashes"]
    assert numpy_only["starts"][0]["changed_vs_baseline"] == 2
    assert numpy_only["starts"][0]["raw_components"]["camera"]["changed_vs_baseline"] == 0
    assert numpy_only["changed_vs_baseline"] and not combined["changed_vs_baseline"]
    assert combined["changed_vs_numpy"]
    assert baseline["starts"][0]["hashes_by_flags"][sha256(b"avx").hexdigest()] == {"b" * 64: 1}
    with pytest.raises(ValueError, match="one return"):
        probe.summarize(results[:1], starts, "approved")
    results[1]["variants"][2]["rows"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        probe.summarize(results, starts, "approved")


def test_torch_probe_reserves_bounded_shared_restarts(stage2_claims):
    from infra import modal_app, modal_torch_cpu_probe as worker
    from scripts import torch_cpu_probe as probe

    assert probe.COUNTS == {"collector": 48, "l4": 2} and probe.TIMEOUT == 600 and probe.K == 16
    assert 0 < probe.reservation(modal_app.RolloutConfig()) <= 3
    with pytest.raises(ValueError, match="budget"):
        probe.reservation(modal_app.RolloutConfig(cpu=8))
    for index in range(2):
        assert worker.claim_probe("run", "l4", index) == 1
    assert worker.claim_probe("run", "l4", 0) == 2
    with pytest.raises(RuntimeError, match="restart budget"):
        worker.claim_probe("run", "l4", 1)
    assert worker.claim_probe("run", "collector", 0) == 1
    assert worker.claim_probe("run", "collector", 0) == 2
    assert worker.claim_probe("new-run", "l4", 0) == 1
    assert worker.claim_probe("new-run", "l4", 0) == 2
    stage2_claims.id = "fc-duplicate"
    with pytest.raises(RuntimeError, match="Duplicate Stage 2 submission"):
        worker.claim_probe("run", "collector", 0)


def test_torch_probe_child_dispatch_environment(monkeypatch, stage2_claims):
    from infra import modal_torch_cpu_probe as worker

    assert worker.VARIANTS == ((dict(MKL_CBWR="AVX2"), True), (dict(MKL_CBWR="COMPATIBLE"), True),
                               (dict(MKL_CBWR="COMPATIBLE"), False), (dict(MKL_CBWR="SSE4_2"), False))
    for name in ("GLIBC_TUNABLES", "MKL_ENABLE_INSTRUCTIONS", "MKL_DEBUG_CPU_TYPE"):
        monkeypatch.setenv(name, "inherited")
    for name, value in worker.STAGE2_CPU_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(worker, "pin_stage2_cpu_env", lambda: None)
    monkeypatch.setattr(worker, "verify_worker_source", lambda files: "source")
    children = []

    def child(args, *, env, **kwargs):
        children.append(env)
        Path(args[-1]).write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.subprocess, "run", child)
    worker.probe_worker("collector", 0, "run", {}, {})
    for env, (overrides, _) in zip(children, worker.VARIANTS, strict=True):
        assert not {"MKL_ENABLE_INSTRUCTIONS", "MKL_DEBUG_CPU_TYPE"}.intersection(env)
        assert env.get("GLIBC_TUNABLES") == overrides.get("GLIBC_TUNABLES")
        assert (worker.STAGE2_CPU_ENV | overrides).items() <= env.items()


def test_torch_probe_traces_singleton_forward(monkeypatch):
    from hashlib import sha256
    from infra import modal_torch_cpu_probe as worker
    from methods import stage2_euler_train as train

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.leaf = torch.nn.Identity()

        def forward(self, x):
            return self.leaf(x), None, (x.T, x.to(torch.bfloat16))

    model = torch.nn.Module()
    model.vision = torch.nn.Module()
    model.vision.blocks = torch.nn.ModuleList([torch.nn.Identity()])
    model.layers = torch.nn.ModuleList([Block()])
    images = np.arange(6, dtype=np.float32).reshape(2, 3)

    def collate(obs):
        obs[0]["images"] += 1  # The raw hash must already have been taken.
        return torch.utils.data.default_collate(obs)

    def act(batch, **kwargs):
        x = model.vision.blocks[0](batch["images"][0])
        for _ in range(2):
            x = model.layers[0](x)[0]
        return None, x[None].numpy(), dict(features=x[None], base_prefix=x[None])

    policy = SimpleNamespace(device=torch.device("cpu"), base=SimpleNamespace(model=model), collate=collate, act=act)
    row = dict(task_id=1, chunk_seed=100, images=images.copy(), state=images, tokens=np.arange(4))
    replay = SimpleNamespace(rows=lambda indices: [(row, 0)])
    monkeypatch.setattr(train, "prepare_euler_replay", lambda *_: (policy, None, policy, replay))
    monkeypatch.setattr(train, "euler_audit_indices", lambda *_: [17])
    monkeypatch.setattr(train, "base_draw", lambda *_: None)
    rows, metadata = worker.replay_rows({"config": {}})
    stages = dict(rows[0]["stages"])
    assert list(stages) == ["raw.images", "raw.state", "raw.tokens", "collated.images", "collated.state",
                            "collated.tokens", "vision.blocks.0#1", "layers.0.leaf#1", "layers.0#1[0]",
                            "layers.0#1[2][0]", "layers.0#1[2][1]", "layers.0.leaf#2", "layers.0#2[0]",
                            "layers.0#2[2][0]", "layers.0#2[2][1]", *worker.FIELDS]
    assert stages["raw.images"] == sha256(images.tobytes()).hexdigest()
    assert stages["collated.images"] == stages["commands"] == sha256((images + 1).tobytes()).hexdigest()
    assert stages["layers.0#1[2][0]"] == sha256((images + 1).T.tobytes()).hexdigest()
    assert metadata[10] == dict(name="layers.0#1[2][1]", module_name="layers.0", module_type="Block",
                                dtype="torch.bfloat16")
    assert all(not module._forward_hooks for module in model.modules())


def test_torch_probe_groups_complete_ordered_replays(monkeypatch):
    from hashlib import sha256
    from scripts import torch_cpu_probe as probe

    monkeypatch.setattr(probe, "COUNTS", {"collector": 3, "l4": 2})
    expected = [dict(index=i, task_id=i % 10, chunk_seed=i + 100) for i in range(probe.K)]
    names = ["raw.images", "raw.state", "raw.tokens", "collated.images", "collated.state", "collated.tokens",
             "vision.blocks.0#1", "layers.0#1[0]", *probe.FIELDS]
    metadata = [dict(name=name, module_name=None, module_type=None, dtype="torch.float32") for name in names]
    metadata[6].update(module_name="vision.blocks.0", module_type="TransformerEncoderLayer")
    metadata[7].update(module_name="layers.0", module_type="JointBlock")

    def worker(role, index, flags):
        host = dict(flags=flags.split(), flags_sha256=sha256(flags.encode()).hexdigest())
        variants = []
        for i, (overrides, mkldnn) in enumerate(probe.VARIANTS):
            env = probe.STAGE2_CPU_ENV | overrides
            runtime = dict(env=env, mkldnn=mkldnn, threads=2, precision="highest", torch="fixture",
                           cpu_capability=env["ATEN_CPU_CAPABILITY"].upper())
            rows = [dict(row, stages=[(name, "a" * 64) for name in names]) for row in expected]
            if i == 0 and index == 0:
                # Both groups have the same two raw hashes, despite different sizes.
                rows[0]["stages"][0] = (names[0], "d" * 64)
            if i == 0 and (role == "l4" or index == 1):
                # The last row exposes an earlier stage than the first row.
                rows[0]["stages"][7] = (names[7], "b" * 64)
                rows[-1]["stages"][6] = (names[6], "b" * 64)
                rows[-1]["stages"][-1] = ("commands", "b" * 64)
            if i == 1 and role == "collector" and index == 1:
                # Both L4s now agree with A while one collector still differs.
                rows[0]["stages"][1] = ("raw.state", "c" * 64)
                rows[0]["stages"][-3] = ("features", "c" * 64)
            for row in rows:
                row["sha256"] = dict(row["stages"][-3:])
            variants.append(dict(variant=i, host_cpu=host, gpu="L4" if role == "l4" else None,
                                 runtime=runtime, stage_metadata=metadata, rows=rows))
        if (role, index) == ("collector", 0):
            variants[0]["torch_config"] = "BLAS fixture"
        return dict(role=role, index=index, seconds=1, worker_entries=1, source_sha256="source", variants=variants)

    workers = [worker("l4", 1, "avx2 avx512f"), worker("collector", 0, "avx2"), worker("collector", 2, "avx2 avx512f"),
               worker("collector", 1, "avx2 avx512f"), worker("l4", 0, "avx2 avx512f")]
    report = probe.summarize(workers, expected, "source")
    assert report["baseline_class_counts"] == {"A": 2, "B": 3}
    variants = report["variants"]
    first = variants[0]["first_divergence"]
    assert (first["name"], first["module_type"], first["index"]) == (names[6], "TransformerEncoderLayer", probe.K - 1)
    assert first["separates_classes"]
    assert first["hashes_by_baseline_class"] == {"A": {"a" * 64: 2}, "B": {"b" * 64: 3}}
    assert variants[1]["first_divergence"]["name"] == "raw.state"
    assert not variants[1]["first_divergence"]["separates_classes"]
    assert variants[2]["first_divergence"] is None
    assert [v["distinct_hash_classes"] for v in variants] == [2, 2, 1, 1]
    assert [v["final_commands"]["distinct_hash_classes"] for v in variants] == [2, 1, 1, 1]
    assert [v["l4_joins_class_a"] for v in variants] == [False, True, True, True]
    assert [v["l4_joins_single_class"] for v in variants] == [False, False, True, True]
    assert len(variants[1]["classes_by_flags"][sha256(b"avx2 avx512f").hexdigest()]) == 2
    assert len(variants[1]["final_commands"]["classes_by_flags"][sha256(b"avx2 avx512f").hexdigest()]) == 1
    assert probe.baseline_groups([workers[1], workers[3]]) == ["unclassified", "unclassified"]
    with pytest.raises(ValueError, match="one result"):
        probe.summarize(workers[:-1], expected, "source")
    rows = workers[0]["variants"][2]["rows"]
    rows.reverse()
    with pytest.raises(ValueError, match="replay row"):
        probe.summarize(workers, expected, "source")
    rows.reverse()
    rows[0]["stages"].pop(6)
    with pytest.raises(ValueError, match="replay row"):
        probe.summarize(workers, expected, "source")


def test_stage2_cpu_runtime_reports_all_mismatches(monkeypatch):
    from infra.modal_app import STAGE2_CPU_ENV, stage2_cpu_runtime

    for key, value in STAGE2_CPU_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("MKL_CBWR", "AVX2")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS")
    monkeypatch.delenv("NPY_DISABLE_CPU_FEATURES")
    with pytest.raises(RuntimeError, match="differs from the pinned image") as exc:
        stage2_cpu_runtime()
    message = str(exc.value)
    assert "MKL_CBWR expected='COMPATIBLE' actual='AVX2'" in message
    assert "OMP_NUM_THREADS expected='2' actual='8'" in message
    assert "OPENBLAS_NUM_THREADS expected='1' actual=None" in message
    assert "NPY_DISABLE_CPU_FEATURES expected=" in message
    assert "MKL_NUM_THREADS" not in message


def test_stage2_workers_refuse_preloaded_torch_at_entry(monkeypatch):
    from infra import modal_app, modal_render_probe, modal_stage2, modal_stage2_replay, modal_torch_cpu_probe

    monkeypatch.setattr(modal_stage2, "claim_stage2_entry", lambda _: pytest.fail("claimed before pin"))
    monkeypatch.setattr(modal_app, "claim_stage2_entry", lambda _: pytest.fail("claimed before pin"))
    for worker in (lambda: modal_render_probe.probe_worker(0, "run", [], {}, {}),
                   lambda: modal_torch_cpu_probe.probe_worker("collector", 0, "run", {}, {}),
                   lambda: modal_stage2_replay.edit_worker({}),
                   lambda: modal_stage2_replay.replay_worker({}, {}),
                   lambda: modal_stage2.fit_worker({}, 120, {}, None),
                   lambda: modal_app.stage2_dense_worker({}, "dense", "L4", False, False),
                   lambda: modal_app.rollout_shard("tiny:actor", [], False, entry_key=("collection",), source_files={}),
                   lambda: modal_app.evaluation_shard({}, [], None, source_files={}, entry_key=("evaluation",))):
        with pytest.raises(RuntimeError, match="torch is already imported"):
            worker()
        with monkeypatch.context() as patch:
            patch.delitem(sys.modules, "torch")
            with pytest.raises(RuntimeError, match="numpy is already imported"):
                worker()


def test_edit_golden_vectors_refuse_host_or_worker_drift(tmp_path, monkeypatch):
    from infra import modal_stage2_replay as replay

    runtime = dict(env={"cpu": "fixture", "NPY_DISABLE_CPU_FEATURES": "AVX512F"},
                   threads=2, precision="highest", torch="fixture")
    monkeypatch.setattr(replay, "stage2_cpu_runtime", lambda: runtime)
    host = replay.edit_vectors()
    assert len(host["hashes"]) == 64
    receipt = tmp_path / "agreement.json"
    worker = dict(source_sha256="approved", vectors=host)
    p.write_manifest(receipt, p.seal_manifest(host=host, worker=worker))
    replay.require_edit_agreement(receipt, "approved")
    altered = dict(host, hashes=[*host["hashes"][:-1], "0" * 64])
    with monkeypatch.context() as patch:
        patch.setattr(replay, "edit_vectors", lambda: altered)
        with pytest.raises(ValueError, match="edit noise"):
            replay.require_edit_agreement(receipt, "approved")
    for change in (dict(vectors=altered), dict(source_sha256="stale"),
                   dict(vectors=dict(host, runtime=dict(runtime, env={"cpu": "fixture"}))),
                   dict(vectors=dict(host, runtime=dict(runtime, threads=1)))):
        receipt.write_bytes(p.manifest_bytes(p.seal_manifest(host=host, worker=worker | change)))
        with pytest.raises(ValueError, match="edit noise"):
            replay.require_edit_agreement(receipt, "approved")


def test_dense_and_rollout_workers_reject_late_source_and_lock_edits(tmp_path, monkeypatch, stage2_claims):
    from core import common, stage_test_evidence as evidence
    from infra import modal_app

    root, reference = tmp_path / "project", tmp_path / "upstream"
    monkeypatch.setattr(modal_app, "pin_stage2_cpu_env", lambda: None)
    monkeypatch.setattr(evidence, "ROOT", root)
    monkeypatch.setattr(common, "MICROVLA_ROOT", reference)
    for path in (root / "pyproject.toml", root / "scripts/posttrain.py", root / "infra/modal_app.py",
                 root / "scripts/stage2_run.sh", *(reference / name for name in common.MICROVLA_REFERENCE_SOURCES)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# approved")
    lock = reference / "uv.lock"
    lock.write_text('[[package]]\nname="torch"\nversion="1"\n')
    manifest = evidence.source_tree_manifest(root)
    assert evidence.verify_worker_source(manifest) == evidence.source_tree_hash(manifest=manifest)
    with monkeypatch.context() as patch:
        patch.setitem(modal_app.RENDER_ENV, "LP_NATIVE_VECTOR_WIDTH", "fixture")
        assert evidence.source_tree_hash(root) != evidence.source_tree_hash(manifest=manifest)
        with pytest.raises(ValueError, match="renderer pin"):
            evidence.verify_worker_source(manifest)
    assert common.dependency_versions(reference, manifest) == {"torch": "1"}
    for path in (root / "scripts/posttrain.py", root / "infra/modal_app.py", lock):
        original = path.read_bytes()
        path.write_text("# changed")
        dense = dict(stage2_dense=True, source_files=manifest, worker_entry=["recap-dense", str(path)])
        for worker in (lambda: modal_app.stage2_dense_worker(dense, "dense", "L4", True, True),
                       lambda: modal_app.rollout_shard("tiny:actor", [], False, source_files=manifest),
                       lambda: modal_app.evaluation_shard({}, [], None, source_files=manifest)):
            with pytest.raises(ValueError, match="worker source digest mismatch"):
                worker()
        if path == lock:
            with pytest.raises(ValueError, match="dependency lock"):
                common.dependency_versions(reference, manifest)
        path.write_bytes(original)


def test_preflight_worker_manifest_rejects_source_changes(tmp_path, monkeypatch):
    from core import stage_test_evidence
    from infra import modal_stage2

    assert "infra.stage2_host" in modal_stage2.MODULES
    assert modal_stage2.stage2_host is runner.stage2_host
    host_digest = s.digest(stage_test_evidence.ROOT / "infra/stage2_host.py")
    monkeypatch.setattr(modal_stage2, "MODULES", ("infra.modal_stage2", "infra.stage2_host"))
    reference = {f"microvla/{name}": "b" * 64 for name in modal_stage2.MICROVLA_REFERENCE_SOURCES}
    manifest = {"infra/modal_stage2.py": "a" * 64, "infra/stage2_host.py": host_digest, **reference}
    source = stage_test_evidence.source_tree_hash(manifest=manifest)
    p.write_manifest(tmp_path / "inputs.json", p.seal_manifest(source_sha256=source, source_files=manifest))
    monkeypatch.setattr(stage_test_evidence, "source_tree_manifest", lambda: manifest)
    approved = stage_test_evidence.approved_source(tmp_path, source)
    assert modal_stage2.approved_worker_sources(approved) == {
        "infra.modal_stage2": "a" * 64, "infra.stage2_host": host_digest, **reference}
    manifest["infra/stage2_host.py"] = "c" * 64
    with pytest.raises(ValueError, match="source changed"):
        stage_test_evidence.approved_source(tmp_path, source)


def test_repeated_v1_checks_paired_totals_before_freeze():
    summaries = [dict(arms=dict(v1=dict(successes=1))) for _ in range(2)]
    first, second = {1: False, 2: True}, {1: True, 2: False}
    repeated = gates.repeated_baseline((first, second), summaries, 2)
    assert repeated["table"] == dict(both_succeed=0, only_a=1, only_b=1, both_fail=0)
    second[2] = True
    summaries[1]["arms"]["v1"]["successes"] = 2
    with pytest.raises(gates.GateError, match="Review before freezing") as error:
        gates.repeated_baseline((first, second), summaries, 2)
    assert error.value.measurements["successes"] == [1, 2]


def test_round2_pairing_receipt_is_stable_across_trial_order(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUN", tmp_path)
    monkeypatch.setattr(s, "EPISODES", 1)
    obj = runner.Runner.__new__(runner.Runner)
    obj.source, obj.artifacts = "fixture", set()
    trials = [("grpo", 1e-6), ("ppo", 1e-6)]
    for (method, rate), observation in zip(trials, [settled_row(), settled_row("5", "6", "7")], strict=True):
        folder = obj.trial_dir(method, 0, rate) / "collection"
        pairing = [dict(observation, task=0, reset=42, replica=0, noise_seed=3, noise_sha256=["c" * 64])]
        receipt = p.seal_manifest(producer=method, worker_source_sha256=obj.source, lock_sha256="d" * 64,
                                  pairing=pairing)
        p.write_manifest(folder / "collection-manifest.json", receipt)
        p.write_manifest(folder / "index.json", p.seal_manifest(
            recording_sha256=receipt["sha256"], manifest_sha256=receipt["lock_sha256"],
            pairing_sha256=p.manifest_sha256(dict(pairing=pairing))))
    digest = obj.verify_trial_pairing(0, trials)
    path, = obj.artifacts
    report = s.read_sealed(path)
    assert report["sha256"] == digest == obj.verify_trial_pairing(0, trials[::-1])
    assert report["cross_host_render_differences"] == 1
    assert report["cross_host_render_pairs"] == [dict(flags_sha256=["1" * 64, "5" * 64], count=1)]


def test_round2_pairing_and_replay_are_independent_of_checkpoint_filenames(tmp_path, monkeypatch):
    from core.replay import RolloutReplay
    from core.stage2_data import verify_collection_pairing

    monkeypatch.setattr(s, "EPISODES", 1)

    def receipt(*draws, settled="a", flags="1", main="2"):
        return dict(lock_sha256="a" * 64, pairing=[dict(task=0, reset=42, replica=0, noise_seed=3,
                    **settled_row(flags, main, settled), noise_sha256=[value * 64 for value in draws])])

    trials = [receipt("a"), receipt("a", "b", "c"), receipt("a", "b")]
    assert verify_collection_pairing(trials)["cross_host_render_differences"] == 0
    other = receipt("a", "b", "c", flags="5", main="6", settled="7")
    report = verify_collection_pairing([trials[0], other, trials[2]])
    assert report["sha256"] == p.manifest_sha256(report)
    assert report["cross_host_render_differences"] == 2
    assert report["cross_host_render_pairs"] == [dict(flags_sha256=["1" * 64, "5" * 64], count=2)]
    with pytest.raises(ValueError, match="settled hashes"):
        verify_collection_pairing([trials[0], other, receipt("a", main="8", settled="9")])
    from core.rollout import chunk_seed
    from core.stage2_euler_data import edit_hashes

    job = dict(suite=p.SUITE, task_id=0, init=["random", 42], noise_seed=3)
    for trial, producer in zip(trials[1:], ("expo", "expo-ft"), strict=True):
        trial["producer"] = producer
        row, = trial["pairing"]
        row["edit_noise_sha256"] = edit_hashes(chunk_seed(job, i) for i in range(len(row["noise_sha256"])))
    verify_collection_pairing(trials)
    edits = trials[1]["pairing"][0]["edit_noise_sha256"]
    for index in (1, 2):
        saved, edits[index] = edits[index], "0" * 64
        with pytest.raises(ValueError, match="edit noise"):
            verify_collection_pairing(trials)
        edits[index] = saved
    with pytest.raises(ValueError, match="settled hashes or noise"):
        verify_collection_pairing([*trials, receipt("a", "d")])
    with pytest.raises(ValueError, match="settled hashes or noise"):
        verify_collection_pairing([*trials, receipt("a", settled="b")])
    for index, names in enumerate((("z.npz", "a.npz"), ("a.npz", "z.npz"))):
        folder = tmp_path / str(index)
        folder.mkdir()
        for task, name in enumerate(names):
            np.savez(folder / name, reward=[1], done=[True], task_id=[task])
        assert RolloutReplay([folder], "all", shard_order=names).tasks == [0, 1]


@pytest.mark.parametrize("method", s.FLOW_METHODS)
def test_zero_step_checks_the_real_method_initializer(tmp_path, monkeypatch, method):
    from methods import stage2_online as online

    model = torch.nn.Linear(1, 1)
    reference = torch.nn.Linear(1, 1)
    reference.load_state_dict(model.state_dict())
    actor = SimpleNamespace(model=model, trainable=lambda freeze: None)
    calls = []

    class Model:
        @classmethod
        def load(cls, path, device="cpu"):
            if path.name == "actor.pt":
                return actor
            return SimpleNamespace(model=reference, checkpoint_sha256=p.V1_SHA256)

    def features(*args, reward_mode, progress_sha256):
        assert reward_mode == ("dense" if method == s.PPO_DENSE else "sparse")
        assert progress_sha256 == (s.PROGRESS_SHA256 if method == s.PPO_DENSE else None)
        calls.append("ppo")
        return np.ones(2), {}

    def optimizer(params, *, lr):
        calls.append("optimizer")
        with torch.no_grad():
            model.weight.add_(1)

    monkeypatch.setattr(online, "TinyVLA", Model)
    monkeypatch.setattr(online, "setup_threads", lambda *_: None)
    monkeypatch.setattr(online.torch, "set_float32_matmul_precision", lambda *_: None)
    monkeypatch.setattr(online.torch.optim, "AdamW", optimizer)
    monkeypatch.setattr(online, "ActionGates", lambda *_: SimpleNamespace(zero_update=True))
    monkeypatch.setattr(online, "OnlineReplay", lambda *_, **__: SimpleNamespace(
        shards=[tmp_path / "one.npz"], ends=[2], starts=[0], tasks=[0], successes=[True],
        metrics=dict(mixed_groups=50, mixed_tasks=6)))
    monkeypatch.setattr(online.ppo, "advantages", features)
    monkeypatch.setattr(online, "FlowAudit", lambda *_: SimpleNamespace(indices=np.arange(2)))
    monkeypatch.setattr(online, "check_replay", lambda *_, **__: fixture_replay())
    monkeypatch.setattr(online, "pack_subset", lambda *args, **kwargs: args[3].touch())
    monkeypatch.setattr(online, "pack_manifest", lambda *_: {})
    monkeypatch.setattr(online, "unpack_demo_cache", lambda *_: None)
    monkeypatch.setattr(online, "DemoReplay", lambda *_: calls.append("demo"))
    monkeypatch.setattr(online, "deploy", lambda policy, *_: policy)
    monkeypatch.setattr(s, "EPISODES", 1)
    monkeypatch.setattr(s, "digest", lambda *_: "a" * 64)
    inputs = dict(config=s.fit_config(method, s.PILOT, s.RATES[0], 0), actor_sha256="a" * 64,
                  gate_pack_sha256="a" * 64, gate_keys_sha256="a" * 64, behavior_sha256=p.V1_SHA256,
                  recording=dict(shards={}, shard_order=[], decisions=2, resets={"one.npz": 42},
                                 progress_sha256=s.PROGRESS_SHA256),
                  demos=dict(demos_per_task=5, pack_seed=0, demo_episode_ids=[1],
                             demo_pack_sha256="a" * 64, demo_cache_admission="content"))
    phases = []
    with pytest.raises(gates.GateError, match="initialization changed the actor"):
        online.train_round(inputs, tmp_path, tmp_path / "latest.pt", 0., 120, {}, record_phase=phases.append)
    assert phases == ["shard_verification", "flow_replay", "demos", "export_reload_gate"]
    assert calls == (["ppo"] if method in s.PPO_METHODS else []) + ["demo", "optimizer"]
    assert not (tmp_path / "latest.pt").exists()


def test_fixture_launcher_uses_only_sealed_arguments(tmp_path, monkeypatch):
    from core import stage_test_evidence as evidence
    from infra import modal_tests

    monkeypatch.setattr(stage2_layout, "RUN", tmp_path)
    monkeypatch.setattr(stage2_layout, "STATE", tmp_path / "state")
    step = stage2_layout.STATE / "steps/fixtures"
    monkeypatch.setenv("MICROVLA_STAGE2_STATE", str(step))
    monkeypatch.setenv("MICROVLA_STAGE2_STEP", "fixtures")
    monkeypatch.setenv("MICROVLA_STAGE2_FAILURE", str(tmp_path / "failure.json"))
    invocation = evidence.fixture_invocation()
    request = p.seal_manifest(kind="fixtures", out=str(tmp_path), source_sha256="fixture", parameters=invocation)
    p.write_manifest(step / "request.json", request)
    monkeypatch.setattr(evidence, "approved_source", lambda *_: {})
    submissions = []
    monkeypatch.setattr(modal_tests, "_submit_tests", lambda args, options: submissions.append(options))
    argv = ["--stage2-report", str(tmp_path / "pytest.json"), "--spend-cap", "1"]
    modal_tests.cli(argv)
    for options in (["-k", "ppo"], ["--collect-only"], ["tests/test_stage2.py"]):
        with pytest.raises(SystemExit):
            modal_tests.cli([*argv, "--", *options])
    assert submissions == [invocation["pytest_args"]]


def test_fixture_attempts_adopt_only_success_bound_to_request(tmp_path):
    from core.stage_test_evidence import fixture_invocation, stage2_fixture_passed
    from infra.modal_tests import adopt_stage2_fixture

    dest = tmp_path / "pytest.json"
    invocation = fixture_invocation()
    request = p.seal_manifest(kind="fixtures", source_sha256="fixture", parameters=invocation)
    values = dict(stage=2, skip_count=0, memory_mib=12288, request_sha256=request["sha256"],
                  source_tree_sha256="fixture", pytest_args=invocation["pytest_args"],
                  executed_tests=invocation["required_tests"])
    assert "tests/test_expo.py::test_real_zero_step_production_reload_and_task_keys[expo-ft]" in values["executed_tests"]
    assert "tests/test_expo.py::test_production_digest_and_46_arm_sequential_loader" in values["executed_tests"]
    assert "tests/test_expo.py::test_ppo_dense_ema_euler_with_strict_scoring_only[True]" in values["executed_tests"]
    assert "tests/test_ppo_dense_rewards.py::test_pbrs_telescopes_from_each_decision[44-False]" in values["executed_tests"]
    assert "tests/test_spend.py::test_billing_unavailable_refuses[timeout]" in values["executed_tests"]
    assert ("tests/test_project_billing.py::ProjectBillingTests::test_only_project_apps_across_hours"
            in values["executed_tests"])
    for method in s.EULER_METHODS:
        assert f"tests/test_expo.py::test_run_updates_accept_journal_and_reject[{method}]" in values["executed_tests"]
    for i, change in enumerate((dict(executed_tests=[]), dict(executed_tests=values["executed_tests"][:-1]),
                                dict(pytest_args=["--collect-only"]), dict(pytest_args=["-k", "ppo"]))):
        report = p.seal_manifest(**(values | change), exit_code=0)
        p.write_manifest(tmp_path / f"attempts/filtered-{i}.json", report)
        assert not stage2_fixture_passed(report, request)
    p.write_manifest(tmp_path / "attempts/failed.json", p.seal_manifest(**values, worker_seconds=20, exit_code=1))
    p.write_manifest(tmp_path / "attempts/unrelated.json",
                     p.seal_manifest(**(values | {"request_sha256": "other"}), worker_seconds=10, exit_code=0))
    assert not adopt_stage2_fixture(dest, request) and not dest.exists()
    good = p.seal_manifest(**values, worker_seconds=30, exit_code=0)
    p.write_manifest(tmp_path / "attempts/succeeded.json", good)
    assert adopt_stage2_fixture(dest, request) and s.read_sealed(dest) == good
    assert adopt_stage2_fixture(dest, request)


def test_fixture_worker_evidence_uses_executed_junit_cases(tmp_path, monkeypatch):
    from core.stage_test_evidence import fixture_invocation
    from infra import modal_app, modal_tests

    invocation = fixture_invocation()
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    monkeypatch.setattr(modal_tests, "source_tree_hash", lambda root: "fixture")
    monkeypatch.setattr(modal_tests, "installed_numpy_limit", lambda: "AVX512F")
    runtime = dict(env=dict(modal_app.STAGE2_CPU_ENV, NPY_DISABLE_CPU_FEATURES="AVX512F"), torch="fixture")
    monkeypatch.setattr(modal_app, "stage2_cpu_runtime", lambda: runtime)
    first, second = invocation["required_tests"][:2]
    billing = "tests/test_project_billing.py::ProjectBillingTests::test_start_and_approved_ceiling"

    def run(command, *, env, **kwargs):
        assert "PYTEST_ADDOPTS" not in env
        assert runtime["env"].items() <= env.items()
        assert env["PYTEST_PLUGINS"] == "infra.modal_tests"
        monkeypatch.setenv("MICROVLA_STAGE2_PYTEST_RUNTIME", env["MICROVLA_STAGE2_PYTEST_RUNTIME"])
        modal_tests.pytest_sessionstart()
        assert command[command.index("pytest") + 1:-3] == invocation["pytest_args"]
        report = Path(command[-3].removeprefix("--junitxml="))
        path, name = first.split("::")
        other_path, other_name = second.split("::")
        report.write_text(f'<testsuite><testcase file="{path}" name="{name}"/>'
                          '<testcase file="tests/test_project_billing.py" classname="tests.test_project_billing.ProjectBillingTests" '
                          'name="test_start_and_approved_ceiling"/>'
                          f'<testcase file="{other_path}" name="{other_name}"><skipped/></testcase></testsuite>')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(modal_tests.subprocess, "run", run)
    result, _, skips = modal_tests.run_pytest(invocation["pytest_args"], root=tmp_path)
    assert result["cpu_inference"] == runtime
    assert result["executed_tests"] == sorted([first, billing]) and sum(skips.values()) == 1


def test_changed_predecessor_creates_stage2_failure_record(tmp_path, monkeypatch, stage_failure_path):
    monkeypatch.setattr(runner, "STATE", tmp_path)
    failure = tmp_path / "stage2/failure.json"
    monkeypatch.setattr(runner, "FAILURE", failure)
    original = tmp_path / "original.json"
    original.write_text("{}")
    p.write_manifest(tmp_path / "preflight.done", p.seal_manifest(phase="preflight",
                                                                files={str(original): s.digest(original)}))
    original.write_text("[]")
    obj = runner.Runner.__new__(runner.Runner)
    obj.args = SimpleNamespace(phase="locks")
    with pytest.raises(ValueError, match="receipt changed"):
        asyncio.run(obj.run())
    assert json.loads(failure.read_bytes())["phase"] == "locks"
    assert not stage_failure_path.exists()


def test_demo_admission_uses_numeric_stage1_pack_settings(tmp_path, monkeypatch):
    from core import stage2_data
    from infra import modal_posttrain

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest.json").write_text("{}")
    (cache / "images.bin").write_bytes(b"demo images")
    payload = tmp_path / "expected.npz"
    payload.write_bytes(b"stage 1 pack")
    expected = s.digest(payload)

    def pack(source, per_task, seed, out, *, episode_ids, verbose):
        assert (source, per_task, seed, episode_ids) == (cache, 5, 0, [7, 9])
        out.write_bytes(payload.read_bytes())

    monkeypatch.setattr(stage2_data, "read_tiny", lambda _: (dict(config={"image_size": 96}), p.V1_SHA256))
    monkeypatch.setattr(modal_posttrain, "checkpoint_demo_ids", lambda _: [7, 9])
    monkeypatch.setattr(modal_posttrain, "stage_demo_ids", lambda *args: ([7, 9], "content"))
    monkeypatch.setattr(stage2_data, "pack_subset", pack)
    receipt = stage2_data.demo_evidence(cache, tmp_path / "v1.pt", tmp_path, expected)
    assert receipt["demo_pack_sha256"] == expected and receipt["demos_per_task"] == 5
    with pytest.raises(ValueError, match="frozen Stage 1"):
        stage2_data.demo_evidence(cache, tmp_path / "v1.pt", tmp_path, "a" * 64)


def test_wandb_endpoints_freeze_table_and_interrupted_replay(tmp_path, monkeypatch):
    from core import stage_wandb
    from infra import modal_stage2
    from scripts import stage2_jobs

    monkeypatch.setattr(stage2_jobs, "RUN", tmp_path)
    intervals = {"arms": {"v1": {"wilson95": [.6, .8]}}, "paired": {"x vs v1": {"paired_normal95": [-.1, .2]}}}
    assert dict(stage2_jobs.flatten(intervals)) == {
        "arms/v1/wilson95/low": .6, "arms/v1/wilson95/high": .8,
        "paired/x vs v1/paired_normal95/low": -.1, "paired/x vs v1/paired_normal95/high": .2}
    published = []
    monkeypatch.setattr(stage2_jobs, "publish", lambda out, events, config, cap: published.extend(events))
    trials = [dict(method=method, lr=lr, successes=140, v1_successes=138, starts=200)
              for method in s.METHODS for lr in s.METHOD_RATES[method]]
    freeze = tmp_path / "freeze"
    freeze.mkdir()
    stage2_jobs.execute("freeze", freeze, {"selection": p.seal_manifest(
        trials=trials, repeated_v1={}, independent_winners={}, ppo_rate_source="ppo",
        learning_rates={method: s.METHOD_RATES[method][0] for method in s.METHODS})}, 1, 1)
    assert len(published[0]["lr_trials"]["data"]) == 18
    out = tmp_path / "fits/grpo-100-1e-06/round-1"
    config = s.fit_config("grpo", 100, s.RATES[0], 1)
    p.write_manifest(out / "started.json", p.seal_manifest(inputs=dict(config=config)))
    (out / "wandb.done").write_text("offline\n")
    monkeypatch.setattr(modal_stage2, "interrupted_journal", lambda _: dict(
        worker_entries=2, updates=[dict(step=1, kl=.002, accepted=True)]))
    uploads = []
    monkeypatch.setattr(stage_wandb, "upload", lambda payload, directory, mode: uploads.append(payload))
    stage2_jobs.upload_saved(tmp_path)
    stage2_jobs.upload_saved(tmp_path)
    assert len(uploads) == 1 and uploads[0]["events"][1]["kl"] == .002
    assert uploads[0]["events"][0]["journal_entry"] == 2
    assert uploads[0]["identity"] == stage2_jobs.telemetry_payload(out, [], config)["identity"]
    assert (out / "wandb-recovery.done").read_text().strip() == uploads[0]["sha256"]
    assert not stage_wandb.publication_complete(out / "wandb.done", online=True)
    completed = tmp_path / "completed"
    payload = stage2_jobs.telemetry_payload(completed, [{"count": 1}], {})
    p.write_manifest(completed / "wandb-payload.json", payload)
    (completed / "wandb.done").write_text("journal\n")
    stage2_jobs.upload_saved(tmp_path)
    assert uploads[-1] == payload and stage_wandb.publication_complete(completed / "wandb.done", online=True)


def test_smoke_resources_track_process_tree_and_project_retained_bytes(tmp_path, monkeypatch):
    from core import stage2_resources as resources

    for pid, parent, rss in ((100, 1, 10), (101, 100, 20), (102, 101, 30), (103, 1, 1000)):
        node = tmp_path / str(pid)
        node.mkdir()
        (node / "stat").write_text(f"{pid} (test process) " + " ".join(["R", str(parent), *(["0"] * 19), str(rss)]))
    assert resources.process_tree_rss_kib(100, tmp_path) == 60 * resources.os.sysconf("SC_PAGE_SIZE") // 1024
    amounts = iter(((1000, 2000), (700, 1500), (800, 1900), (850, 1950)))
    monkeypatch.setattr(resources.SmokeResources, "free", lambda _: dict(zip(("run", "temporary"), next(amounts))))
    peaks = iter((300, 200))
    monkeypatch.setattr(resources, "process_tree_rss_kib", lambda _: next(peaks))
    monitor = resources.SmokeResources(tmp_path, tmp_path / "attempts/measurements.json")
    monitor.sample()
    receipt = monitor.report([10, 15], 14)
    assert receipt["peak_process_tree_rss_kib"] == 300
    assert receipt["minimum_free_disk_bytes"] == dict(run=700, temporary=1500)
    assert receipt["projected_remaining_collection_bytes"] == 210


def test_sft_anchor_verifies_stage1_lineage_and_practice(tmp_path, monkeypatch):
    from core import stage2_data, stage_evidence
    from infra.modal_posttrain import OFFLINE_SETTINGS
    from methods.progress import version_sha256
    from methods.recap import GATE_DECISIONS, GATE_SEED

    practice_lock = dict(protocol="stage1-practice-v1", sha256="a" * 64,
                         jobs=[dict(task_id=task) for task in p.TASKS for _ in range(10)])
    locks = dict(practice=practice_lock, pools=dict(pools={"0": {"sha256": "b" * 64}}))
    monkeypatch.setattr(p, "stage_practice_starts_per_task", lambda: 10)
    selection = dict(sha256="c" * 64, learning_rates={"sft-continue": 1e-4},
                     **dict.fromkeys(stage_evidence.COMMON_DIGESTS, "d" * 64))
    checkpoint = tmp_path / "sft-continue-0/latest.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"selected Stage 1 SFT")
    digest = s.digest(checkpoint)
    training = dict(checkpoint_sha256=digest, base_sha256=p.V1_SHA256, pool_sampler="flow-sde",
                    config=dict(OFFLINE_SETTINGS, mode="sft-continue", seed=0, demo_frac=1., lr=1e-4,
                                precision="bf16", gpu_seconds_cap=3600),
                    recipe="sft-continue", qualifying=True, demo_cache_admission="content", completed_steps=400,
                    progress_sha256=version_sha256(), practice_lock_sha256=practice_lock["sha256"],
                    pool_lock_sha256="b" * 64, pool_sha256="e" * 64, selection_sha256=selection["sha256"],
                    gates=dict(passed=True, zero_update_bit_identical=True, decisions=GATE_DECISIONS,
                               noise_seed=GATE_SEED, mean_abs_action_delta_vs_v1=.01),
                    **{key: selection[key] for key in stage_evidence.COMMON_DIGESTS})
    receipt = checkpoint.with_name("training.json")
    p.write_manifest(receipt, training)
    spec = f"tiny:{checkpoint}"
    checkpoints = [dict(arm="v1", spec="tiny:v1.pt", sha256=p.V1_SHA256),
                   dict(arm="sft-continue:0", spec=spec, sha256=digest, training_receipt_sha256=s.digest(receipt),
                        training={key: training.get(key) for key in stage_evidence.LINEAGE_FIELDS})]
    practice = tmp_path / "practice-0/summary.json"
    summary = dict(protocol=practice_lock["protocol"], lock_sha256=practice_lock["sha256"],
                   practice_starts_per_task=10, rollout_precision="cpu-fp32", planned_starts=100,
                   valid_starts=100, voided_starts=0, checkpoints=checkpoints,
                   arms={spec: dict(episodes=100, successes=70), "tiny:v1.pt": dict(episodes=100, successes=80)})
    p.write_manifest(practice, p.seal_manifest(**summary))
    index = dict(recording_sha256=training["pool_sha256"])
    arm = stage2_data.import_anchor(tmp_path, locks, selection, 0, index, "sft")
    assert arm["arm"] == "sft:0" and arm["sha256"] == digest and arm["training_sha256"] == s.digest(receipt)
    with pytest.raises(ValueError, match="lineage"):
        stage2_data.import_anchor(tmp_path, locks, selection, 0, {"recording_sha256": "different"}, "sft")
    summary["arms"][spec]["successes"] -= 1
    practice.unlink()
    p.write_manifest(practice, p.seal_manifest(**summary))
    with pytest.raises(ValueError, match="collapse"):
        stage2_data.import_anchor(tmp_path, locks, selection, 0, index, "sft")
    checkpoint.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="checkpoint|Checkpoint"):
        stage2_data.import_anchor(tmp_path, locks, selection, 0, index, "sft")

    # Recompute both the training and practice digests for each independent recipe drift.
    for method, recipe in s.ANCHORS.items():
        rate = 3e-5 if method == "rft" else 1e-4
        selection["learning_rates"][recipe] = rate
        checkpoint = tmp_path / f"{recipe}-0/latest.pt"
        checkpoint.parent.mkdir(exist_ok=True)
        checkpoint.write_bytes(b"selected Stage 1 SFT")
        receipt = checkpoint.with_name("training.json")
        training["recipe"] = recipe
        config = dict(training["config"], mode=recipe, demo_frac=.25 if method == "rft" else 1., lr=rate)
        spec = f"tiny:{checkpoint}"
        summary["arms"] = {spec: dict(episodes=100, successes=70), "tiny:v1.pt": dict(episodes=100, successes=80)}
        for change in ({}, dict(batch_size=32), dict(demo_frac=.5), dict(freeze="vision"), dict(ema=.99),
                       dict(precision="fp32"), dict(gpu_seconds_cap=3601), dict(lr=1e-5)):
            training["config"] = config | change
            receipt.write_bytes(p.manifest_bytes(training))
            checkpoints[1].update(arm=f"{recipe}:0", spec=spec, training_receipt_sha256=s.digest(receipt),
                                  training={key: training.get(key) for key in stage_evidence.LINEAGE_FIELDS})
            practice.write_bytes(p.manifest_bytes(p.seal_manifest(**summary)))
            if change:
                with pytest.raises(ValueError, match="recipe|grid"):
                    stage2_data.import_anchor(tmp_path, locks, selection, 0, index, method)
            else:
                assert stage2_data.import_anchor(tmp_path, locks, selection, 0, index, method)["arm"] == f"{method}:0"


def test_dense_seed_zero_fit_and_practice_block_batch_until_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUN", tmp_path)
    obj = runner.Runner.__new__(runner.Runner)
    obj.source, obj.artifacts, obj.slots = "approved", set(), asyncio.Semaphore(3)
    obj.args = SimpleNamespace(stage1_run=tmp_path)
    obj.stage1 = obj.base = obj.demos = tmp_path
    obj.v1 = dict(arm="v1")
    obj.selection = lambda: dict(learning_rates={method: s.METHOD_RATES[method][0] for method in s.METHODS})
    obj.check_snapshot = lambda *_: None
    obj.s1_locks = lambda: dict(practice={"sha256": "practice"})
    obj.recap_inputs = lambda seed: {}
    obj.online_arm = lambda method, seed, rate: dict(arm=f"{method}:{seed}")
    monkeypatch.setattr(p, "stage_practice_starts_per_task", lambda: 10)
    events = []
    smoke = tmp_path / "recap-dense/smoke.json"

    async def prepare(seed):
        if seed:
            assert s.read_sealed(smoke)["arm"]["stage1_practice_sha256"] == "verified"
        return []

    async def step(name, kind, out, args, *_, **kwargs):
        assert kind == s.DENSE
        events.append(("fit", args["seed"]))

    async def evaluate(name, arms, **kwargs):
        if kwargs.get("gate") == "dense":
            assert kwargs["lock"] == obj.s1_locks()["practice"] and arms[2]["arm"].endswith(":bad")
            events.append(("practice", int(name.rsplit("-", 1)[1])))

    def arm(seed, *, with_practice=False):
        result = dict(arm=f"{s.DENSE}:{seed}", spec="recap:path")
        if with_practice:
            assert ("practice", seed) in events
            events.append(("verify", seed))
            result.update(stage1_practice_sha256="verified")
        return result

    async def workflows(*args, **kwargs):
        assert smoke.is_file()

    obj.prepare_seed, obj.step, obj.evaluation, obj.workflows, obj.recap_arm = prepare, step, evaluate, workflows, arm
    with monkeypatch.context() as patch:
        patch.setattr(obj, "dense_smoke", lambda: {})
        with pytest.raises(ValueError, match="before batching"):
            asyncio.run(obj.seeds())
        assert events == [("fit", 0), ("practice", 0), ("verify", 0)]
    events.clear()
    asyncio.run(obj.seeds())
    assert events[:4] == [("fit", 0), ("practice", 0), ("verify", 0), ("verify", 0)]
    for kind in ("fit", "practice"):
        assert sorted(seed for event, seed in events if event == kind) == list(s.SEEDS)


def test_failed_dense_payload_survives_exit_and_recovery(tmp_path, monkeypatch):
    from core import stage_wandb
    from infra import modal_posttrain
    from scripts import stage2_jobs

    out = tmp_path / s.DENSE / "seed-0"
    state = tmp_path / "state"
    monkeypatch.setattr(stage2_jobs, "STATE", state)
    step = state / "steps/recap-dense-0"
    monkeypatch.setenv("MICROVLA_STAGE2_STATE", str(step))
    p.write_manifest(step / "fit-telemetry.json", dict(events=[{"step": 1}]))
    metadata = dict(config=dict(seed=0, mode=s.DENSE), gates=dict(passed=False, reason="zero parity",
                                                                 zero_update_bit_identical=False))

    def fail(settings, **kwargs):
        modal_posttrain.publish_training_result(settings.out, metadata, "interrupted", None)

    monkeypatch.setattr(modal_posttrain, "run_modal_posttrain", fail)
    local = []
    monkeypatch.setattr(stage_wandb, "publish", lambda *a, **kw: local.append(kw["local_only"]))
    args = {key: str(tmp_path / key) for key in ("base", "demos", "pool", "locks", "gate")}
    with pytest.raises(SystemExit, match="zero parity"):
        stage2_jobs.execute(s.DENSE, out, dict(args, seed=0, expected={}), 1, 1)
    path = out / "wandb-payload.json"
    payload = s.read_sealed(path)
    assert local == [True] and payload["config"]["failed"] and payload["config"]["method"] == s.DENSE_LABEL
    assert payload["events"][0] == {"step": 1} and payload["events"][-1]["action_gate/reason"] == "zero parity"
    assert s.DENSE_LABEL in payload["identity"]["name"]
    assert s.DENSE_LABEL in stage2_jobs.telemetry_payload(tmp_path / "recap-dense-practice-0", [], {})["identity"]["name"]
    path.unlink()
    uploaded = []
    monkeypatch.setattr(stage_wandb, "upload", lambda record, *args: uploaded.append(record))
    stage2_jobs.upload_saved(tmp_path)
    assert uploaded == [payload]
    (step / "fit-telemetry.json").write_text("{}")
    assert stage2_jobs.dense_publication(step, metadata)[0] == payload["events"][-1:]


def test_dense_teardown_resumes_sealed_return_without_retraining(tmp_path, monkeypatch, fake_receipt):
    from contextlib import contextmanager, nullcontext
    from hashlib import sha256
    from unittest.mock import Mock
    from core.stage_test_evidence import source_tree_hash
    from infra import modal_app, modal_posttrain as fit, modal_sft, stage2_host
    from methods.recap import GATE_DECISIONS, GATE_SEED
    from scripts import stage2_jobs

    step, out = tmp_path / "step", tmp_path / s.DENSE / "seed-0"
    folder = out / "host-1"
    monkeypatch.setattr(stage2_layout, "RUN", tmp_path)
    monkeypatch.setenv("MICROVLA_STAGE2_STEP", "microvla-s2-dense")
    monkeypatch.setenv("MICROVLA_STAGE2_STATE", str(step))
    monkeypatch.setenv("MICROVLA_STAGE2_FAILURE", str(tmp_path / "failure.json"))
    locks = dict(practice={"sha256": "a" * 64}, pools=dict(pools={"0": {"sha256": "b" * 64}}))
    expected = dict(source_sha256=source_tree_hash(manifest={}), progress_sha256=fit.version_sha256(),
                    pool_sha256="c" * 64, gate_recording_sha256="d" * 64,
                    gate_decisions_sha256=sha256(b"gate").hexdigest(), demo_pack_sha256=sha256(b"demos").hexdigest())
    args = {key: str(tmp_path / key) for key in ("base", "demos", "pool", "locks", "gate")}
    request = p.seal_manifest(kind=s.DENSE, out=str(out), parameters=dict(args, seed=0, expected=expected))
    gate = dict(passed=True, zero_update_bit_identical=True, label_flip_passed=False,
                mean_abs_action_delta_vs_v1=.01, mean_abs_good_bad_action_delta=0.,
                mean_abs_good_null_action_delta=.01, decisions=GATE_DECISIONS, noise_seed=GATE_SEED)
    metrics = dict(worker_source_sha256=expected["source_sha256"], worker_entries=2, completed_steps=400,
                   gates=gate, _stage_metrics=dict(events=[dict(step=1)]))
    remote = Mock(return_value=(b"checkpoint", "worker log", None, 3., metrics))
    fake_receipt.key = "original"
    reserve = Mock(return_value=nullcontext(fake_receipt))

    @contextmanager
    def disconnect():
        yield
        saved = s.read_sealed(folder / "returned.json")
        assert saved["started_sha256"] == s.read_sealed(folder / "started.json")["sha256"]
        assert saved["metrics"] == metrics and (folder / "returned.pt").read_bytes() == b"checkpoint"
        raise TimeoutError("disconnect")

    app = SimpleNamespace(name="microvla-s2-dense", app_id="ap-" + "A" * 22, run=disconnect,
                          function=lambda **_: lambda _: SimpleNamespace(remote=remote))
    image = Mock()
    image.add_local_file.return_value = image.apt_install.return_value = image.add_local_python_source.return_value = image
    monkeypatch.setattr(modal_app, "import_modal", lambda: SimpleNamespace(App=lambda _: app, enable_output=nullcontext))
    monkeypatch.setattr(modal_sft, "training_image", lambda *a, **kw: image)
    monkeypatch.setattr(fit, "reserve", reserve)
    monkeypatch.setattr(p, "read_stage_locks", lambda _: locks)
    monkeypatch.setattr(fit, "read_tiny", lambda _: ({}, p.V1_SHA256))
    monkeypatch.setattr(modal_app, "slim_weights", lambda _: {})
    monkeypatch.setattr(fit, "stage_demo_ids", lambda *_: ([1], "content"))
    monkeypatch.setattr(fit, "read_stage_pool", lambda *a, **kw: ([], expected["pool_sha256"], {}))
    monkeypatch.setattr(fit, "stage_recording", lambda *_: ([], dict(sha256=expected["gate_recording_sha256"])))
    monkeypatch.setattr(fit, "pack_gate_decisions", lambda _, path: path.write_bytes(b"gate"))
    monkeypatch.setattr(fit, "build_rollout_pack", lambda *a, **kw: dict(kept_decisions=1))
    monkeypatch.setattr(fit, "pack_subset", lambda *a, **kw: a[3].write_bytes(b"demos"))
    publish = Mock()
    monkeypatch.setattr(stage2_jobs, "publish", publish)

    def run():
        with stage2_host.attempt_scope(step, request):
            stage2_jobs.execute(s.DENSE, out, request["parameters"], 1, 1, source_files={})

    with pytest.raises(TimeoutError, match="disconnect"):
        run()
    assert not (out / "training.json").exists() and not list(step.glob("host-*.json"))
    spend.stage_failure_path().unlink()
    (folder / "returned.pt").write_bytes(b"changed")
    with pytest.raises(gates.GateError, match="pending worker return changed"):
        run()
    assert not (out / "latest.pt").exists()
    spend.stage_failure_path().unlink()
    (folder / "returned.pt").write_bytes(b"checkpoint")
    run()
    remote.assert_called_once()
    reserve.assert_called_once()
    fake_receipt.succeeded.assert_not_called()
    assert s.read_sealed(step / "host-1.json")["apps"] == [
        dict(name=app.name, app_id=app.app_id, reservation="original")]
    assert (out / "latest.pt").read_bytes() == b"checkpoint" and (out / "train.log").read_text() == "worker log"
    assert fit.validate_stage2_dense(out, locks, 0, expected)[2:] == (gate, 2)
    assert json.loads((out / "compute.json").read_bytes())["charged_seconds"] == fit.GPU_TIMEOUT + 3.
    assert publish.call_args.args[1][0] == dict(step=1)


def test_dense_uses_pinned_recipe_and_records_nonqualifying_gates(tmp_path, monkeypatch):
    from core import stage_evidence
    from infra import modal_posttrain
    from methods.progress import version_sha256
    from methods.recap import GATE_DECISIONS, GATE_SEED
    from scripts import stage2_jobs

    locks = dict(practice={"sha256": "a" * 64}, pools=dict(pools={"0": {"sha256": "b" * 64}}))
    expected = dict(progress_sha256=version_sha256(), pool_sha256="c" * 64,
                    **dict.fromkeys(stage_evidence.COMMON_DIGESTS, "c" * 64))
    out = tmp_path / "recap-dense/seed-0"
    state = tmp_path / "step"
    p.write_manifest(state / "fit-telemetry.json", {"events": []})
    out.mkdir(parents=True)
    monkeypatch.setenv("MICROVLA_STAGE2_STATE", str(state))
    action_gate = dict(passed=True, zero_update_bit_identical=True, label_flip_passed=False,
                       mean_abs_action_delta_vs_v1=.01, mean_abs_good_bad_action_delta=0.,
                       mean_abs_good_null_action_delta=.01, decisions=GATE_DECISIONS, noise_seed=GATE_SEED)

    def train(args, *, stage2_dense, source_files):
        assert args.out == out and args.gpu == "L4" and args.pool == tmp_path / "pool"
        assert stage2_dense == expected and source_files == {"approved": "fixture"}
        config = modal_posttrain.offline_settings(args, stage=True)
        assert config == dict(modal_posttrain.OFFLINE_SETTINGS, mode=s.DENSE, seed=0, label_lr=1e-3,
                              label_dropout=.2, **p.STAGE_RECAP_CRITIC)
        return dict(gates=action_gate, checkpoint_sha256="a" * 64, config=config)

    uploads = []
    monkeypatch.setattr(modal_posttrain, "run_modal_posttrain", train)
    monkeypatch.setattr(stage2_jobs, "publish", lambda out, events, config, cap, **kwargs: uploads.append(config))
    args = {key: str(tmp_path / key) for key in ("base", "demos", "pool", "locks", "gate")}
    stage2_jobs.execute("recap-dense", out, dict(args, seed=0, expected=expected), 1, 1,
                        source_files={"approved": "fixture"})
    config = uploads[0]["recipe"]
    assert uploads[0]["method"] == s.DENSE_LABEL
    training = dict(expected, config=config, gates=action_gate, completed_steps=400, qualifying=False,
                    demo_cache_admission="content", base_sha256=p.V1_SHA256, pool_sampler="flow-sde",
                    practice_lock_sha256="a" * 64, pool_lock_sha256="b" * 64)
    assert stage_evidence.validate_training(training, locks, seed=0, steps=400, stage2_dense=True) == s.DENSE
    expected["source_sha256"] = "d" * 64
    checkpoint = out / "latest.pt"
    checkpoint.write_bytes(b"returned dense fit")
    (out / "train.log").write_text("fixture")
    metadata = dict(training, stage2_dense=expected, worker_source_sha256=expected["source_sha256"],
                    config=dict(config, precision="bf16", gpu_seconds_cap=3600), recipe=s.DENSE,
                    checkpoint_sha256=s.digest(checkpoint), worker_entries=2)
    p.write_manifest(out / "training.json", metadata)
    assert modal_posttrain.validate_stage2_dense(out, locks, 0, expected)[-1] == 2
    (out / "training.json").write_bytes(p.manifest_bytes(dict(metadata, worker_entries=True)))
    with pytest.raises(ValueError, match="worker entry count"):
        modal_posttrain.validate_stage2_dense(out, locks, 0, expected)
    with pytest.raises(ValueError, match="qualifying"):
        stage_evidence.validate_training(training, locks, seed=0, steps=400)
    label = "recap-dense:0"
    summary = dict(planned_starts=100, arms={arm: dict(successes=wins)
                                            for arm, wins in (("v1", 80), (label, 70), (label + ":bad", 71))})
    assert gates.dense_practice(summary, label) == dict(collapse=True, good_beats_bad=False,
                                                       starts=100, v1_successes=80, good_successes=70, bad_successes=71)
    summary["arms"][label]["successes"] = 69
    assert gates.dense_practice(summary, label)["collapse"] is False
    action_gate["mean_abs_good_bad_action_delta"] = None
    with pytest.raises(ValueError, match="flip evidence"):
        stage_evidence.validate_training(training, locks, seed=0, steps=400, stage2_dense=True)


def test_combined_pilot_grids_ties_and_euler_parent_lineage():
    trials = [dict(method=method, lr=lr, starts=200, successes=145, passed=True)
              for method, rates in s.METHOD_RATES.items() for lr in reversed(rates)]
    assert len(trials) == 18
    assert gates.select_learning_rates(trials) == {method: min(rates) for method, rates in s.METHOD_RATES.items()}
    with pytest.raises(gates.GateError, match="18 qualifying"):
        gates.select_learning_rates(trials[:-1] + [dict(trials[-1], passed=False)])
    for row in trials:
        if (row["method"], row["lr"]) in (("ppo", 1e-6), ("ppo-dense", 3e-6)):
            row["successes"] += 1
    winners, rates = gates.independent_winners(trials), gates.select_learning_rates(trials)
    assert winners["ppo-dense"] == 3e-6
    assert winners["ppo"] == rates["ppo"] == rates["ppo-dense"] == 1e-6
    selection = dict(learning_rates=rates, independent_winners=winners, ppo_rate_source="ppo")
    assert gates.ppo_rate_evidence(selection) == dict(rate_source="ppo", common_lr=1e-6, dense_pilot_lr=3e-6,
                                                     dense_preferred_another_rate=True)
    with pytest.raises(gates.GateError, match="sparse PPO"):
        gates.ppo_rate_evidence(dict(selection, learning_rates=winners))
    config = s.fit_config("dsrl", 0, 1e-5, 1)
    recording = dict(behavior_sha256=p.V1_SHA256, producer="v1", sampler="euler")
    gates.behavior_identity(config, p.V1_SHA256, p.V1_SHA256, recording, None)
    for changed in (dict(recording, sampler="flow-sde"), dict(recording, producer="dsrl")):
        with pytest.raises(gates.GateError, match="true producer"):
            gates.behavior_identity(config, p.V1_SHA256, p.V1_SHA256, changed, None)
    sha = "a" * 64
    with pytest.raises(gates.GateError, match="identity"):
        gates.behavior_identity(dict(config, round=2), sha, sha,
                                dict(recording, behavior_sha256=sha, producer="dsrl"),
                                dict(checkpoint_sha256=sha, inputs={"config": dict(config, seed=1)}))


def test_exact_component_counts_and_no_dsrl_resampling():
    config = s.fit_config("dsrl", 0, 1e-5, 1)
    values = budget(component_steps={"noise_head": 200}, component_seconds={"noise_head": 1700.},
                    unique_decisions=9600, unique_demo_frames=1800, decisions=9600, effective_passes=1.)
    gates.euler_component_budget(values, config)
    for changes in (dict(component_steps={"noise_head": 199}), dict(unique_decisions=9500),
                    dict(component_seconds={"noise_head": 1801.})):
        with pytest.raises(gates.GateError, match="one-pass budget"):
            gates.euler_component_budget(values | changes, config)


def test_fractional_component_journal_through_round_admission():
    import math

    config = s.fit_config("expo", 0, 1e-6, 1)
    digest = "a" * 64
    components = dict.fromkeys(("base", "actor", "twin_q", "target_q"), digest)
    recording = dict(behavior_sha256=p.V1_SHA256, recording_sha256=digest, sampler="euler", producer="v1",
                     episodes=800, decisions=13000)
    demos = dict(demo_episode_ids=[1], demo_pack_sha256=digest, demo_cache_admission="content")
    inputs = dict(config=config, recording=recording, source_sha256=digest,
                  actor_sha256=p.V1_SHA256, behavior_sha256=p.V1_SHA256,
                  demos=demos, gate_pack_sha256=digest, gate_keys_sha256=digest)
    init = dict(method="expo", initialized_components=components, reference_components=components,
                initialized_weights_sha256=digest, reference_weights_sha256=digest,
                actions_bit_identical=True, gate_keys_sha256=digest)
    replay = p.seal_manifest(method="expo", components=components, checked_decisions=512,
                             task_counts={str(i): 51 + (i < 2) for i in p.TASKS},
                             actions_and_commands_replayed=True, ratio_max_error=0., kl_max=0., **recording)
    events = [dict(step=i, accepted=True, accepted_steps=i, kl=.001,
                   component_seconds=dict(editor=.0012345 + i * 1e-8, twin_q=.0023),
                   component_grad_norm=dict(editor=.5, twin_q=.8)) for i in range(1, 201)]
    totals = gates.component_totals(events, config["components"])
    assert totals["twin_q"] == math.fsum([.0023] * 200)
    motion = dict(decisions=64, ema_mean_abs_action_delta_vs_v1=.01, raw_mean_abs_action_delta_vs_v1=.02,
                  frozen_base_tensors_identical=True, finite_commands=True, raw=dict(parent_delta=.02, v1_delta=.02),
                  ema=dict(parent_delta=.01, v1_delta=.01))
    metrics = budget(**demos, initialization=init, replay=replay, deployment_components=components,
                     worker_source_sha256=digest,
                     decisions=13000, unique_decisions=9600, effective_passes=9600/13000, unique_demo_frames=900,
                     audit_decision_indices_sha256=digest, movement=motion, updates=events,
                     component_steps=dict(editor=200, twin_q=200), component_seconds=totals, cumulative_gpu_seconds=1799.)
    receipt = json.loads(json.dumps(dict(status="admitted", inputs=inputs, metrics=metrics, checkpoint_sha256=digest)))
    gates.admitted_round(receipt, inputs)
    with pytest.raises(gates.GateError, match="approved worker source"):
        gates.admitted_round(dict(receipt, metrics=dict(metrics, worker_source_sha256="b" * 64)), inputs)
    receipt["metrics"]["component_seconds"]["editor"] = math.nextafter(totals["editor"], math.inf)
    with pytest.raises(gates.GateError, match="component timings"):
        gates.admitted_round(receipt, inputs)


def test_800_start_power_and_cost_register_shared_collection_only_once():
    power = import_module("experiments.05_comparison.stage2_power")
    assert power.ONLINE == len(s.METHODS) == 6
    assert power.FINAL_ARMS == len(s.FINAL_ARMS) == 46
    low, high = power.costs(800)
    assert [item["l4_seconds_per_round"] for item in (low, high)] == [910, 1800]
    for item in (low, high):
        assert item["final_episodes"] == 36800
        assert item["per_added_method"]["round1_collection_usd"] == 0
        assert item["added_methods_by_name_usd"]["ppo_dense"] == item["per_added_method_usd"]
        assert item["shared_euler_round1_usd"] == pytest.approx(6 * 800 * .00069 * 1.3)
        assert item["shared_flow_round1_usd"] == pytest.approx(6 * 800 * .00069 * 1.3)
        assert item["round1_sharing_savings_usd"] == pytest.approx(4 * 6 * 800 * .00069 * 1.3)
        assert item["round2_collection_usd"] == pytest.approx(48 * 800 * .00069 * 1.3)
        assert item["online_fits_usd"] == pytest.approx(96 * item["l4_seconds_per_round"] * .000288 * 1.3)
        assert item["pilot_practice_usd"] == pytest.approx((18 + 2) * 200 * .00056 * 1.3)
        assert item["additional_methods_usd"] == pytest.approx(item["shared_euler_round1_usd"]
                                                              + 4 * item["per_added_method_usd"])
        assert item["per_added_method"]["zero_export_usd"] == pytest.approx(600 * .000288 * 1.3)
        assert item["zero_export_usd"] == pytest.approx(6 * 600 * .000288 * 1.3)
        assert item["total_usd"] == pytest.approx(137.39 if item is low else 169.38, abs=.01)
    assert power.FINAL_STARTS == 800
    assert power.ALPHA == .05 / 6
    assert power.power(5.2, 800, .20, 1, 0.) == pytest.approx(.8, abs=.04)


def test_power_preflight_rejects_superseded_family_and_arm_count():
    from infra.modal_stage2_power import validate

    power = import_module("experiments.05_comparison.stage2_power")
    report = power.report()
    validate(report)
    for change in (dict(alpha=.01), dict(final_arms=41),
                   dict(cost=[dict(row, shared_flow_round1_usd=0.) for row in report["cost"]])):
        with pytest.raises(ValueError, match="power report"):
            validate(report | change)
