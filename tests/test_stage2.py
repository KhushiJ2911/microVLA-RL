"""Stage 2 CPU fixtures. The suite needs no simulator, checkpoints, credentials or .git."""
import asyncio
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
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
])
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
    return dict(dict(attempted_steps=200, accepted_steps=200, gpu_seconds=1799., gpu="L4",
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
    recording = dict(behavior_sha256=p.V1_SHA256, sampler="flow-sde", progress_sha256=s.PROGRESS_SHA256,
                     episodes=800, decisions=800, shard_order=list(resets), resets=resets)
    demos = dict(demo_pack_sha256=sha, demo_episode_ids=[0], demo_cache_admission="content")
    expected = dict(config=config, recording=recording, demos=demos, gate_pack_sha256=sha,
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
                     movement=dict(decisions=64, raw_mean_abs_action_delta_vs_v1=.1, ema_mean_abs_action_delta_vs_v1=.01),
                     worker_sources={"methods.progress": s.PROGRESS_SHA256},
                     updates=[dict(step=i + 1, accepted=True, kl=.001) for i in range(200)])

    def admit(**updates):
        gates.admitted_round(dict(inputs=expected, metrics=metrics | updates, status="admitted",
                                  checkpoint_sha256=sha), expected)

    admit()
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


def test_kl_rollback_discards_candidate_and_fit_never_publishes(tmp_path, monkeypatch):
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
    metrics = budget(accepted_steps=5, attempted_steps=6, stop_reason=stop)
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
        yield lambda cost: None

    monkeypatch.setattr(fit_module, "modal", SimpleNamespace(App=App, enable_output=nullcontext))
    monkeypatch.setattr(fit_module, "reserve", reservation)
    monkeypatch.setattr(fit_module, "training_image_for", lambda *args: None)
    monkeypatch.setattr(fit_module, "worker_sources", lambda: {})
    monkeypatch.setattr(fit_module, "approved_worker_sources", lambda _: {})
    inputs = dict(config=s.fit_config("grpo", 100, 1e-6, 1), behavior_sha256=p.V1_SHA256,
                  actor_sha256=p.V1_SHA256, recording=dict(behavior_sha256=p.V1_SHA256))
    out = tmp_path / "fit"
    receipt = fit_module.fit(out, inputs, {}, parent=None, spend_cap=1, source_files={})
    assert receipt["status"] == "failed" and receipt["checkpoint_sha256"] is None
    assert s.read_sealed(out / "training.json") == receipt
    assert not (out / "latest.pt").exists()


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
    positive = dict(decisions=64, raw_mean_abs_action_delta_vs_v1=.01, ema_mean_abs_action_delta_vs_v1=.001)
    gates.movement(positive)
    with pytest.raises(gates.GateError, match="zero movement"):
        gates.movement(dict(positive, ema_mean_abs_action_delta_vs_v1=0.))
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
    euler = s.euler_round1(pool)
    assert euler["jobs"] == [job for job in pool["jobs"] if job["group_id"] in chosen]
    assert all(job["record_images"] and "sde" not in job for job in p.stage_collection_jobs(euler, "euler"))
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
    calls = []
    obj.locks = lambda: {"practice": {}}
    obj.s1_selection = lambda: {"demo_pack_sha256": "a" * 64}
    obj.online_arm = lambda method, seed, lr, **options: dict(arm=method)

    async def noop(*args, **kwargs):
        pass

    async def workflows(seed, trials, *, earlier=()):
        calls.extend((method, seed, lr) for method, lr in trials)
        for method, lr in trials:
            p.write_manifest(obj.trial_dir(method, seed, lr) / "collection/storage.json",
                             p.seal_manifest(retained_bytes=100))
        if earlier:
            assert earlier == [(method, s.METHOD_RATES[method][0]) for method in s.METHODS]

    async def review(name, *args):
        files = args[-1]
        assert {path.parent.parent.name for path in files if path.parts[-2:] == ("round-2", "training.json")} == {
            s.fit_name(method, 100, s.METHOD_RATES[method][0]) for method in s.METHODS}
        calls.append(("review", name))
        (tmp_path / "smoke.reviewed.json").touch()

    obj.step = obj.import_pool = obj.fit = obj.evaluation = obj.collect_euler_round1 = noop
    obj.workflows, obj.review = workflows, review
    p.write_manifest(tmp_path / "recordings/v1-euler-100/storage.json", p.seal_manifest(retained_bytes=100))

    async def phases():
        await obj.smoke()
        await obj.pilot()

    asyncio.run(phases())
    assert len(calls) == 19
    assert set(calls[:6]) == {(method, 100, s.METHOD_RATES[method][0]) for method in s.METHODS}
    assert calls[6] == ("review", "smoke")
    assert set(calls[7:]) == {(method, 100, lr) for method in s.METHODS for lr in s.METHOD_RATES[method][1:]}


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
    from infra import modal_app, modal_cache_check, modal_posttrain, modal_power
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
                   lambda: p.stage_cli(["stage-lock", "--stage", "1", "--out", str(stage2_layout.REGISTRY / "bad")])):
        with pytest.raises(ValueError, match="stage2_run"):
            launch()
    monkeypatch.setenv("MICROVLA_STAGE1_STEP", "fixture")
    for launch in (lambda: collect_pool.main([*argv, "--practice", "--locks", "no"]),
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

    def evaluate(out, lock, arms, **options):
        assert options["practices"] == {} and options["gate"] == "sampler"
        p.write_manifest(out / "summary.json", summary)
        return summary, None

    async def subprocess(*command, **options):
        job = s.read_sealed(Path(command[command.index("--request") + 1]))
        assert job["parameters"]["practices"] is None
        stage2_jobs.execute(job["kind"], Path(job["out"]), job["parameters"], 1., 1)
        return SimpleNamespace(wait=success)

    async def success():
        return 0

    monkeypatch.setattr(stage2_evaluate, "evaluate", evaluate)
    monkeypatch.setattr(stage2_jobs, "publish", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", subprocess)
    monkeypatch.setattr(runner, "save_commit", lambda *args: None)
    monkeypatch.setattr(obj, "summary", lambda name: s.read_sealed(tmp_path / name / "summary.json"))
    observed = asyncio.run(obj.evaluation("sampler-parity", [obj.locks()], gate="sampler"))
    assert observed == summary


def test_fit_worker_reentry_stops_before_second_training(tmp_path, monkeypatch):
    from infra import modal_app, modal_stage2
    from methods import stage2_online

    values = {}

    def put(key, value, *, skip_if_exists):
        assert skip_if_exists
        if key in values:
            return False
        values[key] = value
        return True

    calls = []

    def train(inputs, assets, output, started, limit, metrics, *, record_event):
        calls.append(1)
        record_event({"step": 1, "loss": 1.})
        output.write_bytes(b"checkpoint")

    monkeypatch.setattr(modal_app, "stage2_attempts", lambda **_: SimpleNamespace(put=put))
    monkeypatch.setattr(modal_stage2, "worker_sources", lambda: {})
    monkeypatch.setattr(stage2_online, "train_round", train)
    key = ("fit", "fixture")
    assert modal_stage2.fit_worker({}, 120, {}, key)[1] == b"checkpoint"
    with pytest.raises(RuntimeError, match="reservation stays charged"):
        modal_stage2.fit_worker({}, 120, {}, key)
    assert calls == [1] and values[(key, 1)]["loss"] == 1.


def test_unresolved_fit_retains_reservation_and_refuses_resubmission(tmp_path, monkeypatch):
    from contextlib import contextmanager, nullcontext
    from unittest.mock import Mock

    from infra import modal_stage2 as fit

    remote = Mock(side_effect=RuntimeError("unreconciled worker re-entry"))
    charge = Mock()
    reservations = []

    @contextmanager
    def reserve(*args, **kwargs):
        reservations.append(args)
        yield charge

    app = SimpleNamespace(name="fixture", run=nullcontext, function=lambda **_: lambda _: SimpleNamespace(remote=remote))
    monkeypatch.setattr(fit, "modal", SimpleNamespace(App=lambda _: app, enable_output=nullcontext))
    monkeypatch.setattr(fit, "reserve", reserve)
    monkeypatch.setattr(fit, "worker_sources", dict)
    monkeypatch.setattr(fit, "approved_worker_sources", lambda _: {})
    monkeypatch.setattr(fit, "training_image_for", lambda *_: None)
    inputs = dict(config=s.fit_config("ppo", s.PILOT, s.RATES[0], 1), behavior_sha256=p.V1_SHA256,
                  actor_sha256=p.V1_SHA256, recording={"behavior_sha256": p.V1_SHA256, "sampler": "flow-sde"})
    with pytest.raises(RuntimeError, match="unreconciled"):
        fit.fit(tmp_path, inputs, {}, parent=None, spend_cap=1, source_files={})
    with pytest.raises(gates.GateError, match="full allowance stays charged"):
        fit.fit(tmp_path, inputs, {}, parent=None, spend_cap=1, source_files={})
    assert len(reservations) == remote.call_count == 1
    charge.assert_not_called()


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


def test_preflight_worker_manifest_rejects_source_changes(tmp_path, monkeypatch):
    from core import stage_test_evidence
    from infra import modal_stage2

    monkeypatch.setattr(modal_stage2, "MODULES", ("infra.modal_stage2",))
    reference = {f"microvla/{name}": "b" * 64 for name in modal_stage2.MICROVLA_REFERENCE_SOURCES}
    manifest = {"infra/modal_stage2.py": "a" * 64, **reference}
    source = stage_test_evidence.source_tree_hash(manifest=manifest)
    p.write_manifest(tmp_path / "inputs.json", p.seal_manifest(source_sha256=source, source_files=manifest))
    monkeypatch.setattr(stage_test_evidence, "source_tree_manifest", lambda: manifest)
    approved = stage_test_evidence.approved_source(tmp_path, source)
    assert modal_stage2.approved_worker_sources(approved) == {"infra.modal_stage2": "a" * 64, **reference}
    manifest["infra/modal_stage2.py"] = "c" * 64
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


def test_round2_pairing_and_replay_are_independent_of_checkpoint_filenames(tmp_path):
    from core.replay import RolloutReplay
    from core.stage2_data import verify_collection_pairing

    pairing = dict(manifest_sha256="a" * 64, pairing_sha256="b" * 64)
    verify_collection_pairing([pairing, dict(pairing, decisions=3)])
    with pytest.raises(ValueError, match="settled hashes or noise"):
        verify_collection_pairing([pairing, dict(pairing, pairing_sha256="c" * 64)])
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
    with pytest.raises(gates.GateError, match="initialization changed the actor"):
        online.train_round(inputs, tmp_path, tmp_path / "latest.pt", 0., 120, {})
    assert calls == (["ppo"] if method in s.PPO_METHODS else []) + ["demo", "optimizer"]
    assert not (tmp_path / "latest.pt").exists()


def test_fixture_attempts_adopt_only_success_bound_to_request(tmp_path):
    from infra.modal_tests import adopt_stage2_fixture

    dest = tmp_path / "pytest.json"
    request = p.seal_manifest(kind="fixtures", source_sha256="fixture")
    values = dict(stage=2, skip_count=0, memory_mib=12288, request_sha256=request["sha256"],
                  source_tree_sha256="fixture")
    p.write_manifest(tmp_path / "attempts/failed.json", p.seal_manifest(**values, worker_seconds=20, exit_code=1))
    p.write_manifest(tmp_path / "attempts/unrelated.json",
                     p.seal_manifest(**(values | {"request_sha256": "other"}), worker_seconds=10, exit_code=0))
    assert not adopt_stage2_fixture(dest, request) and not dest.exists()
    good = p.seal_manifest(**values, worker_seconds=30, exit_code=0)
    p.write_manifest(tmp_path / "attempts/succeeded.json", good)
    assert adopt_stage2_fixture(dest, request) and s.read_sealed(dest) == good
    assert adopt_stage2_fixture(dest, request)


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
    monkeypatch.setattr(modal_stage2, "saved_events", lambda _: [dict(step=1, kl=.002, accepted=True)])
    uploads = []
    monkeypatch.setattr(stage_wandb, "upload", lambda payload, directory, mode: uploads.append(payload))
    stage2_jobs.upload_saved(tmp_path)
    stage2_jobs.upload_saved(tmp_path)
    assert len(uploads) == 1 and uploads[0]["events"][1]["kl"] == .002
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
                    config=dict(OFFLINE_SETTINGS, mode="sft-continue", seed=0, demo_frac=1., lr=1e-4),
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

    def train(args, *, stage2_dense):
        assert args.out == out and args.gpu == "L4" and args.pool == tmp_path / "pool"
        assert stage2_dense == expected
        config = modal_posttrain.offline_settings(args, stage=True)
        assert config == dict(modal_posttrain.OFFLINE_SETTINGS, mode=s.DENSE, seed=0, label_lr=1e-3,
                              label_dropout=.2, **p.STAGE_RECAP_CRITIC)
        return dict(gates=action_gate, checkpoint_sha256="a" * 64, config=config)

    uploads = []
    monkeypatch.setattr(modal_posttrain, "run_modal_posttrain", train)
    monkeypatch.setattr(stage2_jobs, "publish", lambda out, events, config, cap, **kwargs: uploads.append(config))
    args = {key: str(tmp_path / key) for key in ("base", "demos", "pool", "locks", "gate")}
    stage2_jobs.execute("recap-dense", out, dict(args, seed=0, expected=expected), 1, 1)
    config = uploads[0]["recipe"]
    assert uploads[0]["method"] == s.DENSE_LABEL
    training = dict(expected, config=config, gates=action_gate, completed_steps=400, qualifying=False,
                    demo_cache_admission="content", base_sha256=p.V1_SHA256, pool_sampler="flow-sde",
                    practice_lock_sha256="a" * 64, pool_lock_sha256="b" * 64)
    assert stage_evidence.validate_training(training, locks, seed=0, steps=400, stage2_dense=True) == s.DENSE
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


def test_800_start_power_and_cost_register_shared_collection_only_once():
    power = import_module("experiments.05_comparison.stage2_power")
    low, high = power.costs(800)
    assert [item["l4_seconds_per_round"] for item in (low, high)] == [910, 1800]
    for item in (low, high):
        assert item["final_episodes"] == 36800
        assert item["per_added_method"]["round1_collection_usd"] == 0
        assert item["added_methods_by_name_usd"]["ppo_dense"] == item["per_added_method_usd"]
        assert item["shared_euler_round1_usd"] == pytest.approx(6 * 800 * .00069 * 1.3)
        assert item["round2_collection_usd"] == pytest.approx(48 * 800 * .00069 * 1.3)
        assert item["additional_methods_usd"] == pytest.approx(item["shared_euler_round1_usd"]
                                                              + 4 * item["per_added_method_usd"])
        assert item["total_usd"] == pytest.approx(132.01 if item is low else 164., abs=.03)
    assert power.FINAL_STARTS == 800
    assert power.ALPHA == .05 / 6
    assert power.power(5.2, 800, .20, 1, 0.) == pytest.approx(.8, abs=.04)


def test_power_preflight_rejects_superseded_family_and_arm_count():
    from infra.modal_stage2_power import validate

    power = import_module("experiments.05_comparison.stage2_power")
    report = power.report()
    validate(report)
    for change in (dict(alpha=.01), dict(final_arms=41)):
        with pytest.raises(ValueError, match="power report"):
            validate(report | change)
