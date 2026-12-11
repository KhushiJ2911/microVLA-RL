import json
import math
from importlib import import_module

import pytest


analysis = import_module("experiments.05_comparison.analysis")


def test_task_stratified_differences_seed_t_interval_and_all_arm_void():
    seeds = (0, 1, 2, 3)
    starts = {(0, 10), (0, 11), (1, 20), (1, 21)}
    rows = []
    for task, start in starts:
        outcomes = {"v1": False}
        for seed in seeds:
            outcomes[f"sft-continue:{seed}"] = outcomes[f"rft:{seed}"] = False
            outcomes[f"recap:{seed}"] = start == 21 or (start == 10 and seed in (1, 3)) or (
                start == 20 and seed in (2, 3))
            outcomes[f"recap-dense:{seed}"] = outcomes[f"recap-time-potential:{seed}"] = outcomes[f"recap:{seed}"]
        for arm, success in outcomes.items():
            rows.append(dict(task_id=task, start=start, arm=arm, success=success, persistent_success=False, voided=False,
                             settled_pose_sha256="pose", settled_obs_sha256="obs",
                             first_frame_sha256="mismatch" if (start, arm) == (21, "recap:3") else "image"))
    result = analysis.analyze(rows, starts, seeds=seeds, replicates=1000)
    assert result == analysis.analyze(rows, starts, seeds=seeds, replicates=1000)
    assert result["voided_starts"] == 1 and result["valid_starts_per_task"] == {"0": 2, "1": 1}
    assert result["descriptive"]["recap:3"]["raw_success_rate"] == pytest.approx(2 / 3)
    assert result["descriptive"]["recap:3"]["a2_flag"] is True
    difference = result["comparisons"][2]
    assert [item["d_s"] for item in difference["per_seed"].values()] == [0., .25, .5, .75]
    assert difference["df"] == 3 and difference["estimate"] == .375
    tau = math.sqrt(5 / 48)
    assert difference["tau_hat"] == pytest.approx(tau)
    assert difference["t"] == pytest.approx(.375 / (tau / 2))
    half_width = 3.182446305 * tau / 2
    assert difference["conditional_seed_t_ci95"] == pytest.approx([.375 - half_width, .375 + half_width])
    assert difference["per_seed"]["3"]["mcnemar_exact_p"] == .5
    assert difference["verdict"] == "inconclusive"
    ties = result["comparisons"][0]
    assert ties["t"] == 0 and ties["p"] == ties["p_holm"] == 1.
    assert ties["conditional_seed_t_ci95"] == ties["seeds_and_starts_bootstrap_ci95"] == [0., 0.]
    assert ties["verdict"] == "inconclusive" and ties["equivalence_claimed"] is False
    with pytest.raises(ValueError, match="Incomplete final evaluation"):
        analysis.analyze(rows[:-1], starts, seeds=seeds)


def test_holm_ties_and_constant_effects_in_both_directions():
    assert analysis.holm([.03, .01, .04, .01, .8]) == pytest.approx([.09, .05, .09, .05, .8])
    arms = {"v1": False}
    for seed in range(2):
        arms.update({f"sft-continue:{seed}": False, f"rft:{seed}": True, f"recap:{seed}": True,
                     f"recap-dense:{seed}": True, f"recap-time-potential:{seed}": True})
    rows = [dict(task_id=0, start=10, arm=arm, success=win, voided=False,
                 settled_pose_sha256="pose", settled_obs_sha256="obs", first_frame_sha256="image")
            for arm, win in arms.items()]
    result = analysis.analyze(rows, {(0, 10)}, seeds=(0, 1), replicates=32)
    assert [item["verdict"] for item in result["comparisons"] if item["family"] == "main"] == [
        "inconclusive", "win", "win", "inconclusive", "loss"]
    assert result["comparisons"][1]["t"] == "inf"
    assert result["comparisons"][4]["t"] == "-inf"


@pytest.mark.parametrize("sparse_excluded", [False, True])
def test_a7_analysis_seeds_holm_filter_and_shaped_descriptives(monkeypatch, sparse_excluded):
    from core import protocols

    learning_rates = dict.fromkeys(protocols.STAGE_METHODS, 3e-5)
    failures = [dict(variant="recap", seed=100, lr=lr, gate="flip") for lr in protocols.STAGE_LRS
                if sparse_excluded]
    arms = protocols.stage_final_arm_ids(learning_rates, excluded={"recap"} if sparse_excluded else ())
    assert {int(arm.split(":")[1]) for arm in arms - {"v1"}} == set(protocols.ANALYSIS_SEEDS) == set(range(5))
    rows = [dict(task_id=0, start=10, arm=arm, success=True, persistent_success=True,
                 strict_success=True, voided=False,
                 settled_pose_sha256="pose", settled_obs_sha256="obs", first_frame_sha256="image") for arm in arms]
    original = analysis.paired_seed_statistics

    def paired(differences, *, test):
        stats = original(differences, test=test)
        return dict(stats, p=.01) if test else stats

    monkeypatch.setattr(analysis, "paired_seed_statistics", paired)
    result = analysis.analyze(rows, {(0, 10)}, learning_rates=learning_rates, replicates=32, failures=failures)
    assert result["seeds"] == list(protocols.ANALYSIS_SEEDS)
    main = [item for item in result["comparisons"] if item["family"] == "main"]
    expected_pairs = [pair for pair in analysis.FAMILY if not sparse_excluded or "recap" not in pair]
    assert [(item["method"], item["comparator"]) for item in main] == expected_pairs
    assert all(item["df"] == 4 and item["p_holm"] == pytest.approx(.01 * len(expected_pairs)) for item in main)
    shaped = [item for item in result["comparisons"] if item["family"] == "descriptive"]
    assert [(item["method"], item["comparator"]) for item in shaped] == [
        (mode, comparator) for mode in protocols.RECAP_VARIANTS[1:] for comparator in ("v1", "rft")]
    assert all(item["df"] == 4 and "p" not in item and "p_holm" not in item for item in shaped)
    assert result["descriptive"]["recap-time-potential:0"]["label"] == "RECAP + time-only progress (control)"
    assert ("recap" in result["exclusions"]) == sparse_excluded


def test_a2_descriptives_weight_actions_and_flips_and_use_strict_threshold():
    rows = [dict(arm="v1", episode_length=length, mean_abs_action=magnitude, gripper_flips=flips,
                 success=raw, persistent_success=persistent)
            for length, magnitude, flips, raw, persistent in
            [(1, 1., 0, True, False), (3, 2., 1, False, False),
             (5, 3., 2, True, True), (7, 4., 0, True, True)]]
    rows.extend(dict(arm="rft:0", episode_length=1, mean_abs_action=0., gripper_flips=0,
                     success=True, persistent_success=i >= 3) for i in range(100))
    stats = analysis.descriptive_statistics(rows)
    assert stats["v1"] == dict(episodes=4, episode_length_median=4., episode_length_q1=2.5,
                               episode_length_q3=5.5, episode_length_iqr=3.,
                               mean_abs_action=50 / 16, gripper_flip_rate=3 / 12,
                               raw_success_rate=.75, persistent_success_rate=.5,
                               strict_success_rate=None, raw_minus_persistent=.25, a2_flag=True)
    assert stats["rft:0"]["raw_minus_persistent"] == .03
    assert stats["rft:0"]["a2_flag"] is False
    assert stats["rft:0"]["gripper_flip_rate"] is None


def test_practice_analysis_reports_a2_for_valid_rows(tmp_path):
    results_path = tmp_path / "results.jsonl"
    out = tmp_path / "analysis.json"
    row = dict(protocol="stage1-practice-v1", lock_sha256="lock", arm="v1", episode_length=5,
               mean_abs_action=.25, gripper_flips=1, success=True, persistent_success=True, voided=False)
    results_path.write_text("".join(json.dumps(episode) + "\n" for episode in [
        row, dict(row, voided=True, persistent_success=False)]))
    result = analysis.main(["--practice", "--results", str(results_path), "--out", str(out)])
    assert result == json.loads(out.read_bytes())
    assert result["descriptive"]["v1"]["episodes"] == 1
    assert result["descriptive"]["v1"]["gripper_flip_rate"] == .25
    assert result["descriptive"]["v1"]["a2_flag"] is False
