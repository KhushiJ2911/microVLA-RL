"""Fail-closed Stage 2 fit, practice and final admission rules."""
from collections import Counter, defaultdict
from itertools import combinations
from math import fsum, isfinite
from pathlib import Path

from core import protocols as p, stage2_protocol as s, stage_evidence
from core.common import stage2_worker_entries
from core.rollout import FIRST_FRAME_FIELD, SETTLED_FIELDS


MAIN_CAMERA = "observation.images.image"
REQUIRED_COMPONENTS = {MAIN_CAMERA, "observation.images.image2", "observation.state"}


def settled_evidence(row, *, evaluation=False):
    """Validate raw components independently of the aggregate (prepared for collection)."""
    components = row.get("settled_obs_components")
    host = row.get("host_cpu")
    if (not isinstance(host, dict) or not stage_evidence.is_digest(host.get("flags_sha256"))
            or not isinstance(components, dict) or not REQUIRED_COMPONENTS.issubset(components)
            or not all(map(stage_evidence.is_digest, components.values()))
            or not all(stage_evidence.is_digest(row.get(field)) for field in SETTLED_FIELDS)
            or evaluation and not stage_evidence.is_digest(row.get(FIRST_FRAME_FIELD))):
        raise ValueError("Missing or invalid Stage 2 settled observation evidence")
    return host["flags_sha256"], components


def compare_settled(rows, differences, *, evaluation=False):
    """Check all pairs, including same-flag trials on either side of a different host."""
    evidence = [(row, *settled_evidence(row, evaluation=evaluation)) for row in rows]
    for (left, a, first), (right, b, second) in combinations(evidence, 2):
        if left["settled_pose_sha256"] != right["settled_pose_sha256"] or first.keys() != second.keys():
            raise ValueError("Stage 2 settled poses or observation keys disagree")
        changed = {key for key in first if first[key] != second[key]}
        if a != b and changed == {MAIN_CAMERA}:
            differences[tuple(sorted((a, b)))] += 1
        elif (changed or left["settled_obs_sha256"] != right["settled_obs_sha256"]
              or evaluation and left[FIRST_FRAME_FIELD] != right[FIRST_FRAME_FIELD]):
            raise ValueError("Stage 2 settled observations disagree")


def render_counts(differences):
    return dict(cross_host_render_differences=sum(differences.values()),
                cross_host_render_pairs=[dict(flags_sha256=list(pair), count=count)
                                         for pair, count in sorted(differences.items())])


class GateError(ValueError):
    def __init__(self, reason, **measurements):
        super().__init__(reason)
        self.measurements = measurements


def integer(value, *, minimum=0):
    return type(value) is int and value >= minimum


def measured(value):
    return type(value) in (int, float) and isfinite(value)


def zero_phase_seconds(method, progress, *, complete):
    """Validate elapsed worker-clock boundaries. Never infer the interrupted phase's duration."""
    middle = ("singleton_replay", "export_reload_gate") if method in s.EULER_METHODS else ("flow_replay",)
    expected = ("setup", "shard_verification", *middle, "demos", "export_reload_gate", "return")
    if (not isinstance(progress, list) or not progress or len(progress) > len(expected)
            or complete and len(progress) != len(expected)):
        raise GateError("Missing Modal zero-step timing boundaries")
    seconds = defaultdict(float)
    previous = None
    for name, boundary in zip(expected, progress):
        elapsed = boundary.get("elapsed_s") if isinstance(boundary, dict) else None
        if (not measured(elapsed) or boundary.get("phase") != name
                or (elapsed != 0 if previous is None else elapsed <= previous["elapsed_s"])):
            raise GateError("Invalid Modal zero-step timing boundary")
        if previous is not None:
            seconds[previous["phase"]] += elapsed - previous["elapsed_s"]
        previous = boundary
    return dict(seconds)


def check_replay_gate(evidence):
    bins = evidence["replay_by_time"]
    coverage = evidence["audit_task_time_counts"]
    n = evidence["checked_decisions"]
    if (not integer(n, minimum=512) or set(bins) != {f"{i / 10:g}" for i in range(1, 10)}
            or set(coverage) != set(map(str, p.TASKS))
            or any(not integer(count, minimum=1) for times in coverage.values() for count in times.values())
            or any(not integer(b["decisions"], minimum=1) or not measured(b["ratio_max_error"])
                   or not measured(b["kl_max"]) or not 0 <= b["ratio_max_error"] <= 1e-3
                   or not 0 <= b["kl_max"] <= 1e-6 for b in bins.values())
            or any(sum(times.get(t, 0) for times in coverage.values()) != b["decisions"] for t, b in bins.items())
            or sum(b["decisions"] for b in bins.values()) != n
            or evidence["ratio_max_error"] != max(b["ratio_max_error"] for b in bins.values())
            or evidence["kl_max"] != max(b["kl_max"] for b in bins.values())):
        raise GateError("Stage 2 old-policy replay gate failed", replay=evidence)


def behavior_identity(config, behavior_sha, actor_sha, recording, parent):
    round_number = config["round"]
    if round_number == 2 and not isinstance(parent, dict):
        raise GateError("Round 2 requires an admitted round-1 EMA receipt")
    expected = p.V1_SHA256 if round_number < 2 else parent["checkpoint_sha256"]
    if (actor_sha != expected or behavior_sha != expected
            or recording.get("behavior_sha256") != expected
            or round_number == 2 and parent["inputs"]["config"] != dict(config, round=1)):
        raise GateError("Stage 2 behavior and initialization identity disagree",
                        actor_sha256=actor_sha, behavior_sha256=behavior_sha, expected_sha256=expected)
    producer = config["method"] if round_number == 2 else "v1"
    if config["method"] in s.EULER_METHODS:
        if recording.get("sampler") != "euler" or recording.get("producer") != producer:
            raise GateError("Euler learner requires the locked Euler recording and its true producer")
    elif config["method"] in s.FLOW_METHODS:
        if (config != s.fit_config(config["method"], config["seed"], config["lr"], round_number)
                or recording.get("sampler") != "flow-sde" or recording.get("producer") != producer
                or config["method"] == s.PPO_DENSE and recording.get("progress_sha256") != s.PROGRESS_SHA256):
            raise GateError("Flow-SDE recording, reward mode or producer disagrees with the protocol")


def euler_replay_gate(evidence, inputs):
    config, recording = inputs["config"], inputs["recording"]
    counts = evidence.get("task_counts", {})
    n = evidence.get("checked_decisions")
    ratio, kl = (evidence.get(key) for key in ("ratio_max_error", "kl_max"))
    if (evidence.get("sha256") != p.manifest_sha256(evidence)
            or evidence.get("method") != config["method"]
            or any(evidence.get(key) != recording.get(key) for key in ("behavior_sha256", "recording_sha256", "producer"))
            or evidence.get("actions_and_commands_replayed") is not True
            or not integer(n, minimum=512) or set(counts) != set(map(str, p.TASKS))
            or any(not integer(value, minimum=1) for value in counts.values()) or sum(counts.values()) != n
            or not measured(ratio) or not 0 <= ratio <= 1e-3 or not measured(kl) or not 0 <= kl <= 1e-6):
        raise GateError("Stage 2 Euler compatibility or collecting-policy replay failed", replay=evidence)


def exact_budget(metrics, *, previous_seconds=0.):
    attempted, accepted = metrics.get("attempted_steps"), metrics.get("accepted_steps")
    seconds = metrics.get("gpu_seconds")
    if (not measured(seconds) or not 0 < seconds <= s.ROUND_SECONDS or not measured(previous_seconds)
            or not 0 <= previous_seconds <= s.ROUND_SECONDS or seconds + previous_seconds > 2 * s.ROUND_SECONDS
            or metrics.get("gpu") != "L4"):
        raise GateError("Stage 2 L4 budget exceeded or missing", gpu_seconds=seconds, previous_seconds=previous_seconds)
    if (not integer(attempted) or not integer(accepted) or (attempted, accepted) != (s.STEPS, s.STEPS)
            or metrics.get("rollout_draws") != s.STEPS * s.ROLLOUT_BATCH
            or metrics.get("demo_draws") != s.STEPS * s.DEMO_BATCH):
        raise GateError("Stage 2 requires exactly 200 accepted updates and full draws per round",
                        attempted_steps=attempted, accepted_steps=accepted, stop_reason=metrics.get("stop_reason"))
    if metrics.get("stop_reason") not in ("complete", "kl_target_reached"):
        raise GateError("Stage 2 round did not complete", stop_reason=metrics.get("stop_reason"))


def movement(values, *, zero=False):
    delta = values.get("ema_mean_abs_action_delta_vs_v1")
    raw = values.get("raw_mean_abs_action_delta_vs_v1")
    if values.get("decisions") != 64 or not measured(delta) or not measured(raw):
        raise GateError("Missing or nonfinite Stage 2 movement evidence", movement=values)
    if zero:
        if (delta != 0 or raw != 0 or values.get("zero_update_bit_identical") is not True
                or values.get("initial_weights_sha256") != values.get("deployed_weights_sha256")
                or not stage_evidence.is_digest(values.get("initial_weights_sha256"))):
            raise GateError("Stage 2 zero-step weights, actions or commands differ", movement=values)
    else:
        for name, v1 in (("raw", raw), ("ema", delta)):
            motion = values.get(name, {})
            parent = motion.get("parent_delta")
            if (not measured(parent) or parent < 0 or v1 < 0 or motion.get("v1_delta") != v1
                    or values.get("finite_commands") is not True):
                raise GateError("Invalid parent movement or executable commands", movement=values)
            if name == "ema" and (parent <= 0 or v1 <= 0):
                raise GateError("Stage 2 deployed EMA has zero movement", movement=values)


def ppo_reward_gate(config, metrics, recording):
    """Check reward lineage and held-out scoring inside the charged PPO worker."""
    dense = config["method"] == s.PPO_DENSE
    critic = metrics.get("critic", {})
    scores = ("mse", "mean_baseline_mse") if dense else ("brier", "prevalence_brier")
    folds = critic.get("episode_folds", [])
    if (critic.get("reward_mode") != config["reward_mode"]
            or critic.get("progress_sha256") != config["progress_sha256"]
            or critic.get("fold_sha256") != p.manifest_sha256(dict(episodes=folds))
            or any(not stage_evidence.is_digest(critic.get(key)) for key in
                   ("reward_sha256", "target_sha256", "raw_advantage_sha256", "advantage_sha256"))
            or any(not measured(row.get(key)) or not 0 <= row[key] <= (2.89 if dense else 1.)
                   for row in (critic, *critic.get("folds", [])) for key in scores)
            or [item["reset"] for item in folds] != [recording["resets"][name] for name in recording["shard_order"]]
            or any(not integer(item.get("decisions"), minimum=1) for item in folds)
            or any(row["held_out"] != sum(item["decisions"] for item in folds if item["fold"] == row["fold"])
                   for row in critic.get("folds", []))):
        raise GateError("PPO reward, scores or fold lineage disagree")
    if dense:
        seconds = critic.get("shaping_seconds")
        increments = critic.get("increments", [])
        if (metrics.get("worker_sources", {}).get("methods.progress") != s.PROGRESS_SHA256
                or not stage_evidence.is_digest(critic.get("phi_sha256"))
                or not measured(seconds) or not measured(metrics.get("gpu_seconds"))
                or not 0 < seconds <= metrics["gpu_seconds"]
                or sum(row["count"] for row in increments) != metrics["decisions"]
                or sum(row["terminal_count"] for row in increments) != s.EPISODES):
            raise GateError("Missing pinned or charged PPO-dense shaping evidence")


def admitted_round(receipt, expected, *, parent=None):
    if receipt.get("inputs") != expected or receipt.get("status") != "admitted":
        raise GateError("Stage 2 fit receipt is uncommitted, failed or has changed inputs")
    config, metrics = expected["config"], receipt["metrics"]
    try:
        stage2_worker_entries(metrics)
    except ValueError as exc:
        raise GateError(str(exc)) from exc
    if (not stage_evidence.is_digest(expected.get("source_sha256"))
            or metrics.get("worker_source_sha256") != expected["source_sha256"]):
        raise GateError("Stage 2 fit source differs from the approved worker source")
    behavior_identity(config, expected["behavior_sha256"], expected["actor_sha256"], expected["recording"], parent)
    if parent and expected["parent_sha256"] != parent["sha256"]:
        raise GateError("Stage 2 round-1 compute receipt changed")
    movement(metrics["movement"], zero=config["round"] == 0)
    initialization = metrics.get("initialization", {})
    check_initialization(initialization, config["method"])
    stage_evidence.require_demo_cache_admission(metrics)
    if (metrics["demo_pack_sha256"] != expected["demos"]["demo_pack_sha256"]
            or metrics["demo_episode_ids"] != expected["demos"]["demo_episode_ids"]
            or metrics["demo_cache_admission"] != expected["demos"]["demo_cache_admission"]
            or not stage_evidence.is_digest(receipt.get("checkpoint_sha256"))
            or not stage_evidence.is_digest(expected["gate_pack_sha256"])
            or not stage_evidence.is_digest(expected.get("gate_keys_sha256"))
            or initialization.get("gate_keys_sha256") != expected["gate_keys_sha256"]):
        raise GateError("Stage 2 checkpoint, demo or gate pack lineage disagrees")
    if expected["recording"]["episodes"] != s.EPISODES:
        raise GateError("Stage 2 requires all 800 complete training episodes")
    euler = config["method"] in s.EULER_METHODS
    if euler:
        euler_replay_gate(metrics["replay"], expected)
        if (initialization["initialized_components"] != metrics["replay"]["components"]
                or set(metrics["deployment_components"]) != set(initialization["initialized_components"])
                or any(not stage_evidence.is_digest(value) for value in metrics["deployment_components"].values())
                or (config["round"] == 2 and initialization["initialized_components"] != parent["metrics"]["deployment_components"])):
            raise GateError("Stage 2 Euler component, replay or gate-key lineage changed")
        if config["round"] and (metrics["movement"].get("frozen_base_tensors_identical") is not True
                or (config["method"] == "expo-ft" and any(
                    not integer(metrics["movement"].get(field), minimum=1)
                    for field in ("raw_changed_expert_tensors", "changed_expert_tensors")))):
            raise GateError("Stage 2 Euler frozen tensors or action expert movement failed")
        if config["round"] and config["method"] == "dsrl":
            audit = metrics.get("training_likelihood_replay", {})
            if any(not measured(audit.get(key)) or not 0 <= audit[key] <= maximum
                   for key, maximum in (("ratio_max_error", 1e-3), ("kl_max", 1e-6))):
                raise GateError("Stage 2 worker DSRL likelihood replay failed")
    else:
        check_replay_gate(metrics["replay"])
    if (not stage_evidence.is_digest(metrics.get("audit_decision_indices_sha256"))
            or metrics["decisions"] != expected["recording"]["decisions"]):
        raise GateError("Stage 2 round audit is missing decision lineage")
    if config["method"] in ("grpo", "dsrl") and (metrics["mixed_groups"] < 50 or metrics["mixed_tasks"] < 6):
        raise GateError("Grouped advantages require at least 50 mixed groups across six tasks", mixed_groups=metrics["mixed_groups"],
                        mixed_tasks=metrics["mixed_tasks"])
    if config["method"] in s.PPO_METHODS:
        ppo_reward_gate(config, metrics, expected["recording"])
        critic = metrics["critic"]
        assignment = defaultdict(set)
        for item in critic["episode_folds"]:
            assignment[item["task"], item["reset"]].add(item["fold"])
        group_counts = Counter((item["task"], item["reset"]) for item in critic["episode_folds"])
        fold_counts = Counter((task, fold) for (task, _), folds in assignment.items() for fold in folds)
        if (len(critic["episode_folds"]) != s.EPISODES or len(assignment) != s.EPISODES // 4
                or any(len(folds) != 1 for folds in assignment.values())
                or set(group_counts.values()) != {4}
                or fold_counts != {(task, fold): 4 for task in p.TASKS for fold in range(5)}
                or {f["fold"] for f in critic["folds"]} != set(range(5))
                or len(critic["folds"]) != 5 or critic["feature_passes"] != 1 or critic["solves"] != 5
                or critic["features"] != critic["predictions"] or critic["predictions"] != metrics["decisions"]
                or sum(f["held_out"] for f in critic["folds"]) != critic["predictions"]
                or any(f["held_out"] <= 0 or f["train"] + f["held_out"] != critic["predictions"]
                       or not stage_evidence.is_digest(f["head_sha256"]) for f in critic["folds"])
                or not integer(critic["dimensions"], minimum=1)
                or any(not stage_evidence.is_digest(critic[key]) for key in ("feature_sha256", "prediction_sha256"))
                or not measured(critic["raw_advantage_sd"]) or critic["raw_advantage_sd"] <= 0):
            raise GateError("PPO critic has incomplete or invalid held-out evidence", critic=critic)
    if not config["round"]:
        if (metrics.get("accepted_steps") != 0 or metrics.get("attempted_steps") != 0
                or metrics.get("gpu") != "L4" or not measured(metrics.get("gpu_seconds"))
                or not 0 < metrics["gpu_seconds"] <= s.ZERO_SECONDS
                or (euler and metrics["deployment_components"] != initialization["initialized_components"])
                or initialization["initialized_weights_sha256"] != metrics["movement"]["deployed_weights_sha256"]):
            raise GateError("Stage 2 zero-step export differs from the initialized actor or its compute budget")
        return
    previous_seconds = 0. if parent is None else parent["metrics"]["gpu_seconds"]
    exact_budget(metrics, previous_seconds=previous_seconds)
    if euler:
        euler_component_budget(metrics, config)
    if metrics["cumulative_gpu_seconds"] != previous_seconds + metrics["gpu_seconds"]:
        raise GateError("Stage 2 cumulative worker time disagrees with its linked round receipts")
    events = metrics["updates"]
    if (len(events) != s.STEPS or any(
            ev["step"] != i or ev.get("accepted") is not True or not measured(ev.get("kl"))
            or not 0 <= ev["kl"] <= s.SETTINGS["kl_ceiling"]
            or (i < s.STEPS and ev["kl"] >= s.SETTINGS["kl_target"])
            for i, ev in enumerate(events, 1))):
        raise GateError("Stage 2 candidate audit evidence disagrees with the admitted step count")
    if euler:
        components = set(config["components"])
        if any(set(event.get("component_seconds", {})) != components
               or set(event.get("component_grad_norm", {})) != components
               or event.get("accepted_steps") != event["step"]
               or any(not measured(value) or value < 0 for field in ("component_seconds", "component_grad_norm")
                      for value in event[field].values()) for event in events):
            raise GateError("Stage 2 Euler transaction journal is missing component evidence")
        if metrics["component_seconds"] != component_totals(events, components):
            raise GateError("Stage 2 Euler component timings disagree with the transaction journal")


def component_totals(events, components):
    # A rejected step can stop before any backward pass. Admission requires complete events above.
    return {name: fsum(event.get("component_seconds", {}).get(name, 0.) for event in events)
            for name in components}


def euler_component_budget(metrics, config):
    components = set(config["components"])
    unique, passes = (metrics.get(key) for key in ("unique_decisions", "effective_passes"))
    if (metrics.get("component_steps") != dict.fromkeys(components, s.STEPS)
            or set(metrics.get("component_seconds", {})) != components
            or any(not measured(value) or not 0 < value <= metrics["gpu_seconds"]
                   for value in metrics["component_seconds"].values())
            or not integer(metrics.get("unique_demo_frames"), minimum=1)
            or not integer(unique, minimum=1) or unique > min(metrics["decisions"], metrics["rollout_draws"])
            or passes != metrics["rollout_draws"] / metrics["decisions"]
            or (config["method"] == "dsrl" and (unique != s.STEPS * s.ROLLOUT_BATCH or not 0 < passes <= 1))):
        raise GateError("Stage 2 Euler component or one-pass budget disagrees with the accepted transactions")


def check_initialization(evidence, method):
    before, after = (evidence.get(key) for key in ("reference_weights_sha256", "initialized_weights_sha256"))
    if (evidence.get("method") != method or not stage_evidence.is_digest(before) or before != after
            or evidence.get("actions_bit_identical") is not True):
        raise GateError("Stage 2 method initialization changed the actor weights, actions or commands",
                        initialization=evidence)
    if method in s.EULER_METHODS:
        components = evidence.get("initialized_components", {})
        expected = {"base", "actor"} if method == "dsrl" else {"base", "actor", "twin_q", "target_q"}
        if (set(components) != expected or components != evidence.get("reference_components")
                or components["base"] != after or any(not stage_evidence.is_digest(value) for value in components.values())):
            raise GateError("Stage 2 Euler initialization changed auxiliary tensors", initialization=evidence)


def zero_parity(summary, reference, candidate):
    n = summary.get("planned_starts")
    pair = summary["paired"].get(f"{reference} vs {candidate}")
    labels = (reference, candidate)
    if pair is None:
        labels = (candidate, reference)
        pair = summary["paired"].get(f"{candidate} vs {reference}", {})
    table = pair.get("table", {})
    both, a, b, neither = (table.get(key) for key in ("both_succeed", "only_a", "only_b", "both_fail"))
    counts = [summary["arms"][arm] for arm in labels]
    if (not integer(n, minimum=1) or not integer(summary.get("valid_starts"))
            or summary["valid_starts"] != n or not integer(summary.get("voided_starts"))
            or summary["voided_starts"] != 0 or not integer(pair.get("complete_pairs"))
            or pair["complete_pairs"] != n or not integer(pair.get("incomplete_pairs"))
            or pair["incomplete_pairs"] != 0
            or any(not integer(item.get("successes")) or not integer(item.get("episodes"))
                   or item["episodes"] != n for item in counts)
            or not all(integer(cell) for cell in (both, a, b, neither))
            or both + a + b + neither != n or counts[0]["successes"] != both + a
            or counts[1]["successes"] != both + b or counts[0]["successes"] != counts[1]["successes"]):
        raise GateError(f"Stage 2 A8 parity failed for {candidate}", comparison=pair, counts=counts)
    return dict(passed=True, successes=both + a, discordant_starts=a + b, complete_pairs=n, table=table)


def complete_practice(summary, expected_count):
    if (summary.get("planned_starts") != expected_count or summary.get("valid_starts") != expected_count
            or summary.get("voided_starts") != 0 or any(
                not integer(item["episodes"]) or item["episodes"] != expected_count
                or not integer(item["successes"]) or item["successes"] > expected_count
                for item in summary["arms"].values())):
        raise GateError("Stage 2 practice needs all locked starts and complete pairs")


def collapse(summary, arm):
    counts = summary["arms"]
    n = summary["planned_starts"]
    complete_practice(summary, n)
    ref, wins = counts["v1"]["successes"], counts[arm]["successes"]
    if 10 * (ref - wins) > n:
        raise GateError(f"Stage 2 practice collapse gate failed for {s.display_arm(arm)}",
                        v1_successes=ref, successes=wins, starts=n)
    return dict(passed=True, successes=wins, v1_successes=ref, starts=n)


def repeated_baseline(waves, summaries, expected=200):
    first, second = waves
    if first.keys() != second.keys() or len(first) != expected or any(
            type(value) is not bool for wave in waves for value in wave.values()):
        raise GateError("Stage 2 pilot v1 repetition is incomplete")
    table = dict(both_succeed=0, only_a=0, only_b=0, both_fail=0)
    cells = {(True, True): "both_succeed", (True, False): "only_a",
             (False, True): "only_b", (False, False): "both_fail"}
    for key in first:
        table[cells[first[key], second[key]]] += 1
    totals = [sum(wave.values()) for wave in waves]
    if totals != [summary["arms"]["v1"]["successes"] for summary in summaries] or totals[0] != totals[1]:
        raise GateError("Stage 2 repeated v1 totals disagree across pilot waves. Review before freezing rates.",
                        successes=totals, table=table)
    return dict(starts=expected, successes=totals, discordant_starts=table["only_a"] + table["only_b"], table=table)


def independent_winners(trials):
    expected = {(method, lr) for method, rates in s.METHOD_RATES.items() for lr in rates}
    if (len(trials) != len(expected) or {(row["method"], row["lr"]) for row in trials} != expected
            or any(row["starts"] != 200 or row.get("passed") is not True
                   or not integer(row["successes"]) or row["successes"] > 200 for row in trials)):
        raise GateError(f"Stage 2 selection requires all {len(expected)} qualifying locked pilot trials")
    return {method: min((row for row in trials if row["method"] == method),
                        key=lambda row: (-row["successes"], row["lr"]))["lr"] for method in s.METHODS}


def select_learning_rates(trials):
    rates = independent_winners(trials)
    rates[s.PPO_DENSE] = rates["ppo"]  # A9 reward ablation at sparse PPO's rate
    return rates


def ppo_rate_evidence(selection):
    """Keep the estimand and any different dense pilot choice visible in the final report."""
    winners = selection["independent_winners"]
    rate = winners["ppo"]
    if (selection["ppo_rate_source"] != "ppo" or rate not in s.RATES or winners[s.PPO_DENSE] not in s.RATES
            or any(selection["learning_rates"][name] != rate for name in s.PPO_METHODS)):
        raise GateError("Both PPO arms require sparse PPO's selected rate")
    return dict(rate_source="ppo", common_lr=rate, dense_pilot_lr=winners[s.PPO_DENSE],
                dense_preferred_another_rate=winners[s.PPO_DENSE] != rate)


def dense_practice(summary, arm):
    ref, good, bad = (summary["arms"][key]["successes"] for key in ("v1", arm, arm + ":bad"))
    n = summary["planned_starts"]
    return dict(collapse=10 * (ref - good) <= n, good_beats_bad=good > bad,
                v1_successes=ref, good_successes=good, bad_successes=bad, starts=n)


def final_admission(arms, practices):
    by_arm = {arm["arm"]: arm for arm in arms}
    if len(by_arm) != len(arms) or set(by_arm) != set(s.FINAL_ARMS) or by_arm["v1"]["sha256"] != p.V1_SHA256:
        raise GateError(f"Stage 2 final requires v1 and all {len(s.FINAL_ARMS) - 1} seeded arms, including all Stage 1 anchors")
    if set(practices or {}) != set(s.SEEDS):
        raise GateError("Stage 2 final requires every analysis practice receipt")
    for seed, summary in practices.items():
        complete_practice(summary, 100)
        scoped = {key: by_arm[key] for key in ("v1", *(f"{method}:{seed}" for method in s.SEEDED_METHODS))}
        if {item["arm"]: item for item in summary["checkpoints"]} != scoped:
            raise GateError("Stage 2 final practice must match the exact admitted checkpoints", seed=seed)
        for label, arm in scoped.items():
            if label == "v1":
                continue
            if not stage_evidence.is_digest(arm["sha256"]) or not stage_evidence.is_digest(arm["training_sha256"]):
                raise GateError("Stage 2 final arm is missing checkpoint or training evidence", arm=label)
            method = label.partition(":")[0]
            if method in s.EULER_METHODS:
                hashes = arm.get("bundle_components", {})
                components = {"base", "actor"} if method == "dsrl" else {"base", "actor", "twin_q", "target_q"}
                if (arm.get("method") != method or set(hashes) != components
                        or any(not stage_evidence.is_digest(value) for value in hashes.values())):
                    raise GateError("Stage 2 final Euler arm is missing deployment component evidence", arm=label)
            if label.partition(":")[0] in s.ANCHORS and (
                    not arm.get("stage1") or any(not stage_evidence.is_digest(arm["stage1"].get(key)) for key in (
                        "selection_sha256", "pool_sha256", "demo_pack_sha256", "practice_sha256", "gate_sha256"))):
                raise GateError("Stage 2 final anchor is missing Stage 1 admission", arm=label)
            if label.startswith(s.DENSE + ":") and (
                    arm.get("display_label") != s.DENSE_LABEL
                    or not stage_evidence.is_digest(arm.get("stage1_practice_sha256"))
                    or arm.get("practice_gates", {}).get("collapse") is not True
                    or arm.get("action_gate", {}).get("zero_update_bit_identical") is not True):
                raise GateError(f"{s.display_arm(label)} lacks verified descriptive practice evidence", arm=label)
            collapse(summary, label)
