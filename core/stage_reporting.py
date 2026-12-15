"""Project Stage 1 evidence and buffered fit observations into W&B metrics."""
from collections import Counter, defaultdict
import json

import numpy as np

from core import protocols, stage_wandb as wb
from methods import progress


def fit_payload(args, variant, locks, metadata, compute, telemetry):
    run = wb.identity(args.mode, variant, args.seed, args.lr)
    provenance = wb.config(args, lock_sha256s=protocols.stage_lock_file_digests(locks), **{
        key: metadata.get(key) for key in ("pool_sha256", "demo_pack_sha256", "pool_lock_sha256",
                                           "practice_lock_sha256", "gate_recording_sha256", "demo_set_id",
                                           "selection_sha256")})
    if args.mode == "recap-time-potential":
        provenance["method_label"] = protocols.TIME_ONLY_CONTROL_LABEL
    gates = metadata.get("gates", {})
    summary = {"fit/completed_steps": metadata.get("completed_steps"),
               "compute/completed_gpu_seconds": compute["gpu_seconds"],
               "compute/modal_cost": compute["modal_cost"],
               "compute/gpu_seconds_cap": metadata["config"]["gpu_seconds_cap"],
               "gates/qualifying": metadata["qualifying"],
               **{f"gates/{key}": value for key, value in gates.items()}}
    if "mean_abs_action_delta_vs_v1" in gates:
        summary["fit/does_it_move"] = gates["mean_abs_action_delta_vs_v1"]
    if "mean_abs_good_bad_action_delta" in gates:
        summary["recap/label_flip"] = gates["mean_abs_good_bad_action_delta"]
    recap = telemetry.get("recap") or metadata.get("recap") or {}
    critic = recap.get("critic", {})
    for key in ("oof_auc", "oof_brier", "baseline_oof_auc", "baseline_oof_brier"):
        if key in critic:
            summary[f"critic/{key}"] = critic[key]
    for task, threshold in recap.get("labels", {}).get("thresholds", {}).items():
        summary[f"recap/task_{task}/threshold"] = threshold
    for source, name in (("phi", "phi"), ("phi_time_potential", "phi_p")):
        for metric, histogram in critic.get(source, {}).items():
            if isinstance(histogram, dict) and "edges" in histogram:
                summary[f"recap/{name}/{metric}"] = wb.histogram(histogram["counts"], histogram["edges"])
    return run, provenance, [*telemetry.get("events", ()), summary]


def pool_payload(args, locks, lock, episodes, receipt):
    seed = lock.get("seed", protocols.STAGE_SEEDS[0])
    run = wb.identity("collection", "practice" if args.practice else args.sampler, seed)
    provenance = wb.config(args, lock_sha256s=protocols.stage_lock_file_digests(locks),
                           pool_sha256=None if args.practice else receipt["sha256"],
                           collection_sha256=receipt["sha256"], collection_lock_sha256=lock["sha256"])
    lengths, replicas, phi = defaultdict(list), defaultdict(Counter), defaultdict(lambda: defaultdict(list))
    for episode, job in zip(episodes, lock["jobs"], strict=True):
        lengths[episode.task].append(episode.steps)
        if args.practice:
            continue
        replicas[episode.task][job["replica_id"]] += 1
        with np.load(episode.shard, allow_pickle=False) as shard:
            trace = progress.from_recording(shard)
        outcome = "success" if episode.success else "failure"
        for index, value in enumerate(trace):
            phi[episode.task, outcome][index].append(value)
    event = {}
    for task, data in receipt["per_task"].items():
        if not data["episodes"]:
            continue
        prefix = f"pool/task_{task}"
        event[f"{prefix}/success_rate"] = data["successes"] / data["episodes"]
        counts, bins = np.histogram(lengths[int(task)], bins=min(64, max(lengths[int(task)])))
        event[f"{prefix}/episode_length"] = wb.histogram(counts.tolist(), bins.tolist())
        for replica, count in sorted(replicas[int(task)].items()):
            event[f"{prefix}/replica_{replica}_count"] = count
    for (task, outcome), by_step in sorted(phi.items()):
        prefix = f"pool/task_{task}/phi/{outcome}"
        rows = [[index, float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0., len(values)]
                for index, values in sorted(by_step.items())]
        index, mean, sd, _ = zip(*rows)
        event[f"{prefix}/points"] = wb.table(["decision", "mean", "sd", "episodes"], rows)
        event[prefix] = {"media": "line_series", "xs": [list(index)] * 3,
                         "ys": [list(mean), [m - s for m, s in zip(mean, sd)], [m + s for m, s in zip(mean, sd)]],
                         "keys": ["mean", "mean - sd", "mean + sd"], "xname": "decision",
                         "title": f"Task {task} Φ ({outcome})"}
    for index, row in enumerate(receipt.get("top_phi_failures", ()), 1):
        event[f"pool/top_phi_failure/{index}"] = wb.video(
            args.out / row["video"], f"Task {row['task_id']} start {row['start']} replica {row['replica_id']} "
            f"peak Φ {row['peak_phi']:.3f} at decision {row['decision']}")
    return run, provenance, [event]


def practice_payload(args, locks, summary, seed, *, variant, gate_flags, selection_gate=None):
    trials = [arm["training"] for arm in summary["checkpoints"] if "training" in arm]
    lineage = {key: sorted({trial[key] for trial in trials if trial.get(key)})
               for key in ("pool_sha256", "demo_pack_sha256", "pool_lock_sha256")}
    lineage = {key: (values[0] if len(values) == 1 else values or None) for key, values in lineage.items()}
    provenance = wb.config(args, lock_sha256s=protocols.stage_lock_file_digests(locks), **lineage)
    columns = ["arm", "task_id", "successes", "episodes", "rate"]
    totals = [[arm, stats["successes"], stats["episodes"], stats["rate"]] for arm, stats in summary["arms"].items()]
    rows = [[arm, int(task), stats["successes"], stats["episodes"], stats["successes"] / stats["episodes"]]
            for task, data in sorted(summary.get("per_task", {}).items(), key=lambda item: int(item[0]))
            for arm, stats in data.items() if arm != "task_text"]
    event = {"practice/success_by_arm": wb.table(["arm", "successes", "episodes", "rate"], totals),
             "practice/success_by_task": wb.table(columns, rows)}
    action_gates = [[arm["spec"], gates.get("passed"), gates.get("zero_update_bit_identical"),
                     gates.get("label_flip_passed")] for arm in summary["checkpoints"]
                    if (gates := arm.get("training", {}).get("gates"))]
    if action_gates:
        event["practice/action_gates"] = wb.table(["arm", "passed", "zero_update", "label_flip"], action_gates)
    if gate_flags:
        event["practice/rollout_gates"] = wb.table(["arm", "gate", "passed"], [
            [arm, gate, passed] for arm, flags in gate_flags.items() for gate, passed in flags.items()
            if type(passed) is bool])
        discordance = [[arm, flags["zero_step_discordant_starts"]] for arm, flags in gate_flags.items()
                       if "zero_step_discordant_starts" in flags]
        if discordance:
            event["practice/zero_step_discordant_starts"] = wb.table(["arm", "discordant_starts"], discordance)
    for key in ("analysis_seed_gate", "pool_sampler_parity"):
        if key in summary:
            event[f"practice/{key}/passed"] = summary[key]["passed"]
    if "pool_sampler_parity" in summary:
        event["practice/parity_difference"] = summary["pool_sampler_parity"]["euler_minus_flow_sde"]
    if selection_gate is not None:
        event.update({f"practice/pilot_selection/{key}": value for key, value in selection_gate.items()})
    return wb.identity("evaluation", variant, seed), provenance, [event]


def final_payload(args, final, selection, report, arms, seed, seed_cis):
    from core import stage_evidence
    from core.policies import tiny_spec_parts

    suffix = f":{seed}"
    # Final admission requires a common recorded pool per seed.
    arm = arms[f"rft{suffix}"]
    _, path, _ = tiny_spec_parts(arm["spec"])
    receipt, digest = stage_evidence.read_training(path, arm["sha256"])
    if digest != arm["training_receipt_sha256"]:
        raise ValueError("Final W&B provenance disagrees with the admitted training receipt")
    provenance = wb.config(args, lock_sha256s=selection["lock_file_sha256"],
                           pool_sha256=receipt["pool_sha256"], pool_lock_sha256=receipt["pool_lock_sha256"],
                           demo_pack_sha256=selection["demo_pack_sha256"], selection_sha256=selection["sha256"],
                           run_id=report["run_id"], learning_rates=selection["learning_rates"])
    event = {}
    for arm, stats in report["descriptive"].items():
        if arm == "v1" or arm.endswith(suffix):
            event.update({f"final/arm/{arm.partition(':')[0]}/{metric}": value for metric, value in stats.items()})
    for family in ("main", "descriptive"):
        rows = []
        columns = ["method", "comparator", "seed", "d_s", "within_seed_ci_low", "within_seed_ci_high",
                   "mean_difference", "seed_t_low", "seed_t_high", "seed_start_low", "seed_start_high"]
        if family == "main":
            columns += ["mcnemar_exact_p", "p_holm", "verdict"]
        for comparison in report["comparisons"]:
            if comparison["family"] != family:
                continue
            method, comparator = comparison["method"], comparison["comparator"]
            paired = comparison["per_seed"][str(seed)]
            label = protocols.TIME_ONLY_CONTROL_LABEL if method == "recap-time-potential" else method
            row = [label, comparator, seed, paired["d_s"], *seed_cis[method, comparator],
                   comparison["estimate"], *comparison["conditional_seed_t_ci95"],
                   *comparison["seeds_and_starts_bootstrap_ci95"]]
            if family == "main":
                row += [paired["mcnemar_exact_p"], comparison["p_holm"], comparison["verdict"]]
            rows.append(row)
        if rows:
            event[f"final/paired/{family}"] = wb.table(columns, rows)
    if report["exclusions"]:
        event["final/exclusions"] = wb.table(["variant", "status", "seed", "lr", "gate", "values", "receipt"], [
            [variant, data["status"], failure["seed"], failure["lr"], failure["gate"],
             json.dumps(failure["values"], sort_keys=True), failure["receipt"]]
            for variant, data in report["exclusions"].items() for failure in data["failures"]])
    manifest = final / report["video_audit"]["selection"]
    for row in json.loads(manifest.read_bytes())["episodes"]:
        if row["seed"] == seed:
            event[f"final/audit/{row['method']}/{row['video']}"] = wb.video(
                manifest.parent / row["video"], f"{row['arm']} task {row['task_id']} start {row['start']}")
    return wb.identity("analysis", "final", seed), provenance, [event]
