"""Stage 1 analysis from PLAN §1.6 and A2. Effects and bounds are success-rate differences."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
from scipy.stats import t as student_t

from core import protocols, stage_audit, stage_evidence, stage_exclusions, stage_wandb
from core.envs import bench
from core.rollout import FIRST_FRAME_FIELD, SETTLED_FIELDS, atomic_bytes
from infra.spend import DEFAULT_CAP, stage_step


FAMILY = (("sft-continue", "v1"), ("rft", "v1"), ("recap", "v1"), ("recap", "rft"), ("sft-continue", "rft"))
ANALYSIS_SEEDS = protocols.ANALYSIS_SEEDS
BOOTSTRAP_SEED = 2026121004
BOOTSTRAP_REPLICATES = 10_000
ALPHA = .05


def paired_seed_statistics(differences, *, test=True):
    n = len(differences)
    estimate, tau = mean(differences), stdev(differences)
    se, df = tau / math.sqrt(n), n - 1
    half_width = float(student_t.ppf(1 - ALPHA / 2, df)) * se
    stats = dict(estimate=estimate, tau_hat=tau, df=df,
                 conditional_seed_t_ci95=[estimate - half_width, estimate + half_width])
    if not test:
        return stats
    if se:
        t = estimate / se
        p = float(2 * student_t.sf(abs(t), df))
    else:
        # Use the limiting result with zero variance. Mark infinite t explicitly in valid JSON.
        t = "inf" if estimate > 0 else "-inf" if estimate < 0 else 0.
        p = 0. if estimate else 1.
    return dict(stats, t=t, p=p)


def holm(p_values):
    adjusted = [None] * len(p_values)
    highest = 0.
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        highest = min(1., max(highest, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = highest
    return adjusted


def paired_outcomes(rows, expected_starts, arms):
    grouped = defaultdict(dict)
    for row in rows:
        start, arm = (row["task_id"], row["start"]), row["arm"]
        if start not in expected_starts or arm not in arms or arm in grouped[start]:
            raise ValueError("Unexpected or duplicate final start/arm result")
        if type(row["success"]) is not bool:
            raise ValueError("Expected boolean episode success")
        grouped[start][arm] = row
    if grouped.keys() != expected_starts or any(members.keys() != arms for members in grouped.values()):
        raise ValueError("Incomplete final evaluation")

    by_task = defaultdict(list)
    valid_rows = []
    voided = 0
    for (task, reset), members in sorted(grouped.items()):
        signatures = {tuple(row[field] for field in (*SETTLED_FIELDS, FIRST_FRAME_FIELD)) for row in members.values()}
        if any(not all(signature) for signature in signatures):
            raise ValueError("Missing final evaluation hash")
        if len(signatures) != 1 or any(row["voided"] for row in members.values()):
            voided += 1
        else:
            valid_rows.extend(members.values())
            by_task[task].append({arm: row["success"] for arm, row in members.items()})
    if by_task.keys() != {task for task, _ in expected_starts}:
        raise ValueError("No valid starts remain for at least one task")
    return by_task, voided, valid_rows


def descriptive_statistics(rows):
    """Summarize executed policy steps and the A2 success outcomes for each arm."""
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    stats = {}
    for arm, episodes in sorted(by_arm.items()):
        n = len(episodes)
        raw = sum(row["success"] for row in episodes)
        strict = sum(row["strict_success"] for row in episodes) if all("strict_success" in row for row in episodes) else None
        lengths = [row["episode_length"] for row in episodes if "episode_length" in row]
        total_steps = sum(lengths)
        complete_lengths = len(lengths) == n
        q1, median, q3 = np.quantile(lengths, [.25, .5, .75]).tolist() if complete_lengths else (None,) * 3
        magnitude = flips = persistent = drop = flag = None
        if complete_lengths and all("mean_abs_action" in row for row in episodes):
            magnitude = sum(row["mean_abs_action"] * row["episode_length"] for row in episodes) / total_steps
        if complete_lengths and total_steps > n and all("gripper_flips" in row for row in episodes):
            flips = sum(row["gripper_flips"] for row in episodes) / (total_steps - n)
        if all("persistent_success" in row for row in episodes):
            persistent = sum(row["persistent_success"] for row in episodes)
            drop = (raw - persistent) / n
            flag = 100 * (raw - persistent) > 3 * n
        stats[arm] = dict(episodes=n, episode_length_median=median, episode_length_q1=q1, episode_length_q3=q3,
                          episode_length_iqr=q3 - q1 if median is not None else None,
                          mean_abs_action=magnitude, gripper_flip_rate=flips, raw_success_rate=raw / n,
                          persistent_success_rate=persistent / n if persistent is not None else None,
                          strict_success_rate=strict / n if strict is not None else None,
                          raw_minus_persistent=drop, a2_flag=flag)
        method = episodes[0].get("method", arm.partition(":")[0])
        if method == "recap-time-potential":
            stats[arm]["label"] = protocols.TIME_ONLY_CONTROL_LABEL
    return stats


def bootstrap_ci(effects, replicates):
    """Resample a seed vector and one common start vector per task for each draw."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_seeds = effects[0].shape[0]
    draws = np.empty(replicates)
    for offset in range(0, replicates, 256):
        batch = draws[offset:offset + 256]
        seed_idx = rng.integers(n_seeds, size=(len(batch), n_seeds, 1))
        batch.fill(0.)
        for task in effects:
            n_starts = task.shape[1]
            start_idx = rng.integers(n_starts, size=(len(batch), 1, n_starts))
            batch += task[seed_idx, start_idx].mean(axis=(1, 2)) / len(effects)
    return np.quantile(draws, [ALPHA / 2, 1 - ALPHA / 2]).tolist()


def contrast_effects(by_task, method, comparator, seeds):
    return {task: np.array([
            [int(start[f"{method}:{seed}"]) - int(start["v1" if comparator == "v1" else f"{comparator}:{seed}"])
             for start in outcomes] for seed in seeds
        ], dtype=np.int8) for task, outcomes in sorted(by_task.items())}


def contrast(by_task, method, comparator, seeds, replicates, *, test=True):
    effects = contrast_effects(by_task, method, comparator, seeds)
    per_seed = {}
    for index, seed in enumerate(seeds):
        task_means = {str(task): float(values[index].mean()) for task, values in effects.items()}
        only_method = sum(int(np.count_nonzero(values[index] == 1)) for values in effects.values())
        only_comparator = sum(int(np.count_nonzero(values[index] == -1)) for values in effects.values())
        entry = dict(d_s=mean(task_means.values()), per_task=task_means,
                     only_method=only_method, only_comparator=only_comparator)
        if test:
            entry["mcnemar_exact_p"] = bench.mcnemar(only_method, only_comparator)
        per_seed[str(seed)] = entry
    stats = paired_seed_statistics([entry["d_s"] for entry in per_seed.values()], test=test)
    return dict(method=method, comparator=comparator, per_seed=per_seed,
                per_task={str(task): float(values.mean()) for task, values in effects.items()},
                seeds_and_starts_bootstrap_ci95=bootstrap_ci(list(effects.values()), replicates), **stats)


def analyze(rows, expected_starts, *, seeds=ANALYSIS_SEEDS, replicates=BOOTSTRAP_REPLICATES, learning_rates=None,
            failures=()):
    if learning_rates is None:
        learning_rates = dict.fromkeys(protocols.STAGE_METHODS, protocols.STAGE_LRS[0])
    excluded = stage_exclusions.excluded_variants(failures)
    available = (set(learning_rates) - excluded) | {"v1"}
    arms = protocols.stage_final_arm_ids(learning_rates, seeds, excluded=excluded)
    outcomes, voided, valid_rows = paired_outcomes(rows, expected_starts, arms)
    comparisons = [contrast(outcomes, method, comparator, seeds, replicates) for method, comparator in FAMILY
                   if method in available and comparator in available]
    for comparison, adjusted in zip(comparisons, holm([item["p"] for item in comparisons]), strict=True):
        comparison.update(family="main", p_holm=adjusted, equivalence_claimed=False,
                          verdict=("inconclusive" if adjusted >= ALPHA else
                                   "win" if comparison["estimate"] > 0 else "loss"))
    comparisons.extend(dict(contrast(outcomes, method, comparator, seeds, replicates, test=False),
                            family="descriptive")
                       for method in protocols.RECAP_VARIANTS[1:] if method in available
                       for comparator in ("v1", "rft"))
    exclusions = {mode: dict(status="failed gate", failures=[item for item in failures if item["variant"] == mode])
                  for mode in sorted(excluded)}
    return dict(seeds=list(seeds), alpha=ALPHA, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=replicates,
                exclusions=exclusions, failed_gate_trials=list(failures),
                valid_starts_per_task={str(task): len(starts) for task, starts in outcomes.items()},
                voided_starts=voided, comparisons=comparisons, descriptive=descriptive_statistics(valid_rows))


def final_logging_payload(args, final, selection, report, arms, rows, expected, seed, results_digest):
    from core.stage_reporting import final_payload

    summary = json.loads((final / "summary.json").read_bytes())
    if (summary["run_id"] != report["run_id"] or summary["lock_sha256"] != report["lock_sha256"]
            or summary["checkpoints"] != list(arms.values())
            or sha256((final / "results.jsonl").read_bytes()).hexdigest() != results_digest):
        raise ValueError("W&B requires the completed Stage 1 final evaluation")
    outcomes, _, _ = paired_outcomes(rows, expected, arms.keys())
    pairs = [(item["method"], item["comparator"]) for item in report["comparisons"]]
    seed_cis = {(method, comparator): bootstrap_ci(
        list(contrast_effects(outcomes, method, comparator, (seed,)).values()), report["bootstrap_replicates"])
        for method, comparator in pairs}
    run, provenance, events = final_payload(args, final, selection, report, arms, seed, seed_cis)
    run_id = sha256(f"{results_digest}:{seed}".encode()).hexdigest()[:32]
    return dict(run, id=run_id, resume="allow"), provenance, events


@stage_step("analysis")
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--practice", action="store_true", help="report A2 descriptives for Stage 1 practice rows")
    stage_wandb.add_args(parser)
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    from core.stage2_layout import check_destination

    check_destination(args.out)
    args._stage_cli_argv = argv
    if args.practice:
        rows = [json.loads(line) for line in args.results.read_bytes().splitlines()]
        if (not rows or {row["protocol"] for row in rows} != {"stage1-practice-v1"}
                or len({row["lock_sha256"] for row in rows}) != 1):
            raise ValueError("Practice analysis requires one Stage 1 practice evaluation")
        result = dict(protocol=rows[0]["protocol"], lock_sha256=rows[0]["lock_sha256"],
                      descriptive=descriptive_statistics(row for row in rows if not row["voided"]))
        atomic_bytes(args.out, protocols.manifest_bytes(result))
        print(f"Wrote {args.out}")
        return result
    final = protocols.STAGE_FINAL_OUT
    selection = protocols.read_frozen_stage_selection()
    failures = stage_exclusions.read()
    lock_data = (final / "lock.json").read_bytes()
    lock = json.loads(lock_data)
    audit_starts = protocols.stage_audit_starts(lock)
    if (lock["protocol"] != "stage1-final-v1" or not audit_starts
            or protocols.manifest_sha256(lock) != lock["sha256"]):
        raise ValueError("Analysis requires the verified Stage 1 final lock")
    if sha256(lock_data).hexdigest() != selection["lock_file_sha256"].get("final.json"):
        raise ValueError("Final lock disagrees with the frozen Stage 1 selection")
    arms_data = (final / "arms.json").read_bytes()
    run = json.loads((final / "run-id.json").read_bytes())
    if run.get("progress_sha256") != stage_evidence.version_sha256():
        raise ValueError("Stage 1 final run-id marker has a different or missing progress implementation")
    if (not isinstance(run.get("worker"), dict)
            or run != stage_evidence.final_run_marker(lock, sha256(arms_data).hexdigest(),
                                                       selection["sha256"], run["worker"],
                                                       audit_count=run.get("audit_count"),
                                                       audit_seed=run.get("audit_seed"),
                                                       exclusions_sha256=stage_exclusions.digest(failures))):
        raise ValueError("Final lock or admitted arms disagree with the Stage 1 run-id marker")
    admitted = json.loads(arms_data)
    arms = {arm["arm"]: arm for arm in admitted}
    expected_arms = protocols.stage_final_arm_ids(selection["learning_rates"],
                                                  excluded=stage_exclusions.excluded_variants(failures))
    if (len(arms) != len(admitted) or arms.keys() != expected_arms or arms["v1"]["sha256"] != protocols.V1_SHA256
            or any(not stage_evidence.is_digest(arm.get("sha256")) for arm in arms.values())):
        raise ValueError("Invalid admitted arm mapping for Stage 1 analysis")
    expected = {(job["task_id"], job["init"][1]): job for job in lock["jobs"]}
    results_data = args.results.read_bytes()
    rows = [json.loads(line) for line in results_data.splitlines()]
    for row in rows:
        job = expected.get((row["task_id"], row["start"]))
        if (job is None or row.get("run_id") != run["run_id"] or row.get("modal_worker") != run["worker"]
                or row["lock_sha256"] != lock["sha256"] or row["protocol"] != lock["protocol"]
                or row["init"] != job["init"] or row["noise_seed"] != job["noise_seed"]):
            raise ValueError("Evaluation results disagree with the final lock or run-id marker")
        arm = arms.get(row["arm"])
        if (arm is None or row.get("checkpoint_sha256") != arm["sha256"]
                or row.get("policy_spec") != arm["spec"]):
            raise ValueError(f"Final result disagrees with the admitted checkpoint for {row['arm']}")
        if type(row.get("strict_success")) is not bool or (row["strict_success"] and row.get("persistent_success") is not True):
            raise ValueError(f"Final result has invalid strict-success evidence for {row['arm']}")
    result = analyze(rows, expected.keys(), learning_rates=selection["learning_rates"], failures=failures)
    results_digest = sha256(results_data).hexdigest()
    result.update(protocol=lock["protocol"], lock_sha256=lock["sha256"], run_id=run["run_id"],
                  video_audit=stage_audit.audit_report(final, rows, audit_starts, run["run_id"],
                                                        results_digest,
                                                        run["audit_count"], run["audit_seed"]))
    atomic_bytes(args.out, protocols.manifest_bytes(result))
    if args.wandb != "disabled":
        for seed in ANALYSIS_SEEDS:
            stage_wandb.publish(args, final, lambda: final_logging_payload(
                args, final, selection, result, arms, rows, expected.keys(), seed, results_digest),
                publication=stage_wandb.analysis_publication(final, results_digest, seed), required=True)
        missing = stage_wandb.missing_analysis_publications(final, results_digest)
        if missing:
            raise RuntimeError(f"Missing Stage 1 analysis publication receipts for seeds {missing}")
    print(f"Wrote {args.out}")
    return result


if __name__ == "__main__":
    main()
