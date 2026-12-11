"""Evaluate one or more policy checkpoints on the same LIBERO benchmark jobs."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
from statistics import mean, variance
import sys

from core.common import sync_directory, wandb_options
from core.envs import bench
from core.policies import RECAP_SPECS, add_sde_args, checkpoint_digest, sde_settings, tiny_policy_spec, tiny_spec_parts
from infra.spend import DEFAULT_CAP, DEFAULT_MAX_CONTAINERS, record_failure, stage_step
from core import protocols, stage_audit, stage_evidence, stage_exclusions, stage_layout, stage_wandb
from core.protocols import SUITE, TASKS, evaluation_jobs, fresh_test_lock, recap_dev_jobs, write_manifest
from core.rollout import (FIRST_FRAME_FIELD, SETTLED_FIELDS, Results, add_rollout_worker_args, atomic_bytes,
                          collect_evaluation_local, job_args, job_key, make_jobs, pending_evaluation, same_shard)


def summarize(rows, specs, *, verify_pairing=False):
    by_replicate = defaultdict(list)
    for row in rows:
        by_replicate[row.get("replicate", 0)].append(row)
    summary = summarize_episodes(rows, specs, verify_pairing=verify_pairing,
                                 seed_replicates=set(by_replicate) or {0})
    summary["per_replicate"] = {
        str(rep): dict(noise_seed=data[0]["noise_seed"],
                       **summarize_episodes(data, specs, verify_pairing=verify_pairing))
        for rep, data in sorted(by_replicate.items())
    }
    return summary


def seed_averaged_pair(left, right, replicates):
    starts = defaultdict(dict)
    for key in sorted(left.keys() | right.keys()):
        # Pair episodes by noise seed, then group those pairs by the fixed start.
        start = (*key[:-2], key[-1])
        effects = starts[start]
        if key in left and key in right:
            effects[left[key].get("replicate", 0)] = int(left[key]["success"]) - int(right[key]["success"])
    by_task = defaultdict(list)
    for start, effects in starts.items():
        if effects.keys() == replicates:
            by_task[start[:2]].append(mean(effects.values()))
    n = sum(map(len, by_task.values()))
    delta = math.fsum(map(sum, by_task.values())) / n if n else None
    ci = None
    if by_task and all(len(effects) > 1 for effects in by_task.values()):
        # The start means are clusters. Center them within each fixed task stratum.
        se = math.sqrt(math.fsum(len(effects) * variance(effects) for effects in by_task.values())) / n
        ci = [max(-1., delta - 1.96 * se), min(1., delta + 1.96 * se)]
    return dict(complete_starts=n, incomplete_starts=len(starts) - n,
                rate_difference_a_minus_b=delta, cluster_robust95=ci)


def summarize_episodes(rows, specs, *, verify_pairing, seed_replicates=None, test_pairs=True):
    independent = seed_replicates is None or len(seed_replicates) == 1
    arms, per_task, paired = {}, {}, {}
    episodes = {spec: {} for spec in specs}
    jobs = {}
    for row in rows:
        spec = row["policy_spec"]
        key = job_key(spec, dict(row, sde=None))[1:]
        episodes[spec][key] = row
        jobs.setdefault(key, []).append(row)
    colocated = checked = 0
    mismatches = []
    for key, members in jobs.items():
        complete = len(members) == len(specs)
        shared = same_shard(members)
        colocated += complete and shared
        if not verify_pairing:
            continue
        if len(members) > 1 and not shared:
            raise ValueError(f"Evaluation arms did not share a rollout shard for {key}")
        signatures = []
        for row in members:
            renderer = row.get("modal_renderer", {})
            hashes = tuple(row.get(field) for field in SETTLED_FIELDS)
            if not all(hashes):
                raise ValueError(f"Missing settled observation or pose hash for {key}")
            signatures.append((*hashes, row.get("mujoco_gl"), renderer.get("renderer"),
                               renderer.get("vendor"), row.get("modal_worker")))
        checked += complete and len(specs) > 1
        if any(signature != signatures[0] for signature in signatures[1:]):
            mismatches.append(key)
    if mismatches:
        raise ValueError(f"Evaluation arms disagree on the settled observation, poses or renderer "
                         f"for {len(mismatches)} co-located job(s), first {mismatches[0]}")
    for spec, data in episodes.items():
        wins, n = sum(r["success"] for r in data.values()), len(data)
        arms[spec] = dict(successes=wins, episodes=n, rate=wins / n if n else None,
                          wilson95=bench.wilson(wins, n) if independent else None,
                          modal_cost=sum(row.get("modal_cost", 0.) for row in data.values()))
        for row in data.values():
            task = per_task.setdefault(str(row["task_id"]), {"task_text": row["task_text"]})
            counts = task.setdefault(spec, {"successes": 0, "episodes": 0})
            counts["successes"] += row["success"]
            counts["episodes"] += 1
        for task in per_task.values():
            if spec in task:
                counts = task[spec]
                counts["wilson95"] = bench.wilson(counts["successes"], counts["episodes"]) if independent else None
    for a, b in itertools.combinations(specs, 2):
        left, right = episodes[a], episodes[b]
        table = dict(both_succeed=0, only_a=0, only_b=0, both_fail=0)
        fingerprints = []
        by_task = {}
        for key in left.keys() & right.keys():
            x, y = left[key]["success"], right[key]["success"]
            outcome = "both_succeed" if x and y else "only_a" if x else "only_b" if y else "both_fail"
            table[outcome] += 1
            by_task.setdefault(str(left[key]["task_id"]), dict.fromkeys(table, 0))[outcome] += 1
            if "trajectory_sha256" in left[key] and "trajectory_sha256" in right[key]:
                fingerprints.append(left[key]["trajectory_sha256"] == right[key]["trajectory_sha256"])
        complete = sum(table.values())
        delta = (table["only_a"] - table["only_b"]) / complete if complete else None
        ci = None
        if independent and complete > 1:
            var = max(0., (table["only_a"] + table["only_b"]) / complete - delta ** 2)
            half_width = 1.96 * math.sqrt(var / (complete - 1))
            ci = [max(-1., delta - half_width), min(1., delta + half_width)]
        pair = dict(arm_a=a, arm_b=b, table=table, complete_pairs=complete,
                    incomplete_pairs=len(left.keys() | right.keys()) - complete,
                    rate_difference_a_minus_b=delta, paired_normal95=ci, per_task=by_task,
                    mcnemar_exact_p=bench.mcnemar(table["only_a"], table["only_b"]) if independent and test_pairs else None)
        paired[f"{a} vs {b}"] = pair
        if seed_replicates is not None:
            pair["seed_averaged"] = seed_averaged_pair(left, right, seed_replicates)
        if fingerprints:
            pair["trajectories"] = dict(compared=len(fingerprints), identical=sum(fingerprints))
    return dict(arms=arms, per_task=per_task, paired=paired, co_located_jobs=colocated,
                settled_jobs_checked=checked, settled_mismatches=len(mismatches),
                modal_cost=sum(row.get("modal_cost", 0.) for row in rows))


def summarize_recap(rows, specs, starts, *, fresh_test):
    expected = {job_key(spec, job) for spec in specs for job in starts}
    observed = {job_key(row["policy_spec"], row) for row in rows}
    if expected != observed or len(rows) != len(expected):
        raise ValueError("RECAP evaluation requires exactly one completed result per arm and start")
    streams = defaultdict(list)
    for row in rows:
        noise = row.get("noise_sha256")
        if row.get("sde") is not None or not noise or len(noise) != row["policy_calls"]:
            raise ValueError("Missing Euler noise fingerprints for a RECAP evaluation start")
        streams[job_key(row["policy_spec"], row)[1:]].append(noise)
    for key, noises in streams.items():
        longest = max(noises, key=len)
        if any(stream != longest[:len(stream)] for stream in noises):
            raise ValueError(f"Evaluation arms used different noise for {key}")

    summary = summarize_episodes(rows, specs, verify_pairing=True, seed_replicates={0})
    primary = f"{specs[0]} vs {specs[1]}" if fresh_test else None
    for name, pair in summary["paired"].items():
        pair["task_stratified_paired95"] = pair.pop("seed_averaged")["cluster_robust95"]
        pair.pop("paired_normal95")
        if name != primary:
            pair.pop("mcnemar_exact_p")
    if primary:
        summary["primary_comparison"] = primary
    summary["shared_noise_starts_verified"] = len(streams)
    return summary


def recap_arm_manifest(specs):
    manifest, training = [], []
    for spec in specs:
        _, path, _ = tiny_spec_parts(spec)
        digest = checkpoint_digest(path)
        manifest.append(dict(spec=spec, sha256=digest))
        if len(training) < 2:
            receipt = json.loads(path.with_name("training.json").read_text())
            mode = ("recap", "matched-rft")[len(training)]
            config = dict(receipt["config"])
            if config.pop("mode") != mode or receipt["checkpoint_sha256"] != digest:
                raise ValueError(f"Checkpoint and offline {mode} training receipt disagree: {path}")
            if mode == "recap":
                for key in ("label_lr", "label_dropout", "value_steps"):
                    config.pop(key, None)
            training.append((config, receipt))
    (recap_config, recap), (rft_config, rft) = training
    shared = ("base_sha256", "pool_sha256", "replay_episode_ids", "demo_pack_sha256")
    if recap_config != rft_config or any(recap[key] != rft[key] for key in shared):
        raise ValueError("RECAP and matched RFT must share v1, the replay pool, demos and training settings")
    if rft["trained_shard_sha256"].items() - recap["trained_shard_sha256"].items():
        raise ValueError("Matched RFT replay shards differ from the RECAP pool")
    return manifest


def stage_arms(specs, locks, *, selection=None, practice=(), failures=()):
    arms = []
    pool_digests = {}
    final = selection is not None
    excluded = stage_exclusions.excluded_variants(failures)
    recipes = ({mode: recipe for mode, recipe in protocols.stage_recipes(selection["learning_rates"]).items()
                if mode not in excluded} if final else {})
    practice_by_seed = (stage_evidence.final_practice_by_seed(practice, selection, locks, failures=failures) if final
                        else {})
    for spec in specs:
        kind, path, _ = tiny_spec_parts(spec)
        if kind not in ("tiny", "recap", "recap-bad") or (final and kind == "recap-bad"):
            raise ValueError("Use the Stage 1 TinyVLA and RECAP policies for evaluation")
        digest = checkpoint_digest(path)
        arm = dict(arm=spec, spec=spec, sha256=digest)
        if digest == protocols.V1_SHA256 and kind == "tiny":
            arm["arm"] = "v1"
        elif final:
            receipt, receipt_digest = stage_evidence.read_training(path, digest)
            config = receipt["config"] or {}
            seed = config.get("seed")
            if type(seed) is not int or seed not in protocols.ANALYSIS_SEEDS:
                raise ValueError("Final evaluation requires every analysis seed and excludes the pilot")
            mode = stage_evidence.validate_training(receipt, locks, seed=seed, steps=400)
            stage_evidence.check_deployment(spec, mode)
            recipe = receipt.get("recipe")
            if (recipes.get(recipe) != (mode, config.get("lr"))
                    or receipt.get("selection_sha256") != selection["sha256"]):
                raise ValueError(f"Final arm does not match the frozen Stage 1 selection: {path}")
            stage_evidence.check_analysis_lineage(receipt, selection, seed, pool_digests, spec)
            practice_digest, practiced = practice_by_seed.get(seed, (None, {}))
            practice_arm = practiced.get(recipe)
            if (practice_arm is None or practice_arm["sha256"] != digest
                    or practice_arm.get("training_receipt_sha256") != receipt_digest):
                raise ValueError(f"Missing checkpoint-bound Stage 1 practice summary for {recipe} seed {seed} ({digest})")
            arm.update(arm=f"{recipe}:{seed}", training_receipt_sha256=receipt_digest,
                       practice_summary_sha256=practice_digest,
                       zero_step_summary_sha256=selection["pilot_summary_sha256"], selection_sha256=selection["sha256"])
        else:
            training, receipt_digest = stage_evidence.read_training(path, digest)
            arm.update(training=training, training_receipt_sha256=receipt_digest)
        arms.append(arm)
    labels = {arm["arm"] for arm in arms}
    if len(labels) != len(arms) or (
            final and labels != protocols.stage_final_arm_ids(selection["learning_rates"], excluded=excluded)):
        raise ValueError("Use distinct arms and include v1 and all frozen analysis recipes for the final lock")
    return arms


def stage_void_reasons(rows):
    if not same_shard(rows):
        raise ValueError("Stage 1 requires every arm of a start to share one rollout shard")
    reasons = []
    for field in (*SETTLED_FIELDS, FIRST_FRAME_FIELD):
        hashes = {row.get(field) for row in rows}
        if not all(hashes):
            raise ValueError(f"Missing Stage 1 verification hash {field}")
        if len(hashes) != 1:
            reasons.append(field)
    streams = [row["noise_sha256"] for row in rows]
    if any(not stream or len(stream) != row["policy_calls"] for stream, row in zip(streams, rows, strict=True)):
        raise ValueError("Missing decision-noise fingerprints for a Stage 1 start")
    longest = max(streams, key=len)
    if any(stream != longest[:len(stream)] for stream in streams):
        reasons.append("noise_sha256")
    return reasons


def stage_pilot_evidence(args, locks, *, failures=()):
    practice = locks["practice"]
    pilot = stage_evidence.read_practice_summary(args.pilot_summary, practice)
    sampler = stage_evidence.read_practice_summary(args.sampler_summary, practice)
    label_failures = {}
    selection = stage_evidence.selection_from_practice(locks, pilot, sampler, failures=failures,
                                                        label_failures=label_failures)
    events = stage_evidence.practice_failure_events(args.pilot_summary, stage_exclusions.PILOT, label_failures)
    if events != [item for item in failures if item["seed"] == stage_exclusions.PILOT
                  and item["gate"] == stage_exclusions.LABEL_GATE]:
        raise ValueError("Stage 1 pilot practice exclusions disagree with the frozen pilot evidence")
    return selection


def add_stage_pilot_args(parser, *, required=False):
    parser.add_argument("--pilot-summary", type=Path, required=required, help="Stage 1 pilot practice summary.json")
    parser.add_argument("--sampler-summary", type=Path, required=required, help="Stage 1 sampler parity summary.json")


@stage_step("freeze-selection")
def freeze_stage_selection(argv):
    from core.stage_reporting import practice_payload
    from methods.sft import output_lock

    parser = argparse.ArgumentParser(description="Freeze the Stage 1 learning rates from the completed pilot")
    parser.add_argument("--locks", type=Path, required=True)
    add_stage_pilot_args(parser, required=True)
    stage_wandb.add_args(parser)
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    args = parser.parse_args(argv)
    args._stage_cli_argv = ["freeze-selection", *argv]
    locks = protocols.read_stage_locks(args.locks)
    path = protocols.STAGE_SELECTION
    digest_path = path.with_suffix(".sha256")
    gate_flags = {}
    with output_lock(path.parent), stage_step():
        resume = stage_wandb.runner_state() is not None
        if (path.exists() or digest_path.exists()) and not resume:
            raise ValueError("Stage 1 selection is already frozen")
        pilot = stage_evidence.read_practice_summary(args.pilot_summary, locks["practice"])
        sampler = stage_evidence.read_practice_summary(args.sampler_summary, locks["practice"])
        label_failures = {}
        try:
            selection = stage_evidence.selection_from_practice(
                locks, pilot, sampler, gate_flags=gate_flags, failures=stage_exclusions.read(locks=locks),
                label_failures=label_failures)
        except ValueError as exc:
            record_failure(exc)
            stage_wandb.publish(args, args.pilot_summary.parent, lambda: practice_payload(
                args, locks, pilot, protocols.STAGE_SEEDS[0], variant="selection",
                gate_flags=gate_flags, selection_gate=dict(passed=False, reason=str(exc))), local_only=True)
            raise
        stage_exclusions.record(stage_evidence.practice_failure_events(
            args.pilot_summary, stage_exclusions.PILOT, label_failures), locks=locks)
        stage_evidence.check_frozen_pilot_exclusions(selection, stage_exclusions.read(locks=locks))
        data = protocols.manifest_bytes(selection)
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError("Frozen Stage 1 selection and pilot evidence disagree")
        elif digest_path.exists():
            raise ValueError("Stage 1 selection is missing")
        else:
            atomic_bytes(path, data)
        if not digest_path.exists():
            atomic_bytes(digest_path, (sha256(data).hexdigest() + "\n").encode())
        protocols.read_stage_selection(locks)
    excluded = sorted(set(protocols.STAGE_METHODS) - selection["learning_rates"].keys())
    stage_wandb.publish(args, args.pilot_summary.parent, lambda: practice_payload(
        args, locks, pilot, protocols.STAGE_SEEDS[0], variant="selection",
        gate_flags=gate_flags, selection_gate=dict(passed=True, learning_rates=selection["learning_rates"],
                                                   excluded_variants=excluded)))
    print(json.dumps(selection, indent=2), flush=True)
    return selection


def evaluate_stage(args):
    from dataclasses import replace
    from infra.modal_app import STAGE_EVALUATION_TIMEOUT, _worker_signature, collect_evaluation_modal, rollout_config
    from methods.sft import output_lock

    split = args.lock.stem
    out = Path(args.out).resolve()
    locks = protocols.read_stage_locks(args.lock.parent)
    if out.exists() and stage_exclusions.registered_output(out, locks=locks):
        return
    if split == "final" and out != protocols.STAGE_FINAL_OUT:
        raise ValueError(f"Stage 1 final requires --out {protocols.STAGE_FINAL_OUT}")
    lock = locks[split]
    failures = () if args.compare_sde else stage_exclusions.read(locks=locks)
    selection = None
    practice = ()
    if split == "final":
        selection = protocols.read_stage_selection(locks)
        if selection != stage_pilot_evidence(args, locks, failures=failures):
            raise ValueError("Frozen Stage 1 selection and pilot evidence disagree")
        starts_per_task = protocols.stage_practice_starts_per_task()
        practice = [stage_evidence.read_practice_summary(path, locks["practice"], starts_per_task=starts_per_task)
                    for path in args.practice_summary]
    arms = stage_arms(args.policy, locks, selection=selection, practice=practice, failures=failures)
    jobs = lock["jobs"]
    analysis_seed = None
    if split == "practice":
        seeds = {((arm.get("training") or {}).get("config") or {}).get("seed") for arm in arms}
        seeds.discard(None)
        if not args.compare_sde and seeds - {stage_exclusions.PILOT}:
            if len(seeds) != 1 or not seeds.issubset(protocols.ANALYSIS_SEEDS):
                raise ValueError("Practice evaluation requires checkpoints from one Stage 1 analysis seed")
            analysis_seed, = seeds
        starts_per_task = (protocols.stage_practice_starts_per_task() if analysis_seed is not None
                           else protocols.PRACTICE_PER_TASK)
        if args.practice_starts_per_task not in (None, starts_per_task):
            gate = "PLAN's analysis-seed practice gate" if analysis_seed is not None else "Pilot and sampler practice"
            raise ValueError(f"{gate} requires {starts_per_task} starts per task")
        jobs = protocols.stage_practice_jobs(lock, starts_per_task)
        if analysis_seed is not None:
            selection = protocols.read_stage_selection(locks)
            stage_evidence.seed_practice_arms(arms, analysis_seed, selection, locks, failures=failures)
        elif not args.compare_sde:
            stage_evidence.check_pilot_training(arms, locks, failures=failures)
    settings = [None] * len(arms)
    labels = args.policy
    if args.compare_sde:
        arm, = arms
        if arm["arm"] != "v1":
            raise ValueError("Stage 1 sampler parity requires the preregistered v1 checkpoint")
        labels = list(stage_evidence.SAMPLER_ARMS)
        arms = [dict(arm, arm=label) for label in labels]
        settings = [None, protocols.stage_sde_settings()]
    if args.compare_sde:
        methods = ["v1"] * len(arms)
    elif split == "final":
        methods = [arm["arm"].partition(":")[0] for arm in arms]
    else:
        methods = [arm["training"]["config"]["mode"] if "training" in arm else "v1" for arm in arms]
    audit_starts = protocols.stage_audit_starts(lock) if split == "final" else set()
    bundles = []
    for job in jobs:
        settings_for_start = dict(job, _eval=True, _stage_eval=True, _verify_noise=True)
        if split == "final":
            settings_for_start["_strict_success"] = True
        if (job["task_id"], job["init"][1]) in audit_starts:
            settings_for_start["video"] = True
        bundles.append([(arm["spec"], dict(settings_for_start, _arm=arm["arm"], _method=method, sde=sde))
                        for arm, method, sde in zip(arms, methods, settings, strict=True)])
    config = rollout_config(args)
    if args.rollout_memory is None:
        config = replace(config, memory=max(config.memory, 6144))
    all_rows, voided = [], defaultdict(int)
    results_path = out / "results.jsonl"
    summary_path = out / "summary.json"
    gate_failure = None
    gate_flags = {}
    label_failures = {}
    run = None
    if split == "final":
        audit_count = args.audit_videos if args.audit_videos is not None else stage_audit.MAX_PER_METHOD
        audit_seed = args.audit_seed if args.audit_seed is not None else stage_audit.DEFAULT_SEED
        run = stage_evidence.final_run_marker(lock, sha256(protocols.manifest_bytes(arms)).hexdigest(),
                                              selection["sha256"], _worker_signature(config),
                                              audit_count=audit_count, audit_seed=audit_seed,
                                              exclusions_sha256=stage_exclusions.digest(failures))
    with output_lock(out), ExitStack() as stack, stage_step():
        if stage_exclusions.registered_output(out, locks=locks):
            return
        results = stack.enter_context(Results(out / "commits", completion_path=summary_path if run is not None else None))
        if split == "practice" and summary_path.exists():
            previous = json.loads(summary_path.read_bytes())
            if previous.get("practice_starts_per_task", protocols.PRACTICE_PER_TASK) != starts_per_task:
                raise ValueError(f"Practice starts per task changed for {out}")
        manifests = {out / "lock.json": lock, out / "arms.json": arms}
        if run is not None:
            marker_path = out / "run-id.json"
            artifacts = (*manifests, results_path, summary_path)
            if not marker_path.exists() and (results.rows or any(path.exists() for path in artifacts)):
                raise ValueError(f"Existing Stage 1 final output has no run-id marker: {out}")
            manifests = {marker_path: run, **manifests}
        if results.completed:
            for path, manifest in manifests.items():
                if not path.is_file() or path.read_bytes() != protocols.manifest_bytes(manifest):
                    raise ValueError(f"Job manifest changed: {path}")
            if (len(results.rows) != len(bundles) * len(arms)
                    or next(pending_evaluation(results, bundles, run["worker"]), None) is not None):
                raise ValueError(f"Completed Stage 1 final has an inconsistent commits journal: {results.path}")
        else:
            for path, manifest in manifests.items():
                write_manifest(path, manifest)
            if run is not None:
                stage_audit.check_recordings(out, results.rows.values(), audit_starts)
                sync_directory(out)
            collect_evaluation_modal(results, bundles, args.shard_size, config=config, spend_cap=args.spend_cap,
                                     max_containers=args.max_containers, stage=True)
        for bundle in bundles:
            rows = [results.rows[job_key(spec, job)] for spec, job in bundle]
            for row, arm in zip(rows, arms, strict=True):
                if row["arm"] != arm["arm"] or row["checkpoint_sha256"] != arm["sha256"]:
                    raise ValueError("A Stage 1 evaluation row disagrees with its locked arm")
            reasons = stage_void_reasons(rows)
            for reason in reasons:
                voided[reason] += 1
            all_rows.extend(dict(row, protocol=lock["protocol"], lock_sha256=lock["sha256"],
                                 voided=bool(reasons), void_reasons=reasons) for row in rows)
        if run is not None:
            for row in all_rows:
                row["run_id"] = run["run_id"]
        valid = [row for row in all_rows if not row["voided"]]
        metrics_rows = [dict(row, policy_spec=row["arm"]) for row in valid] if args.compare_sde else valid
        metrics = summarize_episodes(metrics_rows, labels, verify_pairing=False, test_pairs=split != "final")
        good_starts = len(valid) // len(arms)
        summary = dict(metrics, protocol=lock["protocol"], lock_sha256=lock["sha256"],
                       planned_starts=len(bundles), valid_starts=good_starts, voided_starts=len(bundles) - good_starts,
                       settled_jobs_checked=len(bundles), voided_by_reason=dict(voided),
                       modal_timeout_seconds=STAGE_EVALUATION_TIMEOUT, rollout_precision=stage_evidence.PRECISION,
                       checkpoints=arms,
                       modal_cost=sum(row.get("modal_cost", 0.) for row in all_rows))
        if args.compare_sde:
            summary["pool_sampler_parity"] = stage_evidence.pool_sampler_gate(summary)
            if not summary["pool_sampler_parity"]["passed"]:
                gate_failure = "Stage 1 pool-sampler parity gate failed"
        if analysis_seed is not None:
            try:
                stage_evidence.check_seed_practice(summary, analysis_seed, selection, locks, gate_flags=gate_flags,
                                                   failures=failures, label_failures=label_failures)
            except ValueError as exc:
                gate_failure = str(exc)
            summary["analysis_seed_gate"] = dict(seed=analysis_seed, passed=gate_failure is None and not label_failures)
            if gate_failure is not None:
                summary["analysis_seed_gate"]["reason"] = gate_failure
            elif label_failures:
                summary["analysis_seed_gate"]["excluded_variants"] = sorted({mode for mode, _ in label_failures})
        if gate_failure is not None:
            gate_failure = f"{gate_failure}. See {summary_path}."
            record_failure(gate_failure)
        if run is not None:
            summary.update(selection_sha256=run["selection_sha256"], run_id=run["run_id"])
            summary["audit_recording"] = dict(starts=len(audit_starts),
                                              episodes=stage_audit.check_recordings(out, all_rows, audit_starts))
        if results.completed:
            results_data = results_path.read_bytes() if results_path.is_file() else b""
            if [json.loads(line) for line in results_data.splitlines()] != all_rows:
                raise ValueError(f"Completed Stage 1 final disagrees with the published results: {results_path}")
            if json.loads(summary_path.read_bytes()) != summary:
                raise ValueError(f"Completed Stage 1 final disagrees with its summary: {summary_path}")
        else:
            results_data = "".join(json.dumps(row, allow_nan=False) + "\n" for row in all_rows).encode()
            atomic_bytes(results_path, results_data)
            if split == "practice":
                summary = protocols.seal_manifest(**summary, practice_starts_per_task=starts_per_task)
                write_manifest(summary_path, summary)
                if gate_failure is None and label_failures:
                    stage_exclusions.record(stage_evidence.practice_failure_events(
                        summary_path, analysis_seed, label_failures), locks=locks)
            else:
                atomic_bytes(summary_path, protocols.manifest_bytes(summary))
        if run is not None:
            path = stage_audit.publish_audit_videos(out, all_rows, audit_starts, run["run_id"],
                                                    sha256(results_data).hexdigest(),
                                                    run["audit_count"], run["audit_seed"])
            print(f"Stage 1 audit video selection: {path}", flush=True)
    if split == "practice":
        from core.stage_reporting import practice_payload

        variant = "sampler-parity" if args.compare_sde else "practice"
        logging_seed = protocols.STAGE_SEEDS[0] if analysis_seed is None else analysis_seed
        stage_wandb.publish(args, out, lambda: practice_payload(
            args, locks, summary, logging_seed, variant=variant, gate_flags=gate_flags),
            local_only=gate_failure is not None)
        if args.compare_sde:
            print(json.dumps(summary["pool_sampler_parity"], indent=2), flush=True)
        if gate_failure is not None:
            raise SystemExit(gate_failure)
    print(f"Stage 1 {split} {good_starts}/{len(bundles)} valid starts with {len(arms)} arms", flush=True)
    return summary


def log_evaluation(args, summary, rows):
    if args.wandb == "disabled":
        return
    import wandb

    with wandb.init(**wandb_options(), group=args.group, name=Path(args.out).name,
                    mode=args.wandb, config=vars(args)) as run:
        run.summary.update(summary)
        table = wandb.Table(columns=["policy", "task_id", "task_text", "successes", "episodes"])
        for task_id, task in sorted(summary["per_task"].items(), key=lambda item: int(item[0])):
            for spec in args.policy:
                if spec in task:
                    table.add_data(spec, int(task_id), task["task_text"], task[spec]["successes"], task[spec]["episodes"])
        videos = {f"video/{i}": wandb.Video(str(Path(args.out) / row["video"]), format="mp4",
                                           caption=f'{row["policy_spec"]} · task {row["task_id"]} · init {row["init_index"]}')
                  for i, row in enumerate(r for r in rows if r.get("video"))}
        run.log({"per_task": table, **videos})


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "freeze-selection":
        return freeze_stage_selection(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    job_args(parser)
    parser.add_argument("--policy", "--policies", nargs="+", required=True,
                        help="policy specs, with the primary comparison first and second for --protocol test")
    parser.add_argument("--backend", choices=("local", "modal"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shard-size", type=int, default=10, help="benchmark jobs per shard")
    parser.add_argument("--videos", type=int, default=0, help="number of benchmark jobs to render per policy")
    parser.add_argument("--audit-videos", type=int, choices=range(1, stage_audit.MAX_PER_METHOD + 1), metavar="K",
                        help="publish up to K recorded final successes per trained method (default 10)")
    parser.add_argument("--audit-seed", type=int, metavar="S", help="Stage 1 audit sampling seed (default 0)")
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--group")
    parser.add_argument("--protocol", choices=("dev", "test", "recap-dev", "recap-test", "stage"))
    parser.add_argument("--lock", type=Path, help="Stage 1 practice.json or final.json")
    add_stage_pilot_args(parser)
    parser.add_argument("--practice-summary", type=Path, nargs="+", help="Stage 1 analysis seed practice summaries")
    parser.add_argument("--practice-starts-per-task", type=int, choices=(10, protocols.PRACTICE_PER_TASK),
                        help="assert the Stage 1 practice starts per task fixed by PLAN")
    parser.add_argument("--recap-run", type=Path, help="recorded run for the fresh-test exclusions and RFT r2 arm")
    parser.add_argument("--fresh-lock", type=Path, help="RECAP test manifest created by protocols.py")
    parser.add_argument("--noise-replicates", type=int, default=1, metavar="K",
                        help="run each protocol start with noise seeds 0 through K-1 (default 1)")
    parser.add_argument("--dev-limit", type=int, help="run and fingerprint the first N dev jobs per stratum")
    parser.add_argument("--compare-sde", action="store_true", help="pair v1 Flow-SDE and Euler on dev or Stage 1 practice")
    parser.add_argument("--max-containers", type=int, default=DEFAULT_MAX_CONTAINERS)
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    add_sde_args(parser)
    add_rollout_worker_args(parser)
    with stage_step():
        args = parser.parse_args(argv)
    stage_layout.require_runner_output(args.out)
    step = "pool-sampler-parity" if args.compare_sde else args.lock.stem if args.lock else "evaluation"
    with stage_step(step if args.protocol == "stage" else None):
        return _run_evaluation(args, parser, argv)


def _run_evaluation(args, parser, argv):
    from methods.sft import output_lock

    if (args.audit_videos is not None or args.audit_seed is not None) and (
            args.protocol != "stage" or args.lock is None or args.lock.name != "final.json"):
        parser.error("Video audit options require the Stage 1 final lock")
    args.backend = args.backend or ("modal" if args.protocol == "stage" else "local")
    args.policy = [tiny_policy_spec(*tiny_spec_parts(spec)) if spec.startswith(RECAP_SPECS) else spec
                   for spec in args.policy]
    if not args.inits.startswith("bench:") or args.videos < 0 or min(args.workers, args.shard_size) < 1:
        parser.error("Use bench initial states, positive worker and shard counts, and --videos >= 0")
    if len(set(args.policy)) != len(args.policy):
        parser.error("Use distinct policy specs")
    if args.noise_replicates < 1 or (args.noise_replicates > 1 and not args.protocol):
        parser.error("--noise-replicates must be positive and requires --protocol for multiple seeds")
    if args.compare_sde and (args.protocol not in ("dev", "stage") or len(args.policy) != 1 or args.dev_limit is not None):
        parser.error("--compare-sde requires one checkpoint and the full dev or Stage 1 practice lock")
    if args.compare_sde and (args.rollout_gpu or (args.backend == "local" and args.device != "cpu")):
        parser.error("--compare-sde uses CPU FP32 in both arms")
    if args.compare_sde and args.policy[0].startswith("dsrl:"):
        parser.error("DSRL uses the plain Euler sampler")
    if args.dev_limit is not None and (args.protocol != "dev" or args.dev_limit < 1):
        parser.error("--dev-limit requires --protocol dev and a positive job count")
    if args.protocol and (args.suite != SUITE or args.tasks != list(TASKS) or args.noise_seed != 0
                          or args.max_steps is not None or args.inits != "bench:0-19"):
        parser.error("--protocol fixes the suite, tasks, initial states, noise seed and episode cap")
    if args.practice_starts_per_task is not None and (
            args.protocol != "stage" or args.lock is None or args.lock.stem != "practice"):
        parser.error("--practice-starts-per-task requires the Stage 1 practice lock")
    if args.protocol == "stage":
        args._stage_cli_argv = list(argv)
        max_arms = (protocols.STAGE_MAX_FINAL_ARMS if args.lock and args.lock.name == "final.json" else
                    protocols.STAGE_MAX_PRACTICE_ARMS)
        if (args.backend != "modal" or args.lock is None or args.lock.name not in ("practice.json", "final.json")
                or args.noise_replicates != 1 or args.recap_run or args.fresh_lock or args.videos
                or len(args.policy) > max_arms):
            parser.error(f"Stage 1 requires Modal, --lock practice.json or final.json, and at most "
                         f"{max_arms} arms")
        if args.rollout_gpu or args.device != "cpu":
            parser.error("Stage 1 evaluation uses CPU FP32")
        if args.lock.stem == "final":
            if args.compare_sde or not (args.pilot_summary and args.sampler_summary and args.practice_summary):
                parser.error("Stage 1 final requires --pilot-summary, --sampler-summary and --practice-summary")
        elif args.compare_sde and sde_settings(args) != protocols.stage_sde_settings():
            parser.error("Stage 1 sampler parity uses the locked pool's Flow-SDE settings")
        return evaluate_stage(args)
    if args.lock:
        parser.error("--lock requires --protocol stage")
    recap = args.protocol in ("recap-dev", "recap-test")
    fresh = args.protocol == "recap-test"
    lock = None
    if recap:
        if (args.backend != "modal" or args.noise_replicates != 1 or len(args.policy) != 2
                or not args.policy[0].startswith(("recap:", "recap-legacy:"))
                or not args.policy[1].startswith("tiny:")):
            parser.error("Use Modal and pass a RECAP policy then tiny:MATCHED_RFT with one noise stream per start")
        if fresh:
            if not args.fresh_lock or not args.recap_run:
                parser.error("--protocol recap-test requires --recap-run and --fresh-lock")
            lock = json.loads(args.fresh_lock.read_text())
            if lock != fresh_test_lock(args.recap_run):
                raise ValueError("The locked fresh test is inconsistent with the protocol or source manifests")
            starts = lock["jobs"]
            secondary = args.recap_run / "rft/round-001/train/latest.pt"
            if Path(args.policy[1].split(":", 1)[1]).expanduser().resolve() == secondary.resolve():
                parser.error("The matched offline RFT checkpoint must be distinct from the recorded RFT r2")
            args.policy.append(f"tiny:{secondary.resolve()}")
            base = json.loads((args.recap_run / "grpo/state.json").read_text())["config"]["base"]
            args.policy.append(base if ":" in base else f"tiny:{base}")  # v1 reference arm
        else:
            starts = recap_dev_jobs()
    else:
        starts = (evaluation_jobs(args.protocol) if args.protocol
                  else make_jobs(args.suite, args.tasks, args.inits, args.noise_seed, args.max_steps))
    if not fresh and (args.recap_run or args.fresh_lock):
        parser.error("--recap-run and --fresh-lock are evaluation options for --protocol recap-test")
    if args.dev_limit is not None:
        starts = [dict(job, _fingerprint=True) for kind in ("bench", "random")
                  for job in [j for j in starts if j["init"][0] == kind][:args.dev_limit]]
    jobs = [dict(job, replicate=rep, noise_seed=job["noise_seed"] + rep)
            for rep in range(args.noise_replicates) for job in starts]
    for job in jobs[:args.videos]:
        job["video"] = True
    verify_pairing = bool(args.protocol or args.compare_sde or len(args.policy) > 1)
    arms = [(spec, spec, None) for spec in args.policy]
    arm_manifest = recap_arm_manifest(args.policy) if recap else None
    if args.compare_sde:
        spec, = args.policy
        arms.append((f"{spec} [SDE]", spec, sde_settings(args)))
    bundles = [[(spec, dict(job, _eval=True, verify_reset=verify_pairing, sde=sde, _verify_noise=recap))
                for _, spec, sde in arms] for job in jobs]
    out = Path(args.out)
    with output_lock(out), ExitStack() as stack:
        if stage_exclusions.registered_output(out):
            return
        results = stack.enter_context(Results(out))
        if args.protocol:
            write_manifest(out / "manifest.json", [dict(job, video=False) for job in starts])
            if lock is not None:
                write_manifest(out / "fresh-lock.json", lock)
            if arm_manifest is not None:
                write_manifest(out / "arms.json", arm_manifest)
            if args.noise_replicates > 1:
                write_manifest(out / "noise-replicates.json",
                               [dict(job, video=False) for job in jobs[len(starts):]])
        if args.backend == "modal":
            from infra.modal_app import collect_evaluation_modal, rollout_config

            collect_evaluation_modal(results, bundles, args.shard_size, config=rollout_config(args),
                                     spend_cap=args.spend_cap, max_containers=args.max_containers)
        else:
            collect_evaluation_local(results, bundles, args.device, args.workers, args.shard_size,
                                     num_envs=args.rollout_num_envs, render_on_demand=not args.render_every_step)
        rows = [dict(results.rows[job_key(spec, job)], policy_spec=label, replicate=job["replicate"])
                for bundle in bundles for (label, _, _), (spec, job) in zip(arms, bundle, strict=True)]
        if arm_manifest is not None:
            digests = {arm["spec"]: arm["sha256"] for arm in arm_manifest}
            if any(row["checkpoint_sha256"] != digests[row["policy_spec"]] for row in rows):
                raise ValueError("An evaluated checkpoint differs from the locked arm")
        args.policy = [label for label, _, _ in arms]
        videos = [row for row in rows if row.get("video")]
        metrics = (summarize_recap(rows, args.policy, starts, fresh_test=fresh) if recap
                   else summarize(rows, args.policy, verify_pairing=verify_pairing))
        summary = {**metrics,
                   "suite": args.suite, "noise_seed": args.noise_seed, "noise_replicates": args.noise_replicates,
                   "init_indices": sorted({row["init_index"] for row in rows if row["init_index"] is not None})}
        if args.protocol:
            summary["protocol"] = args.protocol
            if not recap:
                summary["strata"] = {
                    kind: summarize([row for row in rows if row["init"][0] == kind], args.policy,
                                    verify_pairing=verify_pairing)
                    for kind in sorted({row["init"][0] for row in rows})
                }
        if args.protocol == "test" and len(args.policy) > 1:
            # The design's primary contrast is the first two arms (GRPO, online RFT).
            summary["primary_comparison"] = f"{args.policy[0]} vs {args.policy[1]}"
        if args.compare_sde:
            baseline = summary["per_replicate"]["0"]
            euler, hybrid = args.policy
            loss = baseline["arms"][euler]["rate"] - baseline["arms"][hybrid]["rate"]
            pair, = baseline["paired"].values()
            summary["zero_update_gate"] = dict(euler_minus_sde=loss,
                                               recalibrate=(loss > 0.05 + 1e-12 or pair["complete_pairs"] != 240
                                                            or pair["incomplete_pairs"] != 0))
            atomic_bytes(out / "zero-update.json", (json.dumps(summary, indent=2) + "\n").encode())
        atomic_bytes(out / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    log_evaluation(args, summary, videos)
    print(json.dumps(summary, indent=2))
    if args.compare_sde and summary["zero_update_gate"]["recalibrate"]:
        raise SystemExit("Zero-update SDE gate failed. See zero-update.json.")
    return summary


if __name__ == "__main__":
    main()
