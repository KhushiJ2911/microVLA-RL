"""Co-located practice and final Stage 2 evaluation, with immutable run admission."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from core import envs, protocols as p, stage2_diagnostic, stage2_evidence as gates, stage2_protocol as s, stage_audit
from core.evaluate import stage_void_reasons, summarize_episodes
from core.policies import tiny_spec_parts
from core.stage2_collection import ExactStarts
from core.rollout import Results, atomic_bytes, chunk_seed, edit_draw, edit_seed, job_key, pending_evaluation


AUDIT_METHODS = s.SEEDED_METHODS
NOISE_STREAMS = dict(base="historical-singleton-chunk-seed", edit="stage2-edit-v1")
EVALUATION_SMOKE = "evaluation-smoke"
FINAL_MEMORY_MIB = 12288


def start_key(row):
    return row["task_id"], row["init"][1]


def pairing_reasons(rows, job):
    reasons = stage_void_reasons(rows)
    # Stage 2 still requires one shard per start, including sampler parity.
    components = [gates.settled_evidence(row, evaluation=True)[1] for row in rows]
    if any(value != components[0] for value in components[1:]):
        reasons.append("settled_obs_components")
    expo = [row for row in rows if row["method"] in ("expo", "expo-ft")]
    expected = [sha256(edit_draw(edit_seed(chunk_seed(job, i))).numpy().tobytes()).hexdigest()
                for i in range(max((row["policy_calls"] for row in expo), default=0))]
    for row in expo:
        info, count = row["deployment"], row["policy_calls"]
        if (info["edit_noise_sha256"] != expected[:count] or len(info["edit_winners"]) != count
                or any(type(winner) is not bool for winner in info["edit_winners"])
                or sum(info["edit_winners"]) != info["edit_wins"]):
            reasons.append("edit_noise_or_winner")
            break
    return reasons


def bundles_for(jobs, arms, audit_starts, *, final=False):
    if (any(job.get("_progress") for job in jobs)
            or any(arm.get("method", arm["arm"].partition(":")[0]) in s.PPO_METHODS
                   and arm.get("sampler", "euler") != "euler" for arm in arms)):
        raise ValueError("Stage 2 evaluation forbids progress snapshots and requires Euler PPO deployment")
    if (len({arm["arm"] for arm in arms}) != len(arms)
            or len({(arm["spec"], arm.get("sampler", "euler")) for arm in arms}) != len(arms)):
        raise ValueError("Stage 2 evaluation arms must have distinct episode keys")
    return [[(arm["spec"], dict(job, _eval=True, _stage_eval=True, _verify_noise=True,
                               _strict_success=True, video=start_key(job) in audit_starts,
                               _deployment_metrics=True,
                               _arm=arm["arm"], _method=arm.get("method", arm["arm"].partition(":")[0]),
                               sde=p.stage_sde_settings() if arm.get("sampler") == "flow-sde" else None))
             for arm in arms] for job in jobs]


def smoke_measurements(rows, job, *, out=None, run_id=None, publish=False):
    """One full video-enabled shard. No success-rate criterion or model selection."""
    from infra.modal_app import STAGE_EVALUATION_TIMEOUT

    peak, elapsed = rows[0]["worker_peak_rss_kib"], rows[0]["worker_elapsed_s"]
    cost = sum(row["modal_cost"] for row in rows)

    def scored(row):
        trace = row.get("success_trace")
        return (type(row.get("success")) is bool and type(row.get("strict_success")) is bool
                and isinstance(trace, list) and len(trace) == (envs.SUCCESS_HOLD_STEPS if row["success"] else 0)
                and all(type(value) is bool for value in trace)
                and row.get("persistent_success") is bool(trace and trace[-1])
                and (not row["strict_success"] or row["persistent_success"]))

    complete = ([row["arm"] for row in rows] == list(s.FINAL_ARMS)
                and all(row["worker_peak_rss_kib"] == peak and row["worker_elapsed_s"] == elapsed
                        and start_key(row) == start_key(job) and row["noise_seed"] == job["noise_seed"]
                        and row["start"] == job["init"][1] and not row["voided"]
                        and scored(row) and row.get("video_sha256") for row in rows))
    diagnostic = None
    if out is not None and run_id:
        diagnostic = stage2_diagnostic.evidence(out, rows[0], run_id, publish=publish)
    passed = (complete and diagnostic is not None and gates.integer(peak, minimum=1) and peak <= FINAL_MEMORY_MIB * 1024
              and gates.measured(elapsed) and 0 < elapsed <= STAGE_EVALUATION_TIMEOUT
              and gates.measured(cost) and cost > 0)
    return dict(passed=passed, completed=complete, episodes=len(rows), task_id=job["task_id"], strict_diagnostic=diagnostic,
                scored_holds=sum(row.get("success") is True and scored(row) for row in rows),
                start=job["init"][1], peak_rss_kib=peak, elapsed_s=elapsed, estimated_cost_usd=cost)


def require_evaluation_smoke(out, practice, arms, source_sha256):
    from infra.modal_app import RolloutConfig, _worker_signature

    if not (out / "summary.json").is_file():
        raise ValueError("Stage 2 final requires a passing evaluation smoke receipt")
    summary = s.read_sealed(out / "summary.json")
    worker = _worker_signature(RolloutConfig(memory=FINAL_MEMORY_MIB))
    if (practice["protocol"] != "stage2-practice-v1" or summary.get("failure")
            or summary.get("gates", {}).get(EVALUATION_SMOKE, {}).get("passed") is not True
            or summary["lock_sha256"] != practice["sha256"] or summary["worker_source_sha256"] != source_sha256
            or summary["worker"] != worker or summary["checkpoints"] != arms
            or summary["results_sha256"] != s.digest(out / "results.jsonl")):
        raise ValueError("Invalid or stale Stage 2 evaluation smoke receipt")
    job = practice["jobs"][0]
    rows = [json.loads(line) for line in (out / "results.jsonl").read_bytes().splitlines()]
    measurements = smoke_measurements(rows, job, out=out, run_id=summary["run_id"])
    if (not measurements["passed"] or measurements != summary["gates"][EVALUATION_SMOKE]
            or pairing_reasons(rows, job) or any(
                row["modal_worker"] != worker or row["worker_source_sha256"] != source_sha256
                or row["policy_spec"] != arm["spec"] or row["checkpoint_sha256"] != arm["sha256"]
                or row["mounted_checkpoint_sha256"] != arm["sha256"]
                for row, arm in zip(rows, arms, strict=True))):
        raise ValueError("Stage 2 evaluation smoke rows disagree with the receipt")
    stage_audit.audit_report(out, rows, {start_key(job)}, summary["run_id"], summary["results_sha256"],
                             stage_audit.MAX_PER_METHOD, stage_audit.DEFAULT_SEED, methods=AUDIT_METHODS)
    bundles = bundles_for([job], arms, {start_key(job)})
    journal = ExactStarts(out, summary["run_id"], bundles, smoke=True)
    with Results(out / "commits", completion_path=out / "summary.json", unique=True) as results:
        if (journal.recover(results, complete=True) != summary.get("returns_sha256")
                or len(results.rows) != len(arms) or any(
                    dict(results.rows[job_key(spec, locked)], display_label=s.display_arm(locked["_arm"]),
                         protocol=practice["protocol"],
                         lock_sha256=practice["sha256"], run_id=summary["run_id"], voided=False,
                         void_reasons=[]) != row
                    for (spec, locked), row in zip(bundles[0], rows, strict=True))):
            raise ValueError("Evaluation smoke publication disagrees with sealed return")
    return summary["sha256"]


def verify_final_returns(out, lock, arms, summary):
    """Check the entire single-touch journal independently of the published JSONL."""
    if lock["protocol"] != "stage2-final-v1" or summary["lock_sha256"] != lock["sha256"] or summary["checkpoints"] != arms:
        raise ValueError("Final return journal disagrees with admission")
    bundles = bundles_for(lock["jobs"], arms, p.stage_audit_starts(lock), final=True)
    journal = ExactStarts(out, summary["run_id"], bundles)
    with Results(out / "commits", completion_path=out / "summary.json", unique=True) as results:
        if (not results.completed or journal.recover(results, complete=True) != summary.get("returns_sha256")
                or len(results.rows) != len(bundles) * len(arms)):
            raise ValueError("Completed final return bundles disagree with the sealed summary")


def evaluate(out, lock, arms, *, spend_cap, max_containers, source_sha256, source_files, selection=None, practices=None,
             starts_per_task=20, gate=None, probe_timeout=None):
    from infra.modal_app import RolloutConfig, _worker_signature, collect_evaluation_modal
    from methods.sft import output_lock
    from core.stage_test_evidence import source_tree_hash

    if not source_files or source_tree_hash(manifest=source_files) != source_sha256:
        raise ValueError("Stage 2 evaluation source differs from preflight")

    final = lock["protocol"] == "stage2-final-v1"
    smoke = gate == EVALUATION_SMOKE
    if probe_timeout is not None and (lock["protocol"] != "stage2-practice-v1" or gate != "collapse"):
        raise ValueError("Probe timeouts are for Stage 2 practice only")
    if final or smoke:
        from core.stage2_layout import REGISTRY

        gates.final_admission(arms, practices)
        if [arm["arm"] for arm in arms] != list(s.FINAL_ARMS):
            raise ValueError("Stage 2 final arm order disagrees with the protocol")
        practice = s.read_sealed(REGISTRY / "locks/practice.json")
        if smoke and (final or lock != practice or lock["protocol"] != "stage2-practice-v1"):
            raise ValueError("Evaluation smoke requires the locked Stage 2 practice starts")
    if final:
        smoke_sha = require_evaluation_smoke(out.parent / EVALUATION_SMOKE, practice, arms, source_sha256)
        if s.read_sealed(out.parent / "admission.json").get("evaluation_smoke_sha256") != smoke_sha:
            raise ValueError("Stage 2 final evaluation smoke differs from admission")
        if Counter(job["task_id"] for job in lock["jobs"]) != dict.fromkeys(p.TASKS, s.FINAL_PER_TASK):
            raise ValueError("Stage 2 final requires 80 starts per task")
    elif not smoke and starts_per_task not in (10, 20):
        raise ValueError("Stage 2 practice requires ten or twenty starts per task")
    if gate == "zero" and (starts_per_task != 20 or arms[0]["arm"] != "v1"
                           or {arm["arm"] for arm in arms[1:]} != {f"{method}:zero" for method in s.METHODS}
                           or len(arms) != len(s.METHODS) + 1):
        raise ValueError("Stage 2 zero practice requires one zero-step deployment per online method")
    for arm in arms:
        kind, checkpoint, beta = tiny_spec_parts(arm["spec"])
        expected_kind = ("recap-bad" if arm["arm"].endswith(":bad") and gate == "dense" else "recap"
                         if arm["arm"].startswith(s.DENSE + ":") else "stage2-euler"
                         if arm.get("method") in s.EULER_METHODS else "tiny")
        if (kind != expected_kind or (kind.startswith("recap") and beta != 1.)
                or s.digest(checkpoint) != arm["sha256"]):
            raise ValueError(f"Invalid Stage 2 evaluation checkpoint for {arm['arm']}")
    if smoke:
        jobs = lock["jobs"][:1]
        audit_starts = {start_key(jobs[0])}
    else:
        jobs = lock["jobs"] if final else p.stage_practice_jobs(lock, starts_per_task)
        audit_starts = p.stage_audit_starts(lock) if final else set()
    bundles = bundles_for(jobs, arms, audit_starts, final=final)
    if smoke:
        bundles[0][0][1]["_strict_diagnostic"] = True
    config = RolloutConfig(memory=FINAL_MEMORY_MIB if final or smoke else 6144)
    worker = _worker_signature(config)
    admission = dict(protocol=lock["protocol"], lock_sha256=lock["sha256"], source_sha256=source_sha256,
                     arms_sha256=sha256(p.manifest_bytes(arms)).hexdigest(), worker=worker,
                     noise_streams=NOISE_STREAMS,
                     selection_sha256=selection["sha256"] if selection else None,
                     practice={str(seed): summary["sha256"] for seed, summary in (practices or {}).items()},
                     starts_per_task=s.FINAL_PER_TASK if final else starts_per_task,
                     audit_count=stage_audit.MAX_PER_METHOD, audit_seed=stage_audit.DEFAULT_SEED, gate=gate)
    if final:
        admission["evaluation_smoke_sha256"] = smoke_sha
    run = dict(admission, run_id=sha256(p.manifest_bytes(admission)).hexdigest())
    summary_path, results_path = out / "summary.json", out / "results.jsonl"
    marker = out / "run-id.json"
    with output_lock(out), Results(out / "commits", completion_path=summary_path, unique=final or smoke) as results:
        if not marker.exists() and (results.rows or summary_path.exists() or results_path.exists()
                                    or (out / "start-attempts").exists()):
            raise ValueError("Stage 2 evaluation cannot adopt results without its original admission")
        for filename, value in (("run-id.json", run), ("lock.json", lock), ("arms.json", arms)):
            p.write_manifest(out / filename, value)
        exact = ExactStarts(out, run["run_id"], bundles, smoke=smoke) if final or smoke else None
        if exact is not None:
            returns = exact.recover(results, complete=results.completed)
            stage_audit.check_recordings(out, results.rows.values(), audit_starts)
        if not results.completed:
            collect_evaluation_modal(results, bundles, 1, config=config, spend_cap=spend_cap,
                                     max_containers=max_containers, stage=True, original=True, source_files=source_files,
                                     expected_digests={arm["spec"]: arm["sha256"] for arm in arms}, exact=exact,
                                     **({} if probe_timeout is None else {"probe_timeout": probe_timeout}))
            if exact is not None:
                returns = exact.recover(results)
        if (results.completed or exact is not None) and next(pending_evaluation(results, bundles, worker), None) is not None:
            raise ValueError("Committed Stage 2 results have missing or unpaired rows")
        if len(results.rows) != len(arms) * len(jobs):
            raise ValueError("Incomplete Stage 2 evaluation journal")
        rows, voided = [], Counter()
        for bundle in bundles:
            pair = [results.rows[job_key(spec, job)] for spec, job in bundle]
            for row, arm in zip(pair, arms, strict=True):
                if (row["arm"] != arm["arm"] or row["checkpoint_sha256"] != arm["sha256"]
                        or row.get("mounted_checkpoint_sha256") != arm["sha256"]
                        or row.get("worker_source_sha256") != source_sha256
                        or (arm.get("method") in s.EULER_METHODS and (row.get("policy") != arm["method"]
                            or row.get("bundle_components") != arm["bundle_components"]))
                        or row["modal_worker"] != worker or row["device"] != "cpu" or type(row["success"]) is not bool
                        or type(row.get("strict_success")) is not bool
                        or row["strict_success"] and row.get("persistent_success") is not True):
                    raise ValueError("Stage 2 evaluation row disagrees with the admission")
            reasons = pairing_reasons(pair, bundle[0][1])
            if reasons:
                voided[str(pair[0]["task_id"])] += 1
            rows.extend(dict(row, display_label=s.display_arm(row["arm"]),
                             protocol=lock["protocol"], lock_sha256=lock["sha256"], run_id=run["run_id"],
                             voided=bool(reasons), void_reasons=reasons) for row in pair)
        valid = [dict(row, policy_spec=row["arm"]) for row in rows if not row["voided"]]
        metrics = {} if smoke else summarize_episodes(valid, [arm["arm"] for arm in arms], verify_pairing=False,
                                                      test_pairs=not final)
        summary = dict(metrics, planned_starts=len(jobs), valid_starts=len(jobs) - sum(voided.values()),
                       voided_starts=sum(voided.values()), voided_by_task={str(task): voided[str(task)] for task in p.TASKS},
                       modal_cost=sum(row.get("modal_cost", 0.) for row in rows), checkpoints=arms,
                       worker=worker, worker_source_sha256=source_sha256,
                       lock_sha256=lock["sha256"], run_id=run["run_id"], gates={})
        summary["deployment"] = deployment_metrics(rows, arms)
        summary["arm_labels"] = {arm["arm"]: s.display_arm(arm["arm"]) for arm in arms}
        if exact is not None:
            summary["returns_sha256"] = returns
        failure = None
        try:
            if smoke:
                measurements = smoke_measurements(rows, jobs[0], out=out, run_id=run["run_id"], publish=not results.completed)
                summary["gates"][EVALUATION_SMOKE] = measurements
                if not measurements["passed"]:
                    raise gates.GateError("Stage 2 evaluation smoke failed", **measurements)
            elif not final:
                gates.complete_practice(summary, len(jobs))
            if gate == "zero":
                for arm in arms[1:]:
                    summary["gates"][arm["arm"]] = gates.zero_parity(summary, "v1", arm["arm"])
            elif gate == "sampler":
                gate_result = gates_sampler(summary)
                summary["gates"]["sampler"] = gate_result
                if not gate_result["passed"]:
                    raise gates.GateError("Stage 2 v1 Euler / Flow-SDE parity exceeds five points", **gate_result)
            elif gate == "collapse":
                for arm in arms[1:]:
                    summary["gates"][arm["arm"]] = gates.collapse(summary, arm["arm"])
            elif gate == "dense":
                label = arms[1]["arm"]
                measurements = gates.dense_practice(summary, label)
                summary["gates"][label] = measurements
                if not measurements["collapse"]:
                    raise gates.GateError(f"{s.DENSE_LABEL} practice collapse gate failed", **measurements)
        except gates.GateError as exc:
            failure = exc
            summary["failure"] = dict(reason=str(exc), measurements=exc.measurements)
        data = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()
        summary = p.seal_manifest(**summary, results_sha256=sha256(data).hexdigest())
        if results_path.exists():
            if results_path.read_bytes() != data:
                raise ValueError("Stage 2 results changed during resume")
        else:
            atomic_bytes(results_path, data)
        p.write_manifest(summary_path, summary)
        if final or smoke:
            stage_audit.publish_audit_videos(out, rows, audit_starts, run["run_id"], summary["results_sha256"],
                                             run["audit_count"], run["audit_seed"], methods=AUDIT_METHODS)
        return summary, failure


def deployment_metrics(rows, arms):
    by_arm = {arm["arm"]: [] for arm in arms}
    for row in rows:
        by_arm[row["arm"]].append(row)
    output = {}
    for label, episodes in by_arm.items():
        calls = [ep["deployment"] for ep in episodes]
        totals = {key: sum(call[key] for call in calls) for key in (
            "prefix_passes", "expert_calls", "noise_head_calls", "editor_calls", "q_scores", "edit_wins",
            "allocated_worker_seconds")}
        latency = [value for call in calls for value in call["decision_latency_s"]]
        p50, p95 = np.percentile(latency, [50, 95]).tolist()
        output[s.display_arm(label)] = dict(totals, p50_decision_s=p50, p95_decision_s=p95,
                                           mean_episode_wall_s=float(np.mean([ep["wall_time_s"] for ep in episodes])))
    return output


def gates_sampler(summary):
    pair = summary["paired"]["v1-euler vs v1-flow-sde"]
    table = pair["table"]
    # The same validated bundle count is shared by both samplers.
    return dict(passed=pair["complete_pairs"] == summary["planned_starts"] and pair["incomplete_pairs"] == 0
                and 20 * abs(table["only_a"] - table["only_b"]) <= summary["planned_starts"],
                complete_pairs=pair["complete_pairs"], table=table,
                euler_minus_flow_sde=pair["rate_difference_a_minus_b"])
