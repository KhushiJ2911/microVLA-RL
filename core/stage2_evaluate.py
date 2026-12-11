"""Co-located practice and final Stage 2 evaluation, with immutable run admission."""
from collections import Counter
from hashlib import sha256
import json

from core import protocols as p, stage2_evidence as gates, stage2_protocol as s, stage_audit
from core.evaluate import stage_void_reasons, summarize_episodes
from core.policies import tiny_spec_parts
from core.rollout import Results, atomic_bytes, job_key, pending_evaluation


AUDIT_METHODS = s.SEEDED_METHODS


def start_key(row):
    return row["task_id"], row["init"][1]


def bundles_for(jobs, arms, audit_starts, *, final=False):
    if (len({arm["arm"] for arm in arms}) != len(arms)
            or len({(arm["spec"], arm.get("sampler", "euler")) for arm in arms}) != len(arms)):
        raise ValueError("Stage 2 evaluation arms must have distinct episode keys")
    return [[(arm["spec"], dict(job, _eval=True, _stage_eval=True, _verify_noise=True,
                               _strict_success=final, video=start_key(job) in audit_starts,
                               _arm=arm["arm"], _method=arm.get("method", arm["arm"].partition(":")[0]),
                               sde=p.stage_sde_settings() if arm.get("sampler") == "flow-sde" else None))
             for arm in arms] for job in jobs]


def evaluate(out, lock, arms, *, spend_cap, max_containers, source_sha256, selection=None, practices=None,
             starts_per_task=20, gate=None):
    from infra.modal_app import RolloutConfig, _worker_signature, collect_evaluation_modal
    from methods.sft import output_lock

    final = lock["protocol"] == "stage2-final-v1"
    if final:
        gates.final_admission(arms, practices)
        if [arm["arm"] for arm in arms] != list(s.FINAL_ARMS):
            raise ValueError("Stage 2 final arm order disagrees with the protocol")
    elif starts_per_task not in (10, 20):
        raise ValueError("Stage 2 practice requires ten or twenty starts per task")
    for arm in arms:
        kind, checkpoint, beta = tiny_spec_parts(arm["spec"])
        expected_kind = ("recap-bad" if arm["arm"].endswith(":bad") and gate == "dense" else "recap"
                         if arm["arm"].startswith(s.DENSE + ":") else "tiny")
        if (kind != expected_kind or (kind != "tiny" and beta != 1.)
                or s.digest(checkpoint) != arm["sha256"]):
            raise ValueError(f"Invalid Stage 2 evaluation checkpoint for {arm['arm']}")
    jobs = lock["jobs"] if final else p.stage_practice_jobs(lock, starts_per_task)
    audit_starts = p.stage_audit_starts(lock) if final else set()
    bundles = bundles_for(jobs, arms, audit_starts, final=final)
    config = RolloutConfig(memory=12288 if final else 6144)
    worker = _worker_signature(config)
    admission = dict(protocol=lock["protocol"], lock_sha256=lock["sha256"], source_sha256=source_sha256,
                     arms_sha256=sha256(p.manifest_bytes(arms)).hexdigest(), worker=worker,
                     selection_sha256=selection["sha256"] if selection else None,
                     practice={str(seed): summary["sha256"] for seed, summary in (practices or {}).items()},
                     starts_per_task=160 if final else starts_per_task,
                     audit_count=stage_audit.MAX_PER_METHOD, audit_seed=stage_audit.DEFAULT_SEED, gate=gate)
    run = dict(admission, run_id=sha256(p.manifest_bytes(admission)).hexdigest())
    summary_path, results_path = out / "summary.json", out / "results.jsonl"
    marker = out / "run-id.json"
    with output_lock(out), Results(out / "commits", completion_path=summary_path) as results:
        if not marker.exists() and (results.rows or summary_path.exists() or results_path.exists()):
            raise ValueError("Stage 2 evaluation cannot adopt results without its original admission")
        for filename, value in (("run-id.json", run), ("lock.json", lock), ("arms.json", arms)):
            p.write_manifest(out / filename, value)
        if final:
            stage_audit.check_recordings(out, results.rows.values(), audit_starts)
        if results.completed:
            if next(pending_evaluation(results, bundles, worker), None) is not None:
                raise ValueError("Committed Stage 2 results have missing or unpaired rows")
        else:
            collect_evaluation_modal(results, bundles, 1, config=config, spend_cap=spend_cap,
                                     max_containers=max_containers, stage=True, original=True,
                                     expected_digests={arm["spec"]: arm["sha256"] for arm in arms})
        if len(results.rows) != len(arms) * len(jobs):
            raise ValueError("Incomplete Stage 2 evaluation journal")
        rows, voided = [], Counter()
        for bundle in bundles:
            pair = [results.rows[job_key(spec, job)] for spec, job in bundle]
            for row, arm in zip(pair, arms, strict=True):
                if (row["arm"] != arm["arm"] or row["checkpoint_sha256"] != arm["sha256"]
                        or row.get("mounted_checkpoint_sha256") != arm["sha256"]
                        or row["modal_worker"] != worker or row["device"] != "cpu" or type(row["success"]) is not bool
                        or (final and (type(row.get("strict_success")) is not bool
                            or row["strict_success"] and row.get("persistent_success") is not True))):
                    raise ValueError("Stage 2 evaluation row disagrees with the admission")
            reasons = stage_void_reasons(pair)
            if reasons:
                voided[str(pair[0]["task_id"])] += 1
            rows.extend(dict(row, protocol=lock["protocol"], lock_sha256=lock["sha256"], run_id=run["run_id"],
                             voided=bool(reasons), void_reasons=reasons) for row in pair)
        valid = [dict(row, policy_spec=row["arm"]) for row in rows if not row["voided"]]
        metrics = summarize_episodes(valid, [arm["arm"] for arm in arms], verify_pairing=False,
                                     test_pairs=not final)
        summary = dict(metrics, planned_starts=len(jobs), valid_starts=len(jobs) - sum(voided.values()),
                       voided_starts=sum(voided.values()), voided_by_task={str(task): voided[str(task)] for task in p.TASKS},
                       modal_cost=sum(row.get("modal_cost", 0.) for row in rows), checkpoints=arms,
                       worker=worker, lock_sha256=lock["sha256"], run_id=run["run_id"], gates={})
        failure = None
        try:
            if not final:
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
                    raise gates.GateError("Stage 2 RECAP-dense practice collapse gate failed", **measurements)
        except gates.GateError as exc:
            failure = exc
            summary["failure"] = dict(reason=str(exc), measurements=exc.measurements)
        data = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows).encode()
        summary = p.seal_manifest(**summary, results_sha256=sha256(data).hexdigest())
        if results_path.exists():
            if results_path.read_bytes() != data:
                raise ValueError("Stage 2 results changed during resume")
        else:
            atomic_bytes(results_path, data)
        p.write_manifest(summary_path, summary)
        if final:
            stage_audit.publish_audit_videos(out, rows, audit_starts, run["run_id"], summary["results_sha256"],
                                             run["audit_count"], run["audit_seed"], methods=AUDIT_METHODS)
        return summary, failure


def gates_sampler(summary):
    pair = summary["paired"]["v1-euler vs v1-flow-sde"]
    table = pair["table"]
    # The same validated bundle count is shared by both samplers.
    return dict(passed=pair["complete_pairs"] == summary["planned_starts"] and pair["incomplete_pairs"] == 0
                and 20 * abs(table["only_a"] - table["only_b"]) <= summary["planned_starts"],
                complete_pairs=pair["complete_pairs"], table=table,
                euler_minus_flow_sde=pair["rate_difference_a_minus_b"])
