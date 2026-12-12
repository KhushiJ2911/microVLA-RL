"""Execute one Stage 2 runner operation in a separate process."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import resource
import shutil

from core import protocols as p, stage2_protocol as s, stage_wandb
from core.common import atomic_write
from core.stage2_evidence import GateError
from core.stage2_layout import RUN, STATE, check_destination, input_path
from core.stage_test_evidence import approved_source
from infra import stage2_host
from infra.spend import HostInterrupted, record_failure, stage_step


def flatten(values, prefix=""):
    for key, value in values.items():
        name = prefix + (s.DENSE_LABEL if key == s.DENSE else key.replace(s.DENSE + ":", s.DENSE_LABEL + ":"))
        if isinstance(value, dict):
            yield from flatten(value, name + "/")
        elif ("wilson" in key or "paired_normal95" == key or "ci95" in key) and isinstance(
                value, (list, tuple)) and len(value) == 2:
            low, high = value
            if type(low) in (int, float) and type(high) in (int, float):
                yield name + "/low", low
                yield name + "/high", high
        elif type(value) in (int, float, bool):
            yield name, value


def telemetry_payload(out, events, config, *, axis=None, label=None):
    name = label or (f"{out.parent.name}-{out.name}" if out.is_relative_to(RUN / "fits") else out.name)
    if name.startswith(s.DENSE + "-practice-"):
        name = f"{s.DENSE_LABEL} practice seed {name.rsplit('-', 1)[1]}"
    identity = dict(group="stage2", name=name,
                    id=p.manifest_sha256(dict(stage=2, out=str(out)))[:32], resume="allow")
    axes = {key: axis for event in events for key in event if key != axis} if axis else {}
    return p.seal_manifest(identity=identity, config=dict(config, stage=2), events=events, axes=axes)


def publish(out, events, config, cap, *, failed=False, axis=None, label=None):
    from types import SimpleNamespace

    payload = telemetry_payload(out, events, config, axis=axis, label=label)
    p.write_manifest(out / "wandb-payload.json", payload)
    stage_wandb.publish(SimpleNamespace(wandb="online", spend_cap=cap), out,
                        lambda: (payload["identity"], payload["config"], events), axes=payload["axes"],
                        local_only=failed, required=True, publication=out / "wandb.done", retry_online=True)


def fit_events(metrics):
    base = dict(flatten({key: val for key, val in metrics.items() if key != "updates"}))
    increments = metrics.get("critic", {}).get("increments")
    if increments:
        columns = ["task", "decision", "count", "mean_increment", "terminal_count", "mean_terminal_increment"]
        base["critic/phi_increments"] = stage_wandb.table(columns, [[row[k] for k in columns] for row in increments])
    for fold in metrics.get("critic", {}).get("folds", ()):
        base.update(flatten(fold, f"critic/fold_{fold['fold']}/"))
    return [dict(base, step=0, round_stop_reason=metrics.get("stop_reason", metrics.get("error_type", "zero_step"))),
            *(dict(dict(flatten(event)), stop_reason=event.get("stop_reason") or "continue")
              for event in metrics.get("updates", ()))]


def dense_publication(state, metadata):
    telemetry = state / "fit-telemetry.json"
    gate = metadata["gates"]
    failed = gate["passed"] is False
    saved = {} if failed and not telemetry.exists() else json.loads(telemetry.read_bytes())
    events = saved.get("events", []) if failed else saved["events"]
    seed = metadata["config"]["seed"]
    event = dict(flatten(gate, "action_gate/"))
    if failed:
        event["action_gate/reason"] = gate["reason"]
    config = dict(method=s.DENSE_LABEL, checkpoint_sha256=metadata.get("checkpoint_sha256"),
                  seed=seed, recipe=metadata["config"], failed=failed)
    return [*events, event], config, f"{s.DENSE_LABEL} seed {seed}"


def upload_saved(root):
    from infra.modal_stage2 import interrupted_journal, recover_zero_timing

    fits = root / "fits"
    incomplete = []
    for result in (root / s.DENSE).glob("seed-*/training.json"):
        out = result.parent
        path = out / "wandb-payload.json"
        if not path.exists():
            metadata = json.loads(result.read_bytes())
            state = STATE / "steps" / f"{s.DENSE}-{metadata['config']['seed']}"
            events, config, label = dense_publication(state, metadata)
            p.write_manifest(path, telemetry_payload(out, events, config, label=label))
    # Only the canonical receipt can supply a training payload. Earlier hosts
    # keep independent diagnostic streams, even after a later host publishes.
    starts = sorted(fits.glob("*/round-*/started.json"))
    starts.extend(sorted(fits.glob("*/round-*/host-*/started.json")))
    for started in starts:
        out = started.parent
        scoped = out.name.startswith("host-")
        path = out / "wandb-payload.json"
        result = out / "training.json"
        if path.exists() or (scoped and result.exists()):
            continue
        start = s.read_sealed(started)
        if result.exists():
            receipt = s.read_sealed(result)
            config = start["inputs"]["config"] | dict(training_sha256=receipt["sha256"])
            metrics = receipt["metrics"]
            p.write_manifest(path, telemetry_payload(out, fit_events(metrics), config, axis="step"))
        else:
            if (out / "returned.json").exists():
                continue  # Waiting for verification of a known return, never search other entries.
            config = start["inputs"]["config"]
            label = None
            if scoped:
                attempt = start.get("host_attempt")
                key = start.get("worker_entry", [])
                if (type(attempt) is not int or out.name != f"host-{attempt}"
                        or len(key) != 3 or key[0] != "fit" or key[2] != attempt):
                    incomplete.append(f"{out} — Stage 2 diagnostic attempt mismatch")
                    continue
                config = dict(config, host_attempt=attempt, interrupted=True)
                label = f"{out.parent.parent.name}-{out.parent.name}-{out.name}-interrupted"
            try:
                if config.get("round") == 0:
                    evidence = recover_zero_timing(out, start)
                    metrics = dict(error_type="interrupted", zero_seconds=evidence["zero_seconds"],
                                   journal_entry=evidence["journal_entry"],
                                   reserved_worker_seconds=evidence["reserved_worker_seconds"])
                else:
                    record = interrupted_journal(start)
                    metrics = dict(error_type="interrupted", journal_entry=record["worker_entries"],
                                   updates=record["updates"])
            except GateError as exc:
                incomplete.append(f"{out} — {exc}")
                continue
            recovered = telemetry_payload(out, fit_events(metrics), config, axis="step", label=label)
            marker = out / "wandb-recovery.done"
            if not marker.exists() or marker.read_text().strip() != recovered["sha256"]:
                with atomic_write(out / "wandb-recovery.json", "wb") as file:
                    file.write(p.manifest_bytes(recovered))
                stage_wandb.upload(recovered, out, "online")
                with atomic_write(marker, "w") as file:
                    file.write(recovered["sha256"] + "\n")
    for path in sorted(root.rglob("wandb-payload.json")):
        marker = path.with_name("wandb.done")
        if not stage_wandb.publication_complete(marker, online=True):
            stage_wandb.upload(s.read_sealed(path), path.parent, "online")
            with atomic_write(marker, "w") as file:
                file.write("online\n")
    if incomplete:
        raise GateError("\n".join(incomplete))


def execute(kind, out, args, cap, concurrency, *, source_files=None):
    if kind == "power":
        from infra.modal_stage2_power import validate, write_report

        path = out / "power.json"
        if path.exists():
            validate(s.read_sealed(path))
        else:
            write_report(path, cap)
    elif kind == "edit-noise":
        from infra.modal_stage2_replay import check_host_edits

        check_host_edits(out, cap, source_files)
    elif kind == "demo":
        from core.stage2_data import demo_evidence

        p.write_manifest(out / "demos.json", demo_evidence(Path(args["cache"]), Path(args["v1"]), RUN,
                                                          args["expected_pack"]))
    elif kind == "import-pool":
        from core.stage2_data import round1_index

        pool = Path(args["pool"])
        inventory = s.read_sealed(STATE / "stage1.json")
        index = round1_index(pool, args["lock"])
        receipt = pool / "collection-manifest.json"
        if (args["inventory_sha256"] != inventory["sha256"] or s.digest(receipt) != inventory["files"][str(receipt)]
                or index["recording_sha256"] != s.read_sealed(receipt)["sha256"]):
            raise ValueError("Stage 1 imported pool differs from preflight")
        p.write_manifest(out / "index.json", index)
    elif kind == "collect":
        from core.stage2_data import collect

        receipt = collect(out, args["lock"], Path(args["checkpoint"]), args["behavior"],
                          spend_cap=cap, max_containers=concurrency, producer=args.get("producer", "v1"),
                          sampler=args.get("sampler", "euler"), source_files=source_files)
        publish(out, [dict(flatten(receipt["per_task"], "collect/"))],
                dict(stage=2, recording_sha256=receipt["sha256"], lock_sha256=receipt["lock_sha256"],
                     config=args.get("trial")), cap)
    elif kind == "cross-worker-replay":
        from infra.modal_stage2_replay import cross_worker_replay

        cross_worker_replay(out, args, cap, source_files)
    elif kind == "fit":
        from infra.modal_stage2 import fit

        assets = {key: input_path(value) for key, value in args["assets"].items()}
        receipt = fit(out, args["inputs"], assets, parent=args["parent"], spend_cap=cap, source_files=source_files)
        metrics = receipt["metrics"]
        failed = receipt["status"] != "admitted"
        if failed:
            failure = GateError(receipt["failure"])
            stage2_host.terminal(failure)
            record_failure(receipt["failure"])
        publish(out, fit_events(metrics), args["inputs"]["config"] | dict(training_sha256=receipt["sha256"]), cap,
                failed=failed, axis="step")
        if failed:
            raise failure
    elif kind == "recap-dense":
        from types import SimpleNamespace

        from core.policies import tiny_policy_spec
        from core.stage2_data import S1_DEMOS_PER_TASK
        from infra.modal_posttrain import OFFLINE_SETTINGS, run_modal_posttrain

        sources = {key: input_path(args[key]) for key in ("base", "demos", "pool", "locks", "gate")}
        settings = SimpleNamespace(**OFFLINE_SETTINGS, mode=s.DENSE, seed=args["seed"], out=out, gpu="L4",
                                   base=tiny_policy_spec("tiny", sources["base"]), demo_cache=sources["demos"],
                                   pool=sources["pool"], locks=sources["locks"], gate_decisions=sources["gate"],
                                   label_lr=p.STAGE_RECAP_LABEL_LR, label_dropout=p.STAGE_RECAP_LABEL_DROPOUT,
                                   value_steps=p.STAGE_RECAP_CRITIC["value_steps"], rollouts=[], recap_run=None,
                                   replay_demos_per_task=S1_DEMOS_PER_TASK, save_every=50, group="stage2",
                                   wandb="disabled", spend_cap=cap)
        try:
            metadata = run_modal_posttrain(settings, stage2_dense=args["expected"], source_files=source_files)
        except SystemExit as exc:
            result = out / "training.json"
            if result.exists():
                metadata = json.loads(result.read_bytes())
                if metadata.get("gates", {}).get("passed") is False:
                    stage2_host.terminal(exc)
                    events, config, label = dense_publication(stage_wandb.runner_state(), metadata)
                    publish(out, events, config, cap, failed=True, label=label)
            raise
        events, config, label = dense_publication(stage_wandb.runner_state(), metadata)
        publish(out, events, config, cap, label=label)
    elif kind == "evaluate":
        from core.stage2_evaluate import evaluate

        practices = {int(seed): summary for seed, summary in (args.get("practices") or {}).items()}
        summary, failure = evaluate(out, args["lock"], args["arms"], spend_cap=cap, max_containers=concurrency,
                                    source_sha256=args["source"], source_files=source_files,
                                    selection=args.get("selection"), practices=practices,
                                    starts_per_task=args["starts_per_task"], gate=args.get("gate"))
        if failure is not None:
            stage2_host.terminal(failure)
            record_failure(failure)
        publish(out, [dict(flatten(summary))], dict(stage=2, summary_sha256=summary["sha256"],
                                                  arm_labels=[s.display_arm(arm["arm"]) for arm in args["arms"]]), cap,
                failed=failure is not None)
        if failure is not None:
            raise failure
    elif kind == "freeze":
        selection = args["selection"]
        columns = ("method", "lr", "successes", "v1_successes", "starts")
        trials = {"lr_trials": stage_wandb.table(list(columns), [[row[key] for key in columns]
                                                                for row in selection["trials"]])}
        trials.update(flatten(selection["repeated_v1"], "repeated_v1/"))
        publish(out, [trials], dict(selection_sha256=selection["sha256"], rates=selection["learning_rates"],
                                    independent_winners=selection["independent_winners"],
                                    ppo_rate_source=selection["ppo_rate_source"]), cap)
    elif kind == "analysis":
        analysis = import_module("experiments.05_comparison.stage2_analysis")
        report = analysis.report(Path(args["final"]), args["lock"], args["admission"], steps=STATE / "steps")
        p.write_manifest(out / "analysis.json", report)
        values = dict(flatten(report["descriptive"], "final/"))
        values.update(flatten(report["ppo_rate"], "ppo-dense_vs_ppo/"))
        values.update(flatten(report["deployment"], "deployment/"))
        values.update(flatten(report["online_gpu_seconds"], "gpu_seconds/"))
        values.update(flatten(report["fit_appendix"], "fit_appendix/"))
        for contrast in report["comparisons"]:
            key = f"{contrast['method_label']}_vs_{contrast['comparator_label']}/"
            values.update(flatten(contrast, key))
            for stat in ("seed_t_ci95_pp", "bootstrap_ci95_pp"):
                low, high = contrast[stat]
                values.update({key + stat + "/low": low, key + stat + "/high": high})
        publish(out, [values], dict(stage=2, run_id=report["run_id"], analysis_sha256=report["sha256"]), cap)
    else:
        raise ValueError(f"Unknown Stage 2 operation {kind}")
    operation = out / "operation.json"
    if operation.exists():
        s.read_sealed(operation)
    else:
        p.write_manifest(operation, p.seal_manifest(kind=kind, peak_rss_kib=resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss, free_disk_bytes=shutil.disk_usage(out).free))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--max-containers", required=True, type=int)
    args = parser.parse_args(argv)
    request = args.request.resolve()
    step = Path(os.environ.get("MICROVLA_STAGE2_STATE", ".")).resolve()
    if not step.is_relative_to(STATE) or request != step / "request.json":
        parser.error("Stage 2 operations require scripts/stage2_run.sh.")
    job = s.read_sealed(request)
    out = Path(job["out"])
    check_destination(out, stage2=True)
    out.mkdir(parents=True, exist_ok=True)
    with stage_step(), stage2_host.attempt_scope(step, job):
        source_files = approved_source(STATE, job["source_sha256"])
        if job["kind"] in ("collect", "evaluate", "analysis"):
            from infra.modal_stage2_replay import require_edit_agreement

            require_edit_agreement(RUN / "preflight/edit-noise/agreement.json", job["source_sha256"])
        execute(job["kind"], out, job["parameters"], float(os.environ["CAP"]), args.max_containers,
                source_files=source_files)


if __name__ == "__main__":
    try:
        main()
    except HostInterrupted as exc:
        print(f"Interrupted Stage 2 client: {exc}", flush=True)
        raise SystemExit(stage2_host.INTERRUPTED_EXIT) from exc
