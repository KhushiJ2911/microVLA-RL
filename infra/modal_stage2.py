"""Run one sealed Stage 2 training round on one L4."""
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

# Modal can import this module before fit_worker runs. Keep Torch/NumPy dependencies local.
from core.common import MICROVLA_REFERENCE_SOURCES, microvla_root, stage2_worker_entries
from core.stage2_layout import input_path
from core.stage_test_evidence import verify_worker_source
from infra import stage2_host
from infra.modal_app import (MAX_ENTRIES, claim_stage2_entry, fit_charge_seconds, image_for, modal,
                             pin_stage2_cpu_env, stage2_cpu_runtime, submit_stage2_fit)
from infra.modal_sft import CPU, CPU_RATE, MEMORY_MIB, MEMORY_RATE, GPU_RATES
from infra.spend import HostInterrupted, MARGIN, reserve, stage_app_name


ASSETS = Path("/opt/stage2")
JOURNAL_ROOT = Path("/opt/stage2-journals")
JOURNALS = modal.Volume.from_name("microvla-stage2-fit-journals", create_if_missing=True)
JOURNAL_READS = 3
RATE = GPU_RATES["L4"] / 3600 + CPU * CPU_RATE + MEMORY_MIB / 1024 * MEMORY_RATE
MODULES = (
    "infra.modal_stage2", "infra.modal_sft", "infra.spend", "infra.modal_app", "infra.stage2_host",
    "core.common", "core.envs", "core.policies", "core.protocols", "core.replay",
    "core.rollout", "core.stage2_evidence", "core.stage2_layout", "core.stage2_protocol", "core.stage2_euler_data",
    "core.stage_evidence", "core.stage_exclusions", "core.stage_layout", "core.update_audit", "core.value",
    "methods.awr", "methods.grpo", "methods.ppo", "methods.ppo_dense", "methods.progress", "methods.recap", "methods.recap_policy",
    "methods.rft", "methods.sft", "methods.stage2_online", "methods.dsrl", "methods.expo",
    "methods.stage2_euler_policy", "methods.stage2_euler_train",
)


def worker_sources():
    from core import stage2_protocol as s

    sources = {name: s.digest(find_spec(name).origin) for name in MODULES}
    root = microvla_root()
    sources.update({f"microvla/{name}": s.digest(root / name) for name in MICROVLA_REFERENCE_SOURCES})
    return sources


def journal_path(entry_key, entries):
    return Path(entry_key[1]) / f"entry-{entries}.json"


def commit_events(entry_key, entries, events, *, complete=False, zero_progress=None):
    """Commit the whole acknowledged prefix before the trainer can advance."""
    from core import protocols as p, stage2_evidence as gates

    path = JOURNAL_ROOT / journal_path(entry_key, entries)
    path.parent.mkdir(exist_ok=True)
    if not events and not complete and len(zero_progress or []) <= 1 and path.exists():
        raise gates.GateError("Stage 2 fit already has a durable update journal")
    timing = {} if zero_progress is None else dict(zero_progress=zero_progress)
    record = p.seal_manifest(worker_entry=list(entry_key), worker_entries=entries,
                             updates=events, complete=complete, **timing)
    temporary = path.with_suffix(".pending")
    temporary.write_bytes(p.manifest_bytes(record))
    temporary.replace(path)
    JOURNALS.commit()
    return record["sha256"]


def fit_worker(inputs, limit, source_files, entry_key):
    pin_stage2_cpu_env()
    entries = claim_stage2_entry(entry_key)
    started = time.perf_counter()
    from core import stage2_evidence as gates

    metrics = dict(gpu="L4", worker_entries=entries)
    attempt = entry_key[2] if len(entry_key) == 3 else 1
    with TemporaryDirectory(prefix=f"stage2-worker-host-{attempt}-entry-{entries}-") as folder:
        path = Path(folder) / "latest.pt"
        checkpoint = None
        try:
            verified = verify_worker_source(source_files)
            sources = worker_sources()
            if verified != inputs["source_sha256"] or sources != approved_worker_sources(source_files):
                raise gates.GateError("Stage 2 L4 worker source digest mismatch")
            from methods.stage2_online import train_round

            metrics.update(worker_sources=sources, worker_source_sha256=verified,
                           journal_seconds=0., journal_commits=0)
            events = []
            zero = inputs["config"]["round"] == 0
            if zero:
                metrics["zero_progress"] = [dict(phase="setup", elapsed_s=0.)]

            def persist(*, complete=False):
                # Include serialization, local writes and synchronous Volume commits in the fit clock.
                tick = time.perf_counter()
                try:
                    metrics["journal_sha256"] = commit_events(
                        entry_key, entries, events, complete=complete, zero_progress=metrics.get("zero_progress"))
                    metrics["journal_commits"] += 1
                finally:
                    metrics["journal_seconds"] += time.perf_counter() - tick

            def record_event(event):
                if event["step"] != len(events) + 1:
                    raise gates.GateError("Stage 2 update journal is out of order")
                events.append(event)
                persist()

            def record_phase(name):
                progress = metrics["zero_progress"]
                progress.append(dict(phase=name, elapsed_s=time.perf_counter() - started))
                metrics["zero_seconds"] = gates.zero_phase_seconds(inputs["config"]["method"], progress,
                                                                   complete=name == "return")
                persist(complete=name == "return")

            persist()
            metrics["cpu_inference"] = stage2_cpu_runtime()
            train_round(inputs, ASSETS, path, started, limit, metrics, record_event=record_event,
                        record_phase=record_phase if zero else None)
            if zero:
                record_phase("return")
            else:
                persist(complete=True)
            checkpoint = path.read_bytes()
        except Exception as exc:
            import traceback

            traceback.print_exc()
            metrics.update(error=str(exc), error_type=type(exc).__name__)
            if isinstance(exc, gates.GateError):
                metrics["gate_failure"] = exc.measurements
            checkpoint = None
    metrics["gpu_seconds"] = time.perf_counter() - started
    if not 0 < metrics["gpu_seconds"] <= limit:
        metrics.update(error="Export exceeded the Stage 2 worker budget", error_type="GateError")
        checkpoint = None
    return metrics, checkpoint


def training_image_for(inputs, assets, source_files):
    image = image_for(microvla_root(), None, source_files=source_files)
    for key in ("v1.pt", "actor.pt", "gate.npz", "gate-keys.json"):
        image = image.add_local_file(assets[key], str(ASSETS / key))
    if inputs["recording"]:
        names = set(inputs["recording"]["shards"])
        for name in names:
            if Path(name).name != name:
                raise ValueError("Invalid Stage 2 mounted shard name")
            input_path(assets["rollouts"] / name)
        image = image.add_local_dir(assets["rollouts"], str(ASSETS / "rollouts"),
                                    ignore=lambda path: Path(path).name not in names)
        for name in ("manifest.json", *inputs["demos"]["cache_files"]):
            image = image.add_local_file(input_path(assets["demos"] / name), str(ASSETS / "demos" / name))
    return image


def approved_worker_sources(source_files):
    return ({name: source_files[name.replace(".", "/") + ".py"] for name in MODULES}
            | {f"microvla/{name}": source_files[f"microvla/{name}"] for name in MICROVLA_REFERENCE_SOURCES})


class JournalUnavailable(RuntimeError):
    """The worker already returned. Only its journal download may be retried."""


def _download_journal(path, *, returned):
    for read in range(1, JOURNAL_READS + 1):
        try:
            return b"".join(JOURNALS.read_file(path))
        except Exception as exc:
            # A missing entry fails verification. Other SDK access errors cannot
            # establish that the worker supplied bad evidence.
            if not returned or isinstance(exc, (FileNotFoundError, KeyError)):
                raise
            if not stage2_host.transient(exc) or read == JOURNAL_READS:
                raise JournalUnavailable(f"Cannot download returned Stage 2 journal {path}: {exc}") from exc
            time.sleep(2 ** (read - 1))


def _read_journal(started, entries, *, returned=False):
    from core import protocols as p, stage2_evidence as gates

    key = started["worker_entry"]
    try:
        raw = _download_journal(f"/{journal_path(key, entries)}", returned=returned)
        record = json.loads(raw)
        events = record["updates"]
        if (record["sha256"] != p.manifest_sha256(record) or record["worker_entry"] != key
                or stage2_worker_entries(record) != entries
                or type(record["complete"]) is not bool or not isinstance(events, list)
                or len(events) > started["inputs"]["config"]["max_attempts"]
                or any(event["step"] != step for step, event in enumerate(events, 1))):
            raise ValueError("invalid identity, digest or update sequence")
    except JournalUnavailable:
        raise
    except Exception as exc:
        raise gates.GateError(f"Incomplete Stage 2 update journal for {key}: {exc}") from exc
    if not record["complete"]:
        print(f"Incomplete Stage 2 update journal for {key}. Recovered {len(events)} acknowledged updates.",
              file=sys.stderr)
    return record


def verify_returned_journal(started, metrics):
    """The sole remote return fixes both the entry and its last synchronous commit."""
    from core import protocols as p, stage2_evidence as gates

    record = _read_journal(started, stage2_worker_entries(metrics), returned=True)
    if (not record["complete"] or record["sha256"] != metrics.get("journal_sha256")
            or p.manifest_bytes(record["updates"]) != p.manifest_bytes(metrics.get("updates", []))
            or record.get("zero_progress") != metrics.get("zero_progress")):
        raise gates.GateError("Stage 2 returned fit disagrees with its durable update journal")


def interrupted_journal(started):
    """Diagnostics only, even if the worker finished writing before losing its return."""
    from core import stage2_evidence as gates

    key = started["worker_entry"]
    try:
        names = {Path(item.path).name for item in JOURNALS.listdir(f"/{key[1]}")}
        entries = max(i for i in range(1, MAX_ENTRIES + 1) if journal_path(key, i).name in names)
    except Exception as exc:
        raise gates.GateError(f"Incomplete Stage 2 update journal for {key}: {exc}") from exc
    return _read_journal(started, entries)


def recover_zero_timing(out, started):
    """Keep partial evidence separate from training.json. It can never authorize another fit."""
    from core import protocols as p, stage2_evidence as gates

    record = interrupted_journal(started)
    config = started["inputs"]["config"]
    progress = record.get("zero_progress")
    seconds = gates.zero_phase_seconds(config["method"], progress, complete=record["complete"])
    evidence = p.seal_manifest(started_sha256=started["sha256"], journal_sha256=record["sha256"],
                               journal_entry=record["worker_entries"],
                               zero_progress=progress, zero_seconds=seconds, last_phase=progress[-1]["phase"],
                               reserved_worker_seconds=started["allocation_seconds"])
    p.write_manifest(out / "zero-interruption.json", evidence)
    return evidence


def fit(out, inputs, assets, *, parent, spend_cap, source_files):
    from hashlib import sha256
    from core import protocols as p, stage2_evidence as gates, stage2_protocol as s
    from core.rollout import atomic_bytes
    from methods.sft import output_lock

    staging = stage2_host.staging(out)
    started_path, training_path = staging / "started.json", out / "training.json"
    checkpoint_path = out / "latest.pt"
    gates.behavior_identity(inputs["config"], inputs["behavior_sha256"], inputs["actor_sha256"],
                            inputs["recording"], parent)
    limit = inputs["config"]["round_seconds"]
    allocation = MAX_ENTRIES * limit
    pending, saved_checkpoint = staging / "returned.json", staging / "returned.pt"
    attempt = stage2_host.number()
    entry = ("fit", p.manifest_sha256(dict(out=str(out), inputs=inputs, host_attempt=attempt)), attempt)

    def finish(started, metrics, checkpoint, charge=None):
        metrics["charged_seconds"] = fit_charge_seconds(metrics, metrics["gpu_seconds"], limit)
        cost = metrics["charged_seconds"] * RATE
        if charge is not None:
            charge(cost)  # Preserve overruns even when admission fails.
        metrics["cumulative_gpu_seconds"] = metrics["gpu_seconds"] + (
            parent["metrics"]["gpu_seconds"] if parent else 0.)
        fields = dict(inputs=inputs, metrics=metrics, status="admitted", host_attempt=attempt,
                      started_sha256=started["sha256"],
                      checkpoint_sha256=sha256(checkpoint).hexdigest() if checkpoint is not None else None)
        result = p.seal_manifest(**fields)
        try:
            if checkpoint is None or "error" in metrics or "error_type" in metrics:
                raise gates.GateError(metrics.get("error", "Stage 2 worker returned no checkpoint"))
            if (metrics.get("worker_sources") != started["worker_sources"]
                    or metrics.get("worker_source_sha256") != inputs["source_sha256"]):
                raise gates.GateError("Stage 2 worker result has different source identity")
            verify_returned_journal(started, metrics)
            gates.admitted_round(result, inputs, parent=parent)
        except JournalUnavailable:
            # A return is evidence, even when verification must wait for a later resume.
            # No new reservation, worker entry or host attempt may replace it.
            if charge is not None:
                atomic_bytes(saved_checkpoint, checkpoint)
                p.write_manifest(pending, p.seal_manifest(started_sha256=started["sha256"], metrics=metrics,
                                                         checkpoint_sha256=fields["checkpoint_sha256"]))
            raise
        except gates.GateError as exc:
            fields.update(status="failed", checkpoint_sha256=None, failure=str(exc))
            result = p.seal_manifest(**fields)
        else:
            if charge is None:
                (staging / "latest.pt").hardlink_to(saved_checkpoint)
            else:
                atomic_bytes(staging / "latest.pt", checkpoint)
        p.write_manifest(staging / "training.json", result)
        names = ["started.json", "training.json"]
        if result["status"] == "admitted":
            names.insert(1, "latest.pt")
        stage2_host.publish(out, names)
        if charge is not None and result["status"] == "admitted":
            charge.succeeded(cost)
        return result

    with output_lock(out):
        if training_path.is_file():
            result = s.read_sealed(training_path)
            if (result["inputs"] != inputs or result.get("host_attempt", 1) != stage2_host.number()
                    or staging != out and result.get("started_sha256") != s.read_sealed(started_path)["sha256"]):
                raise gates.GateError("Stage 2 fit input changed on resume")
            if result["status"] == "admitted":
                gates.admitted_round(result, inputs, parent=parent)
                if s.digest(checkpoint_path) != result["checkpoint_sha256"]:
                    raise gates.GateError("Stage 2 committed EMA hash changed")
            return result
        if pending.exists():
            started, saved = s.read_sealed(started_path), s.read_sealed(pending)
            sources = approved_worker_sources(source_files)
            checkpoint = saved_checkpoint.read_bytes()
            if (started["inputs"] != inputs or started["host_attempt"] != attempt
                    or started["worker_entry"] != list(entry) or started["allocation_seconds"] != allocation
                    or started["worker_sources"] != sources or worker_sources() != sources
                    or saved["started_sha256"] != started["sha256"]
                    or saved["checkpoint_sha256"] != sha256(checkpoint).hexdigest()
                    or checkpoint_path.exists() or staging != out and (out / "started.json").exists()):
                raise gates.GateError("Stage 2 pending worker return changed on resume")
            stage2_host.remember_app(started["app_id"], started["app"], started["reservation"])
            return finish(started, saved["metrics"], checkpoint)
        if started_path.exists() or (out / "started.json").exists() or checkpoint_path.exists():
            raise gates.GateError("Unreconciled Stage 2 L4 attempt. Its full allowance stays charged",
                                  reserved_worker_seconds=allocation)
        app = modal.App(stage_app_name("microvla-stage2-fit"))
        sources = approved_worker_sources(source_files)
        if worker_sources() != sources:
            raise gates.GateError("Stage 2 L4 source differs from preflight")
        worker = app.function(image=training_image_for(inputs, assets, source_files), gpu="L4", cpu=CPU, memory=MEMORY_MIB,
                              volumes={str(JOURNAL_ROOT): JOURNALS},
                              timeout=limit, max_containers=1, single_use_containers=True,
                              retries=0, serialized=True)(stage2_host.protect_worker(fit_worker))
        with reserve(spend_cap, allocation * RATE * MARGIN, app_name=app.name) as charge:
            with modal.enable_output(), stage2_host.run(charge, app):
                started = p.seal_manifest(inputs=inputs, allocation_seconds=allocation, app=app.name,
                                          worker_sources=sources, worker_entry=list(entry), host_attempt=attempt,
                                          app_id=getattr(app, "app_id", None), reservation=getattr(charge, "key", None))
                p.write_manifest(started_path, started)
                try:
                    metrics, checkpoint = submit_stage2_fit(worker, started_path, inputs, limit, source_files, entry)
                except HostInterrupted:
                    raise
                except Exception:
                    if not inputs["config"]["round"] and started_path.is_file():
                        try:
                            evidence = recover_zero_timing(staging, s.read_sealed(started_path))
                            print(f"Interrupted zero-step worker: {evidence}", file=sys.stderr)
                        except Exception as exc:
                            print(f"Could not recover zero-step timing: {exc}", file=sys.stderr)
                    raise
            return finish(started, metrics, checkpoint, charge)
