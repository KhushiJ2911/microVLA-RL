"""Run one sealed Stage 2 training round on one L4."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from core import protocols as p, stage2_evidence as gates, stage2_protocol as s
from core.common import MICROVLA_REFERENCE_SOURCES, microvla_root
from core.rollout import atomic_bytes
from core.stage2_layout import input_path
from infra.modal_app import claim_stage2_entry, modal, stage2_attempts
from infra.modal_sft import CPU, CPU_RATE, MEMORY_MIB, MEMORY_RATE, GPU_RATES, training_image
from infra.spend import MARGIN, assert_no_failure, reserve, stage_app_name
from methods.sft import output_lock


ASSETS = Path("/opt/stage2")
RATE = GPU_RATES["L4"] / 3600 + CPU * CPU_RATE + MEMORY_MIB / 1024 * MEMORY_RATE
MODULES = (
    "infra.modal_stage2", "infra.modal_sft", "infra.spend", "infra.modal_app",
    "core.common", "core.envs", "core.policies", "core.protocols", "core.replay",
    "core.rollout", "core.stage2_evidence", "core.stage2_layout", "core.stage2_protocol", "core.stage2_euler_data",
    "core.stage_evidence", "core.stage_exclusions", "core.stage_layout", "core.update_audit", "core.value",
    "methods.awr", "methods.grpo", "methods.ppo", "methods.ppo_dense", "methods.progress", "methods.recap", "methods.recap_policy",
    "methods.rft", "methods.sft", "methods.stage2_online", "methods.dsrl", "methods.expo",
    "methods.stage2_euler_policy", "methods.stage2_euler_train",
)


def worker_sources():
    sources = {name: s.digest(find_spec(name).origin) for name in MODULES}
    root = microvla_root()
    sources.update({f"microvla/{name}": s.digest(root / name) for name in MICROVLA_REFERENCE_SOURCES})
    return sources


def fit_worker(inputs, limit, source_files, entry_key):
    started = time.perf_counter()
    attempts = claim_stage2_entry(entry_key)
    metrics = dict(gpu="L4")
    from methods.stage2_online import train_round

    with TemporaryDirectory(prefix="stage2-worker-") as folder:
        path = Path(folder) / "latest.pt"
        checkpoint = None
        try:
            if worker_sources() != source_files:
                raise gates.GateError("Stage 2 L4 worker source digest mismatch")
            metrics["worker_sources"] = source_files
            def record_event(event):
                if not attempts.put((entry_key, event["step"]), event, skip_if_exists=True):
                    raise gates.GateError("Stage 2 update event already exists")

            train_round(inputs, ASSETS, path, started, limit, metrics, record_event=record_event)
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


def training_image_for(inputs, assets):
    root = microvla_root()
    image = (training_image(root, ("torchvision", "lerobot", "gymnasium", "opencv-python-headless", "scipy"))
             .apt_install("libglib2.0-0")
             .env({"OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
             .add_local_python_source(*MODULES))
    for path in MICROVLA_REFERENCE_SOURCES:
        image = image.add_local_file(root / path, f"/opt/microvla/{path}")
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


def saved_events(started):
    attempts = stage2_attempts()
    key = tuple(started["worker_entry"])
    if not attempts.get((key, "entry"), False):
        return []
    events = []
    for step in range(1, started["inputs"]["config"]["max_attempts"] + 1):
        event = attempts.get((key, step))
        if event is None:
            break
        if event["step"] != step:
            raise gates.GateError("Stage 2 update journal is out of order")
        events.append(event)
    return events


def fit(out, inputs, assets, *, parent, spend_cap, source_files):
    from hashlib import sha256

    started_path, training_path = out / "started.json", out / "training.json"
    checkpoint_path = out / "latest.pt"
    gates.behavior_identity(inputs["config"], inputs["behavior_sha256"], inputs["actor_sha256"],
                            inputs["recording"], parent)
    limit = inputs["config"]["round_seconds"]
    with output_lock(out):
        if training_path.is_file():
            result = s.read_sealed(training_path)
            if result["inputs"] != inputs:
                raise gates.GateError("Stage 2 fit input changed on resume")
            if result["status"] == "admitted":
                gates.admitted_round(result, inputs, parent=parent)
                if s.digest(checkpoint_path) != result["checkpoint_sha256"]:
                    raise gates.GateError("Stage 2 committed EMA hash changed")
            return result
        if started_path.exists() or checkpoint_path.exists():
            raise gates.GateError("Unreconciled Stage 2 L4 attempt. Its full allowance stays charged",
                                  reserved_worker_seconds=limit)
        app = modal.App(stage_app_name("microvla-stage2-fit"))
        sources = approved_worker_sources(source_files)
        if worker_sources() != sources:
            raise gates.GateError("Stage 2 L4 source differs from preflight")
        entry = ("fit", p.manifest_sha256(dict(out=str(out), inputs=inputs)))
        worker = app.function(image=training_image_for(inputs, assets), gpu="L4", cpu=CPU, memory=MEMORY_MIB,
                              timeout=limit, max_containers=1, single_use_containers=True,
                              retries=0, serialized=True)(fit_worker)
        with reserve(spend_cap, limit * RATE * MARGIN, app_name=app.name) as charge:
            with modal.enable_output(), app.run():
                p.write_manifest(started_path, p.seal_manifest(inputs=inputs, allocation_seconds=limit,
                                                              app=app.name, worker_sources=sources,
                                                              worker_entry=list(entry)))
                assert_no_failure()
                metrics, checkpoint = worker.remote(inputs, limit, sources, entry)
            charge(metrics["gpu_seconds"] * RATE)

        metrics["cumulative_gpu_seconds"] = metrics["gpu_seconds"] + (parent["metrics"]["gpu_seconds"] if parent else 0.)
        fields = dict(inputs=inputs, metrics=metrics, status="admitted",
                      checkpoint_sha256=sha256(checkpoint).hexdigest() if checkpoint is not None else None)
        result = p.seal_manifest(**fields)
        try:
            if checkpoint is None:
                raise gates.GateError(metrics.get("error", "Stage 2 worker returned no checkpoint"))
            if metrics.get("worker_sources") != sources:
                raise gates.GateError("Stage 2 worker result has different source identity")
            gates.admitted_round(result, inputs, parent=parent)
        except gates.GateError as exc:
            fields.update(status="failed", checkpoint_sha256=None, failure=str(exc))
            result = p.seal_manifest(**fields)
        else:
            atomic_bytes(checkpoint_path, checkpoint)
        p.write_manifest(training_path, result)
        return result
