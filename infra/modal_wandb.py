"""Send committed Stage 1 metrics from a CPU worker with the W&B Modal secret."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import tomllib

from core.stage_wandb import ROOT, upload


TIMEOUT = 120


def upload_on_cpu(payload, clips):
    if payload.get("config", {}).get("stage") == 2:
        from core.common import pin_stage2_numpy
        pin_stage2_numpy()
    start = time.perf_counter()
    error = None
    with TemporaryDirectory(prefix="stage1-wandb-") as folder:
        for index, clip in enumerate(clips):
            (Path(folder) / f"{index}.mp4").write_bytes(clip)
        for event in payload["events"]:
            for value in event.values():
                if isinstance(value, dict) and value.get("media") == "Video":
                    value["path"] = str(Path(folder) / f"{value['path']}.mp4")
        try:
            upload(payload, folder, "online")
        except Exception as exc:
            error = type(exc).__name__
    return error, time.perf_counter() - start


def upload_online(payload, spend_cap):
    from infra.modal_app import STAGE2_CPU_ENV, import_modal
    from infra.modal_sft import CPU_RATE, MEMORY_RATE, wandb_secrets
    from infra.spend import DEFAULT_CAP, MARGIN, assert_no_failure, reserve, stage_app_name

    modal = import_modal()
    secrets = wandb_secrets("online")
    dependencies = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    wandb_pin = next(pin for pin in dependencies if pin.startswith("wandb=="))
    stage2 = payload.get("config", {}).get("stage") == 2
    numpy = next(pin for pin in dependencies if pin.startswith("numpy==")) if stage2 else "numpy"
    image = (modal.Image.debian_slim(python_version="3.12").pip_install(wandb_pin, numpy, "pillow")
             .env({"WANDB_CONSOLE": "off", **(STAGE2_CPU_ENV if stage2 else {})})
             .add_local_python_source("core.common", "core.stage_wandb", "infra.modal_wandb"))
    clips = []
    events = []
    for event in payload["events"]:
        copy = dict(event)
        for key, value in event.items():
            if isinstance(value, dict) and value.get("media") == "Video":
                copy[key] = dict(value, path=len(clips))
                clips.append(Path(value["path"]).read_bytes())
        events.append(copy)
    app = modal.App(stage_app_name("microvla-stage1-wandb", "-wandb"))
    send = app.function(image=image, cpu=1, memory=2048, timeout=TIMEOUT, secrets=secrets,
                        retries=0, serialized=True)(upload_on_cpu)
    rate = CPU_RATE + 2 * MEMORY_RATE
    cap = DEFAULT_CAP if spend_cap is None else spend_cap
    with reserve(cap, TIMEOUT * rate * MARGIN, app_name=app.name) as receipt:
        with receipt.run(app):
            submission = dict(payload, events=events)
            assert_no_failure()
            error, seconds = send.remote(submission, clips)
        if error is None:
            receipt.succeeded(seconds * rate)
        else:
            receipt(seconds * rate)
    if error is not None:
        raise RuntimeError(f"W&B SDK failed on Modal with {error}")
