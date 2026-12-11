"""Publish Stage 1 observations without writing to the experiment evidence."""
import json
import os
from pathlib import Path
import subprocess
import warnings

from core.common import atomic_write


ENTITY = "jaiswalkhushi2911-coep-technological-university-"
PROJECT = "microvla-rl-phase2"
ROOT = Path(__file__).resolve().parents[1]
MODES = ("online", "offline", "disabled")


def add_args(parser, *, default="online"):
    parser.add_argument("--wandb", choices=MODES, nargs="?", const="online", default=default)


def runner_state():
    value = os.environ.get("MICROVLA_STAGE2_STATE") or os.environ.get("MICROVLA_STAGE1_STATE")
    return Path(value) if value else None


def config(args, *, lock_sha256s, **lineage):
    from core.protocols import V1_SHA256
    from methods.progress import version_sha256

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=5).strip()
    cli = json.loads(json.dumps({key: value for key, value in vars(args).items() if not key.startswith("_")},
                                default=str))
    return dict(git_commit=commit, lock_sha256s=lock_sha256s, v1_sha256=V1_SHA256,
                pool_sha256=None, demo_pack_sha256=None, phi_code_sha256=version_sha256(),
                cli_args=cli, cli_argv=getattr(args, "_stage_cli_argv", None)) | lineage


def identity(method, variant, seed, lr=None):
    from core.protocols import STAGE_SEEDS

    group = "stage1/pilot" if seed == STAGE_SEEDS[0] else f"stage1/seed{seed}"
    return dict(group=group, name=f"{method}-{variant}-lr{lr if lr is not None else 'na'}-seed{seed}")


def analysis_publication(out, results_digest, seed):
    run = identity("analysis", "final", seed)
    return Path(out) / "wandb" / "stage1-publications" / results_digest / f"wandb-{run['name']}.done"


def publication_complete(publication, *, online=False):
    try:
        status = publication.read_text().strip()
        return status == "online" if online else status in {"online", "offline", "journal"}
    except (FileNotFoundError, UnicodeDecodeError):
        return False


def missing_analysis_publications(out, results_digest):
    from core.protocols import ANALYSIS_SEEDS

    return [seed for seed in ANALYSIS_SEEDS
            if not publication_complete(analysis_publication(out, results_digest, seed))]


def table(columns, rows):
    return {"media": "Table", "columns": columns, "data": rows}


def histogram(counts, edges):
    return {"media": "Histogram", "np_histogram": (counts, edges)}


def video(path, caption):
    return {"media": "Video", "path": str(path), "format": "mp4", "caption": caption}


def upload(payload, directory, mode):
    """Replay a complete stream, including media, into the SDK run."""
    import wandb

    run = wandb.init(entity=ENTITY, project=PROJECT, **payload["identity"], config=payload["config"],
                     mode=mode, dir=str(directory), settings=wandb.Settings(init_timeout=20), reinit=True)
    if run is None:
        raise RuntimeError("W&B did not return a run")
    try:
        for axis in dict.fromkeys(payload["axes"].values()):
            run.define_metric(axis)
        for metric, axis in payload["axes"].items():
            run.define_metric(metric, step_metric=axis)
        for index, event in enumerate(payload["events"]):
            values = {}
            for key, value in event.items():
                if isinstance(value, dict) and "media" in value:
                    kind = value["media"]
                    options = {k: v for k, v in value.items() if k != "media"}
                    if kind == "Video":
                        values[key] = wandb.Video(options.pop("path"), **options)
                    elif kind == "line_series":
                        values[key] = wandb.plot.line_series(**options)
                    else:
                        values[key] = getattr(wandb, kind)(**options)
                else:
                    values[key] = value
            if payload.get("config", {}).get("stage") == 2:
                run.log(values, step=index)
            else:
                run.log(values)
    except Exception:
        try:
            run.finish(exit_code=1)
        except Exception:
            pass
        raise
    run.finish()


class FitMetrics:
    """Buffer scalar measurements on the training worker without calling the SDK."""

    def __init__(self):
        self.events = []
        self.warnings = []
        self.recap = None

    def capture(self, measure):
        try:
            self.events.append(measure())
        except Exception as exc:
            self.warnings.append(f"A fit metric could not be captured ({type(exc).__name__}).")


def publish(args, out, build, *, axes=None, capture_warnings=(), publication=None, local_only=False,
            required=False, retry_online=False):
    """Build and publish telemetry after the canonical result has been committed."""
    from infra.spend import record_failure, stage_failure_record

    mode = getattr(args, "wandb", "disabled")
    state = runner_state()
    if mode == "disabled":
        return
    if local_only or (mode == "online" and stage_failure_record() is not None):
        mode = "offline"
    if not local_only and publication is None and state is not None and (state / "prior-output").is_file():
        return
    notes = list(dict.fromkeys(capture_warnings))
    status = mode
    directory = Path(out) / "wandb"
    run = None
    completion = publication
    try:
        if completion is not None and publication_complete(completion, online=retry_online):
            return
        run, provenance, events = build()
        if completion is None and state is not None:
            completion = state / f"wandb-{run['name']}.done"
            if publication_complete(completion):
                return
        payload = dict(identity=run, config=provenance, events=events, axes=axes or {})
        if mode == "online":
            try:
                from infra.modal_wandb import upload_online

                upload_online(payload, getattr(args, "spend_cap", None))
            except Exception as exc:
                notes.append(f"Online W&B failed ({type(exc).__name__}). Replaying offline.")
                status = "offline"
        if status == "offline":
            directory.mkdir(parents=True, exist_ok=True)
            try:
                upload(payload, directory.parent, "offline")
            except Exception as exc:
                notes.append(f"Offline W&B failed ({type(exc).__name__}).")
                with atomic_write(directory / f"{run['name']}.json", "w") as file:
                    json.dump(payload, file, indent=2)
                status = "journal"
        if completion is not None:
            with atomic_write(completion, "w") as file:
                file.write(status + "\n")
    except Exception as exc:
        if required:
            record_failure(f"Could not save W&B publication {publication}: {type(exc).__name__}")
        notes.append(f"W&B telemetry could not be saved ({type(exc).__name__}).")
        status = "failed"
    if notes:
        try:
            name = run["name"] if run is not None else "stage1"
            with atomic_write(directory / f"{name}.receipt.json", "w") as file:
                json.dump(dict(mode=status, warnings=notes), file, indent=2)
        except Exception:
            # A storage failure must leave the already-published experiment evidence usable.
            try:
                warnings.warn(" ".join(notes), RuntimeWarning)
            except Exception:
                pass
