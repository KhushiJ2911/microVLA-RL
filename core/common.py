"""Shared paths, logging and persistence for microVLA post-training."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

MICROVLA_ROOT = Path(os.environ.get(
    "MICROVLA_ROOT", Path(__file__).resolve().parents[2] / "microVLA"
)).expanduser().resolve()
DEMO_CACHE = Path(os.environ.get(
    "MICROVLA_DEMO_CACHE", MICROVLA_ROOT / "runs/libero_cache_96"
)).expanduser().resolve()
V1_CHECKPOINT = Path(os.environ.get(
    "MICROVLA_V1", MICROVLA_ROOT / "runs/libero_tiny/latest.pt"
)).expanduser().resolve()
MICROVLA_REFERENCE_SOURCES = ("train.py", "bench/__init__.py", "bench/eval_libero.py", "uv.lock")
# Stage 2 renderer override. Keep empty until the paired llvmpipe probe is reviewed.
RENDER_ENV: dict[str, str] = {}
STAGE2_MAX_ENTRIES = 3  # Includes the first delivery of a single Modal input.


def stage2_worker_entries(metrics):
    count = metrics.get("worker_entries")
    if type(count) is not int or not 1 <= count <= STAGE2_MAX_ENTRIES:
        raise ValueError("Invalid Stage 2 worker entry count")
    return count


def dependency_versions(root, source_files=None):
    from hashlib import sha256
    import tomllib

    data = (root / "uv.lock").read_bytes()
    if source_files is not None and sha256(data).hexdigest() != source_files["microvla/uv.lock"]:
        raise ValueError("Stage 2 dependency lock changed since preflight")
    return {pkg["name"]: pkg["version"] for pkg in tomllib.loads(data.decode())["package"]}


def microvla_root():
    if not (MICROVLA_ROOT / "train.py").is_file():
        raise FileNotFoundError(f"Missing {MICROVLA_ROOT / 'train.py'}. "
                                "Set MICROVLA_ROOT to the microVLA checkout or clone it beside microVLA-RL.")
    return MICROVLA_ROOT


def add_microvla_to_path():
    root = str(microvla_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def wandb_options():
    options = dict(project=os.environ.get("WANDB_PROJECT", "microvla-rl"))
    if "WANDB_ENTITY" in os.environ:
        options["entity"] = os.environ["WANDB_ENTITY"]
    return options


def wandb_run(project=None, *, group=None, name=None, config=None, mode="disabled"):
    if mode == "disabled":
        return SimpleNamespace(log=lambda *args, **kwargs: None, finish=lambda: None)
    import wandb

    options = wandb_options()
    if project is not None:
        options["project"] = project
    return wandb.init(**options, group=group, name=name, config=config, mode=mode)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def atomic_write(path, mode, *, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode=mode, dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        temporary = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            if overwrite:
                temporary.replace(path)
            else:
                os.link(temporary, path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_save(obj, path):
    import torch

    with atomic_write(path, "wb") as f:
        torch.save(obj, f)
