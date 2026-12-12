"""Shared paths, logging and persistence for microVLA post-training."""
from contextlib import contextmanager
from functools import cache
import os
from pathlib import Path
import subprocess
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
NUMPY_TARGETS = ("AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX "
                 "AVX512_CNL AVX512_ICL")


def numpy_limit(dispatch):
    # Use compiled dispatch targets even when this CPU lacks the feature.
    return " ".join(name for name in NUMPY_TARGETS.split() if name in dispatch)


@cache
def installed_numpy_limit():
    """Inspect this interpreter's NumPy wheel without initializing NumPy in the worker."""
    env = os.environ.copy()
    env.pop("NPY_DISABLE_CPU_FEATURES", None)
    probe = "from numpy._core._multiarray_umath import __cpu_dispatch__; print(*__cpu_dispatch__)"
    dispatch = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    return numpy_limit(dispatch.split())


def pin_stage2_numpy():
    if "numpy" in sys.modules:
        raise RuntimeError("Cannot pin Stage 2 CPU environment: numpy is already imported")
    os.environ["NPY_DISABLE_CPU_FEATURES"] = installed_numpy_limit()


def verified_stage2_cpu_env(settings, *, probe_baseline=False):
    """Check CPU pins and NumPy dispatch, including on workers without Torch."""
    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__

    differences = []
    env = dict(settings, NPY_DISABLE_CPU_FEATURES=numpy_limit(__cpu_dispatch__))
    if probe_baseline:
        # The diagnostic's unpinned child has a separate, checked dispatch environment.
        del env["NPY_DISABLE_CPU_FEATURES"]
    else:
        enabled = [name for name in env["NPY_DISABLE_CPU_FEATURES"].split() if __cpu_features__.get(name)]
        if enabled:
            differences.append(f"NumPy targets still enabled: {enabled}")
    for key, expected in env.items():
        actual = os.environ.get(key)
        if actual != expected:
            differences.append(f"{key} expected={expected!r} actual={actual!r}")
    if differences:
        raise RuntimeError("Stage 2 CPU inference environment differs from the pinned image: "
                           + ", ".join(differences))
    return env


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
