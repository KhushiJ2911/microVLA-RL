"""Run few-demo MicroVLA SFT on an ephemeral Modal GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import BytesIO, StringIO
import math
import netrc
import os
from pathlib import Path
import shlex
import site
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from core.common import DEMO_CACHE, atomic_write, dependency_versions, microvla_root
from infra.modal_app import RENDER_ENV, STAGE2_CPU_ENV, modal
from infra.spend import DEFAULT_CAP, MARGIN, SpendRefused, assert_no_failure, reserve


app = modal.App("microvla-sft-cli")
CPU, MEMORY_MIB = 4, 6144
GPU_RATES = {"L4": 0.80, "T4": 0.59, "A10G": 1.10}
CPU_RATE, MEMORY_RATE = 0.0000131, 0.00000222  # USD per core/GiB second
REMOTE_ROOT = "/opt/microvla"
REMOTE_PACK = "/opt/sft-data/subset.npz"
TEACHER = "google/siglip-base-patch16-224"


def training_image(root, extra_packages=(), *, source_files=None):
    versions = dependency_versions(root, source_files)
    env = STAGE2_CPU_ENV | RENDER_ENV if source_files is not None else {}
    packages = ("torch", "numpy", "pillow", "transformers", "huggingface-hub", "safetensors", "wandb",
                *extra_packages)
    return (modal.Image.debian_slim(python_version="3.12")
            .apt_install("build-essential", "libgomp1")
            .pip_install(*(f"{name}=={versions[name]}" for name in packages),
                         index_url="https://pypi.org/simple")
            .env({"MICROVLA_ROOT": REMOTE_ROOT, "HF_HUB_CACHE": "/opt/hf-hub", "WANDB_CONSOLE": "off", **env}))


def image_for(root):
    download = ("from huggingface_hub import snapshot_download; "
                f"snapshot_download({TEACHER!r}, allow_patterns=['config.json', 'model.safetensors'])")
    return (training_image(root)
            .run_commands("python -c " + shlex.quote(download))
            .env({"HF_HUB_OFFLINE": "1"})
            .add_local_python_source("infra.modal_sft", "infra.modal_app", "infra.spend",
                                     "methods.sft", "core.common")
            .add_local_file(root / "train.py", f"{REMOTE_ROOT}/train.py"))


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, value):
        self.log.write(value)
        return self.stream.write(value)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def train_on_gpu(settings, name, gpu):
    start = time.perf_counter()
    import torch
    from methods.sft import run_sft

    log = StringIO()
    with TemporaryDirectory(prefix="modal-sft-") as folder:
        args = SimpleNamespace(**settings, pack=Path(REMOTE_PACK), out=Path(folder) / name,
                               device="cuda", resume=False, fp32=gpu == "T4", pin_pack=True)
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f"{name}: {torch.cuda.get_device_name()} with PyTorch {torch.__version__} "
                  f"and CUDA {torch.version.cuda}", flush=True)
            path = run_sft(args)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        fields = ("model", "ema", "config", "norm", "tokenizer", "phase", "step", "cache_fingerprint", "settings")
        payload = BytesIO()
        torch.save({key: checkpoint[key] for key in fields if key in checkpoint}, payload)
        episodes = path.with_name("episodes.json").read_bytes()
    return payload.getvalue(), episodes, log.getvalue(), time.perf_counter() - start


def wandb_secrets(mode):
    settings = {key: os.environ[key] for key in ("WANDB_ENTITY", "WANDB_PROJECT") if key in os.environ}
    if mode != "online":
        return [modal.Secret.from_dict(settings)] if mode == "offline" and settings else []
    try:
        auth = netrc.netrc().hosts.get("api.wandb.ai")
    except (OSError, netrc.NetrcParseError):
        auth = None
    if not auth or not auth[2]:
        raise ValueError("--wandb online requires an api.wandb.ai password in ~/.netrc") from None
    return [modal.Secret.from_dict({**settings, "WANDB_API_KEY": auth[2]})]


@app.local_entrypoint()
def main(demos_per_task: str, out: str, cache: str | None = None, gpu: str = "L4", steps: int = 8000,
         distill_steps: int = 1000, batch_size: int = 32, distill_batch_size: int = 16,
         lr: float = 3e-4, ema: float | None = None, color_jitter: bool = False, seed: int = 0,
         compile: bool = False, wandb: str = "disabled", spend_cap: float = DEFAULT_CAP):
    """Pack the local demo cache, train remotely, and write the resulting checkpoints."""
    counts = [int(value) for value in demos_per_task.split(",")]
    gpu = gpu.upper()
    if gpu not in GPU_RATES:
        raise ValueError("--gpu must be T4, L4 or A10G")
    if min(*counts, batch_size, distill_batch_size) <= 0 or not 0 < lr < math.inf:
        raise ValueError("demo counts, batch sizes and learning rate must be positive")
    if len(set(counts)) != len(counts):
        raise ValueError("--demos-per-task must contain distinct counts")
    if min(steps, distill_steps, seed) < 0 or steps + distill_steps == 0:
        raise ValueError("use nonnegative step counts and seed, with at least one training or distillation step")
    if ema is not None and not 0 <= ema < 1:
        raise ValueError("--ema must be in [0, 1)")
    if gpu == "T4" and compile and steps:
        raise ValueError("--compile requires L4 or A10G because the T4 is outside Triton's GPU support")
    if wandb not in ("disabled", "online"):
        raise ValueError("--wandb must be disabled or online")

    # A standalone Modal CLI can use microVLA's local NumPy and Torch installation.
    root = microvla_root()
    if find_spec("torch") is None:
        site.addsitedir(str(root / ".venv/lib/python3.12/site-packages"))
    from core import stage_layout

    out_path = Path(out).expanduser().resolve()
    stage_layout.require_runner_output(out_path)
    secrets = wandb_secrets(wandb)
    from methods.sft import output_lock, pack_subset

    cache_path = Path(cache).expanduser() if cache else DEMO_CACHE
    settings = dict(steps=steps, distill_steps=distill_steps, batch_size=batch_size,
                    distill_batch_size=distill_batch_size, lr=lr, ema=ema,
                    color_jitter=color_jitter, seed=seed, compile=compile, wandb=wandb)
    destinations = {k: out_path if len(counts) == 1 else out_path / f"k{k}" for k in counts}
    remote_app = modal.App("microvla-sft")
    seconds = cost = 0.
    failures = []
    with ExitStack() as stack:
        folder = Path(stack.enter_context(TemporaryDirectory(prefix="modal-sft-packs-")))
        for target in destinations.values():
            stack.enter_context(output_lock(target))
            if (target / "latest.pt").exists():
                raise FileExistsError(f"{target / 'latest.pt'} exists. Choose another --out.")
        image = image_for(root)
        calls = {}
        for k in counts:
            pack = pack_subset(cache_path, k, seed, folder / f"k{k}.npz")
            calls[k] = remote_app.function(
                name=f"train_k{k}", image=image.add_local_file(pack, REMOTE_PACK, copy=False),
                gpu=gpu, cpu=CPU, memory=MEMORY_MIB, timeout=3600, secrets=secrets,
                serialized=True, single_use_containers=True,
            )(train_on_gpu)

        rate = GPU_RATES[gpu] / 3600 + CPU * CPU_RATE + MEMORY_MIB / 1024 * MEMORY_RATE
        with reserve(spend_cap, len(calls) * 3600 * rate * MARGIN, app_name=remote_app.name) as receipt:
            blocked = None
            with modal.enable_output(), receipt.run(remote_app), ThreadPoolExecutor(max_workers=len(calls)) as pool:
                pending = {}
                for k, function in calls.items():
                    try:
                        assert_no_failure()
                        call = function.spawn(dict(settings, demos_per_task=k), destinations[k].name, gpu)
                    except SpendRefused as exc:
                        blocked = exc
                        break
                    except Exception as exc:
                        failures.append((k, exc))
                        continue
                    pending[pool.submit(call.get)] = k
                for future in as_completed(pending):
                    k = pending[future]
                    try:
                        checkpoint, episodes, log, duration = future.result()
                    except Exception as exc:
                        failures.append((k, exc))
                        continue
                    target = destinations[k]
                    for name, mode, value in (("episodes.json", "wb", episodes), ("train.log", "w", log),
                                              ("latest.pt", "wb", checkpoint)):
                        with atomic_write(target / name, mode) as output:
                            output.write(value)
                    estimate = duration * (GPU_RATES[gpu] / 3600 + CPU * CPU_RATE + MEMORY_MIB / 1024 * MEMORY_RATE)
                    print(f"K={k} wrote {target}: {duration:.1f} GPU seconds, "
                          f"estimated compute ${estimate:.4f} ({gpu} + CPU/memory)", flush=True)
                    seconds += duration
                    cost += estimate
            if blocked is not None:
                raise blocked
            if failures:
                failed = ", ".join(f"K={k} ({type(exc).__name__})" for k, exc in failures)
                raise RuntimeError(f"Modal training failed for {failed}") from failures[0][1]
            receipt.succeeded(cost)
    if len(counts) > 1:
        print(f"Completed sweep jobs: {seconds:.1f} GPU seconds, estimated compute ${cost:.4f}", flush=True)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos-per-task", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache")
    parser.add_argument("--gpu", default="L4")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--distill-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--distill-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ema", type=float)
    parser.add_argument("--color-jitter", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb", default="disabled")
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    return main(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    cli()
