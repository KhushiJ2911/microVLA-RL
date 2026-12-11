"""Supervised fine-tuning of MicroVLA on few or full demonstrations.

Minimize E[||v_theta(o, x_t, t) - (noise - action)||^2] by flow matching.
Select episodes per task from a demo cache or use a prepacked subset.
An optional first phase distills vision features from SigLIP.

Run python -m methods.sft --demos-per-task K --cache CACHE --out OUT.
For full-demo SFT on a balanced cache, set K to the training episode count per task.
"""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core.common import DEMO_CACHE, add_microvla_to_path, atomic_write, sync_directory, wandb_run

add_microvla_to_path()
import train as mv


SAVE_EVERY = 250


def select_episodes(meta, demos_per_task, seed, eligible_ids=None):
    if demos_per_task < 1:
        raise ValueError("--demos-per-task must be positive")
    rng = np.random.default_rng(seed)
    held_out = set(meta["val_episodes"])
    identity = meta["identity"]
    eligible = None if eligible_ids is None else set(eligible_ids)
    selected = []
    for task in identity["tasks"]:
        candidates = sorted({ep["episode_index"] for ep in identity["episodes"]
                             if (ep["tasks"] == [task] and ep["episode_index"] not in held_out
                                 and (eligible is None or ep["episode_index"] in eligible))})
        if len(candidates) < demos_per_task:
            raise ValueError(f"Task {task!r} has {len(candidates)} training demos, need {demos_per_task}")
        selected.extend(rng.choice(candidates, demos_per_task, replace=False).tolist())
    return sorted(selected)


def training_rows(arrays, episode_ids):
    return np.flatnonzero(np.isin(arrays["episode"], episode_ids))


def pack_subset(cache, demos_per_task, seed, out_path, *, episode_ids=None, verbose=True):
    """Write a compressed NPZ containing only the selected training episodes."""
    data = mv.Batches(cache, horizon=16, seed=seed)
    if episode_ids is None:
        episode_ids = select_episodes(data.meta, demos_per_task, seed)
    else:
        episode_ids = sorted(set(episode_ids))
        available = set(data.arrays["episode"][data.indices["train"]])
        if not episode_ids or not set(episode_ids) <= available:
            raise ValueError("Some selected base episodes are absent from the cache's training split")
    rows = training_rows(data.arrays, episode_ids)
    episodes = []
    chosen = set(episode_ids)
    for ep in sorted(data.meta["identity"]["episodes"], key=lambda ep: ep["offset"]):
        if ep["episode_index"] in chosen:
            episodes.append(dict(ep, offset=int(np.searchsorted(rows, ep["offset"]))))
    # Preserve the original train-split normalization and cache identity.
    meta = {key: data.meta[key] for key in ("image_size", "fingerprint", "norm", "tokenizer")}
    meta.update(complete=True, frames=len(rows), val_episodes=[], episode_ids=episode_ids,
                demos_per_task=demos_per_task, seed=seed,
                identity=dict(tasks=data.meta["identity"]["tasks"], episodes=episodes))
    manifest = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    out_path = Path(out_path)
    with atomic_write(out_path, "wb") as output, ZipFile(output, "w", ZIP_DEFLATED, compresslevel=1) as pack:
        with pack.open("manifest.npy", "w") as entry:
            np.lib.format.write_array(entry, manifest, allow_pickle=False)
        for name, (dtype, shape) in mv.array_specs(len(rows), meta["image_size"]).items():
            with pack.open(f"{name}.npy", "w", force_zip64=True) as entry:
                np.lib.format.write_array_header_2_0(entry, dict(
                    descr=np.dtype(dtype).str, fortran_order=False, shape=shape))
                source = data.arrays[name]
                for start in range(0, len(rows), 64):
                    entry.write(source[rows[start:start + 64]].tobytes())
                    if name == "images":
                        mv.release_pages(source)
    if verbose:
        size = out_path.stat().st_size
        raw_size = sum(np.dtype(dtype).itemsize * math.prod(shape)
                       for dtype, shape in mv.array_specs(len(rows), meta["image_size"]).values())
        print(json.dumps(dict(demos_per_task=demos_per_task, selected_episodes=len(episode_ids),
                              training_frames=len(rows), pack_bytes=size, uncompressed_bytes=raw_size,
                              pack_mib=round(size / 2**20, 2))), flush=True)
    return out_path


def pack_manifest(path):
    with np.load(path, allow_pickle=False) as pack:
        return json.loads(pack["manifest"].tobytes())


def check_pack_header(entry, name, dtype, shape):
    if np.lib.format.read_magic(entry) != (2, 0):
        raise ValueError(f"Invalid NPZ array format for {name}")
    if np.lib.format.read_array_header_2_0(entry) != (shape, False, np.dtype(dtype)):
        raise ValueError(f"Invalid array layout for {name}")


def unpack_demo_cache(path, cache, meta):
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "manifest.json").write_text(json.dumps(meta))
    with ZipFile(path) as pack:
        for name, (dtype, shape) in mv.array_specs(meta["frames"], meta["image_size"]).items():
            target = cache / f"{name}.bin"
            with pack.open(f"{name}.npy") as entry, target.open("wb") as output:
                check_pack_header(entry, name, dtype, shape)
                shutil.copyfileobj(entry, output, length=2**20)
            if target.stat().st_size != math.prod(shape) * np.dtype(dtype).itemsize:
                raise ValueError(f"Invalid array size for {name}")


class PinnedBatches:
    """Keep images in pinned RAM and small gather/normalization tensors on the GPU."""

    def __init__(self, path, meta, horizon, seed, device):
        self.meta, self.horizon = meta, horizon
        self.rng = np.random.default_rng(seed)
        self.indices = {"train": np.arange(meta["frames"])}
        dtype, shape = mv.array_specs(meta["frames"], meta["image_size"])["images"]
        self.images = torch.empty(shape, dtype=torch.uint8, pin_memory=device.type == "cuda")
        # Decompress directly into the tensor to avoid a second full image buffer at startup.
        pixels = memoryview(self.images.numpy()).cast("B")
        with ZipFile(path) as pack, pack.open("images.npy") as entry:
            check_pack_header(entry, "images", dtype, shape)
            offset = 0
            while offset < len(pixels):
                count = entry.readinto(pixels[offset:offset + 2**20])
                if not count:
                    raise ValueError("Truncated image array in demo pack")
                offset += count
            if entry.read(1):
                raise ValueError("Invalid image array size in demo pack")
        with np.load(path, allow_pickle=False) as pack:
            self.state = mv.normalize(torch.from_numpy(pack["state"]).to(device), meta["norm"]["state"])
            self.actions = mv.normalize(torch.from_numpy(pack["actions"]).to(device), meta["norm"]["action"])
            instructions = mv.tokenize(meta["identity"]["tasks"], meta["tokenizer"])
            self.tokens = torch.from_numpy(instructions[pack["task"]]).to(device)
        ends = np.empty(meta["frames"], dtype=np.int64)
        for ep in meta["identity"]["episodes"]:
            stop = ep["offset"] + ep["length"]
            ends[ep["offset"]:stop] = stop - 1
        self.ends = torch.from_numpy(ends).to(device)
        self.offsets = torch.arange(horizon, device=device)

    def batch(self, size, device):
        rows = torch.from_numpy(self.rng.choice(self.indices["train"], size))
        images = torch.empty((size, *self.images.shape[1:]), dtype=self.images.dtype,
                             pin_memory=self.images.is_pinned())
        torch.index_select(self.images, 0, rows, out=images)
        if device.type == "cuda":
            rows = rows.pin_memory()
        rows = rows.to(device, non_blocking=True)
        future = torch.minimum(rows[:, None] + self.offsets, self.ends[rows, None])
        return images.to(device, non_blocking=True), self.state[rows], self.tokens[rows], self.actions[future]


@contextmanager
def training_batches(args, horizon, device=None):
    pack_path = getattr(args, "pack", None)
    if pack_path is None:
        data = mv.Batches(args.cache, horizon=horizon, seed=args.seed)
        episode_ids = select_episodes(data.meta, args.demos_per_task, args.seed)
        data.indices["train"] = training_rows(data.arrays, episode_ids)
        yield data, episode_ids
        return

    meta = pack_manifest(pack_path)
    if (meta["demos_per_task"], meta["seed"]) != (args.demos_per_task, args.seed):
        raise ValueError("--demos-per-task and --seed must match the pack")
    if getattr(args, "pin_pack", False):
        yield PinnedBatches(pack_path, meta, horizon, args.seed, device), meta["episode_ids"]
        return
    with TemporaryDirectory(prefix="sft-pack-") as folder:
        cache = Path(folder)
        unpack_demo_cache(pack_path, cache, meta)
        yield mv.Batches(cache, horizon=horizon, seed=args.seed), meta["episode_ids"]


def load_teacher(device, *, dtype=None):
    from transformers import SiglipVisionModel

    if dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224", local_files_only=True,
                                             torch_dtype=dtype).to(device).eval().requires_grad_(False)


def distill_loss(model, images, teacher, head):
    rows = torch.arange(len(images), device=images.device)
    cameras = torch.randint(2, (len(images),), device=images.device)
    images = images[rows, cameras]
    with torch.no_grad():
        pixels = F.interpolate(images.float().div(127.5).sub(1), size=model.config.image_size * 2,
                               mode="bilinear", align_corners=False)
        target = teacher(pixel_values=pixels.to(next(teacher.parameters()).dtype),
                         interpolate_pos_encoding=True).last_hidden_state.float()
        target = F.layer_norm(target, target.shape[-1:])
    pred = head(model.vision(images)).float()
    return (1 - F.cosine_similarity(pred, target, dim=-1)).mean() + F.mse_loss(pred, target)


def validation_loss(model, data, size, device):
    model.eval()
    devices = [device] if device.type == "cuda" else []
    with torch.no_grad(), mv.autocast(device), torch.random.fork_rng(devices=devices):
        torch.manual_seed(12345)
        rng = np.random.default_rng(12345)
        return sum(model.loss(*data.batch(size, device, "val", rng)).item() for _ in range(4)) / 4


def train_phase(phase, model, data, device, args, settings, path, ckpt, ema, run):
    distill = phase == "distill"
    total = args.distill_steps if distill else args.steps
    size = args.distill_batch_size if distill else args.batch_size
    base_lr = 1e-3 if distill else args.lr
    fp32 = getattr(args, "fp32", False)
    teacher = head = None
    if distill:
        teacher = load_teacher(device, dtype=torch.float32) if fp32 else load_teacher(device)
        head = nn.Linear(model.config.width, teacher.config.hidden_size).to(device)
        params = [*model.vision.parameters(), *head.parameters()]
    else:
        params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=.01)
    first = mv.restore_checkpoint(ckpt, model, opt, data.rng, head, ema) if ckpt is not None else 1
    if args.compile and not distill and first <= total:
        from torch._inductor import config as inductor_config

        inductor_config.compile_threads = 1
        model.forward = torch.compile(model.forward)

    start = time.perf_counter()
    for step in range(first, total + 1):
        model.train()
        images, state, instr, actions = data.batch(size, device)
        images = mv.augment(images)
        if args.color_jitter:
            images = mv.color_jitter(images)
        opt.zero_grad(set_to_none=True)
        with (nullcontext() if fp32 else mv.autocast(device)):
            loss = (distill_loss(model, images, teacher, head) if distill
                    else model.loss(images, state, instr, actions))
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.)
        lr = base_lr * min(step / 100, 1) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / total)))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        if ema is not None:
            mv.update_ema(ema, model, args.ema)

        save = step % SAVE_EVERY == 0 or step == total
        metrics = {}
        if step % 50 == 0 or step == total:
            value = loss.item()
            rate = (step - first + 1) / (time.perf_counter() - start)
            vram = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
            print(json.dumps(dict(phase=phase, step=step, loss=value, lr=lr, steps_per_s=rate,
                                  eta_minutes=(total - step) / rate / 60, peak_vram_mb=vram)), flush=True)
            metrics = {f"{phase}/loss": value, f"{phase}/lr": lr, f"{phase}/steps_per_s": rate}
            if vram is not None:
                metrics[f"{phase}/peak_vram_mb"] = vram
        if save:
            if not distill and getattr(args, "pack", None) is None:
                val = validation_loss(model, data, size, device)
                metrics["val/loss"] = val
                print(json.dumps(dict(step=step, val_loss=val)), flush=True)
            mv.save_checkpoint(path, model, opt, phase, step, data.meta, settings, data.rng, head, ema)
            sync_directory(path.parent)
        if metrics:
            run.log(metrics, step=step if distill else args.distill_steps + step)


@contextmanager
def output_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def run_sft(args, *, config=None):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    with training_batches(args, horizon=16 if config is None else config.horizon, device=device) as (data, episode_ids):
        return _run_sft(args, config, device, data, episode_ids)


def _run_sft(args, config, device, data, episode_ids):
    config = config or mv.Config(image_size=data.meta["image_size"], num_cameras=2,
                                 vocab_size=len(data.meta["tokenizer"]["vocab"]), horizon=data.horizon,
                                 state_dim=8, action_dim=7)
    settings = {k: getattr(args, k) for k in ("steps", "distill_steps", "batch_size", "distill_batch_size",
                                            "lr", "seed", "ema", "color_jitter", "demos_per_task")}
    settings["episode_ids"] = episode_ids
    fingerprint = data.meta["fingerprint"]
    path = args.out / "latest.pt"
    with output_lock(args.out):
        if args.resume:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if (ckpt["config"] != asdict(config) or ckpt["settings"] != settings
                    or ckpt["cache_fingerprint"] != fingerprint
                    or (ckpt["cuda_rng"] is not None) != (device.type == "cuda")):
                raise ValueError("Resume requires the same configuration, cache, episode subset and device type")
        else:
            if path.exists():
                raise FileExistsError(f"{path} exists. Use --resume or choose another --out.")
            ckpt = None
        with atomic_write(args.out / "episodes.json", "w") as f:
            json.dump(dict(episode_ids=episode_ids, demos_per_task=args.demos_per_task, seed=args.seed,
                           cache_fingerprint=fingerprint), f, indent=2)
            f.write("\n")

        model = mv.MicroVLA(config).to(device)
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema is not None else None
        print(json.dumps(dict(selected_episodes=len(episode_ids), training_frames=len(data.indices["train"]),
                              parameters=mv.parameter_counts(model))), flush=True)
        if getattr(args, "pack", None) is not None:
            print("Held-out validation is unavailable for a training-only pack.", flush=True)
        run = wandb_run(group="sft", name=args.out.name, config={**settings, "model_config": asdict(config)},
                        mode=args.wandb)
        try:
            if args.distill_steps and (ckpt is None or ckpt["phase"] == "distill"):
                train_phase("distill", model, data, device, args, settings, path, ckpt, ema, run)
                ckpt = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if args.steps:
                train_phase("train", model, data, device, args, settings, path, ckpt, ema, run)
        finally:
            run.finish()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos-per-task", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--distill-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--distill-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ema", type=float)
    parser.add_argument("--color-jitter", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/libero_tiny"), help="directory for latest.pt and episodes.json")
    parser.add_argument("--cache", type=Path, default=DEMO_CACHE)
    parser.add_argument("--pack", type=Path, help="use a training-only NPZ made by pack_subset")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--wandb", nargs="?", const="online", default="disabled", choices=("online", "offline", "disabled"))
    args = parser.parse_args()
    from core.stage2_layout import check_destination

    check_destination(args.out)
    if min(args.demos_per_task, args.batch_size, args.distill_batch_size) <= 0 or not 0 < args.lr < math.inf:
        parser.error("demo count, batch sizes and learning rate must be positive")
    if min(args.steps, args.distill_steps, args.seed) < 0 or args.steps + args.distill_steps == 0:
        parser.error("use nonnegative step counts and seed, with at least one training or distillation step")
    if args.ema is not None and not 0 <= args.ema < 1:
        parser.error("--ema must be in [0, 1)")
    run_sft(args)


if __name__ == "__main__":
    main()
