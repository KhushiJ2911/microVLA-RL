"""Pack local replay data and run TinyVLA post-training on an ephemeral Modal GPU."""
import argparse
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import asdict
import fcntl
from hashlib import sha256
import os
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
import tomllib
from types import SimpleNamespace
from zipfile import ZipFile

import torch

from core.common import DEMO_CACHE, MICROVLA_ROOT, atomic_write
from core.policies import checkpoint_digest, read_tiny
from core.replay import RolloutReplay, demo_ids
from infra.spend import DEFAULT_CAP, MARGIN, ledger_path, reserve
from methods import rft
from methods.awr import DEFAULTS as AWR_DEFAULTS
from methods.recap import OFFLINE_MODES, REPLAY_INDEX, read_pool
from methods.sft import output_lock, pack_manifest, pack_subset, select_episodes, unpack_demo_cache
from scripts.posttrain import add_training_args, validate_training_args


REMOTE_DATA = Path("/opt/posttrain-data")
GPU_TIMEOUT, DSRL_TIMEOUT = 3600, 3600
OFFLINE_SETTINGS = dict(steps=400, batch_size=64, demo_frac=.25, lr=1e-4, freeze="vision+prefix", ema=.999)


def build_rollout_pack(directories, mode, path, *, quiet=False, recap_run=None, base_sha256=None):
    """Copy compressed episode shards as-is. The worker selects the fields when reading."""
    stats, episodes = {}, None
    if mode in OFFLINE_MODES:
        pool, fingerprint = read_pool(recap_run)
        if pool[0].behavior != base_sha256:
            raise ValueError("Offline RECAP and matched RFT must start from the recorded v1 checkpoint")
        stats.update(pool_sha256=fingerprint, pool_episodes=len(pool), pool_starts=len({ep.start for ep in pool}))
        episodes = pool if mode == "recap" else rft.matched_episodes(pool)
        shards = [Path(ep.shard) for ep in episodes]
        decisions = sum(ep.decisions for ep in episodes)
    else:
        replay = RolloutReplay(directories, mode) if mode != "demo" else None
        shards = replay.shards if replay else []
        decisions = sum(replay.counts.values()) if replay else 0
    shard_ids, digests = [], {}
    index = []
    with ZipFile(path, "w") as pack:
        for i, shard in enumerate(shards):
            digest = sha256()
            member = f"{i:08d}-{shard.name}"
            if episodes is not None:
                index.append({**asdict(episodes[i]), "shard": member})
            with shard.open("rb") as source, pack.open(member, "w", force_zip64=True) as target:
                for block in iter(lambda: source.read(2**20), b""):
                    target.write(block)
                    digest.update(block)
            shard_ids.append(shard.name)
            digests[shard.name] = digest.hexdigest()
        if episodes is not None:
            if len(digests) != len(shards):
                raise ValueError("Offline replay shard filenames must be unique across pools")
            pack.writestr(REPLAY_INDEX, json.dumps(dict(episodes=index, tasks=sorted({ep.task for ep in pool}),
                                                      pool_sha256=fingerprint)))
    stats.update(rollout_episodes=len(shards), kept_decisions=decisions,
                 rollout_pack_bytes=Path(path).stat().st_size, trained_shard_ids=sorted(shard_ids),
                 trained_shard_sha256=digests)
    if not quiet:
        print(f"Rollout pack {stats['rollout_pack_bytes'] / 2**20:.2f} MiB, "
              f"{stats['rollout_episodes']} episodes, {stats['kept_decisions']} decisions", flush=True)
    return stats


def cached_demo_pack(cache, demos_per_task, seed, episode_ids=None, *, restrict_to=None, quiet=False):
    cache = Path(cache).resolve()
    manifest = (cache / "manifest.json").read_bytes()
    selected = (select_episodes(json.loads(manifest), demos_per_task, seed, restrict_to) if episode_ids is None
                else sorted(set(episode_ids)))
    files = {path.name: (info.st_size, info.st_mtime_ns)
             for path in cache.glob("*.bin") for info in [path.stat()]}
    key = sha256(manifest + json.dumps([str(cache), files, selected, demos_per_task, seed],
                                       sort_keys=True).encode()).hexdigest()
    folder = Path(os.environ.get("MICROVLA_DEMO_PACK_CACHE", ledger_path().parent / "demo-packs"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.npz"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.is_file():
            pack_subset(cache, demos_per_task, seed, path, episode_ids=selected, verbose=not quiet)
        if pack_manifest(path)["episode_ids"] != selected:
            raise ValueError(f"Cached demo pack has unexpected episode IDs: {path}")
    return path, selected


def checkpoint_demo_ids(checkpoint):
    meta = {key: checkpoint[key] for key in ("settings", "demo_episode_ids", "train_episode_ids")
            if key in checkpoint}
    meta.update(checkpoint.get("meta") or {})
    try:
        return demo_ids(meta)
    except ValueError:
        return None


def train_on_gpu(settings, name, gpu, has_rollouts, has_demos, check=False):
    from infra.modal_app import slim_weights
    from infra.modal_sft import CPU, Tee
    if settings["mode"] == "grpo":
        from methods.grpo import train
    else:
        from scripts.posttrain import train

    start = time.perf_counter()
    log = StringIO()
    with TemporaryDirectory(prefix="modal-posttrain-") as folder:
        work = Path(folder)
        rollouts, demos = work / "rollouts", work / "demos"
        if has_rollouts:
            with ZipFile(REMOTE_DATA / "rollouts.zip") as pack:
                pack.extractall(rollouts)
        if has_demos:
            demo_pack = REMOTE_DATA / "demos.npz"
            unpack_demo_cache(demo_pack, demos, pack_manifest(demo_pack))
        args = SimpleNamespace(**settings, base=f"tiny:{REMOTE_DATA / 'base.pt'}", out=work / name,
                               rollouts=[rollouts] if has_rollouts else [], demo_cache=demos if has_demos else None,
                               demo_episodes_from_base=False, device="cuda", fp32=gpu == "T4",
                               threads=CPU, resume=False, wandb_dir=work)
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f"{name} on {torch.cuda.get_device_name()}", flush=True)
            if check:
                result = train(args, check=True)
                result["gpu_seconds"] = time.perf_counter() - start
                return result
            path = train(args)
        trained, _ = read_tiny(path)
        metrics = {}
        if args.mode == "awr":
            metrics["awr_metrics"] = trained["awr"]["metrics"]
        if args.mode == "grpo":
            metrics["grpo_metrics"] = trained["meta"]["grpo"]
        if args.mode == "recap":
            metrics["recap"] = trained["meta"]["recap"]
        slim = slim_weights(trained)
        slim.update(step=trained["step"], meta=trained["meta"])
        payload = BytesIO()
        torch.save(slim, payload)
        offline = None
        if args.wandb == "offline":
            archive = shutil.make_archive(str(work / "wandb-offline"), "zip", work / "wandb")
            offline = Path(archive).read_bytes()
    return payload.getvalue(), log.getvalue(), offline, time.perf_counter() - start, metrics


def load_training_result(out):
    """The checkpoint is written last and commits the log and receipt."""
    out = Path(out)
    if not (out / "latest.pt").is_file():
        return None
    if not (out / "train.log").is_file():
        raise FileNotFoundError(out / "train.log")
    return json.loads((out / "training.json").read_text())


def run_modal_posttrain(args, *, quiet=False, check=False):
    from infra.modal_app import import_modal, slim_weights

    modal = import_modal()
    from infra.modal_sft import CPU, CPU_RATE, GPU_RATES, MEMORY_MIB, MEMORY_RATE, training_image, wandb_secrets

    gpu = args.gpu.upper()
    out = None if check else Path(args.out).expanduser().resolve()
    if gpu not in GPU_RATES:
        raise ValueError("--gpu must be T4, L4 or A10G")
    kind, _, source = args.base.partition(":")
    if kind != "tiny" or not source:
        raise ValueError("Modal post-training requires --base tiny:PATH")
    if args.mode == "grpo" and not check and gpu != "L4":
        raise ValueError("Run GRPO updates on L4")
    offline_mode = args.mode in OFFLINE_MODES
    if offline_mode:
        if (check or gpu != "L4" or not args.recap_run or args.rollouts or not args.demo_cache
                or args.value_steps <= 0 or any(getattr(args, k) != v for k, v in OFFLINE_SETTINGS.items())):
            raise ValueError("Use L4, --recap-run and demo replay with 400 updates, batch 64, demo fraction .25, "
                             "LR 1e-4, freeze vision+prefix, and EMA .999 for both offline arms")

    with (nullcontext() if check else output_lock(out)), TemporaryDirectory(prefix="posttrain-packs-") as folder:
        if out is not None and (out / "latest.pt").exists():
            raise FileExistsError(f"{out / 'latest.pt'} exists. Choose another --out.")
        work = Path(folder)
        ckpt, digest = read_tiny(source)
        ids = checkpoint_demo_ids(ckpt)
        slim = slim_weights(ckpt)
        if ids is not None:
            slim["meta"] = {"demo_episode_ids": ids}
        torch.save(slim, work / "base.pt")
        del ckpt, slim

        use_demos = not check and (args.mode == "demo" or args.demo_frac > 0)
        use_rollouts = check or (args.mode != "demo" and args.demo_frac < 1)
        metadata = dict(base_sha256=digest, rollout_episodes=0, kept_decisions=0,
                        rollout_pack_bytes=0, demo_pack_bytes=0)
        if use_rollouts:
            pack_start = time.perf_counter()
            if offline_mode:
                metadata.update(build_rollout_pack(args.rollouts, args.mode, work / "rollouts.zip", quiet=quiet,
                                                   recap_run=args.recap_run, base_sha256=digest))
            else:
                metadata.update(build_rollout_pack(args.rollouts, args.mode, work / "rollouts.zip", quiet=quiet))
            metadata["rollout_pack_seconds"] = time.perf_counter() - pack_start
            if not metadata["kept_decisions"]:
                raise ValueError(f"No rollout decisions available for mode={args.mode}")
        demo_pack = None
        if use_demos:
            grouped = getattr(args, "grouped_vla", False)
            fixed = getattr(args, "fixed_demo_ids", None) if grouped else ids
            demo_pack, selected = cached_demo_pack(args.demo_cache, args.replay_demos_per_task, args.seed,
                                                    fixed, restrict_to=ids if grouped else None, quiet=quiet)
            metadata.update(demo_pack_bytes=demo_pack.stat().st_size, replay_episode_ids=selected)
            if offline_mode:
                metadata["demo_pack_sha256"] = checkpoint_digest(demo_pack)
        for name, empty in (("trained_shard_ids", []), ("trained_shard_sha256", {}), ("replay_episode_ids", [])):
            expected = getattr(args, f"expected_{name}", None)
            if expected is not None and expected != metadata.get(name, empty):
                raise ValueError(f"RFT data lineage mismatch for {name}")

        image = (training_image(MICROVLA_ROOT, ("torchvision", "lerobot", "gymnasium", "opencv-python-headless"))
                 .apt_install("libglib2.0-0")
                 .add_local_python_source("infra.modal_posttrain", "infra.modal_app", "infra.modal_sft",
                                          "infra.spend", "scripts.posttrain", "core.common", "core.policies",
                                          "core.replay", "core.rollout", "core.envs", "core.value",
                                          "core.update_audit", "methods.sft", "methods.awr", "methods.rft",
                                          "methods.grpo", "methods.recap", "methods.recap_policy")
                 .add_local_file(MICROVLA_ROOT / "train.py", "/opt/microvla/train.py")
                 .add_local_file(MICROVLA_ROOT / "bench/__init__.py", "/opt/microvla/bench/__init__.py")
                 .add_local_file(MICROVLA_ROOT / "bench/eval_libero.py", "/opt/microvla/bench/eval_libero.py"))
        for path in sorted(work.iterdir()):
            image = image.add_local_file(path, str(REMOTE_DATA / path.name), copy=False)
        if demo_pack is not None:
            image = image.add_local_file(demo_pack, str(REMOTE_DATA / "demos.npz"), copy=False)
        app = modal.App("microvla-posttrain")
        remote = app.function(image=image, gpu=gpu, cpu=CPU, memory=MEMORY_MIB, timeout=GPU_TIMEOUT,
                              secrets=wandb_secrets(args.wandb), serialized=True)(train_on_gpu)
        settings = dict(mode="grpo", seed=args.seed, wandb="disabled") if check else {
            key: getattr(args, key) for key in (
            "mode", "steps", "lr", "batch_size", "ema", "freeze", "demo_frac", "seed", "save_every", "wandb", "group")}
        if args.mode == "grpo":
            from methods.grpo import GRPO_SETTINGS
            from core.policies import FLOW_SDE

            settings.update(behavior_sha256=digest, sde=getattr(args, "sde", FLOW_SDE),
                            **{key: getattr(args, key, val) for key, val in GRPO_SETTINGS.items()})
        if getattr(args, "grouped_vla", False) and args.mode == "rft":
            settings["rollout_action_shape"] = (16, 7)
        if args.mode == "awr":
            settings.update({key: getattr(args, key) for key in AWR_DEFAULTS})
        if offline_mode:
            settings.update(value_steps=args.value_steps, original_base_sha256=digest)
            metadata["config"] = {key: settings[key] for key in ("mode", "seed", *OFFLINE_SETTINGS)}
        rate = GPU_RATES[gpu] / 3600 + CPU * CPU_RATE + MEMORY_MIB / 1024 * MEMORY_RATE
        with reserve(getattr(args, "spend_cap", DEFAULT_CAP), GPU_TIMEOUT * rate * MARGIN,
                     app_name=app.name) as receipt:
            tick = time.perf_counter()
            with (nullcontext() if quiet else modal.enable_output()), app.run():
                if check:
                    setup_seconds = time.perf_counter() - tick
                    result = remote.remote(settings, "grpo-check", gpu, use_rollouts, use_demos, True)
                else:
                    checkpoint, log, offline, seconds, metrics = remote.remote(
                        settings, out.name, gpu, use_rollouts, use_demos)
            receipt((result["gpu_seconds"] if check else seconds) * rate)
        if check:
            result.update(rollout_pack_bytes=metadata["rollout_pack_bytes"],
                          rollout_pack_seconds=metadata["rollout_pack_seconds"],
                          modal_app_setup_seconds=setup_seconds)
            print(json.dumps(result, indent=2), flush=True)
            return result

        cost = seconds * rate
        metadata.update(gpu=gpu, gpu_seconds=seconds, modal_cost=cost)
        if args.mode == "grpo":
            metadata["config"] = {key: settings[key] for key in ("lr", *GRPO_SETTINGS)}
        if offline_mode:
            metadata["checkpoint_sha256"] = sha256(checkpoint).hexdigest()
        metadata.update(metrics)
        if offline is not None:
            with atomic_write(out / "wandb-offline.zip", "wb") as output:
                output.write(offline)
        for name, mode, content in (("train.log", "w", log),
                                    ("training.json", "w", json.dumps(metadata, indent=2) + "\n"),
                                    ("latest.pt", "wb", checkpoint)):
            with atomic_write(out / name, mode) as output:
                output.write(content)
    if not quiet:
        print(f"Wrote {out} in {seconds:.1f} GPU seconds, estimated compute ${cost:.4f} ({gpu} + CPU/memory)",
              flush=True)
    return metadata


def run_modal_dsrl(args, *, quiet=False):
    """Send only the compact replay and the behavior head to a CPU-only Modal function."""
    from methods.dsrl import train_on_cpu
    from infra.modal_app import import_modal, slim_checkpoint
    from infra.modal_sft import CPU_RATE, MEMORY_RATE, training_image
    from core.policies import checkpoint_digest, dsrl_digest, dsrl_paths

    modal = import_modal()
    cpu, memory = 4, 6144
    out = Path(args.out)
    base, noise = dsrl_paths(args.base)
    base_digest = checkpoint_digest(base)
    with output_lock(out), TemporaryDirectory(prefix="dsrl-pack-") as folder:
        if (out / "latest.pt").exists():
            raise FileExistsError(out / "latest.pt")
        work = Path(folder)
        snapshot = work / "noise.pt"
        shutil.copyfile(noise, snapshot)
        behavior_digest = dsrl_digest(base_digest, checkpoint_digest(snapshot))
        metadata = build_rollout_pack(args.rollouts, "dsrl", work / "rollouts.zip", quiet=quiet)
        if not metadata["kept_decisions"]:
            raise ValueError("No DSRL rollout decisions available")

        # The CPU actor is small. The full frozen VLA is mounted for action-prefix diagnostics.
        with_images = getattr(args, "record_images", False)
        if with_images:
            slim_checkpoint(base, work / "base.pt")
            image = training_image(MICROVLA_ROOT, ("torchvision", "lerobot", "gymnasium", "opencv-python-headless"))
            image = image.apt_install("libglib2.0-0")
        else:
            lock = tomllib.loads((MICROVLA_ROOT / "uv.lock").read_text())
            versions = {package["name"]: package["version"] for package in lock["package"]}
            image = (modal.Image.debian_slim(python_version="3.12")
                     .pip_install(f"torch=={versions['torch']}+cpu", index_url="https://download.pytorch.org/whl/cpu",
                                  extra_index_url="https://pypi.org/simple")
                     .pip_install(f"numpy=={versions['numpy']}", f"pillow=={versions['pillow']}")
                     .env({"MICROVLA_ROOT": "/opt/microvla"}))
        image = (image.add_local_python_source("methods.dsrl", "methods.grpo", "methods.rft", "core.common",
                                               "core.replay", "core.rollout", "core.policies", "core.envs",
                                               "core.update_audit", "infra.spend")
                 .add_local_file(MICROVLA_ROOT / "train.py", "/opt/microvla/train.py")
                 .add_local_file(MICROVLA_ROOT / "bench/__init__.py", "/opt/microvla/bench/__init__.py")
                 .add_local_file(MICROVLA_ROOT / "bench/eval_libero.py", "/opt/microvla/bench/eval_libero.py"))
        for path in sorted(work.iterdir()):
            image = image.add_local_file(path, str(REMOTE_DATA / path.name), copy=False)
        app = modal.App("microvla-dsrl")
        remote = app.function(image=image, cpu=cpu, memory=memory, timeout=DSRL_TIMEOUT, serialized=True)(train_on_cpu)
        settings = dict(seed=args.seed, lr=args.lr, beta=args.dsrl_beta, epochs=args.dsrl_epochs,
                        batch_size=args.batch_size, max_steps=args.steps, clip=args.dsrl_clip,
                        kl_max=args.dsrl_kl_max, fixed_std=args.dsrl_fixed_std, threads=cpu)
        rate = cpu * CPU_RATE + memory / 1024 * MEMORY_RATE
        with reserve(getattr(args, "spend_cap", DEFAULT_CAP), DSRL_TIMEOUT * rate * MARGIN,
                     app_name=app.name) as receipt:
            with (nullcontext() if quiet else modal.enable_output()), app.run():
                checkpoint, metrics, history, seconds = remote.remote(str(REMOTE_DATA), behavior_digest, settings)
            receipt(seconds * rate)
        metadata.update(base_sha256=base_digest, behavior_sha256=behavior_digest, cpu_seconds=seconds,
                        modal_cost=seconds * (cpu * CPU_RATE + memory / 1024 * MEMORY_RATE),
                        dsrl_metrics={f"dsrl/{key}": value for key, value in metrics.items()})
        log = "".join(json.dumps(row, allow_nan=False) + "\n" for row in history)
        for name, mode, content in (("train.log", "w", log),
                                    ("training.json", "w", json.dumps(metadata, indent=2) + "\n"),
                                    ("latest.pt", "wb", checkpoint)):
            with atomic_write(out / name, mode) as output:
                output.write(content)
    return metadata


def add_modal_args(parser, *, grpo=False, dsrl=False, offline=False):
    parser.add_argument("--base", required=True, help="tiny:PATH checkpoint")
    parser.add_argument("--demo-cache", type=Path, default=DEMO_CACHE)
    parser.add_argument("--replay-demos-per-task", type=int, default=5)
    parser.add_argument("--gpu", type=str.upper, choices=("T4", "L4", "A10G"), default="L4")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    add_training_args(parser, grpo=grpo, dsrl=dsrl, offline=offline)
    if grpo:
        from methods.grpo import GRPO_SETTINGS, MAX_PASSES

        parser.add_argument("--grpo-rollout-batch", type=int, default=GRPO_SETTINGS["grpo_rollout_batch"])
        parser.add_argument("--grpo-demo-batch", type=int, default=GRPO_SETTINGS["grpo_demo_batch"])
        parser.add_argument("--grpo-passes", type=int, choices=range(1, MAX_PASSES + 1),
                            default=GRPO_SETTINGS["grpo_passes"], help="shuffled passes over each GRPO collection")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_modal_args(parser, offline=True)
    parser.add_argument("--rollouts", type=Path, nargs="+", default=[])
    parser.add_argument("--recap-run", type=Path, help="recorded run supplying all four offline pools")
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), nargs="?", const="online",
                        default="disabled")
    parser.add_argument("--group", default="posttrain")
    args = parser.parse_args(argv)
    validate_training_args(parser, args)
    if args.replay_demos_per_task < 1:
        parser.error("--replay-demos-per-task must be positive")
    if args.recap_run and args.mode not in OFFLINE_MODES:
        parser.error("--recap-run requires --mode recap or matched-rft")
    return run_modal_posttrain(args)


if __name__ == "__main__":
    main()
