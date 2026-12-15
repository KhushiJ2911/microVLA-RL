"""Pack local replay data and run TinyVLA post-training on an ephemeral Modal GPU."""
import argparse
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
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

from core import protocols
from core.common import DEMO_CACHE, MICROVLA_ROOT, atomic_write, stage2_worker_entries
from core import stage_wandb
from core.policies import checkpoint_digest, read_tiny, tiny_policy_spec
from core.replay import RolloutReplay, demo_ids
from infra.spend import DEFAULT_CAP, MARGIN, assert_no_failure, ledger_path, record_failure, reserve, stage_app_name, stage_step
from methods import rft
from methods.awr import DEFAULTS as AWR_DEFAULTS
from methods.progress import version_sha256
from methods.recap import OFFLINE_MODES, REPLAY_INDEX, pack_gate_decisions, read_pool, read_stage_pool, stage_recording
from methods.sft import output_lock, pack_manifest, pack_subset, select_episodes, unpack_demo_cache
from scripts.posttrain import GateFailure, add_training_args, validate_training_args


REMOTE_DATA = Path("/opt/posttrain-data")
GPU_TIMEOUT, DSRL_TIMEOUT = 3600, 3600
STAGE_POLICY_PRECISION = "bf16"
OFFLINE_SETTINGS = dict(steps=400, batch_size=64, demo_frac=.25, lr=1e-4, freeze="vision+prefix", ema=.999)
STAGE_MODES = protocols.STAGE_METHODS
STAGE_LRS = protocols.STAGE_LRS


def offline_settings(args, *, stage):
    fraction = 1. if args.mode == "sft-continue" else args.demo_frac
    config = {**{key: getattr(args, key) for key in OFFLINE_SETTINGS}, "demo_frac": fraction}
    expected = {**OFFLINE_SETTINGS, "demo_frac": 1. if args.mode == "sft-continue" else .25}
    if (args.steps not in (0, expected["steps"]) or args.lr not in (STAGE_LRS if stage else (expected["lr"],))
            or any(config[key] != value for key, value in expected.items() if key not in ("steps", "lr"))):
        raise ValueError("Offline training uses 400 steps (or 0 for parity), batch 64, freeze vision+prefix, "
                         "EMA .999, the shared LR grid, and demo fractions 1 for SFT and .25 for RFT and RECAP")
    if args.mode in protocols.RECAP_VARIANTS:
        if stage and (args.label_lr, args.label_dropout) != (protocols.STAGE_RECAP_LABEL_LR,
                                                            protocols.STAGE_RECAP_LABEL_DROPOUT):
            raise ValueError("Stage 1 RECAP requires label lr 1e-3 and label dropout 0.2")
        config.update(value_steps=args.value_steps, label_lr=args.label_lr, label_dropout=args.label_dropout)
        if stage:
            if args.value_steps != protocols.STAGE_RECAP_CRITIC["value_steps"]:
                raise ValueError("Stage 1 RECAP requires --value-steps=300 for the pinned critic budget")
            config.update(protocols.STAGE_RECAP_CRITIC)
    return dict(mode=args.mode, seed=args.seed, **config)


def pool_stats(pool, fingerprint):
    return dict(pool_sha256=fingerprint, pool_episodes=len(pool), pool_starts=len({ep.start for ep in pool}))


def build_rollout_pack(directories, mode, path, *, quiet=False, recap_run=None, base_sha256=None, stage_pool=None):
    """Copy compressed episode shards as-is. The worker selects the fields when reading."""
    stats, episodes = {}, None
    if stage_pool is not None or mode in OFFLINE_MODES:
        if stage_pool is None:
            pool, fingerprint = read_pool(recap_run)
            expected_digests = None
            if pool[0].behavior != base_sha256:
                raise ValueError("Offline RECAP and matched RFT must start from the recorded v1 checkpoint")
        else:
            pool, fingerprint, expected_digests = stage_pool
        stats.update(pool_stats(pool, fingerprint))
        episodes = pool if mode in protocols.RECAP_VARIANTS else rft.matched_episodes(pool)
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
            if stage_pool is not None and digests[shard.name] != expected_digests[shard.name]:
                raise ValueError(f"Stage-1 shard changed while building the rollout pack: {shard}")
        if episodes is not None:
            if len(digests) != len(shards):
                raise ValueError("Offline replay shard filenames must be unique across pools")
            pack.writestr(REPLAY_INDEX, json.dumps(dict(episodes=index, tasks=sorted({ep.task for ep in pool}),
                                                      pool_sha256=fingerprint, stage_pool=stage_pool is not None)))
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


def stage_demo_ids(cache, ids, checkpoint):
    from infra import modal_demo_cache
    from train import CAMERAS

    cache = Path(cache)
    manifest = json.loads((cache / "manifest.json").read_text())
    fingerprint = checkpoint.get("cache_fingerprint")
    size = checkpoint["config"]["image_size"]
    if manifest.get("image_size") != size:
        raise ValueError(f"Stage 1 demo cache must match v1's {size} px image size "
                         f"(cache image size {manifest.get('image_size')})")
    computed = modal_demo_cache.manifest_fingerprint(manifest)
    if computed == manifest.get("fingerprint") == fingerprint:
        admission = "fingerprint"
    else:
        if any(checkpoint.get(key) is None or manifest.get(key) != checkpoint[key] for key in ("norm", "tokenizer")):
            raise ValueError("Stage 1 demo cache must match v1's recomputed fingerprint or its normalization "
                             "and tokenizer exactly")
        reference = modal_demo_cache.read_reference(modal_demo_cache.REFERENCE_CACHE / "manifest.json")
        if not modal_demo_cache.matches_reference_episodes(manifest, reference):
            raise ValueError("Stage 1 demo cache episodes and validation split must match the pinned Spatial reference")
        modal_demo_cache.validate_pixel_check(cache, computed, CAMERAS)
        admission = "content"
    if ids is None:
        ids = sorted({ep["episode_index"] for ep in manifest["identity"]["episodes"]} - set(manifest["val_episodes"]))
    return ids, admission


def train_on_gpu(settings, name, gpu, has_rollouts, has_demos, check=False):
    if settings.get("stage2_dense"):
        raise ValueError("Stage 2 RECAP-dense requires a claimed worker entry")
    return _train_on_gpu(settings, name, gpu, has_rollouts, has_demos, check, metrics={})


def _train_on_gpu(settings, name, gpu, has_rollouts, has_demos, check, *, metrics):
    if settings.get("stage_pool") and settings.get("progress_sha256") != version_sha256():
        raise ValueError("Modal worker progress implementation differs from the Stage 1 receipt")
    from infra.modal_app import slim_weights
    from infra.modal_sft import CPU, Tee
    if settings["mode"] == "grpo":
        from methods.grpo import train
    else:
        from scripts.posttrain import train

    start = time.perf_counter()
    if settings.get("stage2_dense"):
        if any(checkpoint_digest(REMOTE_DATA / name) != expected
               for name, expected in settings["stage2_asset_digests"].items()):
            raise ValueError("Stage 2 RECAP-dense worker input digest mismatch")
    log = StringIO()
    prefix = (f"stage2-dense-host-{settings.get('host_attempt', 1)}-entry-{stage2_worker_entries(metrics)}-"
              if settings.get("stage2_dense") else "modal-posttrain-")
    with TemporaryDirectory(prefix=prefix) as folder:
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
                               gate_pack=REMOTE_DATA / "gate-decisions.npz",
                               demo_episodes_from_base=False, device="cuda", fp32=gpu == "T4",
                               threads=CPU, resume=False, wandb_dir=work)
        stage_metrics = None
        if getattr(args, "stage_pool", False):
            stage_metrics = args.stage_metrics = stage_wandb.FitMetrics()
            args.gpu_started = start
            args.gpu_seconds_cap = GPU_TIMEOUT
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f"{name} on {torch.cuda.get_device_name()}", flush=True)
            if check:
                result = train(args, check=True)
                result["gpu_seconds"] = time.perf_counter() - start
                return result
            try:
                path = train(args)
            except GateFailure as failure:
                metrics.update(failure.receipt)
                if stage_metrics is not None:
                    metrics["_stage_metrics"] = vars(stage_metrics)
                return None, log.getvalue(), None, time.perf_counter() - start, metrics
        trained, _ = read_tiny(path)
        if args.mode == "awr":
            metrics["awr_metrics"] = trained["awr"]["metrics"]
        if args.mode == "grpo":
            metrics["grpo_metrics"] = trained["meta"]["grpo"]
        if args.mode in protocols.RECAP_VARIANTS:
            metrics["recap"] = trained["meta"]["recap"]
        if "gates" in trained["meta"]:
            metrics.update(gates=trained["meta"]["gates"], completed_steps=trained["step"])
        if stage_metrics is not None:
            metrics["_stage_metrics"] = vars(stage_metrics)
        slim = slim_weights(trained)
        slim.update(step=trained["step"], meta=trained["meta"])
        payload = BytesIO()
        torch.save(slim, payload)
        offline = None
        if args.wandb == "offline" and not getattr(args, "stage_pool", False):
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


def publish_training_result(out, metadata, log, checkpoint, *, excluded=False, saved_checkpoint=None):
    with atomic_write(out / "train.log", "w") as output:
        output.write(log)
    with atomic_write(out / "training.json", "w") as output:
        json.dump(metadata, output, indent=2, allow_nan=False)
        output.write("\n")
    if metadata.get("gates", {}).get("passed") is False:
        if excluded:
            return
        raise SystemExit(f"{metadata['gates']['reason']}. See {out / 'training.json'}.")
    if checkpoint is None:
        raise RuntimeError("Training returned no checkpoint")
    if saved_checkpoint is not None:
        (out / "latest.pt").hardlink_to(saved_checkpoint)
        return
    with atomic_write(out / "latest.pt", "wb") as output:
        output.write(checkpoint)


def publish_stage_fit(args, out, locks, metadata, compute, telemetry):
    from core.stage_reporting import fit_payload

    variant = ("smoke" if getattr(args, "smoke_gates", False) else "zero" if not args.steps else
               "pilot" if args.seed == protocols.STAGE_SEEDS[0] else "primary")
    axes = {metric: "policy/step" for metric in ("policy/*", "compute/gpu_seconds", "compute/gpu_seconds_cap")}
    for fold in range(protocols.STAGE_RECAP_CRITIC["critic_folds"]):
        axes[f"critic/fold_{fold}/*"] = f"critic/fold_{fold}/step"
    stage_wandb.publish(args, out, lambda: fit_payload(args, variant, locks, metadata, compute, telemetry),
                        axes=axes, capture_warnings=telemetry.get("warnings", ()),
                        local_only=metadata.get("gates", {}).get("passed") is False)


def stage_fit_gate(out, metrics, checkpoint, seconds, steps, *, excludable_mode=None):
    from core.stage_evidence import is_flip_failure

    gate = metrics.get("gates", {})
    if seconds > GPU_TIMEOUT:
        gate = dict(gate, passed=False, reason=f"Stage 1 exceeded the {GPU_TIMEOUT}-second GPU time cap")
    elif is_flip_failure(excludable_mode, steps, gate):
        if checkpoint is None and metrics.get("completed_steps") == steps:
            return gate
        gate = dict(gate, reason="inconsistent RECAP flip-gate evidence")
    elif not (gate.get("passed") is False and gate.get("reason")) and (
            gate.get("passed") is not True or checkpoint is None or metrics.get("completed_steps") != steps):
        gate = dict(gate, passed=False, reason="missing passed action gates or complete checkpoint")
    if gate["passed"] is False:
        record_failure(f"{gate['reason']}. See {out / 'training.json'}.", step="fit")
    return gate


def run_modal_posttrain(args, *, quiet=False, check=False, stage2_dense=None, source_files=None):
    from core import stage_evidence, stage_exclusions
    from infra import stage2_host
    from infra.modal_app import (MAX_ENTRIES, fit_charge_seconds, import_modal, slim_weights,
                                 stage2_dense_worker, submit_stage2_fit)

    from infra.modal_sft import CPU, CPU_RATE, GPU_RATES, MEMORY_MIB, MEMORY_RATE, training_image, wandb_secrets

    from core.stage2_layout import RUN as STAGE2_RUN, check_destination
    from core.stage_test_evidence import source_tree_hash, stage2_worker_image

    if not check:
        check_destination(args.out, stage2=stage2_dense is not None)
    if stage2_dense is not None and (source_files is None
                                     or source_tree_hash(manifest=source_files) != stage2_dense["source_sha256"]):
        raise ValueError("Stage 2 RECAP-dense source differs from preflight")
    gpu = args.gpu.upper()
    out = None if check else Path(args.out).expanduser().resolve()
    if gpu not in GPU_RATES:
        raise ValueError("--gpu must be T4, L4 or A10G")
    kind, _, source = args.base.partition(":")
    if kind != "tiny" or not source:
        raise ValueError("Modal post-training requires --base tiny:PATH")
    if args.mode == "grpo" and not check and gpu != "L4":
        raise ValueError("Run GRPO updates on L4")
    pool_dir = getattr(args, "pool", None)
    stage = pool_dir is not None
    practice = getattr(args, "gate_decisions", None)
    smoke = bool(getattr(args, "smoke_gates", False))
    if stage and (not getattr(args, "locks", None) or bool(practice) == smoke):
        raise ValueError("Stage 1 requires --locks and exactly one of --gate-decisions or --smoke-gates")
    if stage and args.seed not in (stage_exclusions.PILOT, *protocols.ANALYSIS_SEEDS):
        raise ValueError("Training requires a Stage 1 pilot or analysis seed")
    demo_only = args.mode in ("demo", "sft-continue")
    offline_mode = stage or args.mode in OFFLINE_MODES
    if offline_mode:
        if check or gpu != "L4" or args.rollouts or not args.demo_cache or (not stage and not args.recap_run):
            raise ValueError("Offline training requires L4, --pool or --recap-run, and demo replay")
        config = offline_settings(args, stage=stage)
    if stage2_dense is not None and (
            check or not stage or smoke or args.mode != "recap-dense" or args.seed not in protocols.ANALYSIS_SEEDS
            or out != STAGE2_RUN / "recap-dense" / f"seed-{args.seed}"
            or any(config[key] != value for key, value in OFFLINE_SETTINGS.items())):
        raise ValueError("Invalid Stage 2 RECAP-dense destination or frozen recipe")
    locks = protocols.read_stage_locks(args.locks) if stage else None
    trial = (args.mode, args.seed, args.lr) if stage and args.steps == OFFLINE_SETTINGS["steps"] else None
    if stage2_dense is None and out is not None and stage_exclusions.registered_output(out, trial=trial, locks=locks):
        return
    selection = None
    if stage2_dense is None and stage and args.seed != stage_exclusions.PILOT and not smoke:
        selection = protocols.read_stage_selection(locks)
    recipe = args.mode
    state = stage_wandb.runner_state() if stage and not smoke else None
    telemetry_path = state / "fit-telemetry.json" if state is not None else None
    rate = GPU_RATES[gpu] / 3600 + CPU * CPU_RATE + MEMORY_MIB / 1024 * MEMORY_RATE
    allocation = GPU_TIMEOUT * (MAX_ENTRIES if stage2_dense is not None else 1)
    staging = stage2_host.staging(out) if stage2_dense is not None else out
    if stage2_dense is not None:
        attempt = stage2_host.number()
        entry = ["recap-dense", protocols.manifest_sha256(dict(out=str(out), inputs=stage2_dense,
                                                              host_attempt=attempt)), attempt]

    def dense_gate(metrics, checkpoint, seconds):
        if metrics.get("worker_source_sha256") != stage2_dense["source_sha256"]:
            raise ValueError("Stage 2 RECAP-dense worker source differs from preflight")
        return stage_fit_gate(out, metrics, checkpoint, seconds, args.steps)

    def finish_dense(metadata, checkpoint, log, seconds, metrics, gate, receipt=None):
        charged = fit_charge_seconds(metrics, seconds, GPU_TIMEOUT)
        cost = charged * rate
        if receipt is not None:
            receipt(cost)
        compute = dict(gpu=gpu, gpu_seconds=seconds, modal_cost=cost, worker_entries=metrics["worker_entries"],
                       charged_seconds=charged, rollout_pack_seconds=metadata.pop("rollout_pack_seconds"))
        telemetry = metrics.pop("_stage_metrics", {})
        metadata.update(metrics)
        metadata.update(gates=gate, qualifying=False, charged_seconds=charged)
        if gate["passed"]:
            metadata.update(checkpoint_sha256=sha256(checkpoint).hexdigest(),
                            policy_spec=tiny_policy_spec("recap", out / "latest.pt", 1.))
        with atomic_write(staging / "compute.json", "w") as output:
            json.dump(compute, output, indent=2, allow_nan=False)
            output.write("\n")
        if telemetry_path is not None:
            with atomic_write(telemetry_path, "w") as output:
                json.dump(telemetry, output)
        names = ["started.json", "compute.json", "train.log", "training.json"]
        gate_exit = None
        try:
            publish_training_result(staging, metadata, log, checkpoint, saved_checkpoint=staging / "returned.pt")
        except SystemExit as exc:
            gate_exit = exc
        else:
            validate_stage2_dense(staging, locks, args.seed, stage2_dense)
            names.append("latest.pt")
        protocols.write_manifest(staging / "result.json", protocols.seal_manifest(
            host_attempt=attempt, files={name: checkpoint_digest(staging / name) for name in names}))
        stage2_host.publish(out, names)
        if gate_exit is not None:
            raise gate_exit
        if receipt is not None:
            receipt.succeeded(cost)
        return metadata

    with (nullcontext() if check else output_lock(out)), stage_step(), ExitStack() as stack:
        # Recheck under the destination lock before creating packs or publishing output.
        if stage2_dense is None and out is not None and stage_exclusions.registered_output(out, trial=trial, locks=locks):
            return
        if selection is not None:
            stage_evidence.check_frozen_pilot_exclusions(selection, stage_exclusions.read(locks=locks))
            if selection["learning_rates"].get(recipe) != args.lr:
                raise ValueError("Training LR differs from the frozen Stage 1 selection")
        if out is not None and (out / "latest.pt").exists():
            path = out / "latest.pt"
            if state is None:
                raise FileExistsError(f"{path} exists. Choose another --out.")
            metadata = load_training_result(out)
            receipt, _ = stage_evidence.read_training(path, checkpoint_digest(path))
            if stage2_dense is not None:
                if metadata.get("host_attempt", 1) != stage2_host.number():
                    raise ValueError("Stage 2 RECAP-dense host attempt changed")
                validate_stage2_dense(out, locks, args.seed, stage2_dense)
                return metadata
            stage_evidence.validate_training(receipt, locks, seed=args.seed, steps=args.steps)
            selection_digest = selection["sha256"] if selection is not None else None
            if (receipt["recipe"] != recipe or receipt["selection_sha256"] != selection_digest
                    or any(receipt["config"].get(key) != value for key, value in config.items())
                    or checkpoint_digest(source) != protocols.V1_SHA256):
                raise ValueError(f"Completed Stage 1 fit disagrees with the requested fit: {path}")
            compute = json.loads((out / "compute.json").read_text())
            if args.wandb != "disabled" and telemetry_path.is_file():
                telemetry = json.loads(telemetry_path.read_text())
                publish_stage_fit(args, out, locks, metadata, compute, telemetry)
            print(f"Reused validated Stage 1 fit at {out}", flush=True)
            return metadata
        if stage2_dense is not None and (staging / "returned.json").exists():
            from core.stage2_protocol import read_sealed

            started = read_sealed(staging / "started.json")
            saved, checkpoint = stage2_host.read_fit_return(staging, started)
            metadata = saved["metadata"]
            if (started["inputs"] != stage2_dense or started["host_attempt"] != attempt
                    or started["worker_entry"] != entry or started["allocation_seconds"] != allocation
                    or metadata["stage2_dense"] != stage2_dense or metadata["host_attempt"] != attempt
                    or metadata["config"] != dict(config, precision=STAGE_POLICY_PRECISION, gpu_seconds_cap=GPU_TIMEOUT)
                    or (staging != out and (out / "started.json").exists()) or (out / "training.json").exists()):
                raise ValueError("Stage 2 RECAP-dense pending worker return changed on resume")
            stage2_host.remember_app(started["app_id"], started["app"], started["reservation"])
            check_dense_lineage(metadata, stage2_dense)
            gate = dense_gate(saved["metrics"], checkpoint, saved["seconds"])
            return finish_dense(metadata, checkpoint, saved["log"], saved["seconds"], saved["metrics"], gate)
        if stage2_dense is not None and ((out / "started.json").exists() or (staging / "started.json").exists()):
            raise ValueError("Unreconciled Stage 2 RECAP-dense worker attempt")
        if state is not None and (failed := out / "training.json").is_file():
            gate = json.loads(failed.read_text()).get("gates", {})
            if gate.get("passed") is False:
                raise ValueError(f"Stage 1 fit already failed its action gate. See {failed}.")
        modal = import_modal()
        prefix = f"posttrain-packs-host-{stage2_host.number()}-" if stage2_dense is not None else "posttrain-packs-"
        work = Path(stack.enter_context(TemporaryDirectory(prefix=prefix)))
        ckpt, digest = read_tiny(source)
        if stage and digest != protocols.V1_SHA256:
            raise ValueError("--base must be the preregistered v1 checkpoint")
        ids = checkpoint_demo_ids(ckpt)
        if stage:
            ids, demo_cache_admission = stage_demo_ids(args.demo_cache, ids, ckpt)
        slim = slim_weights(ckpt)
        if ids is not None:
            slim["meta"] = {"demo_episode_ids": ids}
        torch.save(slim, work / "base.pt")
        del ckpt, slim

        use_demos = not check and (demo_only or args.demo_frac > 0)
        use_rollouts = check or (not demo_only and args.demo_frac < 1)
        metadata = dict(base_sha256=digest, rollout_episodes=0, kept_decisions=0,
                        rollout_pack_bytes=0, demo_pack_bytes=0)
        stage_pool = None
        if stage:
            metadata.update(recipe=recipe, progress_sha256=version_sha256(), demo_cache_admission=demo_cache_admission)
            if selection is not None:
                metadata["selection_sha256"] = selection["sha256"]
            stage_pool = read_stage_pool(pool_dir, digest, args.seed, locks["pools"], require_flow_sde=not smoke)
            pool, fingerprint, _ = stage_pool
            metadata.update(pool_stats(pool, fingerprint))
            if not smoke:
                metadata["pool_sampler"] = "flow-sde"
            gate_episodes, practice_receipt = (pool, None) if smoke else stage_recording(practice, locks["practice"])
            gate_pack = work / "gate-decisions.npz"
            pack_gate_decisions(gate_episodes, gate_pack)
            metadata.update(gate_decisions_sha256=checkpoint_digest(gate_pack),
                            gate_decisions_source="pool-smoke" if smoke else "practice",
                            gate_recording_sha256=practice_receipt["sha256"] if practice_receipt else None,
                            practice_lock_sha256=None if smoke else locks["practice"]["sha256"],
                            pool_lock_sha256=locks["pools"]["pools"][str(args.seed)]["sha256"])
        if use_rollouts:
            pack_start = time.perf_counter()
            if offline_mode:
                metadata.update(build_rollout_pack(args.rollouts, args.mode, work / "rollouts.zip", quiet=quiet,
                                                   recap_run=args.recap_run, base_sha256=digest, stage_pool=stage_pool))
            else:
                metadata.update(build_rollout_pack(args.rollouts, args.mode, work / "rollouts.zip", quiet=quiet))
            metadata["rollout_pack_seconds"] = time.perf_counter() - pack_start
            if not metadata["kept_decisions"]:
                raise ValueError(f"No rollout decisions available for mode={args.mode}")
        demo_pack = None
        if use_demos:
            grouped = getattr(args, "grouped_vla", False)
            fixed = getattr(args, "fixed_demo_ids", None) if grouped else ids
            pack_seed = 0 if stage else args.seed
            if stage2_dense is not None:
                demo_pack = work / "demos.npz"
                selected = sorted(set(fixed))
                pack_subset(args.demo_cache, args.replay_demos_per_task, pack_seed, demo_pack,
                            episode_ids=selected, verbose=not quiet)
            else:
                demo_pack, selected = cached_demo_pack(args.demo_cache, args.replay_demos_per_task, pack_seed,
                                                        fixed, restrict_to=ids if grouped else None, quiet=quiet)
            metadata.update(demo_pack_bytes=demo_pack.stat().st_size, replay_episode_ids=selected)
            if offline_mode:
                metadata["demo_pack_sha256"] = checkpoint_digest(demo_pack)
                metadata["demo_set_id"] = sha256(json.dumps(selected).encode()).hexdigest()
                metadata["demo_episode_count"] = len(selected)
        if stage2_dense is not None:
            check_dense_lineage(metadata, stage2_dense)
            metadata["stage2_dense"] = stage2_dense
        for name, empty in (("trained_shard_ids", []), ("trained_shard_sha256", {}), ("replay_episode_ids", [])):
            expected = getattr(args, f"expected_{name}", None)
            if expected is not None and expected != metadata.get(name, empty):
                raise ValueError(f"RFT data lineage mismatch for {name}")

        packages = ("torchvision", "lerobot", "gymnasium", "opencv-python-headless")
        if stage2_dense is not None:
            image = training_image(MICROVLA_ROOT, packages, source_files=source_files).apt_install("libglib2.0-0")
            image = stage2_worker_image(image).add_local_file(MICROVLA_ROOT / "uv.lock", "/opt/microvla/uv.lock")
        else:
            image = training_image(MICROVLA_ROOT, packages).apt_install("libglib2.0-0")
            image = image.add_local_python_source("infra.modal_posttrain", "infra.modal_app", "infra.modal_sft",
                                          "infra.spend", "scripts.posttrain", "core.common", "core.stage_wandb", "core.policies",
                                          "core.replay", "core.rollout", "core.envs", "core.value",
                                          "core.protocols", "core.update_audit", "methods.sft", "methods.awr", "methods.rft",
                                          "methods.grpo", "methods.recap", "methods.recap_policy", "methods.progress")
        image = (image.add_local_file(MICROVLA_ROOT / "train.py", "/opt/microvla/train.py")
                 .add_local_file(MICROVLA_ROOT / "bench/__init__.py", "/opt/microvla/bench/__init__.py")
                 .add_local_file(MICROVLA_ROOT / "bench/eval_libero.py", "/opt/microvla/bench/eval_libero.py"))
        for path in sorted(work.iterdir()):
            image = image.add_local_file(path, str(REMOTE_DATA / path.name), copy=False)
        if demo_pack is not None and demo_pack.parent != work:
            image = image.add_local_file(demo_pack, str(REMOTE_DATA / "demos.npz"), copy=False)
        app = modal.App(stage_app_name("microvla-posttrain"))
        worker = stage2_host.protect_worker(stage2_dense_worker) if stage2_dense is not None else train_on_gpu
        delivery = dict(retries=0, single_use_containers=True, max_containers=1) if stage2_dense is not None else {}
        remote = app.function(image=image, gpu=gpu, cpu=CPU, memory=MEMORY_MIB, timeout=GPU_TIMEOUT,
                              secrets=[] if stage else wandb_secrets(args.wandb), serialized=True, **delivery)(worker)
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
            settings.update(config, original_base_sha256=digest, stage_pool=stage)
            if stage:
                settings["progress_sha256"] = metadata["progress_sha256"]
            metadata["config"] = dict(config, precision=STAGE_POLICY_PRECISION,
                                      gpu_seconds_cap=GPU_TIMEOUT) if stage else config
        if stage2_dense is not None:
            settings.update(host_attempt=attempt)
            metadata.update(host_attempt=attempt)
            settings.update(stage2_dense=True, source_files=source_files, worker_entry=entry, stage2_asset_digests={
                path.name: checkpoint_digest(path) for path in work.iterdir() if path.is_file()})
        excludable_mode = args.mode if state is not None and stage2_dense is None else None
        with reserve(getattr(args, "spend_cap", DEFAULT_CAP), allocation * rate * MARGIN,
                     app_name=app.name) as receipt:
            tick = time.perf_counter()
            with (nullcontext() if quiet else modal.enable_output()), stage2_host.run(receipt, app), stage_step():
                if stage2_dense is not None:
                    started = protocols.seal_manifest(
                        inputs=stage2_dense, worker_entry=entry, allocation_seconds=allocation,
                        host_attempt=attempt, app_id=app.app_id, app=app.name, reservation=receipt.key)
                    protocols.write_manifest(staging / "started.json", started)
                if check:
                    setup_seconds = time.perf_counter() - tick
                    assert_no_failure()
                    result = remote.remote(settings, "grpo-check", gpu, use_rollouts, use_demos, True)
                elif stage2_dense is not None:
                    checkpoint, log, offline, seconds, metrics = submit_stage2_fit(
                        remote, staging / "started.json", settings, out.name, gpu, use_rollouts, use_demos)
                    stage2_host.save_fit_return(staging, started, metrics, checkpoint,
                                                metadata=metadata, log=log, seconds=seconds)
                    gate = dense_gate(metrics, checkpoint, seconds)
                else:
                    assert_no_failure()
                    checkpoint, log, offline, seconds, metrics = remote.remote(
                        settings, out.name, gpu, use_rollouts, use_demos)
                    if stage:
                        gate = stage_fit_gate(out, metrics, checkpoint, seconds, args.steps,
                                              excludable_mode=excludable_mode)
                        if gate["passed"] is False:
                            checkpoint = None
                        metrics.update(gates=gate, qualifying=not smoke and args.steps > 0 and gate["passed"])
            if stage2_dense is not None:
                return finish_dense(metadata, checkpoint, log, seconds, metrics, gate, receipt)
            if check:
                result.update(rollout_pack_bytes=metadata["rollout_pack_bytes"],
                              rollout_pack_seconds=metadata["rollout_pack_seconds"],
                              modal_app_setup_seconds=setup_seconds)
                print(json.dumps(result, indent=2), flush=True)
                receipt.succeeded(result["gpu_seconds"] * rate)
                return result

            cost = seconds * rate
            receipt(cost)  # Keep any overrun even for a failed or excluded fit.
            compute = dict(gpu=gpu, gpu_seconds=seconds, modal_cost=cost)
            if not stage:
                metadata.update(compute)
            if args.mode == "grpo":
                metadata["config"] = {key: settings[key] for key in ("lr", *GRPO_SETTINGS)}
            telemetry = metrics.pop("_stage_metrics", {})
            metadata.update(metrics)
            if stage:
                if "rollout_pack_seconds" in metadata:
                    compute["rollout_pack_seconds"] = metadata.pop("rollout_pack_seconds")
                with atomic_write(staging / "compute.json", "w") as output:
                    json.dump(compute, output, indent=2, allow_nan=False)
                    output.write("\n")
            if offline_mode and checkpoint is not None:
                metadata["checkpoint_sha256"] = sha256(checkpoint).hexdigest()
                actual_kind = "recap" if args.mode in protocols.RECAP_VARIANTS else "tiny"
                metadata["policy_spec"] = tiny_policy_spec(actual_kind, out / "latest.pt",
                                                          1. if actual_kind == "recap" else None)
            if offline is not None:
                with atomic_write(out / "wandb-offline.zip", "wb") as output:
                    output.write(offline)
            gate_exit = None
            if telemetry_path is not None and args.wandb != "disabled":
                with atomic_write(telemetry_path, "w") as output:
                    json.dump(telemetry, output)
            try:
                excluded = stage_evidence.is_flip_failure(excludable_mode, args.steps, metadata.get("gates", {}))
                publish_training_result(staging, metadata, log, checkpoint, excluded=excluded)
            except SystemExit as exc:
                gate_exit = exc
            if gate_exit is None and not excluded and checkpoint is not None:
                receipt.succeeded(cost)
    if stage and args.wandb != "disabled":
        publish_stage_fit(args, out, locks, metadata, compute, telemetry)
    if gate_exit is not None:
        raise gate_exit
    if not quiet and not excluded:
        print(f"Wrote {out} in {seconds:.1f} GPU seconds, estimated compute ${cost:.4f} ({gpu} + CPU/memory)",
              flush=True)
    return metadata


def check_dense_lineage(training, expected):
    for name in ("pool_sha256", "demo_pack_sha256", "gate_decisions_sha256", "gate_recording_sha256",
                 "progress_sha256"):
        if training.get(name) != expected[name]:
            raise ValueError(f"Stage 2 RECAP-dense {name} differs from the verified Stage 1 inputs")


def validate_stage2_dense(out, locks, seed, expected):
    from core import stage_evidence

    checkpoint = out / "latest.pt"
    digest = checkpoint_digest(checkpoint)
    training, training_sha = stage_evidence.read_training(checkpoint, digest)
    metadata = load_training_result(out)
    entries = stage2_worker_entries(metadata)
    gates = training["gates"]
    if (metadata.get("stage2_dense") != expected
            or metadata.get("worker_source_sha256") != expected["source_sha256"]
            or stage_evidence.validate_training(training, locks, seed=seed, steps=400, stage2_dense=True) != "recap-dense"
            or training["recipe"] != "recap-dense"
            or any(training["config"].get(key) != value for key, value in OFFLINE_SETTINGS.items())
            or training["config"]["precision"] != STAGE_POLICY_PRECISION
            or training["config"]["gpu_seconds_cap"] != GPU_TIMEOUT
            or training["selection_sha256"] is not None):
        raise ValueError("Stage 2 RECAP-dense fit does not match its descriptive recipe")
    check_dense_lineage(training, expected)
    return digest, training_sha, gates, entries


def run_modal_dsrl(args, *, quiet=False):
    """Send only the compact replay and the behavior head to a CPU-only Modal function."""
    from methods.dsrl import train_on_cpu
    from infra.modal_app import import_modal, slim_checkpoint
    from infra.modal_sft import CPU_RATE, MEMORY_RATE, training_image
    from core.policies import checkpoint_digest, dsrl_digest, dsrl_paths
    from core import stage_exclusions

    cpu, memory = 4, 6144
    out = Path(args.out)
    with output_lock(out), ExitStack() as stack:
        if stage_exclusions.registered_output(out):
            return
        if (out / "latest.pt").exists():
            raise FileExistsError(out / "latest.pt")
        modal = import_modal()
        base, noise = dsrl_paths(args.base)
        base_digest = checkpoint_digest(base)
        work = Path(stack.enter_context(TemporaryDirectory(prefix="dsrl-pack-")))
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
            with (nullcontext() if quiet else modal.enable_output()), receipt.run(app):
                assert_no_failure()
                checkpoint, metrics, history, seconds = remote.remote(str(REMOTE_DATA), behavior_digest, settings)
            metadata.update(base_sha256=base_digest, behavior_sha256=behavior_digest, cpu_seconds=seconds,
                            modal_cost=seconds * (cpu * CPU_RATE + memory / 1024 * MEMORY_RATE),
                            dsrl_metrics={f"dsrl/{key}": value for key, value in metrics.items()})
            log = "".join(json.dumps(row, allow_nan=False) + "\n" for row in history)
            for name, mode, content in (("train.log", "w", log),
                                        ("training.json", "w", json.dumps(metadata, indent=2) + "\n"),
                                        ("latest.pt", "wb", checkpoint)):
                with atomic_write(out / name, mode) as output:
                    output.write(content)
            receipt.succeeded(seconds * rate)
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
    from core import stage_layout

    parser = argparse.ArgumentParser(description=__doc__)
    add_modal_args(parser, offline=True)
    parser.add_argument("--rollouts", type=Path, nargs="+", default=[])
    pool = parser.add_mutually_exclusive_group()
    pool.add_argument("--recap-run", type=Path, help="recorded phase-1 run supplying all four offline pools")
    pool.add_argument("--pool", type=Path, help="recorded stage-1 pool for --seed")
    parser.add_argument("--locks", type=Path, help="directory containing the Stage 1 locks")
    gates = parser.add_mutually_exclusive_group()
    gates.add_argument("--gate-decisions", type=Path, help="recorded v1 rollouts from the locked practice starts")
    gates.add_argument("--smoke-gates", action="store_true", help="use pool decisions for a non-qualifying smoke run")
    stage_wandb.add_args(parser, default=None)
    parser.add_argument("--group", default="posttrain")
    argv = list(sys.argv[1:] if argv is None else argv)
    with stage_step():
        args = parser.parse_args(argv)
    stage_layout.require_runner_output(args.out)
    args._stage_cli_argv = argv
    args.wandb = args.wandb or ("online" if args.pool else "disabled")
    with stage_step("fit" if args.pool else None):
        validate_training_args(parser, args)
        if args.replay_demos_per_task < 1:
            parser.error("--replay-demos-per-task must be positive")
        if args.recap_run and args.mode not in OFFLINE_MODES:
            parser.error("--recap-run requires --mode recap or matched-rft")
        if args.pool and args.mode not in STAGE_MODES:
            parser.error("--pool requires --mode sft-continue, rft, or a RECAP variant")
        if args.mode in protocols.RECAP_VARIANTS[1:] and not args.pool:
            parser.error("Dense and time-potential RECAP require a Stage 1 --pool")
        if args.mode == "sft-continue" and not args.pool:
            parser.error("--mode sft-continue requires --pool for shared lineage and gate decisions")
        if args.pool and (not args.locks or not (args.gate_decisions or args.smoke_gates)):
            parser.error("--pool requires --locks and either --gate-decisions or --smoke-gates")
        if not args.pool and (args.locks or args.gate_decisions or args.smoke_gates):
            parser.error("--locks and gate options require --pool")
        return run_modal_posttrain(args)


if __name__ == "__main__":
    main()
