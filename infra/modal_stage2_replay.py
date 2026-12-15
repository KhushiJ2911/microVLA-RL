"""Compare CPU inference in the collection and L4 worker environments before the first update."""
from pathlib import Path
import time

# The protocol and evidence modules transitively import Torch. Load them only on use.
from core.common import microvla_root
from core.stage2_layout import input_path
from core.stage_test_evidence import source_tree_hash, verify_worker_source
from infra.modal_app import RolloutConfig, image_for, modal, pin_stage2_cpu_env, stage2_cpu_runtime
from infra.modal_stage2 import CPU, MEMORY_MIB, RATE
from infra.spend import MARGIN, assert_no_failure, reserve, stage_app_name


ROOT = Path("/opt/replay-fixture")
TIMEOUT = 300


def edit_vectors():
    from core.stage2_euler_data import edit_hashes

    runtime = stage2_cpu_runtime()
    seeds = [0, 1, 2**32 - 1, 2**32, 2**63, 2**64 - 1, *(i * 0x9e3779b97f4a7c15 % 2**64 for i in range(2, 60))]
    return dict(runtime=runtime, chunk_seeds=seeds, hashes=edit_hashes(seeds))


def edit_worker(source_files):
    pin_stage2_cpu_env()
    started = time.perf_counter()
    source = verify_worker_source(source_files)
    return dict(source_sha256=source, vectors=edit_vectors(), seconds=time.perf_counter() - started)


def require_edit_agreement(path, source):
    from core import stage2_protocol as s

    receipt = s.read_sealed(path)
    host, worker = receipt["host"], receipt["worker"]
    if (worker["source_sha256"] != source or host != edit_vectors()
            or any(host[key] != worker["vectors"][key] for key in ("chunk_seeds", "hashes"))
            or any(host["runtime"][key] != worker["vectors"]["runtime"][key]
                   for key in ("env", "threads", "precision"))):
        raise ValueError("Stage 2 host and pinned worker edit noise disagree")


def check_host_edits(out, cap, source_files):
    from core import protocols as p

    path = out / "agreement.json"
    if not path.exists():
        host = edit_vectors()
        config = RolloutConfig()
        app = modal.App(stage_app_name("microvla-stage2-edit-noise"))
        image = image_for(microvla_root(), None, config, source_files=source_files)
        worker = app.function(image=image, cpu=config.cpu, memory=config.memory, timeout=TIMEOUT,
                              single_use_containers=True, retries=0, serialized=True)(edit_worker)
        rate = config.hourly_cost / 3600
        with reserve(cap, TIMEOUT * rate * MARGIN, app_name=app.name) as charge:
            with modal.enable_output(), charge.run(app):
                assert_no_failure()
                result = worker.remote(source_files)
            p.write_manifest(path, p.seal_manifest(app=app.name, host=host, worker=result))
            require_edit_agreement(path, source_tree_hash(manifest=source_files))
            charge.succeeded(result["seconds"] * rate)
    else:
        require_edit_agreement(path, source_tree_hash(manifest=source_files))


def singleton_hashes(root, digests):
    import numpy as np
    import torch
    from core import stage2_protocol as s
    from core.policies import load_policy
    from core.rollout import edit_draw, edit_seed
    from core.stage2_euler_data import OBS
    from methods.stage2_euler_policy import tensor_hash

    if any(s.digest(root / name) != digest for name, digest in digests.items()):
        raise ValueError("Cross-worker replay artifact digest mismatch")
    keys = s.read_sealed(root / "gate-keys.json")["decisions"]
    with np.load(root / "gate.npz", allow_pickle=False) as pack:
        observations = {key: torch.from_numpy(pack[key]) for key in OBS}
    if len(keys) != 64 or any(len(value) != 64 for value in observations.values()):
        raise ValueError("Expected the full deployment gate pack")
    hashes = {}
    for method in s.EULER_METHODS:
        policy = load_policy(f"stage2-euler:{root / (method + '.pt')}", "cpu")
        if policy.name != method or policy.checkpoint_sha256 != digests[method + ".pt"]:
            raise ValueError("Unexpected cross-worker deployment")
        hashes[method] = []
        for i, key in enumerate(keys):
            batch = {field: values[i:i+1] for field, values in observations.items()}
            seed = key["chunk_seed"]
            if key["edit_seed"] != edit_seed(seed):
                raise ValueError("Invalid gate edit key")
            noise = policy.sample_noise(1, torch.Generator().manual_seed(seed))
            proposal, commands, record = policy.act(batch, noise=noise, task_ids=[key["task"]],
                                                    edit_noise=edit_draw(key["edit_seed"]), record=True)
            # Include every candidate, both twins, winners and Gaussian statistics as well as actions.
            hashes[method].append(tensor_hash(dict(record, proposal=proposal, commands=torch.from_numpy(commands))))
        del policy
    return hashes


def replay_worker(digests, source_files):
    pin_stage2_cpu_env()
    start = time.perf_counter()
    source = verify_worker_source(source_files)
    import torch
    from core.rollout import host_cpu

    runtime = stage2_cpu_runtime()
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    if gpu and "L4" not in gpu:
        raise ValueError("Unexpected GPU for the Stage 2 replay fixture")
    hashes = singleton_hashes(ROOT, digests)
    return dict(role="l4" if gpu else "collector", gpu=gpu, source_sha256=source, artifacts=digests,
                cpu_inference=runtime, host_cpu=host_cpu(),
                hashes=hashes, worker_seconds=time.perf_counter() - start)


def check_replay_worker(role, worker, digests, source):
    from core import stage2_protocol as s, stage_evidence

    if (worker["role"] != role or worker["source_sha256"] != source or worker["artifacts"] != digests
            or set(worker["hashes"]) != set(s.EULER_METHODS)
            or any(len(rows) != 64 or not all(map(stage_evidence.is_digest, rows))
                   for rows in worker["hashes"].values())):
        raise ValueError("Stage 2 cross-worker CPU replay mismatch")


def check_replay(results, digests, source):
    for role in ("collector", "l4"):
        check_replay_worker(role, results[role], digests, source)
    cpu, l4 = results["collector"], results["l4"]
    if cpu["cpu_inference"] != l4["cpu_inference"] or cpu["hashes"] != l4["hashes"]:
        raise ValueError("Stage 2 cross-worker CPU replay mismatch")


def cross_worker_replay(out, args, cap, source_files):
    from core import protocols as p, stage2_protocol as s

    digests = args["digests"]
    names = {"gate.npz", "gate-keys.json", *(method + ".pt" for method in s.EULER_METHODS)}
    if names != digests.keys() or names != args["paths"].keys():
        raise ValueError("Cross-worker replay requires the gate and every Euler deployment")
    source = source_tree_hash(manifest=source_files)
    files = [(input_path(args["paths"][name]), str(ROOT / name)) for name in sorted(names)]
    if any(s.digest(path) != digests[Path(target).name] for path, target in files):
        raise ValueError("Cross-worker replay inputs changed before submission")
    image = image_for(microvla_root(), None, files=files, source_files=source_files)
    config = RolloutConfig()
    workers = (("collector", None, config.cpu, config.memory, config.hourly_cost / 3600),
               ("l4", "L4", CPU, MEMORY_MIB, RATE))
    paths = {role: out / f"{role}.json" for role, *_ in workers}
    results = {role: s.read_sealed(path) for role, path in paths.items() if path.exists()}
    if len(results) == len(workers):
        check_replay(results, digests, source)
    for role, gpu, cores, memory, rate in workers:
        if role in results:
            continue
        app = modal.App(stage_app_name("microvla-stage2-replay", "-" + role))
        worker = app.function(image=image, gpu=gpu, cpu=cores, memory=memory, timeout=TIMEOUT,
                              single_use_containers=True, retries=0, serialized=True)(replay_worker)
        with reserve(cap, TIMEOUT * rate * MARGIN, app_name=app.name) as charge:
            with modal.enable_output(), charge.run(app):
                assert_no_failure()
                result = worker.remote(digests, source_files)
            results[role] = p.seal_manifest(**result, app=app.name)
            p.write_manifest(paths[role], results[role])
            if len(results) == len(workers):
                check_replay(results, digests, source)
            else:
                check_replay_worker(role, result, digests, source)
            charge.succeeded(result["worker_seconds"] * rate)
    p.write_manifest(out / "replay.json", p.seal_manifest(
        source_sha256=source, artifacts=digests, workers={role: row["sha256"] for role, row in results.items()}))
