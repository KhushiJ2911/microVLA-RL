"""Replay every v1-euler-100 decision on the CPUs of two fresh Modal workers.

Run from the project root with the smoke environment (MICROVLA_ROOT, V1, DEMOS).
    "$PY" -m scripts.euler_replay_probe --spend-cap "$CAP" --out runs/euler-replay-probe.json
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

# Keep native imports inside the worker, after the Stage 2 pins.
from core.common import DEMO_CACHE, V1_CHECKPOINT, atomic_write, microvla_root
from core.stage2_layout import RUN, check_destination, input_path
from core.stage_test_evidence import source_tree_hash, source_tree_manifest, verify_worker_source
from infra.modal_app import (STARTUP_ALLOWANCE, STAGE2_CPU_ENV, RolloutConfig, _rollout_runtime,
                             _worker_signature, claim_stage2_entry, image_for, modal, pin_stage2_cpu_env,
                             render_settings, rollout_reservation, stage2_cpu_runtime)
from infra.modal_stage2 import ASSETS, CPU, MEMORY_MIB, RATE, training_image_for
from infra.spend import MARGIN, assert_no_failure, reserve


RECORDING = RUN / "recordings/v1-euler-100"
AUDIT_ONLY = os.environ.get("EULER_PROBE_AUDIT_ONLY") == "1"
TIMEOUT = {"l4": 600, "collector": 900} if AUDIT_ONLY else {"l4": 1950, "collector": 4200}
FIELDS = ("selected_prefix", "base_prefix", "executed_actions", "features")


def probe_worker(role, run_id, inputs, config, source_files):
    started = time.perf_counter()
    pin_stage2_cpu_env()
    # This diagnostic reserves one delivery per role. Reject platform redelivery.
    if claim_stage2_entry(("euler-replay-probe", run_id, role)) != 1:
        raise RuntimeError("Unexpected Euler probe redelivery")
    source = verify_worker_source(source_files)

    import numpy as np
    import torch
    from numpy._core._multiarray_umath import __cpu_features__
    from core.rollout import host_cpu, setup_threads
    from methods.stage2_euler_policy import EulerPolicy
    from methods.stage2_euler_train import euler_audit_indices, prepare_euler_replay, replay_compatibility

    if role == "collector":
        with TemporaryDirectory() as folder:
            _rollout_runtime(config, folder)
    runtime = stage2_cpu_runtime()
    if role == "l4":
        setup_threads(2)
        torch.set_float32_matmul_precision("highest")
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    if (role == "l4" and "L4" not in (gpu or "")) or (role == "collector" and gpu is not None):
        raise RuntimeError(f"Unexpected GPU for {role}: {gpu}")
    runtime.update(cpu_capability=torch.backends.cpu.get_cpu_capability(), numpy=np.__version__,
                   numpy_avx512=sorted(k for k, v in __cpu_features__.items() if v and k.startswith("AVX512")),
                   env={key: os.environ.get(key) for key in (*STAGE2_CPU_ENV, "LP_NUM_THREADS", "MUJOCO_GL")},
                   render_env=render_settings())
    host = host_cpu(include_flags=True)
    recording = inputs["recording"]
    v1, _, policy, replay = prepare_euler_replay(inputs, ASSETS)
    if role == "l4":
        second_replay = deepcopy(replay)  # Copy before either shard cache fills.
    # Reproduce the smoke order on the main thread before splitting the remainder.
    audit = euler_audit_indices(replay, inputs["config"])
    rows = replay_compatibility(policy, replay, recording, audit, diagnose=True)
    remaining = np.setdiff1d(np.arange(recording["decisions"]), audit)
    if AUDIT_ONLY:
        remaining = remaining[:0]  # The smoke gate replays only the audit sample.
    if role == "l4":
        # The fit has four CPU cores. Use separate models (feature_cache installs
        # forward hooks) and empty, independent shard caches. Never batch rows.
        second = EulerPolicy(v1, "dsrl", policy.feature_dim, seed=inputs["config"]["seed"])
        left, right = np.array_split(remaining, 2)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(replay_compatibility, second, second_replay, recording, right, diagnose=True)
            rows.extend(replay_compatibility(policy, replay, recording, left, diagnose=True))
            rows.extend(future.result())
    else:
        rows.extend(replay_compatibility(policy, replay, recording, remaining, diagnose=True))
    rows.sort(key=lambda row: row["index"])
    return dict(role=role, gpu=gpu, source_sha256=source, host_cpu=host, runtime=runtime,
                audit_indices=audit.tolist(), seconds=time.perf_counter() - started, rows=rows)


def load_inputs(config):
    from core import protocols as p, stage2_protocol as s
    from core.stage_evidence import is_digest

    inputs = s.read_sealed(RUN / "fits/dsrl-100-1e-05/round-0/started.json")["inputs"]
    index = s.read_sealed(RECORDING / "index.json")
    receipt = s.read_sealed(RECORDING / "collection-manifest.json")
    results = (RECORDING / "results.jsonl").read_bytes()
    # The fit request excludes the large per-episode pairing vectors.
    index.pop("pairing")
    if (inputs["config"] != s.fit_config("dsrl", 100, 1e-5, 0)
            or inputs["recording"] != p.seal_manifest(**index)
            or index["producer"] != "v1" or index["sampler"] != "euler"
            or index["behavior_sha256"] != p.V1_SHA256 or inputs["actor_sha256"] != p.V1_SHA256
            or index["recording_sha256"] != receipt["sha256"] or receipt["worker"] != _worker_signature(config)
            or receipt["results_sha256"] != sha256(results).hexdigest()):
        raise ValueError("Recording or collector settings differ from the DSRL smoke inputs")
    episodes = {}
    for line in results.splitlines():
        row = json.loads(line)
        name = Path(row["trajectory"]).name
        if name in episodes or not is_digest(row["host_cpu"]["flags_sha256"]):
            raise ValueError(f"Duplicate shard or missing collector flags for {name}")
        episodes[name] = row
    order = index["shard_order"]
    if (len(order) != s.EPISODES or set(order) != episodes.keys() or len(episodes) != len(order)
            or sum(row["policy_calls"] for row in episodes.values()) != index["decisions"]):
        raise ValueError("Incomplete collector metadata")
    return inputs, [episodes[name] for name in order]


def replay_images(config, inputs, files, v1, demos):
    """Mount the same sealed smoke assets for both CPU replay diagnostics."""
    gate = RUN / "gate-decisions"
    assets = {"v1.pt": input_path(v1), "actor.pt": input_path(v1), "gate.npz": gate / "gate.npz",
              "gate-keys.json": gate / "gate-keys.json", "rollouts": RECORDING / "shards", "demos": input_path(demos)}
    fit = training_image_for(inputs, assets, files)
    mounts = [(assets[key], str(ASSETS / key)) for key in ("v1.pt", "actor.pt", "gate.npz", "gate-keys.json")]
    image = image_for(microvla_root(), assets["v1.pt"], config, files=mounts, source_files=files)
    names = set(inputs["recording"]["shards"])
    image = image.add_local_dir(assets["rollouts"], str(ASSETS / "rollouts"),
                                ignore=lambda path: Path(path).name not in names)
    return image, fit


def summarize(workers, episodes, source):
    from core.rollout import chunk_seed
    from core.update_audit import AUDIT_SIZE

    indices = workers["l4"]["audit_indices"]
    if indices != workers["collector"]["audit_indices"] or len(indices) != len(set(indices)) or len(indices) != AUDIT_SIZE:
        raise ValueError("Workers did not replay the same smoke audit")
    audit = {index: rank for rank, index in enumerate(indices)}
    rows = []
    for episode, ep in enumerate(episodes):
        for decision in range(ep["policy_calls"]):
            index = len(rows)
            rows.append(dict(index=index, episode=episode, shard=Path(ep["trajectory"]).name,
                             chunk_seed=chunk_seed(ep, decision), m=min(5, ep["episode_length"] - 5 * decision),
                             task_id=ep["task_id"], decision_index=decision, smoke_audit_rank=audit.get(index),
                             collector_host_cpu=ep["host_cpu"]))
    if AUDIT_ONLY:
        rows = [row for row in rows if row["smoke_audit_rank"] is not None]
    groups = {}
    for role, timeout in TIMEOUT.items():
        worker = workers[role]
        host = worker["host_cpu"]
        if (worker["role"] != role or worker["source_sha256"] != source or not 0 < worker["seconds"] <= timeout
                or not host["flags"] or sha256(" ".join(host["flags"]).encode()).hexdigest() != host["flags_sha256"]):
            raise ValueError(f"Invalid {role} replay worker return")
        for row, result in zip(rows, worker["rows"], strict=True):
            if any(result[key] != row[key] for key in ("index", "episode", "task_id", "decision_index", "chunk_seed", "m")):
                raise ValueError(f"Unexpected {role} replay identity at index {row['index']}")
            fields = result["fields"]
            if fields.keys() != set(FIELDS) or any(type(field["mismatch"]) is not bool or "max_abs_diff" not in field
                                                  for field in fields.values()):
                raise ValueError("Incomplete Euler comparisons")
            row[role] = dict(fields=fields, other_mismatches=result["other_mismatches"])
            pair = row["collector_host_cpu"]["flags_sha256"], host["flags_sha256"]
            if pair not in groups:
                groups[pair] = dict(collector_flags_sha256=pair[0], replay_flags_sha256=pair[1],
                                    rows=0, mismatches=dict.fromkeys(FIELDS, 0), by_worker={})
            group = groups[pair]
            if role not in group["by_worker"]:
                group["by_worker"][role] = dict(rows=0, mismatches=dict.fromkeys(FIELDS, 0))
            for counts in (group, group["by_worker"][role]):
                counts["rows"] += 1
                for key in FIELDS:
                    counts["mismatches"][key] += fields[key]["mismatch"]
    return dict(summary=list(groups.values()), decisions=len(rows), rows=rows,
                workers={role: {k: v for k, v in worker.items() if k != "rows"} for role, worker in workers.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spend-cap", type=float, required=True, help="Cumulative project cap in USD")
    parser.add_argument("--v1", type=Path, default=os.environ.get("V1", V1_CHECKPOINT))
    parser.add_argument("--demos", type=Path, default=os.environ.get("DEMOS", DEMO_CACHE))
    args = parser.parse_args()
    check_destination(args.out)
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"Refusing to overwrite {args.out}")
    config = RolloutConfig()
    estimate = (MARGIN * (TIMEOUT["l4"] + STARTUP_ALLOWANCE) * RATE
                + rollout_reservation(config, 1, TIMEOUT["collector"]))
    if not 0 < estimate <= 1:
        raise ValueError(f"Combined Euler probe reservation outside $1 budget: ${estimate:.4f}")
    inputs, episodes = load_inputs(config)
    files = source_tree_manifest()
    source = source_tree_hash(manifest=files)
    image, fit_image = replay_images(config, inputs, files, args.v1, args.demos)
    run_id = uuid4().hex
    app = modal.App(f"microvla-s2-euler-probe-{run_id[:10]}")
    options = dict(max_containers=1, single_use_containers=True, retries=0, serialized=True)
    l4 = app.function(name="euler_l4", image=fit_image, gpu="L4",
                      cpu=CPU, memory=MEMORY_MIB, timeout=TIMEOUT["l4"], **options)(probe_worker)
    collector = app.function(name="euler_collector", image=image, cpu=config.cpu, memory=config.memory,
                             gpu=config.gpu, timeout=TIMEOUT["collector"], **options)(probe_worker)
    with reserve(args.spend_cap, estimate, app_name=app.name) as receipt:
        with modal.enable_output(), receipt.run(app):
            app_id = app.app_id
            assert_no_failure()
            cpu_call = collector.spawn("collector", run_id, inputs, config, files)
            assert_no_failure()
            fit = l4.remote("l4", run_id, inputs, config, files)
            cpu = cpu_call.get()
        report = summarize(dict(l4=fit, collector=cpu), episodes, source)
        cost = fit["seconds"] * RATE + cpu["seconds"] * config.hourly_cost / 3600
        report.update(app_id=app_id, reserved_usd=estimate, estimated_worker_usd=cost, source_sha256=source,
                      recording_sha256=inputs["recording"]["recording_sha256"], config=inputs["config"])
        with atomic_write(args.out, "w", overwrite=False) as output:
            json.dump(report, output, allow_nan=False)
            output.write("\n")
        receipt.succeeded(cost)
    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote {args.out} ({app_id})")


if __name__ == "__main__":
    main()
