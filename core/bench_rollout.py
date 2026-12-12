"""Compare Modal rollout throughput, cost and paired traces on fixed TinyVLA jobs."""
import argparse
import itertools
import json
from pathlib import Path
import tempfile
import time

from core.common import MICROVLA_ROOT, V1_CHECKPOINT
from core.rollout import index_range, job_key, make_jobs
from infra.modal_app import (MOUNTED_CHECKPOINT, RolloutConfig, modal, rollout_function,
                             rollout_reservation, slim_checkpoint)
from infra.spend import DEFAULT_CAP, assert_no_failure, reserve


ARMS = ("cpu2-old", "cpu2-on-demand", "cpu8-vector", "gpu-vector")


def run_arm(config, spec, checkpoint, jobs, shard_size, max_containers, spend_cap=DEFAULT_CAP):
    start = time.perf_counter()
    calls = [(f"tiny:{MOUNTED_CHECKPOINT}", jobs[i:i + shard_size], False, False, config)
             for i in range(0, len(jobs), shard_size)]
    rows, renderers, worker_seconds = {}, set(), 0.
    for group in itertools.batched(calls, max_containers):
        app = modal.App("microvla-rollout-bench")
        remote = rollout_function(app, MICROVLA_ROOT, checkpoint, config, max_containers=max_containers)
        with reserve(spend_cap, rollout_reservation(config, len(group)), app_name=app.name) as receipt:
            durations = []
            pending = {job_key(spec, job) for call in group for job in call[1]}
            with modal.enable_output(), receipt.run(app):
                assert_no_failure()
                for outputs, seconds, renderer in remote.starmap(group, order_outputs=False):
                    durations.append(seconds)
                    worker_seconds += seconds
                    renderers.add(json.dumps(renderer, sort_keys=True))
                    for row, _, _ in outputs:
                        key = job_key(spec, row)
                        if key in rows:
                            raise RuntimeError(f"Duplicate rollout result for {key}")
                        if key not in pending:
                            raise RuntimeError(f"Unexpected rollout result for {key}")
                        pending.remove(key)
                        rows[key] = row
            if pending or len(durations) != len(group):
                raise RuntimeError("Modal returned an incomplete benchmark wave")
            receipt.succeeded(sum(durations) * config.hourly_cost / 3600)
    if rows.keys() != {job_key(spec, job) for job in jobs}:
        raise RuntimeError("Modal returned an incomplete benchmark workload")
    return rows, time.perf_counter() - start, worker_seconds, sorted(renderers)


def compare(reference, current):
    shared_chunks = matching_noise = matching_trajectories = matching_success = 0
    for key, row in current.items():
        prior = reference[key]
        for left, right in zip(prior["noise_sha256"], row["noise_sha256"]):
            shared_chunks += 1
            matching_noise += left == right
        matching_trajectories += prior["trajectory_sha256"] == row["trajectory_sha256"]
        matching_success += prior["success"] == row["success"]
    return (f"noise {matching_noise}/{shared_chunks} shared chunks, "
            f"bitwise traces {matching_trajectories}/{len(current)}, same success {matching_success}/{len(current)}",
            matching_noise == shared_chunks, matching_trajectories == len(current))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default=f"tiny:{V1_CHECKPOINT}")
    parser.add_argument("--tasks", type=index_range, default="0-9")
    parser.add_argument("--inits", default="random:2", help="fixed random-reset seeds per task")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help="optional short smoke workload")
    parser.add_argument("--shard-size", type=int, default=10)
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    parser.add_argument("--max-containers", type=int, default=2)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--vector-cpu", type=float, default=8)
    parser.add_argument("--vector-memory", type=int, default=12288, help="MiB")
    parser.add_argument("--num-envs", type=int, default=6)
    parser.add_argument("--lp-threads", type=int, help="override llvmpipe threads per vector simulator")
    parser.add_argument("--gpu", choices=("T4", "L4"), default="T4")
    parser.add_argument("--repeat", action="store_true", help="run each arm twice to check within-arm determinism")
    args = parser.parse_args()
    if not args.policy.startswith("tiny:") or not args.inits.startswith("random:"):
        parser.error("Use a TinyVLA checkpoint and random initial states")
    if min(args.shard_size, args.max_containers, args.num_envs) < 1 or len(set(args.arms)) != len(args.arms):
        parser.error("Use positive shard, container and environment counts and distinct arms")
    jobs = make_jobs("libero_spatial", args.tasks, args.inits, args.noise_seed, args.max_steps)
    for job in jobs:
        job["_fingerprint"] = True
    vector = dict(cpu=args.vector_cpu, memory=args.vector_memory, num_envs=args.num_envs,
                  lp_threads=args.lp_threads)
    configs = {
        "cpu2-old": RolloutConfig(render_on_demand=False),
        "cpu2-on-demand": RolloutConfig(),
        "cpu8-vector": RolloutConfig(**vector),
        "gpu-vector": RolloutConfig(**vector, gpu=args.gpu),
    }
    if set(args.arms) & {"cpu8-vector", "gpu-vector"} and args.num_envs > min(args.shard_size, len(jobs)):
        parser.error("Use at least --num-envs jobs per shard for the initial vector batch")
    results = {}
    failed = False
    with tempfile.TemporaryDirectory(prefix="microvla-bench-") as folder:
        checkpoint = Path(folder) / "tiny.pt"
        slim_checkpoint(args.policy[5:], checkpoint)
        for arm in args.arms:
            config = configs[arm]
            expected_runs = 2 if args.repeat else 1
            for trial in range(1, expected_runs + 1):
                print(f"Running {arm} trial {trial} with {len(jobs)} episodes, {config.cpu:g} CPU, "
                      f"{config.memory / 1024:g} GiB, {config.num_envs} envs, "
                      f"{config.mesa_threads} llvmpipe threads, GPU {config.gpu or 'none'}", flush=True)
                rows, wall, worker_seconds, renderers = run_arm(config, args.policy, checkpoint, jobs,
                                                                args.shard_size, args.max_containers, args.spend_cap)
                cost = worker_seconds * config.hourly_cost / 3600
                print(f"{arm} trial {trial} | episodes {len(rows)} | wall {wall:.1f} s | "
                      f"worker {worker_seconds:.1f} s | est. ${cost:.5f} | ${cost / len(rows):.6f}/episode | "
                      f"successes {sum(row['success'] for row in rows.values())} | "
                      f"renderer {', '.join(renderers)}", flush=True)
                if trial == 1:
                    results[arm] = rows
                else:
                    message, noise_equal, traces_equal = compare(results[arm], rows)
                    print(f"{arm} repeat | {message}", flush=True)
                    failed |= not (noise_equal and traces_equal)
    reference = "cpu2-old" if "cpu2-old" in results else args.arms[0]
    for arm, rows in results.items():
        if arm != reference:
            message, noise_equal, traces_equal = compare(results[reference], rows)
            print(f"{arm} vs {reference} | {message}", flush=True)
            failed |= not noise_equal or (reference == "cpu2-old" and arm == "cpu2-on-demand" and not traces_equal)
    print("Estimated cost uses summed worker times and requested resources. Wall time includes Modal app startup.",
          flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
