"""Shared LIBERO-Spatial jobs for GRPO, the RFT controls and held-out evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from core.policies import FLOW_SDE
from core.rollout import atomic_bytes, make_jobs

SUITE = "libero_spatial"
TASKS = range(10)
HARD_TASKS = (4, 5, 8, 9)
RESET_BLOCK = 2**20
DEV_START = 2**31
EPISODE_LIMIT = 220
RECAP_TEST_PER_TASK = 60  # 600 starts x 4 arms fits the ~$5 budget with v1 kept as reference
RECAP_TEST_SEED = 2026120406


def training_jobs(round_index, seed, groups=12, hard_groups=30, tasks=TASKS, max_steps=EPISODE_LIMIT, *, sde=FLOW_SDE):
    # Each round gets a disjoint seed block. Block zero is reserved for gate pilots.
    first = (round_index + 1) * RESET_BLOCK
    if not (0 <= first < DEV_START and min(groups, hard_groups) > 0 and seed >= 0):
        raise ValueError("Use round -1 for a pilot or 0–2046 for training, positive counts and a nonnegative seed")
    tasks = tuple(tasks)
    if not tasks or len(set(tasks)) != len(tasks) or any(task not in TASKS for task in tasks):
        raise ValueError("Select distinct LIBERO-Spatial tasks between 0 and 9")
    counts = [hard_groups if t in HARD_TASKS else groups for t in tasks]
    resets = iter(random.Random(seed + round_index + 1).sample(range(first, first + RESET_BLOCK), sum(counts)))
    jobs = []
    for task, count in zip(tasks, counts, strict=True):
        for _ in range(count):
            reset = next(resets)
            for replica in range(4):
                job, = make_jobs(SUITE, [task], f"random:{reset}-{reset}", 4 * seed + replica, max_steps)
                jobs.append(dict(job, group_id=f"{round_index}:{task}:{reset}", reset_seed=reset,
                                 replica_id=replica, sde=sde))
    return jobs


def evaluation_jobs(split):
    if split not in ("dev", "test"):
        raise ValueError(f"Unknown evaluation split: {split}")
    inits = "bench:0-19" if split == "dev" else "bench:20-49"
    jobs = make_jobs(SUITE, TASKS, inits, 0, EPISODE_LIMIT)
    if split == "dev":
        seeds = iter(random.Random(20261204).sample(range(DEV_START, 2**32), 40))
        for task in TASKS:
            for _ in range(4):
                reset = next(seeds)
                jobs.extend(make_jobs(SUITE, [task], f"random:{reset}-{reset}", 0, EPISODE_LIMIT))
    return [dict(job, verify_reset=True) for job in jobs]


def recap_dev_jobs():
    return [job for job in evaluation_jobs("dev") if job["task_id"] in HARD_TASKS]


def fresh_test_lock(run):
    """Derive one fixed test set and record the exact inputs to the disjointness check."""
    run = Path(run)
    training = sorted({*run.glob("grpo/round-*/manifest.json"), *run.glob("rft/round-*/manifest.json"),
                       *run.glob("grpo/round-*/collect/manifest.json"), *run.glob("rft/round-*/collect/manifest.json")})
    expected = {run / arm / f"round-{index:03d}" / "manifest.json"
                for arm, count in (("grpo", 3), ("rft", 2)) for index in range(count)}
    if not expected.issubset(training):
        raise FileNotFoundError(f"Missing training manifests: {sorted(expected - set(training))}")
    dev_and_bench = [*evaluation_jobs("dev"), *evaluation_jobs("test")]
    used = {job["init"][1] for job in dev_and_bench}
    training_resets = set()
    sources = {}
    for path in [*training, *sorted(run.glob("*/manifest.json"))]:
        data = path.read_bytes()
        jobs = json.loads(data)
        mode = training_resets if path in training else used
        for job in jobs:
            kind, seed = job["init"]
            if kind not in ("bench", "random") or not 0 <= seed < 2**32:
                raise ValueError(f"Invalid reset in {path}")
            if "reset_seed" in job and (kind != "random" or seed != job["reset_seed"]):
                raise ValueError(f"Inconsistent reset seed in {path}")
            mode.add(seed)
        sources[str(path.relative_to(run))] = dict(sha256=sha256(data).hexdigest(), jobs=len(jobs))

    forbidden = used | training_resets
    rng = random.Random(RECAP_TEST_SEED)
    count = len(TASKS) * RECAP_TEST_PER_TASK
    resets = []
    while len(resets) < count:
        reset = rng.randrange(DEV_START, 2**32)
        if reset not in forbidden:
            resets.append(reset)
            forbidden.add(reset)
    jobs = []
    for task in TASKS:
        for reset in resets[task * RECAP_TEST_PER_TASK:(task + 1) * RECAP_TEST_PER_TASK]:
            seed = int.from_bytes(sha256(f"recap-fresh-noise-v1:{task}:{reset}".encode()).digest()[:8], "little")
            job, = make_jobs(SUITE, [task], f"random:{reset}-{reset}", seed, EPISODE_LIMIT)
            jobs.append(dict(job, init=list(job["init"]), verify_reset=True))
    if (len(set(resets)) != count or set(resets) & (used | training_resets)
            or len({job["noise_seed"] for job in jobs}) != count):
        raise ValueError("RECAP fresh test reset or noise seed collision")
    return dict(protocol="recap-test-v1", reset_rng_seed=RECAP_TEST_SEED, starts_per_task=RECAP_TEST_PER_TASK,
                training_reset_seeds=len(training_resets), excluded_reset_seeds=len(used | training_resets),
                source_manifests=sources, jobs=jobs)


def write_manifest(path, jobs):
    path = Path(path)
    data = (json.dumps(jobs, indent=2, sort_keys=True) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Job manifest changed: {path}")
    else:
        atomic_bytes(path, data)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Lock the offline RECAP fresh-test starts before evaluation")
    parser.add_argument("--recap-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    lock = fresh_test_lock(args.recap_run)
    write_manifest(args.out, lock)
    print(f"Locked {len(lock['jobs'])} fresh starts in {args.out}")


if __name__ == "__main__":
    main()
