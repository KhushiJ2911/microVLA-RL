"""Shared LIBERO-Spatial jobs for GRPO, the RFT controls and held-out evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys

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
V1_SHA256 = "dc4a45c6585a0054e0938edd52fd440a277503e164ad6aaa64a587f315e14be0"
STAGE_SEEDS = (100, *range(7))
ANALYSIS_SEEDS = (0, 1, 2, 3, 4)
STAGE_RNG = dict(practice=2026121001, final=2026121002, pools=2026121003)
STAGE2_ROUND1 = {"euler": "stage2-round1-euler-v1", "flow-sde": "stage2-round1-flow-sde-v1"}
STAGE2_GROUPED = (*STAGE2_ROUND1.values(), "stage2-round2-v1")
PRACTICE_PER_TASK, FINAL_PER_TASK, POOL_PER_TASK, ROUND_ONE_PER_TASK = 20, 40, 40, 20
STAGE_AUDIT_PER_TASK = 4
RECAP_VARIANTS = ("recap", "recap-dense", "recap-time-potential")
TIME_ONLY_CONTROL_LABEL = "RECAP + time-only progress (control)"
STAGE_METHODS = ("sft-continue", "rft", *RECAP_VARIANTS)
STAGE_LRS = (3e-5, 1e-4, 3e-4)
STAGE_MAX_FINAL_ARMS = 1 + len(ANALYSIS_SEEDS) * len(STAGE_METHODS)
STAGE_MAX_PRACTICE_ARMS = 1 + len(STAGE_METHODS) + len(STAGE_LRS) * (len(STAGE_METHODS) + len(RECAP_VARIANTS))
STAGE_RECAP_LABEL_LR, STAGE_RECAP_LABEL_DROPOUT = 1e-3, .2
STAGE_RECAP_CRITIC = dict(value_steps=300, critic_folds=5, critic_lr=1e-3,
                          critic_batch_size=256, critic_feature_precision="bf16")
REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_PLAN = REPO_ROOT / "experiments/05_comparison/PLAN.md"
STAGE_SELECTION = STAGE_PLAN.parent / "stage1/selection.json"
STAGE_FINAL_OUT = REPO_ROOT / "runs/stage1/final"
PHASE_ONE_RUN = REPO_ROOT.parent / "microVLA-RL/runs/v1-grpo-rft-night1"
FRESH_600 = REPO_ROOT / "experiments/04_offline_recap_vs_rft/results/fresh_lock_600.json"
FRESH_75 = REPO_ROOT.parent / "microVLA-RL-grpo/runs/v1-offline-recap/fresh-lock-75-unused.json"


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


def phase_one_sources(run, required=()):
    run = Path(run)
    training = sorted({*run.glob("grpo/round-*/manifest.json"), *run.glob("rft/round-*/manifest.json"),
                       *run.glob("grpo/round-*/collect/manifest.json"), *run.glob("rft/round-*/collect/manifest.json")})
    expected = {run / arm / f"round-{index:03d}" / "manifest.json"
                for arm, count in (("grpo", 3), ("rft", 2)) for index in range(count)}
    missing = [path for path in expected | {run / name for name in required} if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing phase-1 manifests: {sorted(missing)}")
    dev_and_bench = [*evaluation_jobs("dev"), *evaluation_jobs("test")]
    used = {job["init"][1] for job in dev_and_bench}
    training_resets = set()
    sources = {}
    for path in sorted(set(training) | set(run.glob("*/manifest.json")) | {run / name for name in required}):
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
    return used, training_resets, sources


def fresh_test_lock(run):
    """Derive one fixed test set and record the exact inputs to the disjointness check."""
    used, training_resets, sources = phase_one_sources(run)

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


def manifest_bytes(manifest):
    return (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def write_manifest(path, jobs):
    path = Path(path)
    data = manifest_bytes(jobs)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Job manifest changed: {path}")
    else:
        atomic_bytes(path, data)


def stage_exclusions(run, fresh_600, fresh_75):
    fresh = {}
    resets = set()
    historical = {}
    for name, path in (("fresh-600", fresh_600), ("fresh-75", fresh_75)):
        data = Path(path).read_bytes()
        lock = json.loads(data)
        jobs = lock.get("jobs") if isinstance(lock, dict) else lock
        if not isinstance(jobs, list) or not jobs:
            raise ValueError(f"Missing jobs in phase-1 {name} lock")
        source_manifests = lock.get("source_manifests", {}) if isinstance(lock, dict) else {}
        if name == "fresh-600" and not source_manifests:
            raise ValueError("The fresh-600 lock must identify its phase-1 source manifests")
        for filename, metadata in source_manifests.items():
            if historical.setdefault(filename, metadata) != metadata:
                raise ValueError(f"Phase-1 fresh locks disagree on the source manifest {filename}")
        for job in jobs:
            kind, reset = job["init"]
            if kind != "random" or type(reset) is not int or not 0 <= reset < 2**32:
                raise ValueError(f"Invalid reset in phase-1 {name} lock")
            resets.add(reset)
        fresh[name] = dict(sha256=sha256(data).hexdigest(), jobs=len(jobs))
    if fresh["fresh-600"]["sha256"] == fresh["fresh-75"]["sha256"]:
        raise ValueError("Supply both distinct phase-1 fresh locks")
    used, training, sources = phase_one_sources(run, historical)
    if any(sources[name] != metadata for name, metadata in historical.items()):
        raise ValueError("Phase-1 source manifests disagree with the historical fresh locks")
    return sorted(used | training | resets), dict(phase_one=sources, fresh=fresh)


def manifest_sha256(manifest):
    """Digest of the canonical JSON with the top-level digest field omitted."""
    return sha256(manifest_bytes({k: v for k, v in manifest.items() if k != "sha256"})).hexdigest()


def seal_manifest(**fields):
    return dict(fields, sha256=manifest_sha256(fields))


def stage_audit_starts(lock):
    return {tuple(start) for start in lock.get("audit_starts", ())}


def stage_locks(excluded, sources, final_per_task):
    if type(final_per_task) is not int or final_per_task < STAGE_AUDIT_PER_TASK:
        raise ValueError(f"Final locks need at least {STAGE_AUDIT_PER_TASK} starts per task for recording")
    if (excluded != sorted(set(excluded)) or not set(range(50)).issubset(excluded)
            or any(type(reset) is not int or not 0 <= reset < 2**32 for reset in excluded)):
        raise ValueError("Invalid Stage 1 exclusion list")
    used = set(excluded)
    used_noise = set()
    generator_params = dict(suite=SUITE, tasks=list(TASKS), max_steps=EPISODE_LIMIT,
                            reset_range=[DEV_START, 2**32])
    common = dict(stage=1, base_sha256=V1_SHA256, excluded_resets=excluded, sources=sources,
                  exclusions_sha256=sha256(manifest_bytes(excluded)).hexdigest())

    def starts(rng, per_task):
        for task in TASKS:
            for _ in range(per_task):
                reset = rng.randrange(DEV_START, 2**32)
                while reset in used:
                    reset = rng.randrange(DEV_START, 2**32)
                used.add(reset)
                yield task, reset

    def job(task, reset, rng):
        noise = rng.getrandbits(64)
        while noise in used_noise:
            noise = rng.getrandbits(64)
        used_noise.add(noise)
        return dict(suite=SUITE, task_id=task, init=["random", reset], noise_seed=noise,
                    verify_reset=True, max_steps=EPISODE_LIMIT)

    locks = {}
    for split, per_task in (("practice", PRACTICE_PER_TASK), ("final", final_per_task)):
        rng = random.Random(STAGE_RNG[split])
        jobs = [job(task, reset, rng) for task, reset in starts(rng, per_task)]
        audit = {}
        if split == "final":
            # Draw after all final jobs so the existing reset and noise streams are preserved.
            audit["audit_starts"] = [[task, reset] for task in TASKS for reset in rng.sample(
                [job["init"][1] for job in jobs if job["task_id"] == task], STAGE_AUDIT_PER_TASK)]
        locks[split] = seal_manifest(**common, protocol=f"stage1-{split}-v1", generator_seed=STAGE_RNG[split],
                                     parameters=dict(generator_params, starts_per_task=per_task), jobs=jobs, **audit)
    rng = random.Random(STAGE_RNG["pools"])
    pools = {}
    for seed in STAGE_SEEDS:
        jobs, round_one = [], []
        groups = {task: [] for task in TASKS}
        for task, reset in starts(rng, POOL_PER_TASK):
            group_id = f"stage1:{seed}:{task}:{reset}"
            groups[task].append(group_id)
            for replica in range(4):
                jobs.append(dict(job(task, reset, rng), group_id=group_id, reset_seed=reset, replica_id=replica))
        for task in TASKS:
            round_one.extend(rng.sample(groups[task], ROUND_ONE_PER_TASK))
        pools[str(seed)] = seal_manifest(protocol="stage1-pool-v1", stage=1, seed=seed, base_sha256=V1_SHA256,
                                         jobs=jobs, round_one_group_ids=round_one)
    locks["pools"] = seal_manifest(**common, protocol="stage1-pools-v1", generator_seed=STAGE_RNG["pools"],
                                   parameters=dict(generator_params, starts_per_task=POOL_PER_TASK, replicas=4,
                                                   round_one_groups_per_task=ROUND_ONE_PER_TASK,
                                                   seeds=list(STAGE_SEEDS), final_per_task=final_per_task), pools=pools)
    return locks


def stage_lock_file_digests(locks):
    return {f"{name}.json": sha256(manifest_bytes(locks[name])).hexdigest() for name in STAGE_RNG}


def stage_lock_sidecar(digests):
    return "".join(f"{digest}  {filename}\n" for filename, digest in digests.items()).encode()


def write_stage_locks(directory, locks):
    final_path = directory / "final.json"
    if final_path.is_file() and "audit_starts" not in json.loads(final_path.read_bytes()):
        raise ValueError("Existing Stage 1 final lock predates preregistered audit starts")
    sidecar = directory / "locks.sha256"
    pin = stage_lock_sidecar(stage_lock_file_digests(locks))
    if sidecar.exists() and sidecar.read_bytes() != pin:
        raise ValueError(f"Stage 1 lock digests changed: {sidecar}")
    for name, lock in locks.items():
        path = directory / f"{name}.json"
        if path.exists() and path.read_bytes() != manifest_bytes(lock):
            raise ValueError(f"Job manifest changed: {path}")
    for name, lock in locks.items():
        write_manifest(directory / f"{name}.json", lock)
    if not sidecar.exists():
        atomic_bytes(sidecar, pin)


def read_stage_locks(directory, *, exclusions=None):
    directory = Path(directory)
    data = {name: (directory / f"{name}.json").read_bytes() for name in STAGE_RNG}
    locks = {name: json.loads(raw) for name, raw in data.items()}
    final = locks["final"]
    if "audit_starts" not in final:
        raise ValueError("Existing Stage 1 final lock predates preregistered audit starts")
    if final["parameters"]["starts_per_task"] != FINAL_PER_TASK:
        raise ValueError(f"The Stage 1 final lock must contain PLAN's {FINAL_PER_TASK} starts per task")
    excluded, sources = exclusions if exclusions is not None else (final["excluded_resets"], final["sources"])
    expected = stage_locks(excluded, sources, FINAL_PER_TASK)
    if locks != expected:
        raise ValueError("Stage 1 locks disagree with their deterministic jobs, parameters or sha256")
    digests = stage_lock_file_digests(locks)
    actual = {f"{name}.json": sha256(raw).hexdigest() for name, raw in data.items()}
    if actual != digests or (directory / "locks.sha256").read_bytes() != stage_lock_sidecar(digests):
        raise ValueError("Stage 1 locks do not match locks.sha256 or their canonical bytes")
    return locks


def stage_sde_settings():
    return dict(FLOW_SDE, times=list(FLOW_SDE["times"]))


def stage_records_progress(protocol, producer):
    """Both shared Flow-SDE pools need geometry, even for the sparse learners."""
    return protocol in ("stage1-pool-v1", STAGE2_ROUND1["flow-sde"]) or producer == "ppo-dense"


def stage_collection_jobs(manifest, sampler, *, producer=None):
    settings = {"euler": {}, "flow-sde": {"sde": stage_sde_settings()}}
    if sampler not in settings:
        raise ValueError("Expected euler or flow-sde")
    protocol = manifest.get("protocol")
    pool = protocol == "stage1-pool-v1"
    if protocol in STAGE2_ROUND1.values() and (protocol != STAGE2_ROUND1[sampler] or producer not in (None, "v1")):
        raise ValueError("Stage 2 round one requires v1 and the locked sampler")
    if producer == "ppo-dense" and (protocol != "stage2-round2-v1" or sampler != "flow-sde"):
        raise ValueError("PPO-dense collection requires round-two Flow-SDE")
    pilot = pool and manifest["seed"] == STAGE_SEEDS[0]
    stage2_grouped = protocol in STAGE2_GROUPED
    progress = stage_records_progress(protocol, producer)
    return [dict(job, _stage_record=True, **settings[sampler],
                 **({"_progress": True} if progress else {}),
                 **({"_verify_noise": True} if stage2_grouped else {}),
                 **({"_stage2_euler": True, "record_images": True} if stage2_grouped and sampler == "euler" else {}),
                 **({"_failure_video": True, "video": True} if pilot else {})) for job in manifest["jobs"]]


def stage_practice_starts_per_task():
    counts = re.findall(r"^[ \t]*- `practice-starts-per-task: ([^`]+)`$", STAGE_PLAN.read_text(), flags=re.MULTILINE)
    if not counts or counts[-1] not in ("10", str(PRACTICE_PER_TASK)):
        raise ValueError("PLAN must specify practice-starts-per-task as 10 or 20")
    return int(counts[-1])


def stage_practice_jobs(practice, starts_per_task):
    counts = dict.fromkeys(TASKS, 0)
    jobs = []
    for job in practice["jobs"]:
        task = job["task_id"]
        if counts[task] < starts_per_task:
            jobs.append(job)
            counts[task] += 1
    return jobs


def stage_recipes(learning_rates):
    """Map eligible Stage 1 methods to their frozen deployment rates."""
    return {mode: (mode, learning_rates[mode]) for mode in STAGE_METHODS if mode in learning_rates}


def stage_final_arm_ids(learning_rates, seeds=ANALYSIS_SEEDS, *, excluded=()):
    return {"v1", *(f"{mode}:{seed}" for mode in stage_recipes(learning_rates) if mode not in excluded
                    for seed in seeds)}


def read_frozen_stage_selection():
    data = STAGE_SELECTION.read_bytes()
    if STAGE_SELECTION.with_suffix(".sha256").read_text().strip() != sha256(data).hexdigest():
        raise ValueError("Frozen Stage 1 selection does not match selection.sha256")
    selection = json.loads(data)
    choices = selection.get("learning_rates", {})
    if (selection.get("sha256") != manifest_sha256(selection) or selection.get("stage") != 1
            or selection.get("pilot_seed") != STAGE_SEEDS[0]
            or not isinstance(selection.get("lock_file_sha256"), dict)
            or not {"sft-continue", "rft"} <= choices.keys() <= set(STAGE_METHODS)
            or any(lr not in STAGE_LRS for lr in choices.values())):
        raise ValueError("Invalid frozen Stage 1 learning-rate selection")
    return selection


def read_stage_selection(locks):
    selection = read_frozen_stage_selection()
    if selection.get("practice_lock_sha256") != locks["practice"]["sha256"]:
        raise ValueError("Invalid frozen Stage 1 learning-rate selection")
    if selection.get("lock_file_sha256") != stage_lock_file_digests(locks):
        raise ValueError("Stage 1 locks.sha256 disagrees with the frozen lock digests")
    return selection


def stage_cli(argv):
    from infra.spend import stage_step

    parser = argparse.ArgumentParser(description="Create or verify the Stage 1 locks")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("stage-lock", "verify"):
        action = sub.add_parser(command)
        action.add_argument("--stage", type=int, required=True, choices=(1,))
        action.add_argument("--out" if command == "stage-lock" else "--locks", type=Path, required=True)
        action.add_argument("--recap-run", type=Path, default=PHASE_ONE_RUN,
                            help="phase-1 recorded run supplying exclusions")
        action.add_argument("--fresh-600", type=Path, default=FRESH_600)
        action.add_argument("--fresh-75", type=Path, default=FRESH_75)
    sub.choices["stage-lock"].add_argument("--final-per-task", type=int, choices=(FINAL_PER_TASK,),
                                          default=FINAL_PER_TASK)
    with stage_step(argv[0] if argv else "stage-lock"):
        args = parser.parse_args(argv)
    if args.command == "stage-lock":
        from core.stage2_layout import check_destination

        check_destination(args.out)
    with stage_step(args.command):
        return _stage_command(args)


def _stage_command(args):
    exclusions = stage_exclusions(args.recap_run, args.fresh_600, args.fresh_75)
    if args.command == "verify":
        locks = read_stage_locks(args.locks, exclusions=exclusions)
    else:
        from methods.sft import output_lock

        locks = stage_locks(*exclusions, args.final_per_task)
        with output_lock(args.out):
            write_stage_locks(args.out, locks)
    for name, lock in locks.items():
        count = (sum(len(pool["jobs"]) for pool in lock["pools"].values()) if name == "pools" else len(lock["jobs"]))
        print(f"{name} {count} episodes {lock['sha256']}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("stage-lock", "verify"):
        return stage_cli(argv)
    parser = argparse.ArgumentParser(description="Lock the offline RECAP fresh-test starts before evaluation")
    parser.add_argument("--recap-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    from core.stage2_layout import check_destination

    check_destination(args.out)
    lock = fresh_test_lock(args.recap_run)
    write_manifest(args.out, lock)
    print(f"Locked {len(lock['jobs'])} fresh starts in {args.out}")


if __name__ == "__main__":
    main()
