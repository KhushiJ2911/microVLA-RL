"""Canonical Stage 2 jobs, fit identities, and frozen evidence."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import re

from core import protocols as p
from core.common import RENDER_ENV
from core.stage2_layout import input_path
from core.rollout import atomic_bytes


# A9 reward ablation. DENSE below is the separate, flagged RECAP recipe.
PPO_DENSE = "ppo-dense"
PROGRESS_SHA256 = "72be568739dd6248e831117b6f10d0e5fce49f8343aebf5d2f9bb0ece61c653f"
PPO_METHODS = ("ppo", PPO_DENSE)
FLOW_METHODS = ("grpo", *PPO_METHODS)
EULER_METHODS = ("dsrl", "expo", "expo-ft")
METHODS = (*FLOW_METHODS, *EULER_METHODS)
ANCHORS = {"sft": "sft-continue", "rft": "rft"}
DENSE = "recap-dense"
DENSE_LABEL = "recap-dense (failed pre-registered gates)"
SEEDED_METHODS = (*ANCHORS, DENSE, *METHODS)
PILOT = 100
SEEDS = p.ANALYSIS_SEEDS
RATES = (1e-6, 3e-7, 3e-6)
METHOD_RATES = {**dict.fromkeys(FLOW_METHODS, RATES), "dsrl": (1e-5, 3e-6, 3e-5),
                **dict.fromkeys(("expo", "expo-ft"), RATES)}  # 2026-12-12 smoke: 1e-4 hit KL .0106 after 2 updates
FINAL_PER_TASK = 80
STEPS, ROLLOUT_BATCH, DEMO_BATCH, ROUND_SECONDS = 200, 48, 16, 1800
ZERO_SECONDS = 600  # zero-step only verifies replay parity (no updates); demo loading alone took >80 s on L4 (2026-12-12 smoke)
EPISODES = 800
GENERATOR = dict(practice=2026121201, round2=2026121202, final=2026121203)
SETTINGS = dict(steps=STEPS, max_attempts=STEPS, gpu="L4", round_seconds=ROUND_SECONDS,
                full_seconds=2 * ROUND_SECONDS, rollout_batch=ROLLOUT_BATCH, demo_batch=DEMO_BATCH,
                demo_weight=.25, clip=.10, kl_target=.01, kl_ceiling=.02, freeze="vision+prefix",
                actor_precision="bf16-fm/fp32-likelihood", ema=.999, adamw="torch-defaults",
                grad_norm=1., gamma=1., gae_lambda=.95, ridge=.001, folds=5,
                rollout_sampler=p.stage_sde_settings(), deployment_sampler="euler")
FINAL_ARMS = ("v1", *(f"{method}:{seed}" for seed in SEEDS for method in SEEDED_METHODS))


def display_arm(arm):
    method, sep, seed = arm.partition(":")
    labels = {DENSE: DENSE_LABEL, "dsrl": "DSRL, fixed-variance noise PPO",
              "expo": "EXPO (frozen base)", "expo-ft": "EXPO-FT"}
    for name in EULER_METHODS:
        prefix = f"{name}-{PILOT}-"
        if arm.startswith(prefix):
            return f"{labels[name]} pilot {arm.removeprefix(prefix)}"
    return labels.get(method, method) + sep + seed


def digest(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read_sealed(path):
    path = Path(path)
    raw = path.read_bytes()
    record = json.loads(raw)
    if raw != p.manifest_bytes(record) or record.get("sha256") != p.manifest_sha256(record):
        raise ValueError(f"Invalid sealed receipt {path}")
    return record


def pin(path, record):
    p.write_manifest(path, record)
    sidecar = path.with_suffix(".sha256")
    if not sidecar.exists():
        atomic_bytes(sidecar, (digest(path) + "\n").encode())
    read_pin(path)


def read_pin(path):
    record = read_sealed(path)
    if path.with_suffix(".sha256").read_text().strip() != digest(path):
        raise ValueError(f"Sidecar disagrees with {path}")
    return record


def prior_exclusions(stage1, phase_one, fresh_600, fresh_75):
    stage1 = input_path(stage1)
    phase_one, fresh_600, fresh_75 = map(input_path, (phase_one, fresh_600, fresh_75))
    for path in phase_one.glob("**/manifest.json"):
        input_path(path)
    for name in json.loads(fresh_600.read_bytes()).get("source_manifests", {}):
        input_path(phase_one / name)
    historical = p.stage_exclusions(phase_one, fresh_600, fresh_75)
    for name in (*p.STAGE_RNG, "locks.sha256"):
        input_path(stage1 / (f"{name}.json" if name != "locks.sha256" else name))
    first = p.read_stage_locks(stage1, exclusions=historical)
    jobs = [*first["practice"]["jobs"], *first["final"]["jobs"],
            *(job for pool in first["pools"]["pools"].values() for job in pool["jobs"])]
    all_resets = sorted(set(historical[0]) | {job["init"][1] for job in jobs})
    return p.seal_manifest(stage=2, amendment="A9", excluded_resets=all_resets, approved_removals=[],
                           historical_resets=historical[0], historical_sources=historical[1],
                           stage1_locks=p.stage_lock_file_digests(first))


def generate_locks(exclusions):
    used = set(exclusions["excluded_resets"])
    noise_used = set()
    # Bind the renderer to the existing generator seal. Source-only resealing still
    # reconstructs and compares every job, audit start and other lock field.
    generator = p.manifest_sha256(dict(source_sha256=digest(__file__), render_env=RENDER_ENV))
    common = dict(stage=2, exclusions_sha256=exclusions["sha256"], base_sha256=p.V1_SHA256,
                  generator_sha256=generator)

    def generate(rng, per_task, seed=None):
        jobs = []
        for task in p.TASKS:
            for _ in range(per_task):
                reset = rng.randrange(p.DEV_START, 2**32)
                while reset in used:
                    reset = rng.randrange(p.DEV_START, 2**32)
                used.add(reset)
                for replica in range(1 if seed is None else 4):
                    noise = rng.getrandbits(64)
                    while noise in noise_used:
                        noise = rng.getrandbits(64)
                    noise_used.add(noise)
                    job = dict(suite=p.SUITE, task_id=task, init=["random", reset], noise_seed=noise,
                               verify_reset=True, max_steps=p.EPISODE_LIMIT)
                    if seed is not None:
                        job.update(group_id=f"stage2:{seed}:{task}:{reset}", reset_seed=reset, replica_id=replica)
                    jobs.append(job)
        return jobs

    rng = random.Random(GENERATOR["practice"])
    practice = p.seal_manifest(**common, protocol="stage2-practice-v1", generator_seed=GENERATOR["practice"],
                               jobs=generate(rng, 20))
    rng = random.Random(GENERATOR["round2"])
    pools = {str(seed): p.seal_manifest(**common, protocol="stage2-round2-v1", seed=seed, jobs=generate(rng, 20, seed))
             for seed in (PILOT, *SEEDS)}
    round2 = p.seal_manifest(**common, protocol="stage2-round2-pools-v1", generator_seed=GENERATOR["round2"],
                             pools=pools)
    prior_resets = sorted(used)
    rng = random.Random(GENERATOR["final"])
    jobs = generate(rng, FINAL_PER_TASK)
    audit_starts = [[task, reset] for task in p.TASKS for reset in rng.sample(
        [job["init"][1] for job in jobs if job["task_id"] == task], p.STAGE_AUDIT_PER_TASK)]
    final = p.seal_manifest(**common, protocol="stage2-final-v1", generator_seed=GENERATOR["final"],
                            excluded_resets=prior_resets, jobs=jobs, audit_starts=audit_starts)
    return dict(practice=practice, round2=round2, final=final)


def lock_digests(locks):
    return {f"{name}.json": sha256(p.manifest_bytes(locks[name])).hexdigest() for name in GENERATOR}


def _stored_locks(directory):
    locks = {name: read_sealed(directory / f"{name}.json") for name in GENERATOR}
    if (directory / "locks.sha256").read_bytes() != p.stage_lock_sidecar(lock_digests(locks)):
        raise ValueError("Stage 2 locks disagree with their exclusions, generator or sidecar")
    return locks


def write_locks(directory, exclusions):
    locks = generate_locks(exclusions)
    sidecar = directory / "locks.sha256"
    paths = {name: directory / f"{name}.json" for name in GENERATOR}
    if sidecar.exists() or any(path.exists() for path in paths.values()):
        if not sidecar.is_file() or not all(path.is_file() for path in paths.values()):
            raise ValueError("Incomplete Stage 2 locks")
        stored = _stored_locks(directory)
        previous = stored["practice"].get("generator_sha256")
        if not isinstance(previous, str) or not re.fullmatch(r"[0-9a-f]{64}", previous):
            raise ValueError("Invalid Stage 2 generator digest")

        # Reconstruct the old seals from regenerated jobs, including every nested pool.
        # Compare canonical bytes so even changes like true -> 1 fail before any write.
        def prior_seal(record):
            return p.seal_manifest(**dict(record, generator_sha256=previous))

        pools = {seed: prior_seal(pool) for seed, pool in locks["round2"]["pools"].items()}
        expected = dict(practice=prior_seal(locks["practice"]), final=prior_seal(locks["final"]),
                        round2=prior_seal(dict(locks["round2"], pools=pools)))
        if p.manifest_bytes(stored) != p.manifest_bytes(expected):
            raise ValueError("Stage 2 jobs or lock metadata changed")
        if previous == locks["practice"]["generator_sha256"]:
            return locks

    for name, path in paths.items():
        atomic_bytes(path, p.manifest_bytes(locks[name]))
    atomic_bytes(sidecar, p.stage_lock_sidecar(lock_digests(locks)))
    return locks


def read_locks(directory, exclusions):
    locks = _stored_locks(directory)
    if locks != generate_locks(exclusions):
        raise ValueError("Stage 2 locks disagree with their exclusions, generator or sidecar")
    return locks


def fit_config(method, seed, lr, round_number):
    if (method not in METHODS or type(seed) is not int or seed not in (PILOT, *SEEDS)
            or lr not in METHOD_RATES[method] or type(round_number) is not int or round_number not in (0, 1, 2)
            or (round_number == 0 and (seed, lr) != (PILOT, METHOD_RATES[method][0]))):
        raise ValueError("Invalid Stage 2 fit identity")
    budget = {} if round_number else dict(steps=0, max_attempts=0, round_seconds=ZERO_SECONDS)
    settings = SETTINGS.copy()
    if method in PPO_METHODS:
        settings.update(reward_mode="dense" if method == PPO_DENSE else "sparse",
                        progress_sha256=PROGRESS_SHA256 if method == PPO_DENSE else None)
    if method in EULER_METHODS:
        for key in ("adamw", "gamma", "gae_lambda", "ridge", "folds", "clip", "freeze"):
            del settings[key]
        settings.update(rollout_sampler="euler", optimizer="Adam", audit_size=512)
        if method == "dsrl":
            settings.update(clip=.2, fixed_std=1., prior_weight=.01, rollout_passes=1,
                            freeze="entire base", components={"noise_head": lr})
        else:
            components = dict(editor=lr, twin_q=lr)
            if method == "expo-ft":
                components["action_expert"] = lr / 3
            settings.update(edit_bound=.05, gamma=.99, polyak=.005, entropy=.01, base_proposals=1,
                            candidates=2, freeze="vision+prefix" if method == "expo-ft" else "entire base",
                            components=components)
    return dict(settings | budget, method=method, seed=seed, lr=lr, round=round_number)


def round1_lock(lock, sampler):
    selected = set(lock["round_one_group_ids"])
    jobs = [job for job in lock["jobs"] if job["group_id"] in selected]
    if len(selected) != EPISODES // 4 or len(jobs) != EPISODES or {j["group_id"] for j in jobs} != selected:
        raise ValueError("Stage 2 collection requires the original selected Stage 1 groups")
    return p.seal_manifest(stage=2, protocol=p.STAGE2_ROUND1[sampler], seed=lock["seed"],
                           source_lock_sha256=lock["sha256"], render_env=dict(RENDER_ENV), jobs=jobs)


def fit_name(method, seed, lr):
    return f"{method}-{seed}-{lr:.0e}"
