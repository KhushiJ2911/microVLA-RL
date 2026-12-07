"""Evaluate one or more policy checkpoints on the same LIBERO benchmark jobs."""
import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
from statistics import mean, variance

from core.common import wandb_options
from core.envs import bench
from core.policies import add_sde_args, checkpoint_digest, sde_settings
from infra.spend import DEFAULT_CAP, DEFAULT_MAX_CONTAINERS
from core.protocols import SUITE, TASKS, evaluation_jobs, fresh_test_lock, recap_dev_jobs, write_manifest
from core.rollout import (SETTLED_FIELDS, Results, add_rollout_worker_args, atomic_bytes, collect_evaluation_local,
                     job_args, job_key, make_jobs, same_shard)


def summarize(rows, specs, *, verify_pairing=False):
    by_replicate = defaultdict(list)
    for row in rows:
        by_replicate[row.get("replicate", 0)].append(row)
    summary = summarize_episodes(rows, specs, verify_pairing=verify_pairing,
                                 seed_replicates=set(by_replicate) or {0})
    summary["per_replicate"] = {
        str(rep): dict(noise_seed=data[0]["noise_seed"],
                       **summarize_episodes(data, specs, verify_pairing=verify_pairing))
        for rep, data in sorted(by_replicate.items())
    }
    return summary


def seed_averaged_pair(left, right, replicates):
    starts = defaultdict(dict)
    for key in sorted(left.keys() | right.keys()):
        # Pair episodes by noise seed, then group those pairs by the fixed start.
        start = (*key[:-2], key[-1])
        effects = starts[start]
        if key in left and key in right:
            effects[left[key].get("replicate", 0)] = int(left[key]["success"]) - int(right[key]["success"])
    by_task = defaultdict(list)
    for start, effects in starts.items():
        if effects.keys() == replicates:
            by_task[start[:2]].append(mean(effects.values()))
    n = sum(map(len, by_task.values()))
    delta = math.fsum(map(sum, by_task.values())) / n if n else None
    ci = None
    if by_task and all(len(effects) > 1 for effects in by_task.values()):
        # The start means are clusters. Center them within each fixed task stratum.
        se = math.sqrt(math.fsum(len(effects) * variance(effects) for effects in by_task.values())) / n
        ci = [max(-1., delta - 1.96 * se), min(1., delta + 1.96 * se)]
    return dict(complete_starts=n, incomplete_starts=len(starts) - n,
                rate_difference_a_minus_b=delta, cluster_robust95=ci)


def summarize_episodes(rows, specs, *, verify_pairing, seed_replicates=None):
    independent = seed_replicates is None or len(seed_replicates) == 1
    arms, per_task, paired = {}, {}, {}
    episodes = {spec: {} for spec in specs}
    jobs = {}
    for row in rows:
        spec = row["policy_spec"]
        key = job_key(spec, dict(row, sde=None))[1:]
        episodes[spec][key] = row
        jobs.setdefault(key, []).append(row)
    colocated = checked = 0
    mismatches = []
    for key, members in jobs.items():
        complete = len(members) == len(specs)
        shared = same_shard(members)
        colocated += complete and shared
        if not verify_pairing:
            continue
        if len(members) > 1 and not shared:
            raise ValueError(f"Evaluation arms did not share a rollout shard for {key}")
        signatures = []
        for row in members:
            renderer = row.get("modal_renderer", {})
            hashes = tuple(row.get(field) for field in SETTLED_FIELDS)
            if not all(hashes):
                raise ValueError(f"Missing settled observation or pose hash for {key}")
            signatures.append((*hashes, row.get("mujoco_gl"), renderer.get("renderer"),
                               renderer.get("vendor"), row.get("modal_worker")))
        checked += complete and len(specs) > 1
        if any(signature != signatures[0] for signature in signatures[1:]):
            mismatches.append(key)
    if mismatches:
        raise ValueError(f"Evaluation arms disagree on the settled observation, poses or renderer "
                         f"for {len(mismatches)} co-located job(s), first {mismatches[0]}")
    for spec, data in episodes.items():
        wins, n = sum(r["success"] for r in data.values()), len(data)
        arms[spec] = dict(successes=wins, episodes=n, rate=wins / n if n else None,
                          wilson95=bench.wilson(wins, n) if independent else None,
                          modal_cost=sum(row.get("modal_cost", 0.) for row in data.values()))
        for row in data.values():
            task = per_task.setdefault(str(row["task_id"]), {"task_text": row["task_text"]})
            counts = task.setdefault(spec, {"successes": 0, "episodes": 0})
            counts["successes"] += row["success"]
            counts["episodes"] += 1
        for task in per_task.values():
            if spec in task:
                counts = task[spec]
                counts["wilson95"] = bench.wilson(counts["successes"], counts["episodes"]) if independent else None
    for a, b in itertools.combinations(specs, 2):
        left, right = episodes[a], episodes[b]
        table = dict(both_succeed=0, only_a=0, only_b=0, both_fail=0)
        fingerprints = []
        by_task = {}
        for key in left.keys() & right.keys():
            x, y = left[key]["success"], right[key]["success"]
            outcome = "both_succeed" if x and y else "only_a" if x else "only_b" if y else "both_fail"
            table[outcome] += 1
            by_task.setdefault(str(left[key]["task_id"]), dict.fromkeys(table, 0))[outcome] += 1
            if "trajectory_sha256" in left[key] and "trajectory_sha256" in right[key]:
                fingerprints.append(left[key]["trajectory_sha256"] == right[key]["trajectory_sha256"])
        complete = sum(table.values())
        delta = (table["only_a"] - table["only_b"]) / complete if complete else None
        ci = None
        if independent and complete > 1:
            var = max(0., (table["only_a"] + table["only_b"]) / complete - delta ** 2)
            half_width = 1.96 * math.sqrt(var / (complete - 1))
            ci = [max(-1., delta - half_width), min(1., delta + half_width)]
        pair = dict(arm_a=a, arm_b=b, table=table, complete_pairs=complete,
                    incomplete_pairs=len(left.keys() | right.keys()) - complete,
                    rate_difference_a_minus_b=delta, paired_normal95=ci, per_task=by_task,
                    mcnemar_exact_p=bench.mcnemar(table["only_a"], table["only_b"]) if independent else None)
        paired[f"{a} vs {b}"] = pair
        if seed_replicates is not None:
            pair["seed_averaged"] = seed_averaged_pair(left, right, seed_replicates)
        if fingerprints:
            pair["trajectories"] = dict(compared=len(fingerprints), identical=sum(fingerprints))
    return dict(arms=arms, per_task=per_task, paired=paired, co_located_jobs=colocated,
                settled_jobs_checked=checked, settled_mismatches=len(mismatches),
                modal_cost=sum(row.get("modal_cost", 0.) for row in rows))


def summarize_recap(rows, specs, starts, *, fresh_test):
    expected = {job_key(spec, job) for spec in specs for job in starts}
    observed = {job_key(row["policy_spec"], row) for row in rows}
    if expected != observed or len(rows) != len(expected):
        raise ValueError("RECAP evaluation requires exactly one completed result per arm and start")
    streams = defaultdict(list)
    for row in rows:
        noise = row.get("noise_sha256")
        if row.get("sde") is not None or not noise or len(noise) != row["policy_calls"]:
            raise ValueError("Missing Euler noise fingerprints for a RECAP evaluation start")
        streams[job_key(row["policy_spec"], row)[1:]].append(noise)
    for key, noises in streams.items():
        longest = max(noises, key=len)
        if any(stream != longest[:len(stream)] for stream in noises):
            raise ValueError(f"Evaluation arms used different noise for {key}")

    summary = summarize_episodes(rows, specs, verify_pairing=True, seed_replicates={0})
    primary = f"{specs[0]} vs {specs[1]}" if fresh_test else None
    for name, pair in summary["paired"].items():
        pair["task_stratified_paired95"] = pair.pop("seed_averaged")["cluster_robust95"]
        pair.pop("paired_normal95")
        if name != primary:
            pair.pop("mcnemar_exact_p")
    if primary:
        summary["primary_comparison"] = primary
    summary["shared_noise_starts_verified"] = len(streams)
    return summary


def recap_arm_manifest(specs):
    manifest, training = [], []
    for spec in specs:
        path = Path(spec.split(":", 1)[1]).expanduser()
        digest = checkpoint_digest(path)
        manifest.append(dict(spec=spec, sha256=digest))
        if len(training) < 2:
            receipt = json.loads(path.with_name("training.json").read_text())
            mode = ("recap", "matched-rft")[len(training)]
            config = dict(receipt["config"])
            if config.pop("mode") != mode or receipt["checkpoint_sha256"] != digest:
                raise ValueError(f"Checkpoint and offline {mode} training receipt disagree: {path}")
            training.append((config, receipt))
    (recap_config, recap), (rft_config, rft) = training
    shared = ("base_sha256", "pool_sha256", "replay_episode_ids", "demo_pack_sha256")
    if recap_config != rft_config or any(recap[key] != rft[key] for key in shared):
        raise ValueError("RECAP and matched RFT must share v1, the replay pool, demos and training settings")
    if rft["trained_shard_sha256"].items() - recap["trained_shard_sha256"].items():
        raise ValueError("Matched RFT replay shards differ from the RECAP pool")
    return manifest


def log_evaluation(args, summary, rows):
    if args.wandb == "disabled":
        return
    import wandb

    with wandb.init(**wandb_options(), group=args.group, name=Path(args.out).name,
                    mode=args.wandb, config=vars(args)) as run:
        run.summary.update(summary)
        table = wandb.Table(columns=["policy", "task_id", "task_text", "successes", "episodes"])
        for task_id, task in sorted(summary["per_task"].items(), key=lambda item: int(item[0])):
            for spec in args.policy:
                if spec in task:
                    table.add_data(spec, int(task_id), task["task_text"], task[spec]["successes"], task[spec]["episodes"])
        videos = {f"video/{i}": wandb.Video(str(Path(args.out) / row["video"]), format="mp4",
                                           caption=f'{row["policy_spec"]} · task {row["task_id"]} · init {row["init_index"]}')
                  for i, row in enumerate(r for r in rows if r.get("video"))}
        run.log({"per_task": table, **videos})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    job_args(parser)
    parser.add_argument("--policy", "--policies", nargs="+", required=True,
                        help="policy specs, with the primary comparison first and second for --protocol test")
    parser.add_argument("--backend", choices=("local", "modal"), default="local")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shard-size", type=int, default=10, help="benchmark jobs per shard")
    parser.add_argument("--videos", type=int, default=0, help="number of benchmark jobs to render per policy")
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--group")
    parser.add_argument("--protocol", choices=("dev", "test", "recap-dev", "recap-test"))
    parser.add_argument("--recap-run", type=Path, help="recorded run for the fresh-test exclusions and RFT r2 arm")
    parser.add_argument("--fresh-lock", type=Path, help="RECAP test manifest created by protocols.py")
    parser.add_argument("--noise-replicates", type=int, default=1, metavar="K",
                        help="run each protocol start with noise seeds 0 through K-1 (default 1)")
    parser.add_argument("--dev-limit", type=int, help="run and fingerprint the first N dev jobs per stratum")
    parser.add_argument("--compare-sde", action="store_true", help="pair a single v1 checkpoint's SDE and Euler dev runs")
    parser.add_argument("--max-containers", type=int, default=DEFAULT_MAX_CONTAINERS)
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    add_sde_args(parser)
    add_rollout_worker_args(parser)
    args = parser.parse_args(argv)
    if not args.inits.startswith("bench:") or args.videos < 0 or min(args.workers, args.shard_size) < 1:
        parser.error("Use bench initial states, positive worker and shard counts, and --videos >= 0")
    if len(set(args.policy)) != len(args.policy):
        parser.error("Use distinct policy specs")
    if args.noise_replicates < 1 or (args.noise_replicates > 1 and not args.protocol):
        parser.error("--noise-replicates must be positive and requires --protocol for multiple seeds")
    if args.compare_sde and (args.protocol != "dev" or len(args.policy) != 1 or args.dev_limit is not None):
        parser.error("--compare-sde requires all dev jobs and one checkpoint")
    if args.compare_sde and args.policy[0].startswith("dsrl:"):
        parser.error("DSRL uses the plain Euler sampler")
    if args.dev_limit is not None and (args.protocol != "dev" or args.dev_limit < 1):
        parser.error("--dev-limit requires --protocol dev and a positive job count")
    if args.protocol and (args.suite != SUITE or args.tasks != list(TASKS) or args.noise_seed != 0
                          or args.max_steps is not None or args.inits != "bench:0-19"):
        parser.error("--protocol fixes the suite, tasks, initial states, noise seed and episode cap")
    recap = args.protocol in ("recap-dev", "recap-test")
    fresh = args.protocol == "recap-test"
    lock = None
    if recap:
        if (args.backend != "modal" or args.noise_replicates != 1 or len(args.policy) != 2
                or not args.policy[0].startswith("recap:") or not args.policy[1].startswith("tiny:")):
            parser.error("Use Modal and pass recap:RECAP tiny:MATCHED_RFT with one noise stream per start")
        if fresh:
            if not args.fresh_lock or not args.recap_run:
                parser.error("--protocol recap-test requires --recap-run and --fresh-lock")
            lock = json.loads(args.fresh_lock.read_text())
            if lock != fresh_test_lock(args.recap_run):
                raise ValueError("The locked fresh test is inconsistent with the protocol or source manifests")
            starts = lock["jobs"]
            secondary = args.recap_run / "rft/round-001/train/latest.pt"
            if Path(args.policy[1].split(":", 1)[1]).expanduser().resolve() == secondary.resolve():
                parser.error("The matched offline RFT checkpoint must be distinct from the recorded RFT r2")
            args.policy.append(f"tiny:{secondary.resolve()}")
            base = json.loads((args.recap_run / "grpo/state.json").read_text())["config"]["base"]
            args.policy.append(base if ":" in base else f"tiny:{base}")  # v1 reference arm
        else:
            starts = recap_dev_jobs()
    else:
        starts = (evaluation_jobs(args.protocol) if args.protocol
                  else make_jobs(args.suite, args.tasks, args.inits, args.noise_seed, args.max_steps))
    if not fresh and (args.recap_run or args.fresh_lock):
        parser.error("--recap-run and --fresh-lock are evaluation options for --protocol recap-test")
    if args.dev_limit is not None:
        starts = [dict(job, _fingerprint=True) for kind in ("bench", "random")
                  for job in [j for j in starts if j["init"][0] == kind][:args.dev_limit]]
    jobs = [dict(job, replicate=rep, noise_seed=job["noise_seed"] + rep)
            for rep in range(args.noise_replicates) for job in starts]
    for job in jobs[:args.videos]:
        job["video"] = True
    verify_pairing = bool(args.protocol or args.compare_sde or len(args.policy) > 1)
    arms = [(spec, spec, None) for spec in args.policy]
    arm_manifest = recap_arm_manifest(args.policy) if recap else None
    if args.compare_sde:
        spec, = args.policy
        arms.append((f"{spec} [SDE]", spec, sde_settings(args)))
    bundles = [[(spec, dict(job, _eval=True, verify_reset=verify_pairing, sde=sde, _verify_noise=recap))
                for _, spec, sde in arms] for job in jobs]
    with Results(args.out) as results:
        if args.protocol:
            write_manifest(Path(args.out) / "manifest.json", [dict(job, video=False) for job in starts])
            if lock is not None:
                write_manifest(Path(args.out) / "fresh-lock.json", lock)
            if arm_manifest is not None:
                write_manifest(Path(args.out) / "arms.json", arm_manifest)
            if args.noise_replicates > 1:
                write_manifest(Path(args.out) / "noise-replicates.json",
                               [dict(job, video=False) for job in jobs[len(starts):]])
        if args.backend == "modal":
            from infra.modal_app import collect_evaluation_modal, rollout_config

            collect_evaluation_modal(results, bundles, args.shard_size, config=rollout_config(args),
                                     spend_cap=args.spend_cap, max_containers=args.max_containers)
        else:
            collect_evaluation_local(results, bundles, args.device, args.workers, args.shard_size,
                                     num_envs=args.rollout_num_envs, render_on_demand=not args.render_every_step)
        rows = [dict(results.rows[job_key(spec, job)], policy_spec=label, replicate=job["replicate"])
                for bundle in bundles for (label, _, _), (spec, job) in zip(arms, bundle, strict=True)]
        if arm_manifest is not None:
            digests = {arm["spec"]: arm["sha256"] for arm in arm_manifest}
            if any(row["checkpoint_sha256"] != digests[row["policy_spec"]] for row in rows):
                raise ValueError("An evaluated checkpoint differs from the locked arm")
        args.policy = [label for label, _, _ in arms]
        videos = [row for row in rows if row.get("video")]
        metrics = (summarize_recap(rows, args.policy, starts, fresh_test=fresh) if recap
                   else summarize(rows, args.policy, verify_pairing=verify_pairing))
        summary = {**metrics,
                   "suite": args.suite, "noise_seed": args.noise_seed, "noise_replicates": args.noise_replicates,
                   "init_indices": sorted({row["init_index"] for row in rows if row["init_index"] is not None})}
        if args.protocol:
            summary["protocol"] = args.protocol
            if not recap:
                summary["strata"] = {
                    kind: summarize([row for row in rows if row["init"][0] == kind], args.policy,
                                    verify_pairing=verify_pairing)
                    for kind in sorted({row["init"][0] for row in rows})
                }
        if args.protocol == "test" and len(args.policy) > 1:
            # The design's primary contrast is the first two arms (GRPO, online RFT).
            summary["primary_comparison"] = f"{args.policy[0]} vs {args.policy[1]}"
        if args.compare_sde:
            baseline = summary["per_replicate"]["0"]
            euler, hybrid = args.policy
            loss = baseline["arms"][euler]["rate"] - baseline["arms"][hybrid]["rate"]
            pair, = baseline["paired"].values()
            summary["zero_update_gate"] = dict(euler_minus_sde=loss,
                                               recalibrate=(loss > 0.05 + 1e-12 or pair["complete_pairs"] != 240
                                                            or pair["incomplete_pairs"] != 0))
            atomic_bytes(Path(args.out) / "zero-update.json", (json.dumps(summary, indent=2) + "\n").encode())
        atomic_bytes(Path(args.out) / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    log_evaluation(args, summary, videos)
    print(json.dumps(summary, indent=2))
    if args.compare_sde and summary["zero_update_gate"]["recalibrate"]:
        raise SystemExit("Zero-update SDE gate failed. See zero-update.json.")
    return summary


if __name__ == "__main__":
    main()
