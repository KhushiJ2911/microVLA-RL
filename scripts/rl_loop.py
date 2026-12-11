"""Run resumable LIBERO-Spatial rollout, post-training, and dev rounds on Modal."""
import argparse
from functools import partial
from hashlib import file_digest
import json
import math
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from core.common import atomic_write, wandb_options
from core.policies import FLOW_SDE, add_sde_args, sde_settings
from core.protocols import SUITE, TASKS, evaluation_jobs, training_jobs, write_manifest
from core.rollout import GROUP_FIELDS, SETTLED_FIELDS, Results, add_rollout_worker_args, job_key, make_jobs, same_shard
from core.update_audit import AUDIT_SIZE
from infra.modal_posttrain import add_modal_args, load_training_result, run_modal_dsrl, run_modal_posttrain
from infra.spend import DEFAULT_CAP, DEFAULT_MAX_CONTAINERS
from methods import dsrl as noise_policy
from methods.awr import DEFAULTS as AWR_DEFAULTS
from methods.grpo import DEMO_WEIGHT, GRPO_SETTINGS, LR as GRPO_LR, MIN_MIXED_GROUPS, MIN_MIXED_TASKS
from methods.sft import output_lock
from scripts.posttrain import validate_training_args


STAGES = ("collect", "train", "dev")
RETRY_SETTINGS = ("lr", "grpo_rollout_batch", "grpo_demo_batch", "grpo_passes")
TABLE_COLUMNS = ("round", "rollouts_used_so_far", "collect_success", "dev_success",
                 "kept_decisions", "cumulative_modal_cost")


def round_dir(out, index):
    return out / f"round-{index:03d}"


def save_state(out, state):
    with atomic_write(out / "state.json", "w") as file:
        json.dump(state, file, indent=2, allow_nan=False)
        file.write("\n")


def load_state(args):
    kind, _, value = args.base.partition(":")
    if kind != "tiny" or not value:
        raise ValueError("--base must be tiny:PATH")
    base = Path(value).expanduser().resolve()
    with base.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    adjustable = ("out", "budget", "rounds", "spend_cap", "max_containers", "retrain_round")
    config = {key: value for key, value in vars(args).items() if key not in adjustable}
    if args.mode != "awr":
        for key in AWR_DEFAULTS:
            config.pop(key, None)
    if args.mode != "dsrl":
        for key in ("dsrl_beta", "dsrl_epochs", "dsrl_clip", "dsrl_kl_max", "dsrl_fixed_std", "record_images"):
            config.pop(key, None)
    if args.mode != "grpo":
        for key in (*GRPO_SETTINGS, "min_mixed_groups"):
            config.pop(key, None)
    else:
        for key, value in GRPO_SETTINGS.items():
            config.setdefault(key, value)
    for key in ("rft_from_grpo_data", "online_rft_from_grpo_data"):
        if config.get(key) is not None:
            config[key] = str(Path(config[key]).expanduser().resolve())
        else:
            config.pop(key, None)
    if not grouped(args):
        for key in ("groups_per_task", "hard_groups_per_task", "sde"):
            config.pop(key, None)
        # Keep pre-GRPO loop receipts resumable under the historical worker defaults.
        for key, default in dict(rollout_cpu=2., rollout_memory=None, rollout_num_envs=1, rollout_gpu=None,
                                 rollout_lp_threads=None, render_every_step=False, shard_size=5).items():
            if config.get(key) == default:
                config.pop(key, None)
    config.update(base=f"tiny:{base}", base_sha256=digest, demo_cache=str(args.demo_cache))
    path = args.out / "state.json"
    if path.exists():
        state = json.loads(path.read_text())
        retry = getattr(args, "retrain_round", None)
        previous = dict(state["config"])
        allowed = ()
        if args.mode == "grpo":
            previous.setdefault("grpo_passes", GRPO_SETTINGS["grpo_passes"])
            if retry is not None:
                allowed = RETRY_SETTINGS
            elif (args.rounds > len(state["rounds"]) and not state.get("stop_reason")
                  and all(data.get("logged") for data in state["rounds"])):
                allowed = ("grpo_passes",)
        if ({key: value for key, value in previous.items() if key not in allowed}
                != {key: value for key, value in config.items() if key not in allowed}):
            raise ValueError("Loop settings or base checkpoint changed. Use a fresh --out.")
        if args.mode == "grpo" and retry is None:
            state["config"]["grpo_passes"] = config["grpo_passes"]
        return state
    return dict(config=config, wandb_id=uuid4().hex[:8], rounds=[])


def total_cost(state):
    return sum(data.get("prior_train_cost", 0.) + sum(data[stage]["modal_cost"] for stage in STAGES if stage in data)
               for data in state["rounds"])


def prepare_grpo_retry(args, state, index):
    if (args.mode != "grpo" or index < 0 or index != len(state["rounds"]) - 1 or args.rounds != index + 1
            or not all(data.get("logged") for data in state["rounds"][:index])):
        raise ValueError("Retry the latest existing GRPO round with --rounds set to its index plus one")
    data = state["rounds"][index]
    collection = data.get("collect", {})
    if (not collection.get("complete") or not collection.get("signal_gate", {}).get("passed")
            or collection["policy_calls"] < AUDIT_SIZE):
        raise ValueError("GRPO retry requires a complete collection that passed the collection gates")
    work = round_dir(args.out, index)
    train = work / "train"
    attempt = data.get("train") or load_training_result(train)
    attempt_cost = (attempt or {}).get("modal_cost", 0.)
    if total_cost(state) + (0. if "train" in data else attempt_cost) >= args.budget:
        raise ValueError("The GRPO retry budget must exceed the cost already recorded for this run")
    if train.exists() or attempt:
        archive = work / f"train-before-retry-{uuid4().hex[:8]}"
        archive.mkdir()
        save_state(archive, state)
        if train.exists():
            train.rename(archive / "train")
        data["prior_train_cost"] = data.get("prior_train_cost", 0.) + attempt_cost
        print(f"Archived prior GRPO attempt at {archive}", flush=True)
    for key in ("train", "update_gate", "logged"):
        data.pop(key, None)
    if state.get("stop_reason", {}).get("round") == index:
        state.pop("stop_reason")
    state["config"].update(lr=args.lr)
    for key in RETRY_SETTINGS[1:]:
        state["config"][key] = getattr(args, key, GRPO_SETTINGS[key])


def verify_group_resets(jobs, rows):
    groups = {}
    for job, row in zip(jobs, rows, strict=True):
        group = job["group_id"]
        if any(row.get(key) != job[key] for key in GROUP_FIELDS):
            raise ValueError(f"Collection disagrees with the manifest for group {group}")
        groups.setdefault(group, []).append(row)
    for group, members in groups.items():
        if any(row.get("shard_id") for row in members) and not same_shard(members):
            raise ValueError(f"Replicas in group {group} did not share a rollout shard")
        hashes = {tuple(row.get(key) for key in SETTLED_FIELDS) for row in members}
        if len(hashes) != 1 or not all(next(iter(hashes))):
            raise ValueError(f"Replicas in group {group} disagree on the settled poses or observation")


def mixed_group_signal(rows, minimum=MIN_MIXED_GROUPS):
    outcomes = {}
    for row in rows:
        outcomes.setdefault((row["task_id"], row["group_id"]), set()).add(bool(row["success"]))
    task_counts = {str(task): 0 for task in TASKS}
    for (task, _), rewards in outcomes.items():
        task_counts[str(task)] += len(rewards) == 2
    mixed, tasks = sum(task_counts.values()), sum(count > 0 for count in task_counts.values())
    return dict(mixed_groups=mixed, mixed_groups_by_task=task_counts, mixed_tasks=tasks,
                total_groups=len(outcomes), min_mixed_groups=minimum, min_mixed_tasks=MIN_MIXED_TASKS,
                passed=mixed >= minimum and tasks >= MIN_MIXED_TASKS)


def rollout_stage(collect, spec, jobs, out, budget, *, record=False, success_only=False, shard_size=5,
                  min_mixed_groups=None):
    with Results(out) as results:
        keys = [job_key(spec, job) for job in jobs]
        prior = sum(results.rows.get(key, {}).get("modal_cost", 0.) for key in keys)
        if collect is not None and prior < budget:
            collect(results, spec, jobs, record=record, success_only=success_only, shard_size=shard_size, quiet=True)
        rows = [results.rows[key] for key in keys if key in results.rows]
        complete = not list(results.pending(spec, jobs, record, success_only))
    if complete and jobs and "group_id" in jobs[0]:
        verify_group_resets(jobs, rows)
    rates = {}
    for task in TASKS:
        outcomes = [row["success"] for row in rows if row["task_id"] == task]
        if outcomes:
            rates[str(task)] = sum(outcomes) / len(outcomes)
    data = dict(complete=complete, successes=sum(row["success"] for row in rows), episodes=len(rows),
                per_task=rates, modal_cost=sum(row.get("modal_cost", 0.) for row in rows) if collect else 0.)
    if record and jobs and "group_id" in jobs[0]:
        data["shard_ids"] = sorted(Path(row["trajectory"]).name for row in rows if row.get("trajectory"))
        data["successful_shard_ids"] = sorted(Path(row["trajectory"]).name for row in rows
                                              if row.get("trajectory") and row["success"])
        data["policy_calls"] = sum(row.get("policy_calls", 0) for row in rows)
    if min_mixed_groups is not None and complete:
        data["signal_gate"] = mixed_group_signal(rows, min_mixed_groups)
    return data


def print_rollouts(index, stage, result):
    print(f"Round {index} {stage} {result['successes']}/{result['episodes']} successes, "
          f"estimated ${result['modal_cost']:.4f}", flush=True)


def metrics_for(state, index):
    data = state["rounds"][index]
    collect, train, dev = data["collect"], data["train"], data.get("dev")
    history = state["rounds"][:index + 1]
    metrics = dict(round=index, rollouts_used_so_far=sum(r["train"]["new_rollout_episodes"] for r in history),
                   collect_success=collect["successes"] / collect["episodes"],
                   dev_success=dev["successes"] / dev["episodes"] if dev else None,
                   kept_decisions=train["kept_decisions"],
                   cumulative_modal_cost=total_cost({"rounds": history}))
    metrics.update(train.get("awr_metrics", {}))
    metrics.update(train.get("grpo_metrics", {}))
    metrics.update(train.get("dsrl_metrics", {}))
    for prefix, summary in (("collect", collect), ("dev", dev)):
        if summary:
            metrics.update({f"{prefix}/success/task_{task}": rate for task, rate in summary["per_task"].items()})
    return metrics


def grouped(args):
    return args.mode in ("grpo", "dsrl") or bool(getattr(args, "rft_from_grpo_data", None)
                                                or getattr(args, "online_rft_from_grpo_data", None))


def shared_source(config):
    source = config.get("rft_from_grpo_data") or config.get("online_rft_from_grpo_data")
    if source is None:
        return None, None
    root = Path(source)
    source_config = json.loads((root / "state.json").read_text())["config"]
    fixed = ("base_sha256", "seed", "groups_per_task", "hard_groups_per_task", "demo_cache",
             "replay_demos_per_task", "steps", "demo_frac")
    if (source_config["mode"] != "grpo" or any(source_config[k] != config[k] for k in fixed)
            or source_config.get("sde", FLOW_SDE) != config.get("sde", FLOW_SDE)):
        raise ValueError("RFT controls must share the GRPO base, seed, groups, demo replay and minibatch cap")
    if "online_rft_from_grpo_data" in config:
        workers = ("rollout_cpu", "rollout_memory", "rollout_num_envs", "rollout_gpu",
                   "rollout_lp_threads", "render_every_step", "shard_size")
        if any(source_config.get(k) != config.get(k) for k in workers):
            raise ValueError("Online RFT must use the GRPO rollout worker settings")
    return root, source_config["base"]


def run_loop(args, *, collect=None, train=None):
    from core.stage2_layout import check_destination

    check_destination(args.out)
    dsrl = args.mode == "dsrl"
    if train is None:
        train = run_modal_dsrl if dsrl else run_modal_posttrain
    if collect is None:
        from infra.modal_app import collect_modal, rollout_config

        collect = partial(collect_modal, spend_cap=getattr(args, "spend_cap", DEFAULT_CAP),
                          max_containers=getattr(args, "max_containers", DEFAULT_MAX_CONTAINERS))
        if hasattr(args, "rollout_cpu"):
            collect = partial(collect, config=rollout_config(args))
    args.out = args.out.expanduser().resolve()
    args.demo_cache = args.demo_cache.expanduser().resolve()
    protocol = grouped(args)
    dev_jobs = evaluation_jobs("dev") if protocol else make_jobs(SUITE, TASKS, args.dev_inits, args.eval_noise_seed)
    shard_size = getattr(args, "shard_size", 5)
    with output_lock(args.out):
        state = load_state(args)
        retry = getattr(args, "retrain_round", None)
        if retry is not None:
            prepare_grpo_retry(args, state, retry)
            save_state(args.out, state)
        source, source_base = shared_source(state["config"])
        if protocol:
            write_manifest(args.out / "dev-manifest.json", dev_jobs)
            write_manifest(args.out / "test-manifest.json", evaluation_jobs("test"))
        save_state(args.out, state)
        current = base = state["config"]["base"]
        if retry:
            current = f"tiny:{round_dir(args.out, retry - 1) / 'train' / 'latest.pt'}"
        if dsrl:
            init_policy = args.out / "noise-init.pt"
            if not init_policy.is_file():
                noise_policy.initialize(base, init_policy, args.seed, fixed_std=getattr(args, "dsrl_fixed_std", True))
            current = f"dsrl:{base}@{init_policy}"
        run = None
        try:
            for index in range(retry or 0, args.rounds):
                if index < len(state["rounds"]):
                    data = state["rounds"][index]
                else:
                    data = {}
                ready_to_log = "train" in data if protocol else data.get("dev", {}).get("complete")
                if total_cost(state) >= args.budget and not ready_to_log:
                    break
                if index == len(state["rounds"]):
                    state["rounds"].append(data)
                work = round_dir(args.out, index)
                use_rollouts = args.mode != "demo" and args.demo_frac < 1
                collection_dir = work / "collect"
                reuse = source is not None and (getattr(args, "rft_from_grpo_data", None) or index == 0)
                if reuse:
                    collection_dir = round_dir(source, index) / "collect"

                source_round = None
                source_train = {}
                if reuse:
                    source_rounds = json.loads((source / "state.json").read_text())["rounds"]
                    source_round = source_rounds[index] if index < len(source_rounds) else {}
                    source_train = source_round.get("train", {})
                    if getattr(args, "online_rft_from_grpo_data", None):
                        source_collection = source_round.get("collect", {})
                        if not source_collection.get("complete"):
                            print(f"Waiting for GRPO collection at {collection_dir}", flush=True)
                            break
                        if not source_collection.get("signal_gate", {}).get("passed"):
                            raise ValueError("The shared GRPO collection did not pass the mixed-group gate")
                    else:
                        if not source_train:
                            print(f"Waiting for the GRPO training receipt at {round_dir(source, index)}", flush=True)
                            break
                        if source_train.get("skipped") or source_round.get("update_gate", {}).get("reason"):
                            raise ValueError("The shared GRPO round did not pass its training gates")
                if not data.get("collect", {}).get("complete"):
                    behavior = current
                    if protocol:
                        jobs = training_jobs(index, args.seed, args.groups_per_task, args.hard_groups_per_task,
                                             sde=getattr(args, "sde", FLOW_SDE))
                        write_manifest(work / "manifest.json", jobs)
                        if dsrl:
                            # Keep the saved manifest byte-identical to GRPO. DSRL uses plain Euler.
                            jobs = [{key: value for key, value in job.items() if key != "sde"} for job in jobs]
                            if getattr(args, "record_images", False):
                                jobs = [dict(job, record_images=True) for job in jobs]
                        if reuse:
                            manifest = round_dir(source, index) / "manifest.json"
                            if not manifest.is_file() or not (collection_dir / "results.jsonl").is_file():
                                print(f"Waiting for GRPO collection at {collection_dir}", flush=True)
                                break
                            write_manifest(manifest, jobs)
                            behavior = (source_base if index == 0 else
                                        f"tiny:{round_dir(source, index - 1) / 'train' / 'latest.pt'}")
                    else:
                        start = index * args.episodes_per_task
                        inits = f"random:{start}-{start + args.episodes_per_task - 1}"
                        jobs = make_jobs(SUITE, TASKS, inits, args.seed + index)
                    remaining = args.budget - total_cost(state) + data.get("collect", {}).get("modal_cost", 0.)
                    data["collect"] = rollout_stage(None if reuse else collect, behavior, jobs, collection_dir,
                                                    remaining, record=True,
                                                    success_only=args.mode == "rft" and not protocol,
                                                    shard_size=shard_size,
                                                    min_mixed_groups=(getattr(args, "min_mixed_groups", MIN_MIXED_GROUPS)
                                                                      if args.mode == "grpo" else None))
                    save_state(args.out, state)
                    print_rollouts(index, "collect", data["collect"])
                    if not data["collect"]["complete"] or total_cost(state) >= args.budget:
                        break

                if args.mode == "grpo":
                    signal = data["collect"]["signal_gate"]
                    if not signal["passed"] or data["collect"]["policy_calls"] < AUDIT_SIZE:
                        reason = "insufficient_mixed_groups" if not signal["passed"] else "insufficient_audit_decisions"
                        data["train"] = dict(skipped=True, reason=reason, modal_cost=0., kept_decisions=0,
                                             new_rollout_episodes=0)
                        state["stop_reason"] = dict(round=index, reason=reason, **signal)
                        save_state(args.out, state)
                        print(f"GRPO update skipped for round {index}: {state['stop_reason']}", flush=True)
                        break
                if reuse and data["collect"]["shard_ids"] != source_round["collect"]["shard_ids"]:
                    raise ValueError("RFT source shard IDs differ from the GRPO collection")
                if "train" not in data:
                    out = work / "train"
                    first = 0 if args.include_previous else index
                    collection = state["rounds"][first:index + 1]
                    eligible = "successes" if args.mode == "rft" else "episodes"
                    if use_rollouts and not any(r["collect"][eligible] for r in collection):
                        data["train"] = dict(skipped=True, modal_cost=0., kept_decisions=0, new_rollout_episodes=0)
                        print(f"Round {index} train skipped because RFT had no successful episodes", flush=True)
                    else:
                        result = load_training_result(out)
                        if result is None:
                            rollouts = ([collection_dir] if protocol else
                                        [round_dir(args.out, i) / "collect" for i in range(first, index + 1)])
                            settings = dict(vars(args), out=out, base=base if args.train_from == "base" else current,
                                            rollouts=rollouts, wandb=args.wandb if protocol else "disabled")
                            if protocol and args.mode in ("grpo", "rft"):
                                settings["grouped_vla"] = True
                                settings["expected_trained_shard_ids"] = data["collect"][
                                    "successful_shard_ids" if args.mode == "rft" else "shard_ids"]
                                if "trained_shard_sha256" in source_train:
                                    digests = source_train["trained_shard_sha256"]
                                    settings["expected_trained_shard_sha256"] = {
                                        shard: digests[shard] for shard in settings["expected_trained_shard_ids"]}
                                demo_receipt = source_train if reuse else (state["rounds"][0]["train"] if index else None)
                                if demo_receipt and "replay_episode_ids" in demo_receipt:
                                    expected_demos = demo_receipt["replay_episode_ids"]
                                    settings["expected_replay_episode_ids"] = expected_demos
                                    if expected_demos:
                                        settings["fixed_demo_ids"] = expected_demos
                            result = train(SimpleNamespace(**settings), quiet=True)
                        if reuse:
                            digests = result["trained_shard_sha256"]
                            if set(digests) != set(data["collect"]["successful_shard_ids"]):
                                raise ValueError("RFT shard IDs differ from the shared GRPO collection")
                            if "trained_shard_sha256" in source_train and any(
                                    digest != source_train["trained_shard_sha256"][shard] for shard, digest in digests.items()):
                                raise ValueError("RFT shard contents differ from the GRPO training receipt")
                            if ("replay_episode_ids" in source_train
                                    and result.get("replay_episode_ids", []) != source_train["replay_episode_ids"]):
                                raise ValueError("RFT replay demo IDs differ from the GRPO training receipt")
                        data["train"] = dict(result, new_rollout_episodes=data["collect"][eligible] if use_rollouts else 0)
                        if protocol and use_rollouts:
                            data["train"]["source_shard_ids"] = data["collect"]["shard_ids"]
                        if reuse:
                            data["train"]["shared_grpo_round"] = index
                        seconds = (f"{result['cpu_seconds']:.1f} CPU seconds" if dsrl else
                                   f"{result['gpu_seconds']:.1f} GPU seconds")
                        print(f"Round {index} train {result['kept_decisions']} decisions, "
                              f"rollout pack {result['rollout_pack_bytes'] / 2**20:.2f} MiB, "
                              f"{seconds}, estimated ${result['modal_cost']:.4f}", flush=True)
                    save_state(args.out, state)
                    if not protocol and total_cost(state) >= args.budget:
                        break
                if args.mode == "grpo" and "grpo_metrics" in data["train"]:
                    metrics = data["train"]["grpo_metrics"]
                    reason = metrics["stop_reason"]
                    if not (reason and reason.startswith("nonfinite")):
                        if metrics["accepted_steps"] < 1:
                            reason = "insufficient_accepted_steps"
                        elif metrics["max_high_clip_streak"] >= 2:
                            reason = "high_informative_clip_fraction"
                        else:
                            reason = None
                    data["update_gate"] = dict(passed=reason is None, reason=reason)
                    if reason:
                        state["stop_reason"] = dict(round=index, reason=reason)
                    save_state(args.out, state)
                    if reason:
                        print(f"GRPO expansion stopped in round {index}: {reason}", flush=True)
                        break
                if not data["train"].get("skipped"):
                    checkpoint = work / "train" / "latest.pt"
                    if not checkpoint.is_file():
                        raise FileNotFoundError(checkpoint)
                    current = f"dsrl:{base}@{checkpoint}" if dsrl else f"tiny:{checkpoint}"

                if not protocol and not data.get("dev", {}).get("complete"):
                    remaining = args.budget - total_cost(state) + data.get("dev", {}).get("modal_cost", 0.)
                    data["dev"] = rollout_stage(collect, current, dev_jobs, work / "dev", remaining,
                                                shard_size=shard_size)
                    save_state(args.out, state)
                    print_rollouts(index, "dev", data["dev"])
                    if not data["dev"]["complete"]:
                        break

                if not data.get("logged"):
                    metrics = metrics_for(state, index)
                    if args.wandb == "online":
                        import wandb

                        if run is None:
                            run = wandb.init(**wandb_options(), group=args.group, name=args.out.name,
                                             id=state["wandb_id"], resume="allow", config=state["config"])
                        table = [[metrics_for(state, i)[column] for column in TABLE_COLUMNS] for i in range(index + 1)]
                        run.log({**metrics, "results": wandb.Table(columns=list(TABLE_COLUMNS), data=table)}, step=index)
                    data["logged"] = True
                    save_state(args.out, state)
        finally:
            if run is not None:
                run.finish()
        if total_cost(state) >= args.budget:
            print(f"Budget stop at estimated ${total_cost(state):.4f} (budget ${args.budget:.2f})", flush=True)
    return state


def main(argv=None):
    from infra.modal_app import rollout_config

    parser = argparse.ArgumentParser(description=__doc__)
    add_modal_args(parser, grpo=True, dsrl=True)
    add_rollout_worker_args(parser)
    parser.set_defaults(batch_size=None, lr=None, freeze=None, demo_frac=None, steps=None)
    add_sde_args(parser)
    parser.add_argument("--max-containers", type=int, default=DEFAULT_MAX_CONTAINERS)
    parser.add_argument("--grpo-clip", "--clip", type=float, default=GRPO_SETTINGS["grpo_clip"])
    parser.add_argument("--grpo-kl-max", "--kl-max", type=float, default=GRPO_SETTINGS["grpo_kl_max"])
    parser.add_argument("--max-minibatches", type=int, default=GRPO_SETTINGS["max_minibatches"])
    parser.add_argument("--min-mixed-groups", type=int, default=MIN_MIXED_GROUPS)
    parser.add_argument("--dsrl-clip", type=float, default=noise_policy.CLIP)
    parser.add_argument("--dsrl-kl-max", type=float, default=noise_policy.KL_STOP)
    parser.add_argument("--dsrl-fixed-std", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--retrain-round", type=int, metavar="N", help="archive and retrain the latest collected GRPO round")
    parser.add_argument("--episodes-per-task", type=int)
    parser.add_argument("--groups-per-task", type=int, default=12)
    parser.add_argument("--hard-groups-per-task", type=int, default=30)
    parser.add_argument("--dsrl-epochs", type=int, default=noise_policy.EPOCHS)
    parser.add_argument("--dsrl-beta", type=float, default=noise_policy.BETA, help="DSRL KL penalty to standard-normal noise")
    parser.add_argument("--record-images", action="store_true", help="include TinyVLA inputs in DSRL shards")
    parser.add_argument("--shard-size", type=int, default=5)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--rft-from-grpo-data", type=Path, metavar="GRPO_OUT", help="reuse each GRPO collection")
    controls.add_argument("--online-rft-from-grpo-data", type=Path, metavar="GRPO_OUT",
                          help="reuse the first GRPO collection and collect later rounds with the current RFT checkpoint")
    parser.add_argument("--from", dest="train_from", choices=("base", "current"), default="current")
    parser.add_argument("--include-previous", action="store_true")
    parser.add_argument("--dev-inits", default="bench:10-19")
    parser.add_argument("--eval-noise-seed", type=int, default=0)
    parser.add_argument("--budget", type=float, default=math.inf, help="estimated dollars, checked between stages")
    parser.add_argument("--group", default="rl-loop")
    parser.add_argument("--wandb", choices=("online", "disabled"), default="online")
    args = parser.parse_args(argv)
    dsrl = args.mode == "dsrl"
    if args.retrain_round is not None and (args.mode != "grpo" or not 0 <= args.retrain_round == args.rounds - 1):
        parser.error("--retrain-round requires --mode grpo and --rounds N+1")
    try:
        args.sde = sde_settings(args)
    except ValueError as exc:
        parser.error(str(exc))
    del args.sde_sigma_scale, args.sde_times
    if args.steps is None:
        args.steps = args.max_minibatches if args.mode == "grpo" else (400 if grouped(args) else 500)
    if args.demo_frac is None:
        args.demo_frac = 0. if dsrl else DEMO_WEIGHT
    if args.record_images and not dsrl:
        parser.error("--record-images applies to DSRL")
    if grouped(args):
        if args.mode != "rft" and (args.rft_from_grpo_data or args.online_rft_from_grpo_data):
            parser.error("RFT controls require --mode rft")
        if (args.train_from != "current" or args.include_previous or args.episodes_per_task is not None
                or args.eval_noise_seed != 0 or args.dev_inits != "bench:10-19"):
            parser.error("The grouped protocol uses current-round data and fixed eval jobs")
        if dsrl:
            if args.demo_frac or args.ema is not None or args.freeze is not None:
                parser.error("DSRL trains only the noise policy, with frozen TinyVLA and zero demo replay")
            if (args.dsrl_epochs < 1 or not 0 <= args.dsrl_beta < math.inf or not 0 < args.dsrl_clip < 1
                    or not 0 <= args.dsrl_kl_max < math.inf):
                parser.error("DSRL requires positive epochs, clip in (0, 1), and finite nonnegative beta and KL")
            args.record_images = True  # The fixed action audit reruns the frozen denoiser on recorded observations.
            args.batch_size = noise_policy.BATCH_SIZE if args.batch_size is None else args.batch_size
            args.lr = noise_policy.LR if args.lr is None else args.lr
        else:
            grpo = args.mode == "grpo"
            defaults = dict(batch_size=64, freeze="vision+prefix", ema=None if grpo else .999)
            for key, value in defaults.items():
                if getattr(args, key) is None:
                    setattr(args, key, value)
                elif getattr(args, key) != value:
                    parser.error(f"The grouped protocol fixes --{key.replace('_', '-')} to {value}")
            if args.lr is None:
                args.lr = GRPO_LR if grpo else 1e-4
            if args.gpu != "L4" or (not grpo and args.lr != 1e-4):
                parser.error("Use L4 for grouped VLA updates and 1e-4 LR for RFT controls")
            if grpo and (not 0 <= args.demo_frac < 1 or not 0 < args.grpo_clip < 1
                         or not 0 <= args.grpo_kl_max < math.inf
                         or min(args.grpo_rollout_batch, args.grpo_demo_batch) < 1):
                parser.error("GRPO requires demo weight in [0, 1), clip in (0, 1), finite nonnegative KL and positive batches")
        if args.rounds > 2047 or min(args.groups_per_task, args.hard_groups_per_task) < 1:
            parser.error("Use at most 2047 rounds and positive group counts")
    else:
        args.batch_size = 8 if args.batch_size is None else args.batch_size
        args.lr = 1e-4 if args.lr is None else args.lr
        args.freeze = "none" if args.freeze is None else args.freeze
        if args.episodes_per_task is None or args.episodes_per_task < 1:
            parser.error("--episodes-per-task must be positive")
        if args.rounds * args.episodes_per_task > 2**32:
            parser.error("random reset seeds must fit in uint32")
    validate_training_args(parser, args)
    rollout_config(args)
    if min(args.rounds, args.replay_demos_per_task, args.shard_size, args.max_containers,
           args.min_mixed_groups, args.max_minibatches) < 1:
        parser.error("round, shard and demo counts must be positive")
    if not args.dev_inits.startswith("bench:") or not args.budget >= 0:
        parser.error("use bench dev inits and a nonnegative budget")
    state = run_loop(args)
    if state.get("stop_reason") or len(state["rounds"]) < args.rounds or not state["rounds"][-1].get("logged"):
        raise SystemExit("RL loop stopped before completing the requested rounds. See state.json.")
    return state


if __name__ == "__main__":
    main()
