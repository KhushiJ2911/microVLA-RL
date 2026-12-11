"""Collect one locked Stage 1 v1 pool or the locked Euler practice decisions on Modal."""
import argparse
import json
from pathlib import Path
import sys

from core import protocols, stage_wandb
from core.policies import checkpoint_digest, tiny_policy_spec, tiny_spec_parts
from core.rollout import Results, add_rollout_worker_args
from infra.spend import DEFAULT_CAP, DEFAULT_MAX_CONTAINERS, stage_step
from methods.recap import stage_recording


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument("--seed", type=int, choices=(protocols.STAGE_SEEDS[0], *protocols.ANALYSIS_SEEDS))
    split.add_argument("--practice", action="store_true")
    parser.add_argument("--locks", type=Path, required=True)
    parser.add_argument("--base", required=True, help="tiny:PATH to the preregistered v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sampler", choices=("euler", "flow-sde"),
                        help="defaults to Flow-SDE for seed pools and Euler for practice")
    parser.add_argument("--shard-size", type=int, default=4, help="episodes per shard, keeping four replicas together")
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    parser.add_argument("--max-containers", type=int, default=DEFAULT_MAX_CONTAINERS)
    add_rollout_worker_args(parser)
    stage_wandb.add_args(parser)
    argv = list(sys.argv[1:] if argv is None else argv)
    with stage_step():
        args = parser.parse_args(argv)
    from core.stage2_layout import check_destination

    check_destination(args.out)
    args._stage_cli_argv = argv
    with stage_step("collect-pool"):
        return collect(args, parser)


def collect(args, parser):
    args.sampler = args.sampler or ("euler" if args.practice else "flow-sde")
    if args.practice and args.sampler != "euler":
        parser.error("--practice requires Euler")
    if args.rollout_gpu:
        parser.error("Stage 1 collection uses CPU FP32")
    kind, base, beta = tiny_spec_parts(args.base)
    if kind != "tiny" or checkpoint_digest(base) != protocols.V1_SHA256:
        parser.error("--base must be the preregistered tiny v1 checkpoint")
    spec = tiny_policy_spec(kind, base.resolve(), beta)
    locks = protocols.read_stage_locks(args.locks)
    locked = locks["practice"] if args.practice else locks["pools"]["pools"][str(args.seed)]
    jobs = protocols.stage_collection_jobs(locked, args.sampler)
    receipt_path = args.out / "collection-manifest.json"

    from infra.modal_app import _worker_signature, collect_modal, rollout_config

    config = rollout_config(args)
    worker_signature = _worker_signature(config)
    with Results(args.out) as results, stage_step():
        protocols.write_manifest(args.out / "manifest.json", locked)
        protocols.write_manifest(args.out / "collection.json", dict(lock_sha256=locked["sha256"],
                                                                    sampler=args.sampler, policy_spec=spec))
        if receipt_path.exists():
            episodes, receipt = stage_recording(args.out, locked, worker_signature=worker_signature)
        else:
            collect_modal(results, spec, jobs, record=True, shard_size=args.shard_size, config=config,
                          spend_cap=args.spend_cap, max_containers=args.max_containers)
            if list(results.pending(spec, jobs, record=True)):
                raise RuntimeError("Incomplete Stage 1 collection")
            episodes, receipt = stage_recording(args.out, locked, collecting=True, worker_signature=worker_signature)
            protocols.write_manifest(receipt_path, receipt)
    from core.stage_reporting import pool_payload

    stage_wandb.publish(args, args.out, lambda: pool_payload(args, locks, locked, episodes, receipt))
    print(json.dumps({key: receipt[key] for key in ("sampler", "episodes", "per_task", "sha256")}, indent=2))
    return receipt


if __name__ == "__main__":
    main()
