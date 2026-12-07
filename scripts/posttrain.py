"""Fit a policy's native loss on full rollout proposals and optional demo replay."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from core.common import wandb_options
from core.policies import TinyVLA, load_policy, read_tiny
from core.replay import DemoReplay, RolloutReplay, demo_ids
from core.rollout import setup_threads
from methods import awr, rft


def train(args):
    from train import autocast, update_ema

    device = torch.device(args.device)
    setup_threads(getattr(args, "threads", 2))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    offline = args.mode in ("recap", "matched-rft")
    conditioned = args.mode == "recap"
    if conditioned:
        from methods.recap_policy import RecapVLA

        policy = RecapVLA.load(args.base.removeprefix("tiny:"), device, initialize=True)
    else:
        policy = load_policy(args.base, device)
    tiny = isinstance(policy, TinyVLA)
    if not tiny and (args.demo_cache or args.ema is not None):
        raise ValueError("Mujuco demo replay and EMA currently require a tiny base")
    if args.mode == "demo" and not args.demo_cache:
        raise ValueError("Demo-only training requires --demo-cache")
    if args.demo_episodes_from_base and not args.demo_cache:
        raise ValueError("--demo-episodes-from-base requires --demo-cache")
    fraction = 1. if args.mode == "demo" else args.demo_frac if args.demo_cache else 0.
    if args.mode == "awr" and fraction == 1.:
        raise ValueError("AWR requires rollout replay; use --demo-frac below 1")
    recap_metrics = None
    if offline:
        from methods.recap import RecapReplay

        directory, = args.rollouts
        rollout = RecapReplay(directory) if conditioned else rft.matched_replay(directory)
        demo_rng = np.random.default_rng(args.seed)
        if args.resume:
            raise ValueError("Offline RECAP and matched RFT use a fresh Modal worker")
    else:
        rollout = RolloutReplay(args.rollouts, args.mode) if fraction < 1. else None
    if rollout is not None and not len(rollout.ends):
        raise ValueError(f"No rollout decisions available for mode={args.mode}")
    shape = getattr(args, "rollout_action_shape", None)
    if rollout is not None and shape is not None:
        for path in rollout.shards:
            with np.load(path, allow_pickle=False) as data:
                proposal = data["proposal"]
                if proposal.shape != (len(data["done"]), *shape) or not np.isfinite(proposal).all():
                    raise ValueError(f"Expected finite full normalized {shape} proposals in {path}")
    demo = DemoReplay(args.demo_cache, policy, args.demo_episodes_from_base) if fraction else None

    out = Path(args.out)
    path = out / ("latest.pt" if tiny else "pretrained_model")
    layout = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in rollout.shards] if rollout else []
    settings = {k: getattr(args, k) for k in ("mode", "batch_size", "lr", "freeze", "ema", "seed", "device")}
    settings.update(base_sha256=policy.checkpoint_sha256, demo_frac=fraction,
                    episode_ids=demo_ids(policy.meta) if args.demo_episodes_from_base else None,
                    demo_fingerprint=demo.data.meta.get("fingerprint") if demo else None,
                    rollouts=sha256(json.dumps(layout).encode()).hexdigest())
    if offline:
        settings["rollouts"] = rollout.fingerprint
        settings["base_sha256"] = args.original_base_sha256
        if conditioned:
            settings["value_steps"] = args.value_steps
    if args.mode == "awr":
        settings.update({key: getattr(args, key) for key in awr.DEFAULTS})
    if path.exists() and not args.resume:
        raise FileExistsError(f"{path} already exists. Use --resume or a fresh output directory.")
    start_step, saved = 0, None
    if args.resume:
        if tiny:
            saved, _ = read_tiny(path)
            policy.model.load_state_dict(saved["model"])
        else:
            policy = load_policy(f"lerobot:{path}", device)
            saved = policy.meta
        if saved["settings"] != settings:
            raise ValueError("Resume settings or training data differ from the saved run")
        start_step = saved["step"]
        if args.steps < start_step:
            raise ValueError(f"Checkpoint already reached step {start_step}")
    awr_state = None
    if conditioned:
        from methods.recap import prepare_recap

        frozen_v1 = load_policy(args.base, device).requires_grad_(False)
        precision = nullcontext() if getattr(args, "fp32", False) else autocast(device)
        recap_metrics = prepare_recap(frozen_v1, rollout, seed=args.seed, steps=args.value_steps, precision=precision)
        print(json.dumps(recap_metrics, allow_nan=False), flush=True)
        del frozen_v1
    if args.mode == "awr":
        awr_state = saved["awr"] if saved is not None else awr.prepare_awr(policy, rollout, args)
        rollout.weights = awr_state["weights"].numpy()
        print(json.dumps(awr_state["metrics"], allow_nan=False), flush=True)
    params = policy.trainable(args.freeze)
    if not any(group["params"] for group in params):
        raise ValueError("No trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    ema = ({k: v.detach().clone() for k, v in policy.model.state_dict().items()}
           if args.ema is not None else None)
    if saved is not None:
        optimizer.load_state_dict(saved["opt"])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        if ema is not None:
            for k, value in saved["ema"].items():
                ema[k].copy_(value)

    counts = {f"kept_rollout/task_{k}": v for k, v in (rollout.counts if rollout else {}).items()}
    counts.update({f"kept_demo/task_{k}": v for k, v in (demo.counts if demo else {}).items()})
    print(json.dumps(counts), flush=True)
    run = nullcontext()
    if args.wandb != "disabled":
        import wandb

        run = wandb.init(**wandb_options(), group=args.group, name=out.name, mode=args.wandb,
                         config=settings, dir=getattr(args, "wandb_dir", None))
    if offline:
        torch.manual_seed(args.seed)
    policy.train()
    start = time.perf_counter()
    with run as logger:
        if logger:
            logger.summary.update(counts)
            if awr_state is not None:
                logger.summary.update(awr_state["metrics"])
            if recap_metrics is not None:
                logger.summary["recap"] = recap_metrics
        for step in range(start_step + 1, args.steps + 1):
            exact = args.batch_size * fraction
            n_demo = int(exact)
            if exact > n_demo:
                n_demo += int(rng.random() < exact - n_demo)
            samples = rollout.sample(args.batch_size - n_demo, rng) if n_demo < args.batch_size else []
            if n_demo:
                if offline:
                    samples.extend(demo.sample(n_demo, demo_rng, execution_prefix=True, conditioned=conditioned))
                else:
                    samples.extend(demo.sample(n_demo, rng))
            observations, actions, weights = zip(*samples)
            batch = policy.collate(list(observations))
            batch["actions"] = torch.from_numpy(np.stack(actions)).to(device)
            optimizer.zero_grad(set_to_none=True)
            with (nullcontext() if getattr(args, "fp32", False) else autocast(device)):
                loss = policy.loss(batch, reduction="none")
                if awr_state is not None:
                    loss = awr.weighted_loss(loss, weights, len(samples))
                loss = loss.mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at step {step}")
            loss.backward()
            optimizer.step()
            if ema is not None:
                update_ema(ema, policy.model, args.ema)
            metrics = dict(step=step, loss=loss.item(), lr=optimizer.param_groups[0]["lr"],
                           steps_per_s=(step - start_step) / (time.perf_counter() - start))
            if logger:
                logger.log(metrics, step=step)
            if step == 1 or step % args.save_every == 0 or step == args.steps:
                print(json.dumps(metrics), flush=True)
            if step % args.save_every == 0 or step == args.steps:
                state = dict(step=step, settings=settings, opt=optimizer.state_dict(),
                             numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
                if ema is not None:
                    state["ema"] = ema
                if awr_state is not None:
                    state["awr"] = awr_state
                if conditioned and step == args.steps:
                    from methods.recap import label_flip

                    deployment = RecapVLA(dict(config=vars(policy.model_config), model=policy.model.state_dict(),
                                               ema=ema, norm=policy.adapter.norm, tokenizer=policy.adapter.tok),
                                         device)
                    recap_metrics["action_prefix_label_flip"] = label_flip(deployment, rollout, args.seed)
                    print(json.dumps(recap_metrics["action_prefix_label_flip"], allow_nan=False), flush=True)
                    if logger:
                        logger.summary["recap"] = recap_metrics
                    state["recap"] = recap_metrics
                # Preserve few-demo lineage for later post-training rounds.
                try:
                    state["demo_episode_ids"] = demo_ids(policy.meta or {})
                except ValueError:
                    pass
                policy.save(path, state)
    return path


def add_training_args(parser, *, grpo=False, dsrl=False, offline=False):
    modes = ("demo", "all", "rft", "awr") + (("grpo",) if grpo else ()) + (("dsrl",) if dsrl else ())
    if offline:
        modes += ("recap", "matched-rft")
    parser.add_argument("--mode", choices=modes, required=True)
    parser.add_argument("--demo-frac", "--demo-weight", type=float, default=0.25)
    parser.add_argument("--steps", type=int, required=not grpo, default=500 if grpo else None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--ema", type=float, nargs="?", const=0.999)
    parser.add_argument("--freeze", choices=("none", "vision", "vision+prefix"), default="none")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--gamma", type=float, default=awr.DEFAULTS["gamma"], help="AWR discount per replan")
    parser.add_argument("--beta", type=float, default=awr.DEFAULTS["beta"], help="AWR weight temperature")
    parser.add_argument("--w-max", type=float, default=awr.DEFAULTS["w_max"], help="AWR cap before normalization")
    parser.add_argument("--value-steps", type=int, default=awr.DEFAULTS["value_steps"], help="AWR value update steps")


def validate_training_args(parser, args):
    if not 0 <= args.demo_frac <= 1 or (args.ema is not None and not 0 <= args.ema < 1):
        parser.error("--demo-frac must be in [0, 1] and --ema in [0, 1)")
    if min(args.steps, args.batch_size, args.save_every) <= 0 or not 0 < args.lr < math.inf or args.seed < 0:
        parser.error("Use positive steps, batch size, learning rate and save interval, and a nonnegative seed")
    if args.mode == "awr":
        awr.validate_args(parser, args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--rollouts", type=Path, nargs="+", default=[])
    parser.add_argument("--demo-cache", type=Path)
    parser.add_argument("--demo-episodes-from-base", action="store_true")
    add_training_args(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), nargs="?", const="online",
                        default="disabled")
    parser.add_argument("--group", default="posttrain")
    args = parser.parse_args(argv)
    validate_training_args(parser, args)
    return train(args)


if __name__ == "__main__":
    main()
