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

from core.common import atomic_write, wandb_options
from core.policies import TinyVLA, load_policy, read_tiny
from core.protocols import RECAP_VARIANTS
from core.replay import DemoReplay, RolloutReplay, demo_ids
from core.rollout import setup_threads
from methods import awr, rft


def deployment(policy, ema, device):
    with torch.random.fork_rng(devices=[]):
        return type(policy)(dict(config=vars(policy.model_config), model=policy.model.state_dict(),
                                 ema=ema, norm=policy.adapter.norm, tokenizer=policy.adapter.tok), device).eval()


class GateFailure(RuntimeError):
    def __init__(self, out, reason, metrics, steps):
        self.receipt = dict(gates=dict(metrics, passed=False, reason=reason), completed_steps=steps, qualifying=False)
        with atomic_write(out / "training.json", "w") as file:
            json.dump(self.receipt, file, indent=2)
            file.write("\n")
        super().__init__(reason)


def train(args):
    from train import autocast, update_ema

    device = torch.device(args.device)
    setup_threads(getattr(args, "threads", 2))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    stage_pool = getattr(args, "stage_pool", False)
    telemetry = getattr(args, "stage_metrics", None) if stage_pool else None
    offline = stage_pool or args.mode in ("recap", "matched-rft")
    conditioned = args.mode in RECAP_VARIANTS
    demo_only = args.mode in ("demo", "sft-continue")
    if conditioned:
        from methods.recap_policy import RecapVLA

        policy = RecapVLA.load(args.base.removeprefix("tiny:"), device, initialize=True,
                              label_dropout=args.label_dropout)
    else:
        policy = load_policy(args.base, device)
    tiny = isinstance(policy, TinyVLA)
    if not tiny and (args.demo_cache or args.ema is not None):
        raise ValueError("Mujuco demo replay and EMA currently require a tiny base")
    if demo_only and not args.demo_cache:
        raise ValueError("Demo-only training requires --demo-cache")
    if args.demo_episodes_from_base and not args.demo_cache:
        raise ValueError("--demo-episodes-from-base requires --demo-cache")
    fraction = 1. if demo_only else args.demo_frac if args.demo_cache else 0.
    if args.mode == "awr" and fraction == 1.:
        raise ValueError("AWR requires rollout replay; use --demo-frac below 1")
    recap_metrics = {} if conditioned else None
    if offline:
        from methods.recap import RecapReplay

        rollout = None
        if not demo_only:
            directory, = args.rollouts
            rollout = RecapReplay(directory) if conditioned else rft.matched_replay(directory)
        demo_rng = np.random.default_rng(args.seed)
        if args.resume:
            raise ValueError("Offline stage and matched training use a fresh Modal worker")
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
        settings["rollouts"] = rollout.fingerprint if rollout is not None else None
        settings["base_sha256"] = args.original_base_sha256
        if conditioned:
            settings.update(value_steps=args.value_steps, label_lr=args.label_lr, label_dropout=args.label_dropout)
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
    gates = None
    if stage_pool:
        from methods.recap import ActionGates, FLIP_THRESHOLD

        frozen_cpu = load_policy(args.base, "cpu")
        gates = ActionGates(args.gate_pack, frozen_cpu, deployment(policy, None, "cpu"))
        del frozen_cpu
        print(json.dumps(dict(zero_update_bit_identical=gates.zero_update)), flush=True)
        if not gates.zero_update:
            raise GateFailure(out, "zero-update actions are nonfinite or differ from v1",
                              dict(zero_update_bit_identical=False), 0)
    steps = args.steps
    awr_state = None
    if conditioned and steps:
        from methods.recap import prepare_recap

        frozen_v1 = load_policy(args.base, device).requires_grad_(False)
        if stage_pool and device.type == "cuda":
            precision = torch.autocast(device.type, dtype=torch.bfloat16)
        else:
            precision = nullcontext() if getattr(args, "fp32", False) else autocast(device)
        recap_metrics = prepare_recap(frozen_v1, rollout, seed=args.seed, steps=args.value_steps, precision=precision,
                                      variant=args.mode if stage_pool else None,
                                      **({"telemetry": telemetry} if telemetry is not None else {}))
        if telemetry is not None:
            telemetry.recap = recap_metrics
        print(json.dumps(recap_metrics, allow_nan=False), flush=True)
        del frozen_v1
    if args.mode == "awr":
        awr_state = saved["awr"] if saved is not None else awr.prepare_awr(policy, rollout, args)
        rollout.weights = awr_state["weights"].numpy()
        print(json.dumps(awr_state["metrics"], allow_nan=False), flush=True)
    if conditioned:
        from methods.recap_policy import update_recap_ema

        params = policy.trainable(args.freeze, label_lr=args.label_lr)
        update_ema = update_recap_ema
    else:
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
    if not stage_pool and args.wandb != "disabled":
        import wandb

        run = wandb.init(**wandb_options(), group=args.group, name=out.name, mode=args.wandb,
                         config=settings, dir=getattr(args, "wandb_dir", None))
    if offline:
        torch.manual_seed(args.seed)
    policy.train()
    lineage = {}
    try:
        lineage["demo_episode_ids"] = demo_ids(policy.meta or {})
    except ValueError:
        pass
    start = time.perf_counter()
    with run as logger:
        if logger:
            logger.summary.update(counts)
            if awr_state is not None:
                logger.summary.update(awr_state["metrics"])
            if recap_metrics is not None:
                logger.summary["recap"] = recap_metrics
        if not steps:
            state = dict(step=0, settings=settings, ema=ema, **lineage)
            if conditioned:
                state["recap"] = recap_metrics
            if gates is not None:
                state["gates"] = dict(gates.measure(deployment(policy, ema, "cpu"), conditioned=False), passed=True)
            policy.save(path, state)
        for step in range(start_step + 1, steps + 1):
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
                per_example_loss = policy.loss(batch, reduction="none")
                loss = per_example_loss
                if awr_state is not None:
                    loss = awr.weighted_loss(loss, weights, len(samples))
                loss = loss.mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at step {step}")
            loss.backward()
            optimizer.step()
            if ema is not None:
                update_ema(ema, policy.model, args.ema)
            if telemetry is not None:
                telemetry.capture(lambda: policy_step_metrics(
                    step, loss, per_example_loss, n_demo, optimizer, policy, args, conditioned))
            metrics = dict(step=step, loss=loss.item(), lr=optimizer.param_groups[0]["lr"],
                           steps_per_s=(step - start_step) / (time.perf_counter() - start))
            if logger:
                logger.log(metrics, step=step)
            if step == 1 or step % args.save_every == 0 or step == steps:
                print(json.dumps(metrics), flush=True)
            if step % args.save_every == 0 or step == steps:
                if gates is not None and step != steps:
                    continue
                state = dict(step=step, settings=settings, opt=optimizer.state_dict(),
                             numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                             **lineage)
                if ema is not None:
                    state["ema"] = ema
                if awr_state is not None:
                    state["awr"] = awr_state
                if conditioned and step == steps:
                    if gates is None:
                        from methods.recap import label_flip

                        recap_metrics["action_prefix_label_flip"] = label_flip(
                            deployment(policy, ema, device), rollout, args.seed)
                        print(json.dumps(recap_metrics["action_prefix_label_flip"], allow_nan=False), flush=True)
                    if logger:
                        logger.summary["recap"] = recap_metrics
                    state["recap"] = recap_metrics
                if gates is not None and step == steps:
                    descriptive_dense = conditioned and getattr(args, "stage2_dense", False)
                    gate_options = {"require_finite_commands": True} if descriptive_dense else {}
                    try:
                        state["gates"] = gates.measure(deployment(policy, ema, "cpu"), conditioned=conditioned,
                                                       **gate_options)
                    except ValueError as exc:
                        if not descriptive_dense:
                            raise
                        raise GateFailure(out, str(exc), dict(zero_update_bit_identical=gates.zero_update), step) from exc
                    if descriptive_dense:
                        deltas = [state["gates"].get(key) for key in ("mean_abs_action_delta_vs_v1",
                                  "mean_abs_good_bad_action_delta", "mean_abs_good_null_action_delta")]
                        if any(value is None or not math.isfinite(value) for value in deltas):
                            raise GateFailure(out, "Nonfinite Stage 2 RECAP-dense action gate", state["gates"], step)
                    if conditioned and not state["gates"]["label_flip_passed"]:
                        if not descriptive_dense:
                            raise GateFailure(out, f"RECAP label flip is nonfinite or below {FLIP_THRESHOLD}",
                                              state["gates"], step)
                    state["gates"]["passed"] = True
                    print(json.dumps(state["gates"], allow_nan=False), flush=True)
                policy.save(path, state)
    return path


@torch.no_grad()
def policy_step_metrics(step, loss, per_example, n_demo, optimizer, policy, args, conditioned):
    n_rollout = len(per_example) - n_demo
    grad_norms = [p.grad.detach().float().norm() for group in optimizer.param_groups for p in group["params"]
                  if p.grad is not None]
    metrics = {
        "policy/step": step,
        "policy/flow_matching_loss": loss.item(),
        "policy/demo_flow_matching_loss": per_example[n_rollout:].mean().item() if n_demo else None,
        "policy/rollout_flow_matching_loss": per_example[:n_rollout].mean().item() if n_rollout else None,
        "policy/grad_norm": torch.stack(grad_norms).norm().item() if grad_norms else 0.,
        "policy/lr": optimizer.param_groups[0]["lr"],
        "policy/ema_decay": args.ema,
        "compute/gpu_seconds": time.perf_counter() - args.gpu_started,
        "compute/gpu_seconds_cap": args.gpu_seconds_cap,
    }
    if conditioned:
        metrics["policy/label_embed_norm"] = policy.model.label_embed.weight.float().norm().item()
        metrics["policy/label_embed_lr"] = optimizer.param_groups[1]["lr"]
    return metrics


def add_training_args(parser, *, grpo=False, dsrl=False, offline=False):
    modes = ("demo", "all", "rft", "awr") + (("grpo",) if grpo else ()) + (("dsrl",) if dsrl else ())
    if offline:
        from methods.recap_policy import LABEL_DROPOUT, LABEL_LR

        modes += (*RECAP_VARIANTS, "matched-rft", "sft-continue")
        parser.add_argument("--label-lr", type=float, default=LABEL_LR)
        parser.add_argument("--label-dropout", type=float, default=LABEL_DROPOUT)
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
    can_zero = hasattr(args, "label_lr") and (
        getattr(args, "pool", None) is not None or args.mode in ("recap", "matched-rft"))
    if (args.steps < (0 if can_zero else 1) or min(args.batch_size, args.save_every) <= 0
            or not 0 < args.lr < math.inf or args.seed < 0):
        parser.error("Use a valid step count, positive batch size, learning rate and save interval, and nonnegative seed")
    if args.mode in RECAP_VARIANTS and not (0 < args.label_lr < math.inf and 0 <= args.label_dropout <= 1
                                     and args.value_steps > 0):
        parser.error("RECAP requires positive label LR and critic steps, and label dropout in [0, 1]")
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
    from core.stage2_layout import check_destination

    check_destination(args.out)
    validate_training_args(parser, args)
    from core import stage_exclusions
    from methods.sft import output_lock

    with output_lock(args.out):
        if stage_exclusions.registered_output(args.out):
            return
        return train(args)


if __name__ == "__main__":
    main()
