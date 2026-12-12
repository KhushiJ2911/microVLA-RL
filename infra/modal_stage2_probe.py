"""Single-delivery L4 fits for the round-one practice diagnostic."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import time

# Never initialize NumPy or Torch before the worker pins.
from core.common import atomic_write
from core.stage_test_evidence import verify_worker_source
from infra.modal_app import STARTUP_ALLOWANCE, claim_stage2_entry, modal, pin_stage2_cpu_env, stage2_cpu_runtime
from infra.modal_stage2 import ASSETS, CPU, MEMORY_MIB, RATE, training_image_for
from infra.spend import MARGIN, assert_no_failure, reserve


DEPLOYMENTS = ("raw", "ema99", "ema999")


class ExtraEMA:
    """The trainer retains ownership of the .999 shadow and its export."""

    def initialize(self, params):
        self.shadow = [p.detach().clone() for p in params]

    def accepted(self, params):
        from methods.stage2_online import update_actor_ema

        update_actor_ema(self.shadow, params, .99)

    def export(self, raw, policy, params, names, audit, metrics, config, folder):
        import torch
        from core.policies import TinyVLA
        from core.update_audit import finite
        from methods.stage2_online import deploy, weights_hash

        def save(model, label, decay):
            path = folder / f"{label}.pt"
            model.save(path, dict(step=metrics["accepted_steps"], stage2=config, deployment=label,
                                  deployment_ema=decay))
            if weights_hash(model.model) != weights_hash(TinyVLA.load(path).model):
                raise ValueError(f"{label} weights changed on reload")

        save(raw, "raw", None)
        with torch.no_grad():
            for actor, value in zip(params, self.shadow, strict=True):
                actor.copy_(value)
        log_ratio, kl, times, _ = audit.likelihoods()
        if not finite(log_ratio, kl):
            raise ValueError("Nonfinite .99 EMA likelihood audit")
        metrics["round_local_ema99_kl"] = kl.mean().item()
        metrics["round_local_ema99_kl_by_time"] = audit.by_time(kl, times, lambda x: x.mean().item())
        save(deploy(policy, self.shadow, names, "cpu"), "ema99", .99)


def fit_worker(name, inputs, files, run_id):
    started = time.perf_counter()
    pin_stage2_cpu_env()
    entries = claim_stage2_entry(("probe-fit", run_id, name))
    source = verify_worker_source(files)
    if entries != 1 or source != inputs["source_sha256"]:
        raise ValueError("Unexpected probe delivery or worker source")
    from core import stage2_protocol as s
    from methods.stage2_online import train_round

    metrics = dict(gpu="L4", worker_entries=entries, worker_source_sha256=source,
                   cpu_inference=stage2_cpu_runtime())
    with TemporaryDirectory(prefix="stage2-probe-") as tmp:
        folder = Path(tmp)
        try:
            train_round(inputs, ASSETS, folder / "ema999.pt", started, s.ROUND_SECONDS,
                        metrics, probe=ExtraEMA())
            checkpoints = {key: (folder / f"{key}.pt").read_bytes() for key in DEPLOYMENTS}
        except Exception as exc:
            # Preserve rejected updates and their curves. Never export a failed fit.
            metrics.update(error=str(exc), error_type=type(exc).__name__,
                           gate_failure=getattr(exc, "measurements", {}))
            checkpoints = {}
    metrics["gpu_seconds"] = time.perf_counter() - started
    return name, metrics, checkpoints


def check_fit(inputs, metrics):
    from core import stage2_evidence as gates, stage2_protocol as s

    cfg = inputs["config"]
    n = metrics["accepted_steps"]
    events = metrics["updates"]
    if (not 0 < n <= s.STEPS or n != len(events) or metrics["attempted_steps"] != n
            or metrics["rollout_draws"] != n * s.ROLLOUT_BATCH or metrics["demo_draws"] != n * s.DEMO_BATCH
            or metrics["worker_source_sha256"] != inputs["source_sha256"] or metrics["worker_entries"] != 1
            or not 0 < metrics["gpu_seconds"] <= s.ROUND_SECONDS
            or any(ev["step"] != i or not ev["accepted"] or ev["accepted_steps"] != i
                   or not 0 <= ev["kl"] <= cfg["kl_ceiling"]
                   or i < n and (ev["kl"] >= cfg["kl_target"] or ev["stop_reason"] is not None)
                   for i, ev in enumerate(events, 1))):
        raise ValueError("Invalid probe budget or accepted update sequence")
    reached = events[-1]["kl"] >= cfg["kl_target"]
    if (metrics["stop_reason"] != ("kl_target_reached" if reached else "complete")
            or n < s.STEPS and not reached):
        raise ValueError("Only an accepted KL target stop can shorten a probe fit")
    if cfg["method"] == "ppo":
        gates.ppo_reward_gate(cfg, metrics, inputs["recording"])


def fit_allowance(seconds, count):
    return (seconds + count * STARTUP_ALLOWANCE) * RATE * MARGIN


def fit_all(out, requests, assets, files, run_id, cap, allowance):
    """Stream six unordered returns to disk under one app and one reservation."""
    from core import protocols as p, stage2_protocol as s

    app = modal.App(f"microvla-s2-probe-fit-{run_id[:10]}")
    image = training_image_for(next(iter(requests.values())), assets, files)
    worker = app.function(image=image, gpu="L4", cpu=CPU, memory=MEMORY_MIB, timeout=s.ROUND_SECONDS,
                          single_use_containers=True, max_containers=len(requests), retries=0,
                          serialized=True)(fit_worker)
    calls = [(name, inputs, files, run_id) for name, inputs in requests.items()]
    finished = {}
    seconds = 0.
    with reserve(cap, allowance, app_name=app.name) as receipt:
        with modal.enable_output(), receipt.run(app):
            p.write_manifest(out / "fit-app.json", p.seal_manifest(app=app.name, app_id=app.app_id,
                             reservation=receipt.key, reserved_usd=allowance, run_id=run_id))
            assert_no_failure()
            results = worker.starmap(calls, order_outputs=False)
            for name, metrics, checkpoints in results:
                if name not in requests or name in finished:
                    raise ValueError(f"Unexpected fit return {name}")
                seconds += metrics["gpu_seconds"]
                receipt(seconds * RATE)
                folder = out / name
                hashes = {}
                for label in DEPLOYMENTS:
                    if label in checkpoints:
                        with atomic_write(folder / f"{label}.pt", "wb", overwrite=False) as stream:
                            stream.write(checkpoints[label])
                        hashes[label] = sha256(checkpoints[label]).hexdigest()
                record = p.seal_manifest(inputs=requests[name], metrics=metrics, checkpoints=hashes,
                                         diagnostic=True, app_id=app.app_id)
                p.write_manifest(folder / "fit.json", record)
                finished[name] = record
        if finished.keys() != requests.keys():
            raise ValueError("Incomplete probe fit wave")
        for name, record in finished.items():
            if "error" not in record["metrics"]:
                check_fit(requests[name], record["metrics"])
                if set(record["checkpoints"]) != set(DEPLOYMENTS):
                    raise ValueError(f"Missing deployment from {name}")
        if all("error" not in record["metrics"] for record in finished.values()):
            receipt.succeeded(seconds * RATE)
    return finished, seconds
