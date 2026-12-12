"""Measure raw and EMA RECAP action gates on the locked Stage 1 pilot fit."""
import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from core import protocols
from core.common import DEMO_CACHE, V1_CHECKPOINT, microvla_root, sync_directory
from core.policies import checkpoint_digest, read_tiny
from infra import modal_posttrain
from infra.modal_app import modal, slim_weights
from infra.modal_sft import CPU, CPU_RATE, GPU_RATES, MEMORY_MIB, MEMORY_RATE, training_image
from infra.spend import MARGIN, assert_no_failure, ledger_path, reserve
from methods import recap, recap_policy
from methods.progress import version_sha256
from methods.recap import ActionGates
from methods.recap_policy import BAD, GOOD, update_recap_ema
from scripts import posttrain
from scripts.posttrain import deployment


ROOT = Path(__file__).resolve().parents[1]
STAGE_RUNS = Path("runs/stage1")
LOCKS = ROOT / "experiments/05_comparison/stage1/locks"
POOL = STAGE_RUNS / "pool-100"
GATE_DECISIONS = STAGE_RUNS / "gate-decisions"
PILOT_RECEIPT = STAGE_RUNS / "pilot-recap-1e-4/training.json"
DEFAULT_OUT = ROOT / "runs/flip-diagnostic.json"
DIAGNOSTIC_STOP = ROOT / "runs/flip-diagnostic.stop"
APP_NAME, GPU = "microvla-flip-diagnostic", "L4"
MEASURE_STEPS = (100, 200, 300, 400)
SHADOW_DECAYS = (.99, .995)
PILOT_EMA = "ema_0.999"
GATE_METRICS = ("mean_abs_good_bad_action_delta", "mean_abs_good_null_action_delta",
                "mean_abs_action_delta_vs_v1")
REL_TOL, ABS_TOL = 1e-5, 1e-7


class FlipMeasurements:
    def __init__(self):
        self.policy = None
        self.gates = None
        self.shadows = {}
        self.step = 0
        self.measurements = []

    def deploy(self, policy, ema, device):
        self.policy = policy
        return deployment(policy, ema, device)

    def build_gates(self, path, base, initialized):
        self.gates = ActionGates(path, base, initialized)
        return self.gates

    def update(self, ema, model, decay):
        if not self.shadows:
            # The first call follows the first optimizer step. The original EMA still holds step zero.
            self.shadows = {shadow_decay: {key: value.detach().clone() for key, value in ema.items()}
                            for shadow_decay in SHADOW_DECAYS}
        update_recap_ema(ema, model, decay)
        for shadow_decay, weights in self.shadows.items():
            update_recap_ema(weights, model, shadow_decay)
        self.step += 1
        if self.step in MEASURE_STEPS:
            self.measure(model, ema)

    def measure(self, model, ema):
        embedding = model.label_embed.weight.detach().float()
        label_delta = (embedding[GOOD] - embedding[BAD]).norm().item()
        weights = {"raw": None, **{f"ema_{decay:g}": shadow for decay, shadow in self.shadows.items()}}
        # At step 400 the training loop itself measures the .999 deployment with this gate object.
        if self.step != MEASURE_STEPS[-1]:
            weights[PILOT_EMA] = ema
        gates = {}
        with torch.random.fork_rng(devices=[]):
            for name, state in weights.items():
                gates[name] = self.gates.measure(deployment(self.policy, state, "cpu"), conditioned=True)
        self.measurements.append(dict(step=self.step,
                                      label_embed_good_bad_l2=label_delta if math.isfinite(label_delta) else None,
                                      weights=gates))


def diagnose(settings):
    observer = FlipMeasurements()
    # The worker runs one fit. These wrappers are restored even if that fit raises.
    with (patch.object(posttrain, "deployment", observer.deploy),
          patch.object(recap, "ActionGates", observer.build_gates),
          patch.object(recap_policy, "update_recap_ema", observer.update)):
        _, _, _, seconds, result = modal_posttrain.train_on_gpu(settings, APP_NAME, GPU, True, True)
    if (result.get("completed_steps") != MEASURE_STEPS[-1]
            or tuple(row["step"] for row in observer.measurements) != MEASURE_STEPS):
        raise RuntimeError(f"Diagnostic fit stopped before all gate measurements: {result.get('gates')}")
    observer.measurements[-1]["weights"][PILOT_EMA] = result["gates"]
    return observer.measurements, seconds


def prepare_pilot(work, base, demo_cache, pilot):
    seed = protocols.STAGE_SEEDS[0]
    settings = modal_posttrain.offline_settings(SimpleNamespace(
        **modal_posttrain.OFFLINE_SETTINGS, mode="recap", seed=seed,
        value_steps=protocols.STAGE_RECAP_CRITIC["value_steps"],
        label_lr=protocols.STAGE_RECAP_LABEL_LR, label_dropout=protocols.STAGE_RECAP_LABEL_DROPOUT,
    ), stage=True)
    config = dict(settings, precision="bf16", gpu_seconds_cap=modal_posttrain.GPU_TIMEOUT)
    if pilot["completed_steps"] != MEASURE_STEPS[-1] or config != pilot["config"]:
        raise ValueError("The pinned settings differ from the completed Stage 1 pilot")

    checkpoint, digest = read_tiny(base)
    if digest != protocols.V1_SHA256:
        raise ValueError("--base must be the preregistered Stage 1 v1 checkpoint")
    ids, admission = modal_posttrain.stage_demo_ids(demo_cache, modal_posttrain.checkpoint_demo_ids(checkpoint),
                                                   checkpoint)
    slim = slim_weights(checkpoint)
    slim["meta"] = {"demo_episode_ids": ids}
    torch.save(slim, work / "base.pt")
    del checkpoint, slim

    locks = protocols.read_stage_locks(LOCKS)
    stage_pool = recap.read_stage_pool(ROOT / POOL, digest, seed, locks["pools"], require_flow_sde=True)
    pool = modal_posttrain.build_rollout_pack([], "recap", work / "rollouts.zip", stage_pool=stage_pool)
    gate_episodes, gate_recording = recap.stage_recording(ROOT / GATE_DECISIONS, locks["practice"])
    gate_pack = work / "gate-decisions.npz"
    recap.pack_gate_decisions(gate_episodes, gate_pack)
    demo_pack, selected = modal_posttrain.cached_demo_pack(demo_cache, 5, 0, ids)
    lineage = dict(base_sha256=digest, pool_sha256=pool["pool_sha256"],
                   gate_recording_sha256=gate_recording["sha256"], gate_decisions_sha256=checkpoint_digest(gate_pack),
                   demo_pack_sha256=checkpoint_digest(demo_pack), demo_cache_admission=admission,
                   demo_episode_count=len(selected), progress_sha256=version_sha256())
    for key, value in dict(lineage, replay_episode_ids=selected).items():
        if value != pilot[key]:
            raise ValueError(f"Diagnostic {key} differs from the Stage 1 pilot receipt")

    settings.update(original_base_sha256=digest, progress_sha256=lineage["progress_sha256"],
                    stage_pool=True, save_every=50, wandb="disabled", group="posttrain")
    return settings, config, lineage, demo_pack


def pilot_comparison(measurements, pilot_gates):
    deployed = measurements[-1]["weights"][PILOT_EMA]
    metrics = {}
    for key in GATE_METRICS:
        actual, expected = deployed[key], pilot_gates[key]
        metrics[key] = dict(pilot=expected, diagnostic=actual,
                            match=actual is not None and math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL))
    return dict(match=all(metric["match"] for metric in metrics.values()),
                rel_tol=REL_TOL, abs_tol=ABS_TOL, metrics=metrics)


def print_report(measurements, comparison):
    def number(value):
        return "n/a" if value is None else f"{value:.8f}"

    print(f"{'Step':>4}  {'Weights':<10}  {'|GOOD−BAD|':>12}  {'|GOOD−NULL|':>12}  "
          f"{'|deploy−v1|':>12}  {'Label L2':>12}")
    for row in measurements:
        for weights, gates in row["weights"].items():
            values = [gates[key] for key in GATE_METRICS] + [row["label_embed_good_bad_l2"]]
            columns = "  ".join(f"{number(value):>12}" for value in values)
            print(f"{row['step']:>4}  {weights:<10}  {columns}")
    status = "MATCH" if comparison["match"] else "MISMATCH"
    print(f"\nStep 400 EMA .999 vs pilot-recap-1e-4  {status}")
    for key, metric in comparison["metrics"].items():
        status = "match" if metric["match"] else "mismatch"
        print(f"  {key}  {number(metric['diagnostic'])} vs {number(metric['pilot'])}  ({status})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=V1_CHECKPOINT, help="pilot v1 checkpoint file")
    parser.add_argument("--demo-cache", type=Path, default=DEMO_CACHE, help="pilot demonstration cache")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="new JSON report directly under the repo's runs/")
    parser.add_argument("--spend-cap", required=True, type=float, help="cumulative Modal compute cap in USD")
    args = parser.parse_args(argv)
    requested_out = Path(args.out)
    if ".." in requested_out.parts:
        parser.error("--out must not contain '..' path components")
    requested_out = requested_out.expanduser()
    out = requested_out.parent.resolve() / requested_out.name
    if os.path.lexists(out):
        parser.error(f"--out must name a new file. {out} already exists.")
    if out.parent != ROOT / "runs" or out.suffix != ".json":
        parser.error("--out must resolve to a .json file directly under the repo's runs/ directory")
    spend_ledger = ledger_path()
    protected = (ROOT / STAGE_RUNS, LOCKS.parent, LOCKS, ROOT / POOL, ROOT / GATE_DECISIONS,
                 args.base.expanduser(), args.demo_cache, spend_ledger.parent, spend_ledger, DIAGNOSTIC_STOP)
    if any(out.is_relative_to(path.resolve()) for path in protected):
        parser.error("--out must be separate from Stage 1 data, diagnostic inputs, the spend ledger, and the stop path")

    with (patch.dict(os.environ, {"MICROVLA_STAGE1_FAILURE": str(DIAGNOSTIC_STOP)}),
          TemporaryDirectory(prefix="flip-diagnostic-") as folder):
        assert_no_failure()
        pilot = json.loads((ROOT / PILOT_RECEIPT).read_text())
        work = Path(folder)
        settings, config, lineage, demo_pack = prepare_pilot(work, args.base, args.demo_cache, pilot)
        root = microvla_root()
        image = (training_image(root, ("torchvision", "lerobot", "gymnasium", "opencv-python-headless"))
                 .apt_install("libglib2.0-0")
                 .add_local_python_source("infra.modal_flip_diagnostic", "infra.modal_posttrain", "infra.modal_app",
                                          "infra.modal_sft", "infra.spend", "scripts.posttrain", "core.common",
                                          "core.stage_wandb", "core.policies", "core.replay", "core.rollout",
                                          "core.envs", "core.value", "core.protocols", "core.update_audit",
                                          "methods.sft", "methods.awr", "methods.rft", "methods.recap",
                                          "methods.recap_policy", "methods.progress")
                 .add_local_file(root / "train.py", "/opt/microvla/train.py")
                 .add_local_file(root / "bench/__init__.py", "/opt/microvla/bench/__init__.py")
                 .add_local_file(root / "bench/eval_libero.py", "/opt/microvla/bench/eval_libero.py"))
        remote = modal_posttrain.REMOTE_DATA
        for name in ("base.pt", "gate-decisions.npz", "rollouts.zip"):
            image = image.add_local_file(work / name, str(remote / name), copy=False)
        image = image.add_local_file(demo_pack, str(remote / "demos.npz"), copy=False)
        app = modal.App(APP_NAME)
        timeout = modal_posttrain.GPU_TIMEOUT
        worker = app.function(image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MIB, timeout=timeout,
                              serialized=True)(diagnose)
        rate = GPU_RATES[GPU] / 3600 + CPU * CPU_RATE + MEMORY_MIB / 1024 * MEMORY_RATE
        with reserve(args.spend_cap, timeout * rate * MARGIN, app_name=app.name) as receipt:
            with modal.enable_output(), receipt.run(app):
                assert_no_failure()
                measurements, seconds = worker.remote(settings)
            comparison = pilot_comparison(measurements, pilot["gates"])
            if measurements[-1]["weights"][PILOT_EMA].get("passed") is True:
                receipt.succeeded(seconds * rate)
            else:
                receipt(seconds * rate)

    report = dict(config=config, lineage=lineage, pool=str(POOL), gate_recording=str(GATE_DECISIONS),
                  pilot_receipt=str(PILOT_RECEIPT), flip_threshold=recap.FLIP_THRESHOLD,
                  measurements=measurements, pilot_comparison=comparison,
                  compute=dict(gpu=GPU, gpu_seconds=seconds, modal_cost=seconds * rate))
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(out, flags, 0o600), "w") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    sync_directory(out.parent)
    print_report(measurements, comparison)


if __name__ == "__main__":
    main()
