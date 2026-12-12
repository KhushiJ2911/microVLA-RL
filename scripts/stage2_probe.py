"""One practice-only, single-use Stage 2 probe. Run from the checkout with the smoke environment."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.stage2_layout import check_destination, input_path
from core.stage_test_evidence import source_tree_hash, source_tree_manifest
from infra.modal_app import (STARTUP_ALLOWANCE, STAGE_EVALUATION_TIMEOUT, RolloutConfig, _worker_signature,
                             pin_stage2_cpu_env, rollout_charge, rollout_reservation)
from infra.modal_sft import CPU_RATE, MEMORY_RATE
from infra.modal_stage2_probe import DEPLOYMENTS, RATE, fit_all, fit_allowance
from infra.modal_wandb import TIMEOUT as WANDB_TIMEOUT
from infra.spend import DEFAULT_MAX_CONTAINERS, MARGIN, PROJECT_CAP, SpendRefused, dollars


GROUP = "probe-2026-12-12"
METHODS = ("grpo", "ppo")
GRID = (("a", 1e-6, .01, .02), ("b", 3e-6, .05, .10), ("c", 1e-5, .05, .10))
PRACTICE = RolloutConfig(memory=6144)
STARTS = 200


def configs(method):
    from core import stage2_protocol as s

    base = s.fit_config(method, s.PILOT, 1e-6, 1)
    return {f"{method}-{label}": dict(base, lr=lr, kl_target=target, kl_ceiling=ceiling)
            for label, lr, target, ceiling in GRID}


def load_inputs(run, v1, demos, source):
    """Bind to the two admitted smoke inputs without invoking the runner's receipt writers."""
    from core import protocols as p, stage2_evidence as gates, stage2_protocol as s

    practice = run / "practice-smoke"
    lock = s.read_sealed(practice / "lock.json")
    smoke = s.read_sealed(practice / "summary.json")
    gates.complete_practice(smoke, STARTS)
    if (lock["protocol"] != "stage2-practice-v1" or lock["sha256"] != smoke["lock_sha256"]
            or lock["base_sha256"] != p.V1_SHA256 or len(lock["jobs"]) != STARTS
            or p.stage_practice_jobs(lock, 20) != lock["jobs"] or smoke.get("failure")
            or smoke["worker"] != _worker_signature(PRACTICE) or s.digest(v1) != p.V1_SHA256):
        raise ValueError("Expected the pinned v1 and complete pilot practice-smoke lock and worker")

    folder = run / "recordings/v1-flow-sde-100"
    index = s.read_sealed(folder / "index.json")
    collection = s.read_sealed(folder / "collection-manifest.json")
    index.pop("pairing")
    recording = p.seal_manifest(**index)
    if (recording["recording_sha256"] != collection["sha256"]
            or recording["shards"] != collection["shard_sha256"]
            or len(recording["shard_order"]) != s.EPISODES
            or set(recording["shard_order"]) != recording["shards"].keys()):
        raise ValueError("Invalid shared Flow-SDE collection or shard order")
    gate = run / "gate-decisions"
    assets = {"v1.pt": v1, "actor.pt": v1, "gate.npz": gate / "gate.npz",
              "gate-keys.json": gate / "gate-keys.json", "demos": demos, "rollouts": folder / "shards"}
    demo = s.read_sealed(run / "imports/demos/demos.json")
    requests = {}
    for method in METHODS:
        name = s.fit_name(method, s.PILOT, 1e-6)
        control = run / "fits" / name / "round-1"
        fit = s.read_sealed(control / "training.json")
        inputs = fit["inputs"]
        gates.admitted_round(fit, inputs)
        grid = configs(method)
        if (inputs["config"] != grid[f"{method}-a"] or inputs["recording"] != recording
                or inputs["demos"] != demo or inputs["parent_sha256"] is not None
                or inputs["lock_file_sha256"]["practice.json"] != s.digest(practice / "lock.json")
                or inputs["gate_pack_sha256"] != s.digest(assets["gate.npz"])
                or inputs["gate_keys_sha256"] != s.digest(assets["gate-keys.json"])):
            raise ValueError(f"Probe assets differ from {name} round one")
        for label, cfg in grid.items():
            requests[label] = dict(inputs, config=cfg, source_sha256=source, smoke_fit_sha256=fit["sha256"])
        if (control / "latest.pt").is_file():
            requests[f"{method}-a"]["control_weights_sha256"] = checkpoint_weights(
                control / "latest.pt", fit["checkpoint_sha256"])
    # Check all mounts before paying for six copies of an incomplete recording or cache.
    cache = {**demo["cache_files"], "manifest.json": demo["cache_manifest_sha256"]}
    for root, hashes in ((assets["rollouts"], recording["shards"]), (demos, cache)):
        for filename, expected in hashes.items():
            if Path(filename).name != filename or s.digest(root / filename) != expected:
                raise ValueError(f"Changed or invalid probe input {root / filename}")
    return requests, assets, lock


def checkpoint_weights(path, expected):
    """Compare model tensors independent of archive metadata and serialization order."""
    from core.policies import read_tiny
    from methods.stage2_euler_policy import tensor_hash

    checkpoint, digest = read_tiny(path)
    if digest != expected:
        raise ValueError(f"Checkpoint differs from its fit receipt: {path}")
    return tensor_hash(checkpoint["model"])


def publish(folder, events, config, cap, *, axis=None):
    from core import protocols as p, stage_wandb
    from scripts.stage2_jobs import telemetry_payload

    payload = telemetry_payload(folder, events, config, axis=axis)
    payload["identity"]["group"] = GROUP
    payload = p.seal_manifest(**payload)
    p.write_manifest(folder / "wandb-payload.json", payload)
    marker = folder / "wandb.done"
    stage_wandb.publish(SimpleNamespace(wandb="online", spend_cap=cap), folder,
                        lambda: (payload["identity"], payload["config"], events), axes=payload["axes"],
                        publication=marker, retry_online=True, required=True)
    return marker.read_text().strip() if marker.is_file() else "failed"


def practice_budget(remaining, count):
    """Bound all practice waves together, with the same margin, floor and startup allowance as _collect_waves."""
    seconds = int(remaining * 3600 / (MARGIN * STARTS * PRACTICE.hourly_cost)) - STARTUP_ALLOWANCE
    timeout = min(seconds, STAGE_EVALUATION_TIMEOUT)
    estimate = max(rollout_reservation(PRACTICE, STARTS, timeout), rollout_charge(PRACTICE, [], STARTS * count))
    if timeout <= 0 or estimate > remaining:
        raise SpendRefused(f"Practice needs at least ${estimate:.4f}, only ${remaining:.4f} remains")
    return timeout, estimate


def arm_report(summary):
    from core import stage2_evidence as gates

    rows = {}
    for arm in summary["checkpoints"]:
        label = arm["arm"]
        values = summary["arms"][label]
        b = c = 0
        if label != "v1":
            pair = summary["paired"][f"v1 vs {label}"]
            if pair["incomplete_pairs"] or pair["complete_pairs"] != summary["valid_starts"]:
                raise ValueError(f"Incomplete paired evidence for {label}")
            b, c = pair["table"]["only_b"], pair["table"]["only_a"]
        row = dict(values, b=b, c=c)
        if label != "v1":
            try:
                row["collapse_gate"] = gates.collapse(summary, label)
            except gates.GateError as exc:
                row["collapse_gate"] = dict(passed=False, reason=str(exc), **exc.measurements)
        rows[label] = row
    return rows


def print_tables(report):
    print("fit       lr     target/cap  steps  stop                 raw KL      EMA .99 KL   EMA .999 KL")
    for name, row in report["fits"].items():
        if "ema_kl" not in row:
            print(name, row)
            continue
        cfg = row["config"]
        print(f"{name:9} {cfg['lr']:.0e}  {cfg['kl_target']:.2f}/{cfg['kl_ceiling']:.2f}    "
              f"{row['accepted_steps']:3}    {row['stop_reason']:20} "
              f"{row['round_local_raw_kl']:11.6g} {row['ema_kl']['0.99']:12.6g} {row['ema_kl']['0.999']:12.6g}")
        if "matches_smoke_ema999" in row:
            print(f"          .999 weights identical to smoke round one = {row['matches_smoke_ema999']}")
    print("arm                successes   Wilson 95%       b    c    (b = arm wins, c = v1 wins)")
    for name, row in report["arms"].items():
        ci = row["wilson95"]
        interval = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "unavailable"
        flag = "  FAILED GATE" if not row.get("collapse_gate", {}).get("passed", True) else ""
        print(f"{name:18} {row['successes']:3}/{row['episodes']:<3}     {interval:15} "
              f"{row['b']:4} {row['c']:4}{flag}")
    print("Probe budget (USD)", report["budget"])
    if report.get("failure"):
        print("Probe failure", report["failure"])


def run_probe(args, report):
    from core import protocols as p, stage2_protocol as s
    from core.policies import tiny_policy_spec
    from core.stage2_evaluate import evaluate
    from scripts.stage2_jobs import fit_events, flatten

    out, cap = args.out, args.cap
    files = source_tree_manifest()
    source = source_tree_hash(manifest=files)
    requests, assets, lock = load_inputs(args.run, args.v1, args.demos, source)
    n = len(requests)
    report.update(source_sha256=source, practice_sha256=lock["sha256"], v1_sha256=p.V1_SHA256,
                  recording_sha256=requests["grpo-a"]["recording"]["recording_sha256"])
    budget = report["budget"]
    # The project ledger uses a cumulative cap. The diagnostic also needs a
    # separate incremental limit across training, all uploads and all practice waves.
    wandb = (n + 1) * WANDB_TIMEOUT * (CPU_RATE + 2 * MEMORY_RATE) * MARGIN
    maximum = fit_allowance(n * s.ROUND_SECONDS, n)
    budget.update(fit_reserved=maximum, wandb_reserved=wandb)
    if maximum + wandb > args.ceiling:
        raise SpendRefused("Insufficient probe budget for the full parallel fit reservation")
    arm_count = 1 + n * len(DEPLOYMENTS)
    # Bound both the sum of all nominal timeouts and the margin-adjusted
    # cost using measured fit durations once the L4 workers have returned.
    timeout_budget = (args.ceiling - wandb) * MARGIN - maximum
    practice_budget(timeout_budget, arm_count)
    records, seconds = fit_all(out, requests, assets, files, report["run_id"], cap, maximum)
    charged = fit_allowance(seconds, n)
    budget.update(fit_worker_estimate=seconds * RATE, fit_with_startup_and_margin=charged)
    arms = [dict(arm="v1", spec=tiny_policy_spec("tiny", args.v1), sha256=p.V1_SHA256)]
    for name, inputs in requests.items():
        record = records[name]
        metrics = record["metrics"]
        config = inputs["config"]
        info = {k: metrics.get(k) for k in ("accepted_steps", "attempted_steps", "stop_reason", "rollout_draws",
                                           "demo_draws", "gpu_seconds", "round_local_raw_kl", "round_local_ema_kl")}
        report["fits"][name] = dict(info, config=config, fit_sha256=record["sha256"])
        telemetry = dict(config, training_sha256=record["sha256"], extra_ema=.99)
        report["wandb"][name] = publish(out / name, fit_events(metrics), telemetry, cap, axis="step")
        if "error" in metrics:
            report["fits"][name].update(error=metrics["error"], gate_failure=metrics["gate_failure"])
            continue
        report["fits"][name]["ema_kl"] = {"0.99": metrics["round_local_ema99_kl"],
                                           "0.999": metrics["round_local_ema_kl"]}
        if name.endswith("-a"):
            expected = inputs.get("control_weights_sha256")
            actual = checkpoint_weights(out / name / "ema999.pt", record["checkpoints"]["ema999"])
            report["fits"][name]["matches_smoke_ema999"] = None if expected is None else actual == expected
        for key in DEPLOYMENTS:
            arms.append(dict(arm=f"{name}-{key}", method=config["method"], sampler="euler",
                             spec=tiny_policy_spec("tiny", out / name / f"{key}.pt"),
                             sha256=record["checkpoints"][key], training_sha256=record["sha256"]))
    if len(arms) != arm_count:
        raise ValueError("A probe fit failed. Refusing to drop any arm from practice")

    timeout, allowance = practice_budget(min(args.ceiling - charged - wandb, timeout_budget), arm_count)
    budget.update(practice_reserved=allowance, practice_timeout_s=timeout,
                  nominal_timeout_bound=(maximum + allowance) / MARGIN + wandb,
                  total_with_margin=charged + wandb + allowance)
    if max(budget["nominal_timeout_bound"], budget["total_with_margin"]) > args.ceiling:
        raise SpendRefused("Probe would exceed the combined ceiling")
    summary, failure = evaluate(out / "practice", lock, arms, spend_cap=cap, max_containers=DEFAULT_MAX_CONTAINERS,
                                source_sha256=source, source_files=files, starts_per_task=20, gate="collapse",
                                probe_timeout=timeout)
    budget.update(practice_worker_estimate=summary["modal_cost"])
    report.update(arms=arm_report(summary), evaluation_sha256=summary["sha256"],
                  valid_starts=summary["valid_starts"], voided_starts=summary["voided_starts"],
                  voided_by_task=summary["voided_by_task"])
    report["wandb"]["practice"] = publish(out / "practice", [dict(flatten(report["arms"]))],
                                          dict(summary_sha256=summary["sha256"]), cap)
    if failure is not None:
        raise failure
    if any(fit.get("matches_smoke_ema999") is False for fit in report["fits"].values()):
        raise ValueError("A control .999 export differs from the corresponding round-one smoke weights")
    if any(mode != "online" for mode in report["wandb"].values()):
        raise RuntimeError(f"Some W&B uploads were not online. Saved payloads and statuses: {report['wandb']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "v1", "demos", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--ceiling", type=float, required=True, help="Incremental probe budget in USD, at most 8")
    args = parser.parse_args()
    if not 0 < args.ceiling <= 8:
        parser.error("Expected 0 < --ceiling <= 8")
    args.cap = min(dollars(os.environ.get("CAP", PROJECT_CAP)), PROJECT_CAP)
    args.run, args.v1, args.demos = map(input_path, (args.run, args.v1, args.demos))
    check_destination(args.out)
    args.out = args.out.expanduser().resolve()
    if args.out.is_relative_to(args.run) or args.out.exists():
        parser.error("Use a fresh output directory outside the input run. Paid work is never resubmitted on resume")
    pin_stage2_cpu_env()
    from core import protocols as p

    args.out.mkdir(parents=True)
    run_id = uuid4().hex
    os.environ.pop("MICROVLA_STAGE1_STATE", None)
    os.environ.pop("MICROVLA_STAGE2_STATE", None)
    os.environ.update(MICROVLA_STAGE2_STEP=f"microvla-s2-probe-{run_id[:10]}",
                      MICROVLA_STAGE2_FAILURE=str(args.out / "failure.json"))
    report = dict(run_id=run_id, group=GROUP, diagnostic=True, fits={}, arms={}, wandb={},
                  budget=dict(ceiling=args.ceiling, project_cap=float(args.cap)))
    try:
        run_probe(args, report)
    except BaseException as exc:
        report["failure"] = dict(reason=str(exc), type=type(exc).__name__, measurements=getattr(exc, "measurements", {}))
        raise
    finally:
        p.write_manifest(args.out / "summary.json", p.seal_manifest(**report))
        print_tables(report)


def test_production_defaults(monkeypatch):
    """Run explicitly with pytest scripts/stage2_probe.py to keep the probe self-contained."""
    from copy import deepcopy
    from inspect import signature
    from core import stage2_protocol as s
    from core.stage2_evaluate import evaluate
    from infra.modal_app import collect_evaluation_modal
    from methods import stage2_online as online

    original = deepcopy(s.SETTINGS)
    for method in METHODS:
        baseline = s.fit_config(method, 100, 1e-6, 1)
        assert configs(method)[f"{method}-a"] == baseline
        assert (baseline["kl_target"], baseline["kl_ceiling"], baseline["ema"]) == (.01, .02, .999)
    assert original == s.SETTINGS
    assert signature(online.train_round).parameters["probe"].default is None
    for function in (evaluate, collect_evaluation_modal):
        assert signature(function).parameters["probe_timeout"].default is None
    decays, ceilings = [], []

    def candidate(*args, kl_ceiling):
        ceilings.append(kl_ceiling)
        return {"kl": .01}, None

    monkeypatch.setattr(online, "actor_candidate", candidate)
    monkeypatch.setattr(online, "update_actor_ema", lambda ema, params, decay: decays.append(decay))
    metrics = dict(decisions=1000)
    online.run_updates(None, [], None, None, None, baseline, (), online.time.perf_counter() + s.ROUND_SECONDS,
                       metrics, None)
    assert ceilings == [.02] and decays == [.999]
    assert metrics["stop_reason"] == "kl_target_reached" and metrics["accepted_steps"] == 1


if __name__ == "__main__":
    main()
