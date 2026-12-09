"""Freeze the Stage 1 pilot choices and check practice evidence before final evaluation."""
from hashlib import sha256
import json
from pathlib import Path

from core import protocols
from core.policies import tiny_spec_parts


PRECISION = "cpu-fp32"
SAMPLER_ARMS = ("v1-euler", "v1-flow-sde")
COMMON_DIGESTS = ("demo_pack_sha256", "gate_decisions_sha256", "gate_recording_sha256")
LINEAGE_FIELDS = (*COMMON_DIGESTS, "config", "gates", "qualifying", "completed_steps", "base_sha256",
                  "practice_lock_sha256", "pool_lock_sha256", "pool_sha256", "pool_sampler", "selection_sha256")


def read_training(path, digest):
    receipt_path = path.with_name("training.json")
    try:
        data = receipt_path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"Missing Stage 1 training receipt: {receipt_path}") from exc
    receipt = json.loads(data)
    if receipt.get("checkpoint_sha256") != digest:
        raise ValueError(f"Checkpoint and Stage 1 training receipt disagree: {path}")
    return {field: receipt.get(field) for field in LINEAGE_FIELDS}, sha256(data).hexdigest()


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_training(receipt, locks, *, seed, steps):
    config = receipt.get("config") or {}
    mode = config.get("mode")
    if (mode not in protocols.STAGE_METHODS or type(seed) is not int or seed not in protocols.STAGE_SEEDS
            or config.get("seed") != seed):
        raise ValueError("Invalid Stage 1 training method or seed")
    if (receipt.get("base_sha256") != protocols.V1_SHA256 or receipt.get("pool_sampler") != "flow-sde"
            or receipt.get("practice_lock_sha256") != locks["practice"]["sha256"]
            or receipt.get("pool_lock_sha256") != locks["pools"]["pools"][str(seed)]["sha256"]
            or any(not is_digest(receipt.get(field)) for field in (*COMMON_DIGESTS, "pool_sha256"))
            or (receipt.get("gates") or {}).get("passed") is not True
            or receipt.get("completed_steps") != steps or config.get("steps") != steps
            or (steps > 0 and receipt.get("qualifying") is not True)):
        raise ValueError("Stage 1 training receipt lacks a locked Flow-SDE pool, data digests or passed action gates")
    if config.get("lr") not in protocols.STAGE_LRS:
        raise ValueError("Stage 1 training LR is outside the pilot grid")
    if mode == "recap" and (config.get("label_lr"), config.get("label_dropout")) != (
            protocols.STAGE_RECAP_LABEL_LR, protocols.STAGE_RECAP_LABEL_DROPOUT):
        raise ValueError("Stage 1 RECAP requires label lr 1e-3 and label dropout 0.2")
    if mode == "recap" and any(config.get(field) != value for field, value in protocols.STAGE_RECAP_CRITIC.items()):
        raise ValueError("Stage 1 RECAP receipt disagrees with the pinned critic budget or feature precision")
    return mode


def read_practice_summary(path, lock, *, starts_per_task=protocols.PRACTICE_PER_TASK):
    summary = json.loads(Path(path).read_bytes())
    n = len(protocols.stage_practice_jobs(lock, starts_per_task))
    if (summary.get("sha256") != protocols.manifest_sha256(summary)
            or summary.get("protocol") != lock["protocol"] or summary.get("lock_sha256") != lock["sha256"]
            or summary.get("practice_starts_per_task") != starts_per_task
            or summary.get("rollout_precision") != PRECISION or summary.get("planned_starts") != n
            or summary.get("valid_starts") != n or summary.get("voided_starts") != 0):
        raise ValueError(f"Practice summary must cover {starts_per_task} locked starts per task at CPU FP32 "
                         f"and match its digest: {path}")
    return summary


def practice_wins(summary, spec):
    stats = summary["arms"].get(spec, {})
    n, wins = summary["planned_starts"], stats.get("successes")
    if stats.get("episodes") != n or type(wins) is not int or not 0 <= wins <= n:
        raise ValueError(f"Incomplete practice outcomes for {spec}")
    return wins


def pool_sampler_gate(summary):
    euler, sde = SAMPLER_ARMS
    n = summary["planned_starts"]
    stats = summary["arms"]
    pair = summary["paired"][f"{euler} vs {sde}"]
    table = pair["table"]
    delta = table["only_a"] - table["only_b"]
    passed = (summary["valid_starts"] == n == pair["complete_pairs"] == sum(table.values())
              and pair["incomplete_pairs"] == 0 and 20 * abs(delta) <= n)
    return dict(passed=passed, euler_rate=stats[euler]["rate"], flow_sde_rate=stats[sde]["rate"],
                euler_minus_flow_sde=pair["rate_difference_a_minus_b"], paired_table=table,
                complete_pairs=pair["complete_pairs"])


def check_sampler_summary(summary):
    gate = pool_sampler_gate(summary)
    table = gate["paired_table"]
    euler, sde = SAMPLER_ARMS
    if ([(arm["arm"], arm["sha256"]) for arm in summary["checkpoints"]]
            != [(name, protocols.V1_SHA256) for name in SAMPLER_ARMS]
            or gate != summary.get("pool_sampler_parity") or not gate["passed"]
            or practice_wins(summary, euler) != table["both_succeed"] + table["only_a"]
            or practice_wins(summary, sde) != table["both_succeed"] + table["only_b"]):
        raise ValueError("Stage 1 requires a passed v1 pool-sampler parity gate")


def check_deployment(spec, mode):
    kind, _, beta = tiny_spec_parts(spec)
    if (kind, beta) != (("recap", 1.) if mode == "recap" else ("tiny", None)):
        raise ValueError(f"Invalid Stage 1 deployment for {mode}: {spec}")


def v1_spec(summary):
    reference = [arm["spec"] for arm in summary["checkpoints"]
                 if arm["arm"] == "v1" and arm["sha256"] == protocols.V1_SHA256
                 and tiny_spec_parts(arm["spec"])[0] == "tiny"]
    if len(reference) != 1:
        raise ValueError("Practice summary needs exactly one v1 Euler reference")
    return reference[0]


def check_collapse_and_labels(summary, arm, mode):
    n = summary["planned_starts"]
    wins = practice_wins(summary, arm["spec"])
    if 10 * (practice_wins(summary, v1_spec(summary)) - wins) > n:
        raise ValueError(f"Stage 1 practice collapse gate failed for {arm['spec']}")
    if mode == "recap":
        bad = [other["spec"] for other in summary["checkpoints"] if other["sha256"] == arm["sha256"]
               and tiny_spec_parts(other["spec"])[0] == "recap-bad"]
        if len(bad) != 1 or wins <= practice_wins(summary, bad[0]):
            raise ValueError(f"Stage 1 practice requires RECAP good > bad for {arm['spec']}")


def check_seed_practice(summary, seed):
    checkpoints = summary["checkpoints"]
    reference = v1_spec(summary)
    if (summary["valid_starts"] != summary["planned_starts"] or summary["voided_starts"]
            or set(summary["arms"]) != {arm["spec"] for arm in checkpoints}):
        raise ValueError(f"Incomplete Stage 1 practice outcomes for seed {seed}")
    trained, bad = {}, []
    for arm in checkpoints:
        spec = arm["spec"]
        practice_wins(summary, spec)
        if spec == reference:
            continue
        config = (arm.get("training") or {}).get("config") or {}
        mode = config.get("mode")
        if config.get("seed") != seed or mode not in protocols.STAGE_METHODS:
            raise ValueError(f"Invalid Stage 1 practice checkpoint for seed {seed}: {spec}")
        if mode == "recap" and tiny_spec_parts(spec)[0] == "recap-bad":
            bad.append(arm)
            continue
        check_deployment(spec, mode)
        if mode in trained:
            raise ValueError(f"Duplicate Stage 1 practice arm for {mode} seed {seed}")
        trained[mode] = arm
    if len(checkpoints) != 5 or set(trained) != set(protocols.STAGE_METHODS) or len(bad) != 1:
        raise ValueError(f"Stage 1 practice requires five arms for seed {seed}")
    recap = trained["recap"]
    if (bad[0]["sha256"] != recap["sha256"]
            or bad[0]["training_receipt_sha256"] != recap["training_receipt_sha256"]):
        raise ValueError(f"Stage 1 practice requires the matching RECAP bad-label arm for seed {seed}")
    for mode, arm in trained.items():
        check_collapse_and_labels(summary, arm, mode)


def pilot_choices(summary, locks):
    seed = protocols.STAGE_SEEDS[0]
    reference = v1_spec(summary)
    trials = {mode: {} for mode in protocols.STAGE_METHODS}
    zero_steps = set()
    shared = set()
    for arm in summary["checkpoints"]:
        receipt = arm.get("training")
        if receipt is None or tiny_spec_parts(arm["spec"])[0] == "recap-bad":
            continue
        steps = receipt.get("completed_steps")
        if steps not in (0, 400) or not is_digest(arm.get("training_receipt_sha256")):
            raise ValueError("Invalid Stage 1 pilot training evidence")
        mode = validate_training(receipt, locks, seed=seed, steps=steps)
        check_deployment(arm["spec"], mode)
        shared.add(tuple(receipt[field] for field in (*COMMON_DIGESTS, "pool_sha256")))
        spec = arm["spec"]
        wins = practice_wins(summary, spec)
        if steps == 0:
            pair = summary["paired"].get(f"{reference} vs {spec}", summary["paired"].get(f"{spec} vs {reference}"))
            if (mode in zero_steps or not pair or pair["complete_pairs"] != summary["planned_starts"]
                    or pair["incomplete_pairs"] != 0 or pair["table"]["both_succeed"] != wins
                    or pair["table"]["both_fail"] != summary["planned_starts"] - wins
                    or pair["table"]["only_a"] or pair["table"]["only_b"]
                    or wins != practice_wins(summary, reference)):
                raise ValueError(f"Stage 1 zero-step rollout parity failed for {mode}")
            zero_steps.add(mode)
        else:
            lr = receipt["config"]["lr"]
            if lr in trials[mode]:
                raise ValueError(f"Duplicate Stage 1 pilot trial for {mode} at {lr}")
            trials[mode][lr] = wins, arm

    if zero_steps != set(trials) or any(set(results) != set(protocols.STAGE_LRS) for results in trials.values()):
        raise ValueError("Stage 1 requires zero-step rollout parity and all three pilot trials per method")
    if len(shared) != 1:
        raise ValueError("Stage 1 pilot receipts must share the pool, demos and gate-decision digests")
    choices = {}
    for mode, results in trials.items():
        lr = min(results, key=lambda lr: (-results[lr][0], lr))
        check_collapse_and_labels(summary, results[lr][1], mode)
        choices[mode] = lr
    lineage, = shared
    return choices, dict(zip(COMMON_DIGESTS, lineage[:-1], strict=True))


def selection_from_practice(locks, pilot, sampler):
    check_sampler_summary(sampler)
    learning_rates, common = pilot_choices(pilot, locks)
    return protocols.seal_manifest(stage=1, pilot_seed=protocols.STAGE_SEEDS[0], learning_rates=learning_rates,
                                   practice_lock_sha256=locks["practice"]["sha256"],
                                   lock_file_sha256=protocols.stage_lock_file_digests(locks),
                                   pilot_summary_sha256=pilot["sha256"], sampler_summary_sha256=sampler["sha256"],
                                   **common)


def check_final_practice(summaries, digest, receipt_digest, mode, seed):
    kind = "recap" if mode == "recap" else "tiny"
    for summary in summaries:
        if "pool_sampler_parity" in summary:
            continue
        for arm in summary["checkpoints"]:
            arm_kind, _, beta = tiny_spec_parts(arm["spec"])
            if (arm["sha256"] == digest and arm.get("training_receipt_sha256") == receipt_digest
                    and (arm_kind, beta) == (kind, 1. if kind == "recap" else None)):
                check_seed_practice(summary, seed)
                return summary["sha256"]
    raise ValueError(f"Missing checkpoint-bound Stage 1 practice summary for {mode} ({digest})")


def final_run_marker(lock, arms_sha256, selection_sha256, worker, *, audit_count, audit_seed):
    admission = dict(lock_sha256=lock["sha256"], arms_sha256=arms_sha256, selection_sha256=selection_sha256,
                     worker=worker, audit_count=audit_count, audit_seed=audit_seed)
    return dict(admission, run_id=sha256(protocols.manifest_bytes(admission)).hexdigest())
