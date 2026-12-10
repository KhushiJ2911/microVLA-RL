"""Freeze the Stage 1 pilot choices and check practice evidence before final evaluation."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from core import protocols
from core.policies import tiny_spec_parts
from methods.progress import version_sha256
from methods.recap import FLIP_THRESHOLD, GATE_DECISIONS, GATE_SEED


PRECISION = "cpu-fp32"
SAMPLER_ARMS = ("v1-euler", "v1-flow-sde")
COMMON_DIGESTS = ("demo_pack_sha256", "gate_decisions_sha256", "gate_recording_sha256")
LINEAGE_FIELDS = (*COMMON_DIGESTS, "config", "gates", "qualifying", "completed_steps", "base_sha256",
                  "practice_lock_sha256", "pool_lock_sha256", "pool_sha256", "pool_sampler", "selection_sha256",
                  "recipe", "progress_sha256", "demo_cache_admission")


def require_demo_cache_admission(receipt):
    if receipt.get("demo_cache_admission") not in ("fingerprint", "content"):
        raise ValueError("Stage 1 training receipt requires a valid demo_cache_admission")


def read_training(path, digest):
    receipt_path = path.with_name("training.json")
    try:
        data = receipt_path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"Missing Stage 1 training receipt: {receipt_path}") from exc
    receipt = json.loads(data)
    if receipt.get("checkpoint_sha256") != digest:
        raise ValueError(f"Checkpoint and Stage 1 training receipt disagree: {path}")
    require_demo_cache_admission(receipt)
    return {field: receipt.get(field) for field in LINEAGE_FIELDS}, sha256(data).hexdigest()


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def finite_measurement(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def validate_training(receipt, locks, *, seed, steps):
    require_demo_cache_admission(receipt)
    config = receipt.get("config") or {}
    mode = config.get("mode")
    if (mode not in protocols.STAGE_METHODS or type(seed) is not int or seed not in protocols.STAGE_SEEDS
            or config.get("seed") != seed):
        raise ValueError("Invalid Stage 1 training method or seed")
    if (receipt.get("base_sha256") != protocols.V1_SHA256 or receipt.get("pool_sampler") != "flow-sde"
            or receipt.get("progress_sha256") != version_sha256()
            or receipt.get("practice_lock_sha256") != locks["practice"]["sha256"]
            or receipt.get("pool_lock_sha256") != locks["pools"]["pools"][str(seed)]["sha256"]
            or any(not is_digest(receipt.get(field)) for field in (*COMMON_DIGESTS, "pool_sha256"))
            or receipt.get("completed_steps") != steps or config.get("steps") != steps
            or (steps > 0 and receipt.get("qualifying") is not True)):
        raise ValueError("Stage 1 training receipt lacks locked Flow-SDE pool, v1 or qualifying fit evidence")
    gates = receipt.get("gates")
    if (not isinstance(gates, dict) or gates.get("passed") is not True
            or gates.get("zero_update_bit_identical") is not True
            or not finite_measurement(gates.get("mean_abs_action_delta_vs_v1"))):
        raise ValueError("Stage 1 requires passed action gates with zero-update parity and a finite movement measurement")
    if (type(gates.get("decisions")) is not int or gates["decisions"] != GATE_DECISIONS
            or type(gates.get("noise_seed")) is not int or gates["noise_seed"] != GATE_SEED):
        raise ValueError(f"Stage 1 action gates require {GATE_DECISIONS} decisions and noise seed {GATE_SEED}")
    if mode in protocols.RECAP_VARIANTS and steps > 0:
        delta = gates.get("mean_abs_good_bad_action_delta")
        if (gates.get("label_flip_passed") is not True or not finite_measurement(delta)
                or delta < FLIP_THRESHOLD):
            raise ValueError(f"Stage 1 trained RECAP requires a passed label flip and finite good–bad delta >= {FLIP_THRESHOLD}")
    if config.get("lr") not in protocols.STAGE_LRS:
        raise ValueError("Stage 1 training LR is outside the pilot grid")
    if mode in protocols.RECAP_VARIANTS and (config.get("label_lr"), config.get("label_dropout")) != (
            protocols.STAGE_RECAP_LABEL_LR, protocols.STAGE_RECAP_LABEL_DROPOUT):
        raise ValueError("Stage 1 RECAP requires label lr 1e-3 and label dropout 0.2")
    if mode in protocols.RECAP_VARIANTS and any(
            config.get(field) != value for field, value in protocols.STAGE_RECAP_CRITIC.items()):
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
    if (kind, beta) != (("recap", 1.) if mode in protocols.RECAP_VARIANTS else ("tiny", None)):
        raise ValueError(f"Invalid Stage 1 deployment for {mode}: {spec}")


def v1_spec(summary):
    reference = [arm["spec"] for arm in summary["checkpoints"]
                 if arm["arm"] == "v1" and arm["sha256"] == protocols.V1_SHA256
                 and tiny_spec_parts(arm["spec"])[0] == "tiny"]
    if len(reference) != 1:
        raise ValueError("Practice summary needs exactly one v1 Euler reference")
    return reference[0]


def check_collapse_and_labels(summary, arm, mode, *, gate_flags=None):
    n = summary["planned_starts"]
    wins = practice_wins(summary, arm["spec"])
    collapse_passed = 10 * (practice_wins(summary, v1_spec(summary)) - wins) <= n
    if gate_flags is not None:
        gate_flags.setdefault(arm["spec"], {})["collapse"] = collapse_passed
    if not collapse_passed:
        raise ValueError(f"Stage 1 practice collapse gate failed for {arm['spec']}")
    if mode in protocols.RECAP_VARIANTS:
        bad = [other["spec"] for other in summary["checkpoints"]
               if matching_bad_label(arm, other)]
        labels_passed = len(bad) == 1 and wins > practice_wins(summary, bad[0])
        if gate_flags is not None:
            gate_flags[arm["spec"]]["good_beats_bad"] = labels_passed
        if not labels_passed:
            raise ValueError(f"Stage 1 practice requires RECAP good > bad for {arm['spec']}")


def matching_bad_label(deployment, other):
    kind, path, beta = tiny_spec_parts(other["spec"])
    return (kind == "recap-bad" and beta == 1. and path == tiny_spec_parts(deployment["spec"])[1]
            and other["sha256"] == deployment["sha256"]
            and other["training_receipt_sha256"] == deployment["training_receipt_sha256"])


def check_analysis_lineage(receipt, selection, seed, pool_digests, spec):
    if any(receipt[field] != selection[field] for field in COMMON_DIGESTS):
        raise ValueError(f"Stage 1 arm must share the pilot demo and gate-decision digests: {spec}")
    pool = receipt["pool_sha256"]
    if pool_digests.setdefault(seed, pool) != pool:
        raise ValueError(f"Stage 1 arms for seed {seed} must share the same recorded pool")


def seed_practice_arms(checkpoints, seed, selection, locks):
    reference = v1_spec({"checkpoints": checkpoints})
    expected = protocols.stage_recipes(selection["learning_rates"])
    trained, bad, pool_digests = {}, [], {}
    for arm in checkpoints:
        spec = arm["spec"]
        if spec == reference:
            continue
        receipt = arm["training"]
        mode = validate_training(receipt, locks, seed=seed, steps=400)
        recipe = receipt.get("recipe")
        if (expected.get(recipe) != (mode, receipt["config"]["lr"])
                or receipt.get("selection_sha256") != selection["sha256"]):
            raise ValueError(f"Practice arm does not match the frozen Stage 1 selection: {spec}")
        check_analysis_lineage(receipt, selection, seed, pool_digests, spec)
        if mode in protocols.RECAP_VARIANTS and tiny_spec_parts(spec)[0] == "recap-bad":
            bad.append(arm)
            continue
        check_deployment(spec, mode)
        if recipe in trained:
            raise ValueError(f"Duplicate Stage 1 practice arm for {recipe} seed {seed}")
        trained[recipe] = arm
    conditioned = [arm for recipe, arm in trained.items() if expected[recipe][0] in protocols.RECAP_VARIANTS]
    if trained.keys() != expected.keys():
        raise ValueError(f"Stage 1 practice requires all frozen recipes for seed {seed}")
    if len(bad) != len(conditioned) or any(sum(matching_bad_label(arm, other) for other in bad) != 1
                                          for arm in conditioned):
        raise ValueError(f"Stage 1 practice requires matching RECAP bad-label arms for seed {seed}")
    return trained


def check_seed_practice(summary, seed, selection, locks, *, gate_flags=None):
    checkpoints = summary["checkpoints"]
    if (summary["valid_starts"] != summary["planned_starts"] or summary["voided_starts"]
            or set(summary["arms"]) != {arm["spec"] for arm in checkpoints}):
        raise ValueError(f"Incomplete Stage 1 practice outcomes for seed {seed}")
    trained = seed_practice_arms(checkpoints, seed, selection, locks)
    for arm in trained.values():
        check_collapse_and_labels(summary, arm, arm["training"]["config"]["mode"], gate_flags=gate_flags)
    return trained


def check_pilot_training(checkpoints, locks):
    shared = {}
    for arm in checkpoints:
        receipt = arm.get("training")
        if receipt is None:
            continue
        steps = receipt.get("completed_steps")
        if steps not in (0, 400) or not is_digest(arm.get("training_receipt_sha256")):
            raise ValueError("Invalid Stage 1 pilot training evidence")
        validate_training(receipt, locks, seed=protocols.STAGE_SEEDS[0], steps=steps)
        lineage = {field: receipt[field] for field in (*COMMON_DIGESTS, "pool_sha256")}
        if shared and lineage != shared:
            raise ValueError("Stage 1 pilot receipts must share the pool, demo, gate-decision and gate-recording digests")
        shared = lineage
    return shared


def pilot_choices(summary, locks, *, gate_flags=None):
    reference = v1_spec(summary)
    lineage = check_pilot_training(summary["checkpoints"], locks)
    trials = {mode: {} for mode in protocols.STAGE_METHODS}
    zero_steps = set()
    for arm in summary["checkpoints"]:
        receipt = arm.get("training")
        if receipt is None or tiny_spec_parts(arm["spec"])[0] == "recap-bad":
            continue
        steps = receipt.get("completed_steps")
        mode = receipt["config"]["mode"]
        if receipt.get("recipe") != mode:
            raise ValueError("Pilot trials must use a primary Stage 1 recipe ID")
        check_deployment(arm["spec"], mode)
        spec = arm["spec"]
        wins = practice_wins(summary, spec)
        if steps == 0:
            pair = summary["paired"].get(f"{reference} vs {spec}", summary["paired"].get(f"{spec} vs {reference}"))
            parity_passed = not (
                mode in zero_steps or not pair or pair["complete_pairs"] != summary["planned_starts"]
                or pair["incomplete_pairs"] != 0 or pair["table"]["both_succeed"] != wins
                or pair["table"]["both_fail"] != summary["planned_starts"] - wins
                or pair["table"]["only_a"] or pair["table"]["only_b"]
                or wins != practice_wins(summary, reference))
            if gate_flags is not None:
                gate_flags.setdefault(spec, {})["zero_step_rollout_parity"] = parity_passed
            if not parity_passed:
                raise ValueError(f"Stage 1 zero-step rollout parity failed for {mode}")
            zero_steps.add(mode)
        else:
            lr = receipt["config"]["lr"]
            if lr in trials[mode]:
                raise ValueError(f"Duplicate Stage 1 pilot trial for {mode} at {lr}")
            trials[mode][lr] = wins, arm

    if zero_steps != set(trials) or any(set(results) != set(protocols.STAGE_LRS) for results in trials.values()):
        raise ValueError("Stage 1 requires zero-step rollout parity and all three pilot trials per method")
    choices = {}
    for mode, results in trials.items():
        lr = min(results, key=lambda lr: (-results[lr][0], lr))
        choices[mode] = lr
    for mode, lr in protocols.stage_recipes(choices).values():
        check_collapse_and_labels(summary, trials[mode][lr][1], mode, gate_flags=gate_flags)
    return choices, {field: lineage[field] for field in COMMON_DIGESTS}


def selection_from_practice(locks, pilot, sampler, *, gate_flags=None):
    check_sampler_summary(sampler)
    learning_rates, common = pilot_choices(pilot, locks, gate_flags=gate_flags)
    return protocols.seal_manifest(stage=1, pilot_seed=protocols.STAGE_SEEDS[0], learning_rates=learning_rates,
                                   practice_lock_sha256=locks["practice"]["sha256"],
                                   lock_file_sha256=protocols.stage_lock_file_digests(locks),
                                   pilot_summary_sha256=pilot["sha256"], sampler_summary_sha256=sampler["sha256"],
                                   **common)


def final_practice_by_seed(summaries, selection, locks):
    by_seed = {}
    for summary in summaries:
        if "pool_sampler_parity" in summary:
            continue
        seeds = {(arm["training"].get("config") or {}).get("seed") for arm in summary["checkpoints"]
                 if arm.get("training") is not None}
        if len(seeds) != 1:
            raise ValueError("Stage 1 final practice summary must cover exactly one analysis seed")
        seed, = seeds
        if type(seed) is not int or seed not in protocols.STAGE_SEEDS[1:]:
            raise ValueError("Stage 1 final practice summary must cover exactly one analysis seed")
        if by_seed.setdefault(seed, summary)["sha256"] != summary["sha256"]:
            raise ValueError(f"Stage 1 final requires exactly one practice summary digest for seed {seed}")
    return {seed: (summary["sha256"], check_seed_practice(summary, seed, selection, locks))
            for seed, summary in by_seed.items()}


def final_run_marker(lock, arms_sha256, selection_sha256, worker, *, audit_count, audit_seed):
    admission = dict(lock_sha256=lock["sha256"], arms_sha256=arms_sha256, selection_sha256=selection_sha256,
                     worker=worker, audit_count=audit_count, audit_seed=audit_seed, progress_sha256=version_sha256())
    return dict(admission, run_id=sha256(protocols.manifest_bytes(admission)).hexdigest())
