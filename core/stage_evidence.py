"""Freeze the Stage 1 pilot choices and check practice evidence before final evaluation."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from core import protocols, stage_exclusions, stage_layout
from core.policies import checkpoint_digest, tiny_spec_parts
from methods.progress import version_sha256
from methods.recap import FLIP_THRESHOLD, GATE_DECISIONS, GATE_SEED


PRECISION = "cpu-fp32"
SAMPLER_ARMS = ("v1-euler", "v1-flow-sde")
COMMON_DIGESTS = ("demo_pack_sha256", "gate_decisions_sha256", "gate_recording_sha256")
LINEAGE_FIELDS = (*COMMON_DIGESTS, "config", "gates", "qualifying", "completed_steps", "base_sha256",
                  "practice_lock_sha256", "pool_lock_sha256", "pool_sha256", "pool_sampler", "selection_sha256",
                  "recipe", "progress_sha256", "demo_cache_admission")
FLIP_FAILURE_REASON = f"RECAP label flip is nonfinite or below {FLIP_THRESHOLD}"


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


def is_flip_failure(mode, steps, gates):
    if not isinstance(gates, dict):
        return False
    delta = gates.get("mean_abs_good_bad_action_delta")
    return (mode in protocols.RECAP_VARIANTS and steps == 400
            and gates.get("passed") is False and gates.get("reason") == FLIP_FAILURE_REASON
            and gates.get("zero_update_bit_identical") is True and gates.get("label_flip_passed") is False
            and finite_measurement(gates.get("mean_abs_action_delta_vs_v1"))
            and "mean_abs_good_bad_action_delta" in gates
            and (delta is None or (finite_measurement(delta) and 0 <= delta < FLIP_THRESHOLD)))


def validate_training(receipt, locks, *, seed, steps, failed_flip=False, stage2_dense=False):
    require_demo_cache_admission(receipt)
    config = receipt.get("config") or {}
    mode = config.get("mode")
    qualifying = not (failed_flip or stage2_dense)
    if (mode not in protocols.STAGE_METHODS or type(seed) is not int
            or seed not in (stage_exclusions.PILOT, *protocols.ANALYSIS_SEEDS)
            or config.get("seed") != seed):
        raise ValueError("Invalid Stage 1 training method or seed")
    if (receipt.get("base_sha256") != protocols.V1_SHA256 or receipt.get("pool_sampler") != "flow-sde"
            or receipt.get("progress_sha256") != version_sha256()
            or receipt.get("practice_lock_sha256") != locks["practice"]["sha256"]
            or receipt.get("pool_lock_sha256") != locks["pools"]["pools"][str(seed)]["sha256"]
            or any(not is_digest(receipt.get(field)) for field in (*COMMON_DIGESTS, "pool_sha256"))
            or receipt.get("completed_steps") != steps or config.get("steps") != steps
            or (steps > 0 and receipt.get("qualifying") is not qualifying)):
        raise ValueError("Stage 1 training receipt lacks locked Flow-SDE pool, v1 or qualifying fit evidence")
    gates = receipt.get("gates")
    if failed_flip:
        if not is_flip_failure(mode, steps, gates):
            raise ValueError("Stage 1 training receipt lacks a RECAP flip-gate failure")
    elif (not isinstance(gates, dict) or gates.get("passed") is not True
          or gates.get("zero_update_bit_identical") is not True
          or not finite_measurement(gates.get("mean_abs_action_delta_vs_v1"))):
        raise ValueError("Stage 1 requires passed action gates with zero-update parity and a finite movement measurement")
    if (type(gates.get("decisions")) is not int or gates["decisions"] != GATE_DECISIONS
            or type(gates.get("noise_seed")) is not int or gates["noise_seed"] != GATE_SEED):
        raise ValueError(f"Stage 1 action gates require {GATE_DECISIONS} decisions and noise seed {GATE_SEED}")
    if mode in protocols.RECAP_VARIANTS and steps > 0 and not failed_flip:
        delta = gates.get("mean_abs_good_bad_action_delta")
        if stage2_dense:
            if (mode != "recap-dense" or not finite_measurement(delta) or delta < 0
                    or not finite_measurement(gates.get("mean_abs_good_null_action_delta"))
                    or gates.get("label_flip_passed") is not (delta >= FLIP_THRESHOLD)):
                raise ValueError("Invalid Stage 2 RECAP-dense flip evidence")
        elif (gates.get("label_flip_passed") is not True or not finite_measurement(delta)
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


def committed_fit_input(step, filename):
    run = stage_layout.run_directory()
    completion = run / ".stage1-runner" / "steps" / step / "complete.json"
    path = run / step / filename
    files = json.loads(completion.read_bytes())["files"]
    data = path.read_bytes()
    key = path.relative_to(protocols.REPO_ROOT) if path.is_relative_to(protocols.REPO_ROOT) else path
    if files.get(str(key)) != sha256(data).hexdigest():
        raise ValueError(f"Committed evidence changed for {step}. See {completion}.")
    return json.loads(data)


def exclusion_fit_receipt(mode, seed, lr):
    return stage_layout.run_directory() / stage_layout.fit_name(mode, seed, lr) / "training.json"


def exclusion_receipt(mode, seed, lr, gate):
    if gate == stage_exclusions.FLIP_GATE:
        return exclusion_fit_receipt(mode, seed, lr)
    return stage_layout.run_directory() / stage_layout.practice_name(seed) / "summary.json"


def read_exclusion_evidence(path):
    if path.resolve() != path:
        raise ValueError(f"Stage 1 exclusion event disagrees with its receipt: expected canonical {path}")
    try:
        return path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"Missing Stage 1 exclusion receipt: {path}") from exc


def validate_exclusion_fit(path, receipt, locks, *, mode, seed, lr, failed_flip):
    from infra.modal_posttrain import GPU_TIMEOUT, OFFLINE_SETTINGS, STAGE_POLICY_PRECISION

    config = receipt.get("config") or {}
    if config.get("mode") != mode or config.get("seed") != seed or config.get("lr") != lr:
        raise ValueError(f"Stage 1 exclusion event disagrees with its receipt: {path}")
    validate_training(receipt, locks, seed=seed, steps=OFFLINE_SETTINGS["steps"], failed_flip=failed_flip)
    recipe = dict(OFFLINE_SETTINGS, lr=lr, precision=STAGE_POLICY_PRECISION, gpu_seconds_cap=GPU_TIMEOUT)
    for field, expected in recipe.items():
        if config.get(field) != expected:
            raise ValueError(f"Stage 1 exclusion fit disagrees with its registered recipe field {field}: {path}")
    compute_path = path.with_name("compute.json")
    compute = json.loads(read_exclusion_evidence(compute_path))
    seconds = compute.get("gpu_seconds")
    if compute.get("gpu") != "L4" or not finite_measurement(seconds) or not 0 <= seconds <= GPU_TIMEOUT:
        raise ValueError(f"Stage 1 exclusion fit requires L4 GPU time within the registered cap: {compute_path}")
    selection = None if seed == stage_exclusions.PILOT else protocols.read_stage_selection(locks)
    if (receipt.get("recipe") != mode
            or receipt.get("selection_sha256") != (selection["sha256"] if selection else None)
            or (selection is not None and selection["learning_rates"].get(mode) != lr)):
        raise ValueError(f"Stage 1 exclusion fit disagrees with its recipe or deployment rate: {path}")
    if selection is not None and any(receipt[field] != selection[field] for field in COMMON_DIGESTS):
        raise ValueError(f"Stage 1 exclusion fit must share the pilot demo and gate-decision digests: {path}")
    if seed == stage_exclusions.PILOT:
        training = committed_fit_input("pilot-sft-continue-zero", "training.json")
        if validate_training(training, locks, seed=seed, steps=0) != "sft-continue":
            raise ValueError("Stage 1 failed fit requires validated SFT-continue pilot inputs")
        lineage = {field: training[field] for field in (*COMMON_DIGESTS, "pool_sha256")}
    else:
        collection = committed_fit_input(f"pool-{seed}", "collection-manifest.json")
        lineage = {"pool_sha256": collection["sha256"]}
    if any(receipt[field] != expected for field, expected in lineage.items()):
        raise ValueError(f"Stage 1 exclusion fit disagrees with its validated pool, demo or gate inputs: {path}")


def matches_exclusion_checkpoint(arm, path, digest, training, training_digest):
    kind, checkpoint, beta = tiny_spec_parts(arm["spec"])
    return (kind == "recap" and beta == 1. and checkpoint.resolve() == path
            and arm["sha256"] == digest and arm.get("training_receipt_sha256") == training_digest
            and arm.get("training") == training)


def canonical_exclusion_event(mode, seed, lr, gate, locks, *, flips=(), claimed=None, adopting=False):
    """Reconstruct an exclusion from the canonical fit and, for label gates, its practice summary."""
    path = exclusion_receipt(mode, seed, lr, gate)
    if claimed is not None and claimed["receipt"] != stage_exclusions.receipt_name(path):
        raise ValueError(f"Stage 1 exclusion event disagrees with its receipt: expected canonical {path}")
    fit = exclusion_fit_receipt(mode, seed, lr)
    checkpoint = fit.with_name("latest.pt")
    failed_flip = gate == stage_exclusions.FLIP_GATE
    if adopting and (not fit.is_file() or checkpoint.exists()):
        return None
    data = read_exclusion_evidence(path)
    if claimed is not None and sha256(data).hexdigest() != claimed["receipt_sha256"]:
        raise ValueError(f"Stage 1 exclusion receipt changed: {path}")
    evidence = json.loads(data)
    if failed_flip:
        gates = evidence.get("gates")
        if adopting and (not isinstance(gates, dict) or gates.get("reason") != FLIP_FAILURE_REASON):
            return None
        if checkpoint.exists():
            raise ValueError(f"Invalid Stage 1 failed training receipt: {fit}")
        receipt = evidence
        values = dict(gates, threshold=FLIP_THRESHOLD) if isinstance(gates, dict) else None
    else:
        values = practice_failure_values(evidence, path, locks, seed, failures=flips).get((mode, lr))
        if values is None:
            raise ValueError(f"Stage 1 exclusion event disagrees with its receipt: {path}")
        fit_data = read_exclusion_evidence(fit)
        receipt = json.loads(fit_data)
        digest = checkpoint_digest(checkpoint) if checkpoint.resolve() == checkpoint and checkpoint.is_file() else None
        training = {field: receipt.get(field) for field in LINEAGE_FIELDS}
        training_digest = sha256(fit_data).hexdigest()
        if not digest or receipt.get("checkpoint_sha256") != digest or not any(
                matches_exclusion_checkpoint(arm, checkpoint, digest, training, training_digest)
                for arm in evidence["checkpoints"]):
            raise ValueError(f"Stage 1 label exclusion requires the canonical training checkpoint: {checkpoint}")
    validate_exclusion_fit(fit, receipt, locks, mode=mode, seed=seed, lr=lr, failed_flip=failed_flip)
    expected = stage_exclusions.event(mode, lr, seed, gate, values, path, data)
    if claimed is not None and protocols.manifest_bytes(claimed) != protocols.manifest_bytes(expected):
        raise ValueError(f"Stage 1 exclusion event disagrees with its receipt: {path}")
    return expected


def read_practice_summary(path, lock, *, starts_per_task=protocols.PRACTICE_PER_TASK):
    summary = json.loads(Path(path).read_bytes())
    validate_practice_summary(summary, lock, path, starts_per_task=starts_per_task)
    return summary


def validate_practice_summary(summary, lock, path, *, starts_per_task):
    n = len(protocols.stage_practice_jobs(lock, starts_per_task))
    if (summary.get("sha256") != protocols.manifest_sha256(summary)
            or summary.get("protocol") != lock["protocol"] or summary.get("lock_sha256") != lock["sha256"]
            or summary.get("practice_starts_per_task") != starts_per_task
            or summary.get("rollout_precision") != PRECISION or summary.get("planned_starts") != n
            or summary.get("valid_starts") != n or summary.get("voided_starts") != 0):
        raise ValueError(f"Practice summary must cover {starts_per_task} locked starts per task at CPU FP32 "
                         f"and match its digest: {path}")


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


def check_collapse_and_labels(summary, arm, mode, *, gate_flags=None, label_failures=None):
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
        if len(bad) != 1:
            raise ValueError(f"Stage 1 practice requires a unique matching RECAP bad-label arm for {arm['spec']}")
        bad_wins = practice_wins(summary, bad[0])
        labels_passed = wins > bad_wins
        if gate_flags is not None:
            gate_flags[arm["spec"]]["good_beats_bad"] = labels_passed
        if not labels_passed:
            if label_failures is None:
                raise ValueError(f"Stage 1 practice requires RECAP good > bad for {arm['spec']}")
            config = arm["training"]["config"]
            label_failures[(mode, config["lr"])] = dict(good_successes=wins, bad_successes=bad_wins, starts=n)


def practice_failure_events(path, seed, label_failures):
    if not label_failures:
        return []
    data = path.read_bytes()
    return [stage_exclusions.event(mode, lr, seed, stage_exclusions.LABEL_GATE, values, path, data)
            for (mode, lr), values in sorted(label_failures.items())]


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


def seed_practice_arms(checkpoints, seed, selection, locks, *, failures=()):
    reference = v1_spec({"checkpoints": checkpoints})
    if type(seed) is not int or seed not in protocols.ANALYSIS_SEEDS:
        raise ValueError("Practice evaluation requires a Stage 1 analysis seed")
    expected = {mode: recipe for mode, recipe in protocols.stage_recipes(selection["learning_rates"]).items()
                if recipe[1] not in stage_exclusions.failed_rates(failures, mode, seed)}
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


def check_seed_practice(summary, seed, selection, locks, *, gate_flags=None, failures=(), label_failures=None):
    checkpoints = summary["checkpoints"]
    if (summary["valid_starts"] != summary["planned_starts"] or summary["voided_starts"]
            or set(summary["arms"]) != {arm["spec"] for arm in checkpoints}):
        raise ValueError(f"Incomplete Stage 1 practice outcomes for seed {seed}")
    trained = seed_practice_arms(checkpoints, seed, selection, locks, failures=failures)
    for arm in trained.values():
        check_collapse_and_labels(summary, arm, arm["training"]["config"]["mode"], gate_flags=gate_flags,
                                  label_failures=label_failures)
    return trained


def check_pilot_training(checkpoints, locks, *, failures=()):
    shared = {}
    pilot_failures = [item for item in failures if item["seed"] == stage_exclusions.PILOT]
    excluded = stage_exclusions.excluded_variants(pilot_failures)
    for arm in checkpoints:
        receipt = arm.get("training")
        if receipt is None:
            continue
        steps = receipt.get("completed_steps")
        if steps not in (0, 400) or not is_digest(arm.get("training_receipt_sha256")):
            raise ValueError("Invalid Stage 1 pilot training evidence")
        mode = validate_training(receipt, locks, seed=protocols.STAGE_SEEDS[0], steps=steps)
        if (mode in excluded or (steps > 0 and receipt["config"]["lr"]
                                in stage_exclusions.failed_rates(pilot_failures, mode))):
            raise ValueError(f"Stage 1 pilot practice arm is excluded by the gate ledger: {arm['spec']}")
        lineage = {field: receipt[field] for field in (*COMMON_DIGESTS, "pool_sha256")}
        if shared and lineage != shared:
            raise ValueError("Stage 1 pilot receipts must share the pool, demo, gate-decision and gate-recording digests")
        shared = lineage
    return shared


def pilot_choices(summary, locks, *, gate_flags=None, failures=(), label_failures=None):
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
            pairs = summary.get("paired", {})
            pair = pairs.get(f"{reference} vs {spec}")
            reversed_pair = pair is None
            if reversed_pair:
                pair = pairs.get(f"{spec} vs {reference}")
            table = (pair or {}).get("table") or {}
            cells = tuple(table.get(cell) for cell in ("both_succeed", "only_a", "only_b", "both_fail"))
            both_succeed, only_a, only_b, _ = cells
            reference_wins = practice_wins(summary, reference)
            wins_a, wins_b = (wins, reference_wins) if reversed_pair else (reference_wins, wins)
            planned_starts = summary["planned_starts"]
            parity_passed = (
                mode not in zero_steps and pair is not None
                and type(pair.get("complete_pairs")) is int and pair.get("complete_pairs") == planned_starts
                and type(pair.get("incomplete_pairs")) is int and pair.get("incomplete_pairs") == 0
                and wins == reference_wins
                and all(type(count) is int and count >= 0 for count in cells)
                and both_succeed + only_a == wins_a and both_succeed + only_b == wins_b
                and sum(cells) == planned_starts)
            if gate_flags is not None:
                discordant_starts = only_a + only_b if type(only_a) is int and type(only_b) is int else 0
                gate_flags.setdefault(spec, {}).update(zero_step_rollout_parity=parity_passed,
                                                      zero_step_discordant_starts=discordant_starts)
            if not parity_passed:
                raise ValueError(f"Stage 1 zero-step rollout parity failed for {mode}")
            zero_steps.add(mode)
        else:
            lr = receipt["config"]["lr"]
            if lr in trials[mode]:
                raise ValueError(f"Duplicate Stage 1 pilot trial for {mode} at {lr}")
            trials[mode][lr] = wins, arm

    expected = {mode: set(protocols.STAGE_LRS) - stage_exclusions.failed_rates(failures, mode) for mode in trials}
    if (zero_steps != {mode for mode, rates in expected.items() if rates}
            or any(set(results) != expected[mode] for mode, results in trials.items())):
        raise ValueError("Stage 1 requires zero-step rollout parity and evidence for all three pilot trials per method")
    choices = {mode: min(results, key=lambda lr: (-results[lr][0], lr))
               for mode, results in trials.items() if results}
    common_lr = choices.get("recap")
    if common_lr is not None:
        check_collapse_and_labels(summary, trials["recap"][common_lr][1], "recap", gate_flags=gate_flags,
                                  label_failures=label_failures)
        if label_failures and ("recap", common_lr) in label_failures:
            common_lr = None
    for mode in protocols.RECAP_VARIANTS[1:]:
        if common_lr in trials[mode]:
            choices[mode] = common_lr
    for mode, lr in choices.items():
        if mode == "recap":
            continue
        check_collapse_and_labels(summary, trials[mode][lr][1], mode, gate_flags=gate_flags,
                                  label_failures=label_failures)
    for mode, _ in label_failures or ():
        choices.pop(mode, None)
    return choices, {field: lineage[field] for field in COMMON_DIGESTS}


def practice_failure_values(summary, path, locks, seed, *, failures):
    label_failures = {}
    pilot = seed == stage_exclusions.PILOT
    starts = protocols.PRACTICE_PER_TASK if pilot else protocols.stage_practice_starts_per_task()
    validate_practice_summary(summary, locks["practice"], path, starts_per_task=starts)
    seeds = [arm["training"]["config"]["seed"] for arm in summary["checkpoints"] if "training" in arm]
    if not seeds or any(type(value) is not int or value != seed for value in seeds):
        raise ValueError(f"Stage 1 exclusion practice summary disagrees with its seed: {path}")
    if pilot:
        pilot_choices(summary, locks, failures=failures, label_failures=label_failures)
    else:
        selection = protocols.read_stage_selection(locks)
        check_seed_practice(summary, seed, selection, locks, failures=failures, label_failures=label_failures)
    return label_failures


def pilot_flip_digest(failures):
    return stage_exclusions.digest([item for item in failures if item["seed"] == stage_exclusions.PILOT
                                    and item["gate"] == stage_exclusions.FLIP_GATE])


def check_frozen_pilot_exclusions(selection, failures):
    pilot_failures = [item for item in failures if item["seed"] == stage_exclusions.PILOT]
    eligible = set(protocols.STAGE_METHODS) - stage_exclusions.excluded_variants(pilot_failures)
    if (selection["learning_rates"].keys() != eligible
            or selection.get("pilot_flip_failures_sha256") != pilot_flip_digest(pilot_failures)):
        raise ValueError("Frozen Stage 1 selection disagrees with the pilot exclusion ledger")


def selection_from_practice(locks, pilot, sampler, *, gate_flags=None, failures=(), label_failures=None):
    check_sampler_summary(sampler)
    if gate_flags is None:
        gate_flags = {}
    learning_rates, common = pilot_choices(pilot, locks, gate_flags=gate_flags, failures=failures,
                                          label_failures=label_failures)
    digest = pilot_flip_digest(failures)
    flip_digest = {"pilot_flip_failures_sha256": digest} if digest is not None else {}
    return protocols.seal_manifest(stage=1, pilot_seed=protocols.STAGE_SEEDS[0], learning_rates=learning_rates,
                                   practice_lock_sha256=locks["practice"]["sha256"],
                                   lock_file_sha256=protocols.stage_lock_file_digests(locks),
                                   pilot_summary_sha256=pilot["sha256"], sampler_summary_sha256=sampler["sha256"],
                                   gate_flags=gate_flags,
                                   **common, **flip_digest)


def final_practice_by_seed(summaries, selection, locks, *, failures=()):
    by_seed = {}
    for summary in summaries:
        if "pool_sampler_parity" in summary:
            continue
        seeds = {(arm["training"].get("config") or {}).get("seed") for arm in summary["checkpoints"]
                 if arm.get("training") is not None}
        if len(seeds) != 1:
            raise ValueError("Stage 1 final practice summary must cover exactly one analysis seed")
        seed, = seeds
        if type(seed) is not int or seed not in protocols.ANALYSIS_SEEDS:
            raise ValueError("Stage 1 final practice summary must cover exactly one analysis seed")
        if by_seed.setdefault(seed, summary)["sha256"] != summary["sha256"]:
            raise ValueError(f"Stage 1 final requires exactly one practice summary digest for seed {seed}")
    result = {}
    for seed, summary in by_seed.items():
        label_failures = {}
        trained = check_seed_practice(summary, seed, selection, locks, failures=failures, label_failures=label_failures)
        recorded = {(item["variant"], item["lr"]): item["values"] for item in failures
                    if item["seed"] == seed and item["gate"] == stage_exclusions.LABEL_GATE}
        if label_failures != recorded:
            raise ValueError(f"Stage 1 analysis practice exclusions disagree for seed {seed}")
        result[seed] = summary["sha256"], trained
    return result


def final_run_marker(lock, arms_sha256, selection_sha256, worker, *, audit_count, audit_seed, exclusions_sha256=None):
    admission = dict(lock_sha256=lock["sha256"], arms_sha256=arms_sha256, selection_sha256=selection_sha256,
                     worker=worker, audit_count=audit_count, audit_seed=audit_seed, progress_sha256=version_sha256())
    if exclusions_sha256 is not None:
        admission["exclusions_sha256"] = exclusions_sha256
    return dict(admission, run_id=sha256(protocols.manifest_bytes(admission)).hexdigest())
