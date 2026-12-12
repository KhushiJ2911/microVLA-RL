"""Analyze Stage 2's six-test Holm family after the final admission closes."""
from importlib import import_module
from hashlib import sha256
import json

from core import protocols as p, stage2_protocol as s, stage_audit
from core.stage2_evaluate import AUDIT_METHODS, NOISE_STREAMS, pairing_reasons, start_key, verify_final_returns


shared = import_module("experiments.05_comparison.analysis")
FAMILY = (("grpo", "v1"), ("ppo", "v1"), ("grpo", "rft"), ("ppo", "rft"), ("ppo", "grpo"),
          (s.PPO_DENSE, "ppo"))  # A9, same seed and sparse-selected rate
DESCRIPTIVE = (("rft", "v1"), ("sft", "v1"), ("sft", "rft"), (s.DENSE, "v1"), (s.DENSE, "rft"),
               *((method, anchor) for method in s.EULER_METHODS for anchor in ("v1", "rft")),
               *((method, "sft") for method in s.METHODS), ("expo-ft", "expo"))


def analyze(rows, expected, *, replicates=shared.BOOTSTRAP_REPLICATES):
    outcomes, voided, valid = shared.paired_outcomes(rows, expected, set(s.FINAL_ARMS))
    contrasts = [shared.contrast(outcomes, method, anchor, s.SEEDS, replicates) for method, anchor in FAMILY]
    adjusted = shared.holm([entry["p"] for entry in contrasts])
    for entry, value in zip(contrasts, adjusted, strict=True):
        entry.update(family="confirmatory", p_holm=value,
                     verdict=("inconclusive" if value >= .05 else "win" if entry["estimate"] > 0 else "harm"))
    contrasts.extend(dict(shared.contrast(outcomes, method, anchor, s.SEEDS, replicates, test=False),
                          family="descriptive") for method, anchor in DESCRIPTIVE)
    for entry in contrasts:
        entry.update(method_label=s.display_arm(entry["method"]), comparator_label=s.display_arm(entry["comparator"]),
                     estimate_pp=100 * entry["estimate"],
                     seed_t_ci95_pp=[100 * x for x in entry["conditional_seed_t_ci95"]],
                     bootstrap_ci95_pp=[100 * x for x in entry["seeds_and_starts_bootstrap_ci95"]])
        for seed, paired in entry["per_seed"].items():
            left = f"{entry['method']}:{seed}"
            comparator = entry["comparator"]
            right = "v1" if comparator == "v1" else f"{comparator}:{seed}"
            both = sum(start[left] and start[right] for starts in outcomes.values() for start in starts)
            neither = sum(not start[left] and not start[right] for starts in outcomes.values() for start in starts)
            paired.update(both_succeed=both, both_fail=neither,
                          mcnemar_exact_p=shared.bench.mcnemar(paired["only_method"], paired["only_comparator"]))
    return dict(seeds=list(s.SEEDS), alpha=.05, planned_starts=len(expected), planned_rows=len(expected) * len(s.FINAL_ARMS),
                bootstrap_replicates=replicates,
                bootstrap_seed=shared.BOOTSTRAP_SEED, comparisons=contrasts,
                valid_starts_per_task={str(task): len(results) for task, results in outcomes.items()},
                voided_starts=voided, descriptive={s.display_arm(arm): metrics
                                                   for arm, metrics in shared.descriptive_statistics(valid).items()})


def host_appendix(steps):
    from infra import stage2_host

    attempts, by_method = {}, {}
    for done in sorted(steps.glob("*/complete.json")):
        step = done.parent
        request = s.read_sealed(step / "request.json")
        kind, args = request["kind"], request["parameters"]
        if kind not in stage2_host.KINDS:
            continue
        commit = s.read_sealed(done)
        count = stage2_host.require_completed(step, request)
        if (commit["request_sha256"] != request["sha256"]
                or any(commit["files"].get(str(path)) != s.digest(path) for path in step.glob("host-*.json"))):
            raise ValueError(f"Invalid host attempt evidence for {step.name}")
        attempts[step.name] = count
        if kind == "evaluate":
            methods = {arm.get("method", arm["arm"].partition(":")[0]) for arm in args["arms"]}
        elif kind == "collect":
            methods = {args.get("producer", "v1")}
        else:
            methods = {s.DENSE if kind == s.DENSE else args["inputs"]["config"]["method"]}
            kind = "fit"
        for method in sorted(methods):
            totals = by_method.setdefault(s.display_arm(method), {}).setdefault(kind, dict(steps=0, attempts=0,
                                                                                       interruptions=0))
            totals["steps"] += 1
            totals["attempts"] += count
            totals["interruptions"] += count - 1
    return dict(host_attempts=attempts, host_by_method=by_method,
                host_interruptions=sum(count - 1 for count in attempts.values()))


def fit_appendix(admission, *, steps=None):
    entries = {s.display_arm(label): counts for label, counts in admission["pilot_worker_entries"].items()}
    for arm in admission["arms"]:
        if arm.get("method") in (*s.METHODS, s.DENSE):
            entries[s.display_arm(arm["arm"])] = arm["worker_entries"]
    counts = [count for rounds in entries.values() for count in rounds.values()]
    return dict(worker_entries=entries, fits=len(counts), redelivered_fits=sum(n > 1 for n in counts),
                redeliveries=sum(n - 1 for n in counts), **(host_appendix(steps) if steps is not None else {}))


def report(final, lock, admission, *, steps=None):
    summary = s.read_sealed(final / "summary.json")
    run = json.loads((final / "run-id.json").read_bytes())
    expected_run = {key: value for key, value in run.items() if key != "run_id"}
    if (run["run_id"] != sha256(p.manifest_bytes(expected_run)).hexdigest()
            or admission["lock_sha256"] != lock["sha256"] or run["protocol"] != lock["protocol"]
            or run["selection_sha256"] != admission["selection_sha256"]
            or run["evaluation_smoke_sha256"] != admission["evaluation_smoke_sha256"]
            or run["practice"] != admission["practice"]
            or run["source_sha256"] != admission["source_sha256"]
            or summary.get("worker_source_sha256") != run["source_sha256"]
            or run["noise_streams"] != NOISE_STREAMS or run["starts_per_task"] != s.FINAL_PER_TASK
            or run["run_id"] != summary["run_id"] or run["lock_sha256"] != lock["sha256"]
            or (final / "lock.json").read_bytes() != p.manifest_bytes(lock)
            or (final / "arms.json").read_bytes() != p.manifest_bytes(admission["arms"])
            or summary["checkpoints"] != admission["arms"]
            or s.digest(final / "arms.json") != run["arms_sha256"]
            or s.digest(final / "results.jsonl") != summary["results_sha256"]):
        raise ValueError("Stage 2 analysis requires the one admitted final evaluation")
    verify_final_returns(final, lock, admission["arms"], summary)
    expected = {start_key(job): job for job in lock["jobs"]}
    arms = {entry["arm"]: entry for entry in admission["arms"]}
    rows = [json.loads(line) for line in (final / "results.jsonl").read_bytes().splitlines()]
    by_start = {}
    for row in rows:
        job = expected[start_key(row)]
        arm = arms[row["arm"]]
        if (row["run_id"] != run["run_id"] or row["protocol"] != lock["protocol"]
                or row["lock_sha256"] != lock["sha256"] or row["modal_worker"] != run["worker"]
                or row.get("worker_source_sha256") != run["source_sha256"]
                or row["checkpoint_sha256"] != arm["sha256"] or row["policy_spec"] != arm["spec"]
                or row.get("bundle_components") != arm.get("bundle_components")
                or row.get("mounted_checkpoint_sha256") != arm["sha256"]
                or row["noise_seed"] != job["noise_seed"] or row["start"] != job["init"][1]
                or type(row["strict_success"]) is not bool):
            raise ValueError("Stage 2 analysis row disagrees with its admission")
        by_start.setdefault(start_key(row), []).append(row)
    for key, bundle in by_start.items():
        reasons = pairing_reasons(bundle, expected[key])
        if any(row["voided"] is not bool(reasons) or row["void_reasons"] != reasons for row in bundle):
            raise ValueError("Stage 2 analysis pairing differs from the sealed final results")
    result = analyze(rows, set(expected))
    return p.seal_manifest(**result, run_id=run["run_id"], lock_sha256=lock["sha256"],
                           ppo_rate=admission["ppo_rate"],
                           admission_sha256=admission["sha256"], voided_by_task=summary["voided_by_task"],
                           deployment=summary["deployment"],
                           fit_appendix=fit_appendix(admission, steps=steps),
                           online_gpu_seconds={label: arm["gpu_seconds"] for label, arm in arms.items()
                                               if "gpu_seconds" in arm},
                           video_audit=stage_audit.audit_report(
                               final, rows, p.stage_audit_starts(lock), run["run_id"], summary["results_sha256"],
                               run["audit_count"], run["audit_seed"], methods=AUDIT_METHODS))
