"""Analyze Stage 2's five-test Holm family after the final admission closes."""
from importlib import import_module
from hashlib import sha256
import json

from core import protocols as p, stage2_protocol as s, stage_audit
from core.evaluate import stage_void_reasons
from core.stage2_evaluate import AUDIT_METHODS, start_key


shared = import_module("experiments.05_comparison.analysis")
FAMILY = (("grpo", "v1"), ("ppo", "v1"), ("grpo", "rft"), ("ppo", "rft"), ("ppo", "grpo"))
DESCRIPTIVE = (("rft", "v1"), ("sft", "v1"), ("sft", "rft"), (s.DENSE, "v1"), (s.DENSE, "rft"),
               ("grpo", "sft"), ("ppo", "sft"))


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
    return dict(seeds=list(s.SEEDS), alpha=.05, bootstrap_replicates=replicates,
                bootstrap_seed=shared.BOOTSTRAP_SEED, comparisons=contrasts,
                valid_starts_per_task={str(task): len(results) for task, results in outcomes.items()},
                voided_starts=voided, descriptive={s.display_arm(arm): metrics
                                                   for arm, metrics in shared.descriptive_statistics(valid).items()})


def report(final, lock, admission):
    summary = s.read_sealed(final / "summary.json")
    run = json.loads((final / "run-id.json").read_bytes())
    expected_run = {key: value for key, value in run.items() if key != "run_id"}
    if (run["run_id"] != sha256(p.manifest_bytes(expected_run)).hexdigest()
            or admission["lock_sha256"] != lock["sha256"] or run["protocol"] != lock["protocol"]
            or run["selection_sha256"] != admission["selection_sha256"]
            or run["practice"] != admission["practice"]
            or run["source_sha256"] != admission["source_sha256"]
            or run["run_id"] != summary["run_id"] or run["lock_sha256"] != lock["sha256"]
            or (final / "lock.json").read_bytes() != p.manifest_bytes(lock)
            or (final / "arms.json").read_bytes() != p.manifest_bytes(admission["arms"])
            or summary["checkpoints"] != admission["arms"]
            or s.digest(final / "arms.json") != run["arms_sha256"]
            or s.digest(final / "results.jsonl") != summary["results_sha256"]):
        raise ValueError("Stage 2 analysis requires the one admitted final evaluation")
    expected = {start_key(job): job for job in lock["jobs"]}
    arms = {entry["arm"]: entry for entry in admission["arms"]}
    rows = [json.loads(line) for line in (final / "results.jsonl").read_bytes().splitlines()]
    by_start = {}
    for row in rows:
        job = expected[start_key(row)]
        arm = arms[row["arm"]]
        if (row["run_id"] != run["run_id"] or row["protocol"] != lock["protocol"]
                or row["lock_sha256"] != lock["sha256"] or row["modal_worker"] != run["worker"]
                or row["checkpoint_sha256"] != arm["sha256"] or row["policy_spec"] != arm["spec"]
                or row.get("mounted_checkpoint_sha256") != arm["sha256"]
                or row["noise_seed"] != job["noise_seed"] or row["start"] != job["init"][1]
                or type(row["strict_success"]) is not bool):
            raise ValueError("Stage 2 analysis row disagrees with its admission")
        by_start.setdefault(start_key(row), []).append(row)
    for bundle in by_start.values():
        reasons = stage_void_reasons(bundle)
        if any(row["voided"] is not bool(reasons) or row["void_reasons"] != reasons for row in bundle):
            raise ValueError("Stage 2 analysis pairing differs from the sealed final results")
    result = analyze(rows, set(expected))
    return p.seal_manifest(**result, run_id=run["run_id"], lock_sha256=lock["sha256"],
                           admission_sha256=admission["sha256"], voided_by_task=summary["voided_by_task"],
                           online_gpu_seconds={label: arm["gpu_seconds"] for label, arm in arms.items()
                                               if "gpu_seconds" in arm},
                           video_audit=stage_audit.audit_report(
                               final, rows, p.stage_audit_starts(lock), run["run_id"], summary["results_sha256"],
                               run["audit_count"], run["audit_seed"], methods=AUDIT_METHODS))
