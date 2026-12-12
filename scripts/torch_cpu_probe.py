"""Locate CPU divergence on the first 16 v1-euler-100 smoke audit decisions.

Use the smoke environment (MICROVLA_ROOT, V1, DEMOS) from the project root.
    "$PY" -m scripts.torch_cpu_probe --spend-cap "$CAP" --out runs/torch-cpu-probe-s4d.json
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from core.common import DEMO_CACHE, V1_CHECKPOINT, atomic_write, stage2_worker_entries
from core.stage2_layout import check_destination
from core.stage_test_evidence import source_tree_hash, source_tree_manifest
from infra.modal_app import (STARTUP_ALLOWANCE, STAGE2_CPU_ENV, RolloutConfig, fit_charge_seconds,
                             modal, rollout_reservation)
from infra.modal_stage2 import CPU, MEMORY_MIB, RATE
from infra.modal_torch_cpu_probe import FIELDS, K, RESTARTS, VARIANTS, probe_worker
from infra.spend import MARGIN, assert_no_failure, reserve
from scripts.euler_replay_probe import load_inputs, replay_images


COUNTS = {"collector": 48, "l4": 2}
TIMEOUT = 600


def reservation(config):
    deliveries = {role: count + RESTARTS[role] for role, count in COUNTS.items()}
    estimate = (rollout_reservation(config, deliveries["collector"], TIMEOUT)
                + MARGIN * deliveries["l4"] * (TIMEOUT + STARTUP_ALLOWANCE) * RATE)
    if not 0 < estimate <= 3:  # standing user approval for $1-3 safety tests
        raise ValueError(f"Combined Torch probe reservation outside $3 budget: ${estimate:.4f}")
    return estimate


def expected_rows(episodes, config):
    """Rebuild the audit independently from the sealed episode order and lengths."""
    import numpy as np
    from core.rollout import chunk_seed
    from methods.stage2_euler_train import euler_audit_indices

    ends = np.cumsum([ep["policy_calls"] for ep in episodes])
    replay = SimpleNamespace(tasks=[ep["task_id"] for ep in episodes], ends=ends)
    rows = []
    for index in euler_audit_indices(replay, config)[:K].tolist():
        episode = int(np.searchsorted(ends, index, side="right"))
        decision = index - (int(ends[episode - 1]) if episode else 0)
        ep = episodes[episode]
        rows.append(dict(index=index, task_id=ep["task_id"], chunk_seed=chunk_seed(ep, decision)))
    return rows


def signature(sample, fields):
    digest = sha256()
    for row in sample["rows"]:
        for key in fields:
            digest.update(bytes.fromhex(row["sha256"][key]))
    return digest.hexdigest()


def baseline_groups(workers):
    # Preserve the original probe's 16 x 3 signature. Follow the same hosts even
    # if a pin changes their outputs, or the two groups converge downstream.
    signatures = [signature(w["variants"][0], FIELDS) for w in workers]
    cpu = Counter(key for w, key in zip(workers, signatures) if w["role"] == "collector")
    majority, count = cpu.most_common(1)[0]
    labels = {}
    if count * 2 > sum(cpu.values()):
        labels[majority] = "A"
        others = set(signatures) - {majority}
        if len(others) == 1:
            labels[others.pop()] = "B"
    return [labels.get(key, "unclassified") for key in signatures]


def first_divergence(workers, i, groups):
    if "B" not in groups:
        return None
    samples = [w["variants"][i] for w in workers]
    # Stage takes precedence over audit rank. A later row can expose an earlier operation.
    for position, stage in enumerate(samples[0]["stage_metadata"]):
        for rank, row in enumerate(samples[0]["rows"]):
            hashes = [s["rows"][rank]["stages"][position][1] for s in samples]
            if len(set(hashes)) > 1:
                by_group = defaultdict(Counter)
                for group, digest in zip(groups, hashes):
                    by_group[group][digest] += 1
                # A shared set of outcomes is variation within both groups.
                # A partial overlap can occur when only some B hosts join A.
                a, b = by_group["A"].keys(), by_group["B"].keys()
                if a == b:
                    continue
                return dict(stage, position=position, audit_rank=rank, index=row["index"],
                            hashes_by_baseline_class=by_group, separates_classes=a.isdisjoint(b))
    return None


def class_summary(workers, i, groups, fields):
    by_flags = defaultdict(Counter)
    by_role = defaultdict(Counter)
    by_group = defaultdict(Counter)
    a_collectors = set()
    for worker, group in zip(workers, groups, strict=True):
        sample = worker["variants"][i]
        key = signature(sample, fields)
        by_flags[sample["host_cpu"]["flags_sha256"]][key] += 1
        by_role[worker["role"]][key] += 1
        by_group[group][key] += 1
        if group == "A" and worker["role"] == "collector":
            a_collectors.add(key)
    cpu, l4 = by_role["collector"], by_role["l4"]
    return dict(distinct_hash_classes=len(cpu.keys() | l4.keys()), classes_by_flags=by_flags,
                classes_by_role=by_role, classes_by_baseline_class=by_group,
                l4_joins_class_a=l4.keys() == a_collectors if len(a_collectors) == 1 else None,
                l4_joins_single_class=len(cpu) == 1 and cpu.keys() == l4.keys())


def variant_summary(workers, i, groups):
    capabilities = Counter(w["variants"][i]["runtime"]["cpu_capability"] for w in workers)
    return dict(variant=i, env=workers[0]["variants"][i]["runtime"]["env"], mkldnn=VARIANTS[i][1],
                cpu_capabilities=capabilities, first_divergence=first_divergence(workers, i, groups),
                final_commands=class_summary(workers, i, groups, ("commands",)),
                **class_summary(workers, i, groups, FIELDS))


def stage_order(metadata):
    from core.stage2_euler_data import OBS

    names = [stage["name"] for stage in metadata]
    inputs = [f"{prefix}.{key}" for prefix in ("raw", "collated") for key in OBS]
    modules = metadata[len(inputs):-len(FIELDS)]
    if (names[:len(inputs)] != inputs or names[-len(FIELDS):] != list(FIELDS)
            or len(set(names)) != len(names) or not all(stage["dtype"] for stage in metadata)
            or not all(stage["module_type"] and stage["module_name"] for stage in modules)
            or not all(any(stage["module_name"].startswith(prefix) for stage in modules)
                       for prefix in ("vision.blocks.", "layers."))):
        raise ValueError("Invalid Torch probe stage metadata")
    return names


def summarize(workers, expected, source):
    from core.stage_evidence import is_digest

    keys = [(role, i) for role, count in COUNTS.items() for i in range(count)]
    workers = sorted(workers, key=lambda w: (w["role"], w["index"]))
    if [(w["role"], w["index"]) for w in workers] != sorted(keys):
        raise ValueError("Expected one result per Torch probe container")
    if len(expected) != K or len({row["index"] for row in expected}) != K:
        raise ValueError("Incomplete Torch probe audit")
    baseline = workers[0]["variants"][0]
    if not baseline.get("torch_config") or not baseline["runtime"]["torch"]:
        raise ValueError("Missing Torch build configuration")
    names = stage_order(baseline["stage_metadata"])
    pins = dict(STAGE2_CPU_ENV, NPY_DISABLE_CPU_FEATURES=baseline["runtime"]["env"]["NPY_DISABLE_CPU_FEATURES"])
    restarts = Counter()
    for worker in workers:
        role = worker["role"]
        restarts[role] += stage2_worker_entries(worker) - 1
        samples = worker["variants"]
        if (worker["source_sha256"] != source or not 0 < worker["seconds"] <= TIMEOUT
                or restarts[role] > RESTARTS[role] or len(samples) != len(VARIANTS)):
            raise ValueError(f"Invalid Torch probe worker {role} {worker['index']}")
        host, gpu = samples[0]["host_cpu"], samples[0]["gpu"]
        if (not host["flags"] or sha256(" ".join(host["flags"]).encode()).hexdigest() != host["flags_sha256"]
                or (role == "l4" and "L4" not in (gpu or "")) or (role == "collector" and gpu is not None)):
            raise ValueError("Missing or inconsistent Torch probe host identity")
        for i, (overrides, mkldnn) in enumerate(VARIANTS):
            sample = samples[i]
            runtime = sample["runtime"]
            if (sample["variant"] != i or sample["host_cpu"] != host or sample["gpu"] != gpu
                    or runtime["env"] != pins | overrides or runtime["mkldnn"] is not mkldnn
                    or runtime["threads"] != 2 or runtime["precision"] != "highest"
                    or runtime["torch"] != baseline["runtime"]["torch"] or not runtime["cpu_capability"]
                    or sample["stage_metadata"] != baseline["stage_metadata"] or len(sample["rows"]) != K):
                raise ValueError(f"Inconsistent Torch probe {role} {worker['index']}, variant {i}")
            for row, identity in zip(sample["rows"], expected, strict=True):
                stages = row["stages"]
                if (any(row[key] != value for key, value in identity.items())
                        or [name for name, _ in stages] != names
                        or not all(is_digest(value) for _, value in stages)
                        or row["sha256"] != dict(stages[-len(FIELDS):])):
                    raise ValueError(f"Invalid Torch replay row for {role} {worker['index']}, variant {i}")

    groups = baseline_groups(workers)
    variants = [variant_summary(workers, i, groups) for i in range(len(VARIANTS))]
    warnings = []
    if variants[0]["distinct_hash_classes"] == 1:
        warnings.append("Baseline did not reproduce the split. Agreement is inconclusive.")
    elif "B" not in groups:
        warnings.append("Baseline lacks a unique collector majority and second class. Cannot compare A and B.")
    if len({"avx512f" in w["variants"][0]["host_cpu"]["flags"] for w in workers}) < 2:
        warnings.append("Only one AVX-512 availability tier was sampled.")
    for variant in variants:
        requested = variant["env"]["ATEN_CPU_CAPABILITY"].upper()
        if set(variant["cpu_capabilities"]) != {requested}:
            warnings.append(f"Variant {variant['variant']} reported a CPU capability other than {requested}.")
    return dict(variants=variants, workers=workers, audit=expected, hash_order=FIELDS,
                baseline_class_counts=Counter(groups), stage_metadata=baseline["stage_metadata"],
                restarts=restarts, warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spend-cap", type=float, required=True, help="Cumulative project cap in USD")
    parser.add_argument("--v1", type=Path, default=os.environ.get("V1", V1_CHECKPOINT))
    parser.add_argument("--demos", type=Path, default=os.environ.get("DEMOS", DEMO_CACHE))
    args = parser.parse_args()
    check_destination(args.out)
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"Refusing to overwrite {args.out}")
    config = RolloutConfig()
    estimate = reservation(config)
    inputs, episodes = load_inputs(config)
    expected = expected_rows(episodes, inputs["config"])
    files = source_tree_manifest()
    source = source_tree_hash(manifest=files)
    image, fit_image = replay_images(config, inputs, files, args.v1, args.demos)
    run_id = uuid4().hex
    app = modal.App(f"microvla-s2-torch-cpu-probe-{run_id[:10]}")
    options = dict(timeout=TIMEOUT, single_use_containers=True, retries=0, serialized=True)
    collector = app.function(name="torch_collector", image=image, cpu=config.cpu, memory=config.memory,
                             max_containers=COUNTS["collector"], **options)(probe_worker)
    l4 = app.function(name="torch_l4", image=fit_image, gpu="L4", cpu=CPU, memory=MEMORY_MIB,
                      max_containers=COUNTS["l4"], **options)(probe_worker)
    with reserve(args.spend_cap, estimate, app_name=app.name) as receipt:
        with modal.enable_output(), receipt.run(app):
            app_id = app.app_id
            fits = []
            for i in range(COUNTS["l4"]):
                assert_no_failure()
                call = l4.spawn("l4", i, run_id, inputs, files)
                fits.append(call)
            calls = [("collector", i, run_id, inputs, files) for i in range(COUNTS["collector"])]
            assert_no_failure()
            responses = collector.starmap(calls, order_outputs=False)
            workers = list(responses)
            workers.extend(call.get() for call in fits)
        report = summarize(workers, expected, source)
        # All workers and variants use the same validated metadata. Store it once.
        for worker in workers:
            for sample in worker["variants"]:
                del sample["stage_metadata"]
        report["torch_config"] = report["workers"][0]["variants"][0].pop("torch_config")
        rates = {"collector": config.hourly_cost / 3600, "l4": RATE}
        cost = sum(fit_charge_seconds(w, w["seconds"], TIMEOUT + STARTUP_ALLOWANCE) * rates[w["role"]]
                   for w in workers)
        report.update(app=app.name, app_id=app_id, source_sha256=source, config=inputs["config"],
                      recording_sha256=inputs["recording"]["recording_sha256"], timeout=TIMEOUT,
                      restart_limits=RESTARTS, reserved_usd=estimate, estimated_worker_usd=cost)
        with atomic_write(args.out, "w", overwrite=False) as output:
            json.dump(report, output, allow_nan=False, sort_keys=True, separators=(",", ":"))
            output.write("\n")
        receipt.succeeded(cost)
    for variant in report["variants"]:
        first = variant["first_divergence"]
        location = "none observed" if "B" in report["baseline_class_counts"] else "inconclusive"
        if first:
            location = f"{first['name']} ({first['module_type'] or first['dtype']}), row {first['index']}"
            if not first["separates_classes"]:
                location += " (partial overlap)"
        final = variant["final_commands"]
        print(f"Variant {variant['variant']}: first A/B divergence: {location}, "
              f"{final['distinct_hash_classes']} command classes, L4 joins A: {final['l4_joins_class_a']}")
    for warning in report["warnings"]:
        print(warning)
    print(f"Wrote {args.out} ({app_id})")


if __name__ == "__main__":
    main()
