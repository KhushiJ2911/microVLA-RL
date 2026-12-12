"""Run with `$PY -m scripts.render_probe --spend-cap "$CAP" --out runs/render-probe.json`.

Use the Stage 2 MICROVLA_ROOT and V1. Each container runs every variant on
the same starts. A changed hash is evidence of an effect, whereas identical
hashes alone cannot establish that Mesa ignored a setting.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import uuid4

from core.common import RENDER_ENV, V1_CHECKPOINT, atomic_write, microvla_root
from core.stage2_layout import REGISTRY, check_destination, input_path
from core.stage_test_evidence import source_tree_hash, source_tree_manifest
from infra.modal_app import RolloutConfig, image_for, modal, rollout_reservation
from infra.modal_render_probe import VARIANTS, probe_worker
from infra.spend import assert_no_failure, reserve


K, N, TIMEOUT = 8, int(os.environ.get("PROBE_N", "24")), 480


def locked_starts():
    from core import protocols as p, stage2_protocol as s

    locks = p.read_stage_locks(p.STAGE_SELECTION.parent / "locks")
    if p.stage_lock_file_digests(locks) != s.read_pin(REGISTRY / "exclusions.json")["stage1_locks"]:
        raise ValueError("Stage 1 locks disagree with the Stage 2 exclusions pin")
    pool = locks["pools"]["pools"][str(s.PILOT)]
    # One distinct start per task in lock order, without consulting any outcomes.
    first = {}
    for job in s.round1_lock(pool, "euler")["jobs"]:
        first.setdefault(job["task_id"], job)
    starts = list(first.values())[:K]
    if len(starts) != K or any(j["init"] != ["random", j["reset_seed"]] for j in starts):
        raise ValueError(f"Expected {K} distinct locked Stage 1 training starts")
    return pool["sha256"], starts


def v1_metadata(path):
    from core.policies import read_tiny
    from core.protocols import V1_SHA256

    checkpoint, digest = read_tiny(input_path(path))
    if digest != V1_SHA256:
        raise ValueError("Render probe requires the pinned v1 checkpoint")
    # Only plain preprocessing metadata crosses the wire. No weights or actions.
    return {key: checkpoint[key] for key in ("config", "norm", "tokenizer")}


def summarize(results, starts, source):
    from core.stage_evidence import is_digest

    if sorted(item["index"] for item in results) != list(range(N)):
        raise ValueError(f"Expected one return from each of {N} render containers")
    keys = [(job["task_id"], job["reset_seed"]) for job in starts]
    if len(keys) != K or len(set(keys)) != K:
        raise ValueError(f"Expected {K} distinct starts")
    hosts = {}
    for item in results:
        variants = item["variants"]
        if (item["source_sha256"] != source or not 0 < item["seconds"] <= TIMEOUT
                or len(variants) != len(VARIANTS)):
            raise ValueError(f"Invalid render worker return {item['index']}")
        host = variants[0]["host_cpu"]
        flags = host["flags_sha256"]
        if not host["flags"] or sha256(" ".join(host["flags"]).encode()).hexdigest() != flags:
            raise ValueError(f"Missing or inconsistent host flags on worker {item['index']}")
        hosts[item["index"]] = dict(host, seconds=item["seconds"],
                                    renderers=[v["renderer"] for v in variants],
                                    gl_versions=[v["gl_version"] for v in variants])
        for i, variant in enumerate(variants):
            rows = variant["rows"]
            if (variant["host_cpu"] != host or "llvmpipe" not in variant["renderer"].lower()
                    or "Mesa" not in variant["gl_version"]
                    or variant["env"] != (VARIANTS[i] if i else results[0]["variants"][0]["env"])
                    or [(row["task_id"], row["reset_seed"]) for row in rows] != keys
                    or any(not is_digest(row[field]) for row in rows
                           for field in ("settled_obs_sha256", "settled_pose_sha256"))):
                raise ValueError(f"Invalid or incomplete render worker {item['index']}, variant {i}")

    summaries = []
    for i in range(len(VARIANTS)):
        samples = [item["variants"][i] for item in results]
        by_start = []
        for j, (task, seed) in enumerate(keys):
            grouped = defaultdict(Counter)
            hashes, poses = set(), set()
            changed = changed_vs_128 = pose_changes = 0
            for item, sample in zip(results, samples, strict=True):
                row = sample["rows"][j]
                digest = row["settled_obs_sha256"]
                grouped[sample["host_cpu"]["flags_sha256"]][digest] += 1
                hashes.add(digest)
                poses.add(row["settled_pose_sha256"])
                baseline = item["variants"][0]["rows"][j]
                pose_changes += row["settled_pose_sha256"] != baseline["settled_pose_sha256"]
                changed += digest != baseline["settled_obs_sha256"]
                changed_vs_128 += digest != item["variants"][1]["rows"][j]["settled_obs_sha256"]
            by_start.append(dict(task_id=task, reset_seed=seed, distinct_hashes=sorted(hashes),
                                 hashes_by_flags=grouped, distinct_pose_hashes=sorted(poses),
                                 changed_vs_baseline=changed, changed_vs_128=changed_vs_128,
                                 pose_changes_vs_baseline=pose_changes))
        summaries.append(dict(variant=i, env=samples[0]["env"], starts=by_start,
                              changed_vs_baseline=any(row["changed_vs_baseline"] for row in by_start),
                              changed_vs_128=any(row["changed_vs_128"] for row in by_start),
                              gl_versions=sorted({sample["gl_version"] for sample in samples}),
                              renderers=sorted({sample["renderer"] for sample in samples})))
    flag_sets = len({host["flags_sha256"] for host in hosts.values()})
    warnings = []
    if flag_sets < 2:
        warnings.append("Only one CPU flag set observed. Cross-CPU agreement is inconclusive.")
    if any(row["pose_changes_vs_baseline"] or len(row["distinct_pose_hashes"]) > 1
           for summary in summaries for row in summary["starts"]):
        warnings.append("Settled poses differ. Observation changes cannot be attributed solely to rendering.")
    return dict(hosts=hosts, distinct_flag_sets=flag_sets, variants=summaries, warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spend-cap", type=float, required=True, help="Cumulative project cap in USD")
    parser.add_argument("--v1", type=Path, default=os.environ.get("V1", V1_CHECKPOINT))
    args = parser.parse_args()
    check_destination(args.out)
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"Refusing to overwrite {args.out}")
    if os.environ.get("MUJOCO_GL", "egl") != "egl":
        parser.error("The render probe requires MUJOCO_GL=egl")
    config = RolloutConfig()
    estimate = rollout_reservation(config, N, TIMEOUT)
    if not 0 < estimate <= 3:  # standing user approval for $1-3 safety tests (notes/INTEGRITY.md)
        raise ValueError(f"Render probe reservation outside $3 budget: ${estimate:.4f}")
    pool, starts = locked_starts()
    metadata = v1_metadata(args.v1)
    json.dumps(metadata, allow_nan=False)
    files = source_tree_manifest()
    source = source_tree_hash(manifest=files)
    run_id = uuid4().hex
    app = modal.App(f"microvla-s2-render-probe-{run_id[:10]}")
    image = image_for(microvla_root(), None, config, source_files=files)
    worker = app.function(image=image, cpu=config.cpu, memory=config.memory, timeout=TIMEOUT,
                          max_containers=N, single_use_containers=True, retries=0, serialized=True)(probe_worker)
    calls = [(i, run_id, starts, metadata, files) for i in range(N)]
    with reserve(args.spend_cap, estimate, app_name=app.name) as receipt:
        with modal.enable_output(), receipt.run(app):
            app_id = app.app_id
            assert_no_failure()
            responses = worker.starmap(calls, order_outputs=False)
            results = list(responses)
        report = summarize(results, starts, source)
        cost = sum(item["seconds"] for item in results) * config.hourly_cost / 3600
        report.update(app=app.name, app_id=app_id, source_sha256=source, stage1_pool_sha256=pool,
                      render_env=RENDER_ENV, reserved_usd=estimate, estimated_worker_usd=cost)
        with atomic_write(args.out, "w", overwrite=False) as output:
            json.dump(report, output, allow_nan=False, indent=2, sort_keys=True)
            output.write("\n")
        receipt.succeeded(cost)
    print(f"Wrote {args.out} ({app_id})")


if __name__ == "__main__":
    main()
