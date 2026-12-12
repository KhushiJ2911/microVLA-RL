"""Compare v1's stored cache metadata with a demo manifest on Modal CPU."""
import argparse
from collections.abc import Mapping
from hashlib import sha256
from itertools import islice, zip_longest
import json
import os
from pathlib import Path
import time


APP_NAME = "microvla-cache-check"
CPU, MEMORY, TIMEOUT = 1, 4096, 5 * 60
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT.parent / "Mujuco/.worktrees/infer/runs/libero_cache_96"
REMOTE_V1 = "/opt/cache-check/v1.pt"
REMOTE_MANIFEST = "/opt/cache-check/manifest.json"
MAX_CHANGES = 5
MISSING = object()
VAL_IDS = ("val_episodes", "val_episode_ids")
TRAIN_IDS = ("train_episodes", "train_episode_ids")
DEMO_IDS = ("demo_episodes", "demo_episode_ids", "episode_ids")


def sorted_json(value):
    return json.dumps(value, sort_keys=True)


def fingerprint(payload):
    # train.py hashes the complete manifest before inserting its fingerprint key.
    return sha256(sorted_json(payload).encode()).hexdigest()


def json_value(value):
    if isinstance(value, Mapping):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    return value


def preview(value):
    if value is MISSING:
        return {"missing": True}
    if isinstance(value, dict):
        return {"size": len(value), "keys": sorted(value)[:MAX_CHANGES]}
    if isinstance(value, list):
        return {"length": len(value)}
    if isinstance(value, str) and len(value) > 160:
        return value[:157] + "..."
    return value


def changes(saved, current, path=()):
    if isinstance(saved, dict) and isinstance(current, dict):
        for key in sorted(saved.keys() | current.keys()):
            yield from changes(saved.get(key, MISSING), current.get(key, MISSING), (*path, key))
    elif isinstance(saved, list) and isinstance(current, list):
        for index, (left, right) in enumerate(zip_longest(saved, current, fillvalue=MISSING)):
            yield from changes(left, right, (*path, index))
    elif saved is MISSING or current is MISSING or sorted_json(saved) != sorted_json(current):
        yield dict(path=path, checkpoint=preview(saved), manifest=preview(current))


def norm_deltas(saved, current, path=()):
    import numpy as np

    if isinstance(saved, dict) and isinstance(current, dict):
        for key in sorted(saved.keys() & current.keys()):
            yield from norm_deltas(saved[key], current[key], (*path, key))
    elif isinstance(saved, list) and isinstance(current, list):
        try:
            left, right = np.asarray(saved, dtype=np.float64), np.asarray(current, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            yield dict(path=path, max_abs_diff=None, reason="invalid numeric array")
            return
        delta = None
        if left.shape == right.shape:
            delta = float(np.abs(left - right).max(initial=0))
            if not np.isfinite(delta):
                delta = None
        yield dict(path=path, checkpoint_shape=left.shape, manifest_shape=right.shape, max_abs_diff=delta)


def compare(saved, current, *, norm=False):
    differences = list(islice(changes(saved, current), MAX_CHANGES + 1))
    result = dict(equal=not differences, changes=differences[:MAX_CHANGES],
                  changes_truncated=len(differences) > MAX_CHANGES)
    if norm:
        result["arrays"] = list(norm_deltas(saved, current))
    return result


def episode_aliases(manifest):
    def stored_ids(names):
        return next(((name, manifest[name]) for name in names if manifest.get(name) is not None), None)

    val = stored_ids(VAL_IDS)
    train = stored_ids(TRAIN_IDS)
    episodes = (manifest.get("identity") or {}).get("episodes")
    if train is None and val is not None and episodes is not None:
        ids = {episode["episode_index"] for episode in episodes}
        train = (f"identity.episodes minus {val[0]}", sorted(ids - set(val[1])))
    demo = stored_ids(DEMO_IDS) or train
    return {name: source for names, source in ((VAL_IDS, val), (TRAIN_IDS, train), (DEMO_IDS, demo))
            if source is not None for name in names if name not in manifest}


def compare_ids(saved, current):
    if all(isinstance(ids, list) and all(type(item) is int for item in ids) for ids in (saved, current)):
        only_saved = sorted(set(saved) - set(current))
        only_current = sorted(set(current) - set(saved))
        return dict(equal=not (only_saved or only_current), comparison="episode membership",
                    checkpoint_only_count=len(only_saved), checkpoint_only_sample=only_saved[:MAX_CHANGES],
                    manifest_only_count=len(only_current), manifest_only_sample=only_current[:MAX_CHANGES])
    return compare(saved, current)


def fingerprint_report(payload, stated, saved, observed, alias_differences):
    computed = fingerprint(payload)
    conflicting = sorted(field for field, values in observed.items() if len(values) > 1)
    differing = sorted(field for field, values in observed.items()
                       if values.keys() != {sorted_json(payload[field])})
    substitutions = {field: next(iter(observed[field].values())) for field in differing if field not in conflicting}
    reconstructed = fingerprint(payload | substitutions) if substitutions else None
    candidates = []
    if saved is None:
        diagnosis = "Checkpoint has no cache fingerprint."
    elif saved == computed:
        diagnosis = "Checkpoint fingerprint matches the recomputed manifest fingerprint."
    else:
        candidates = sorted(set(differing) | alias_differences)
        if saved == reconstructed:
            diagnosis = "Substituting the listed checkpoint fields reproduces the checkpoint fingerprint."
        else:
            diagnosis = "The stored fields do not reproduce the checkpoint fingerprint."
    return dict(manifest_fingerprint=stated, recomputed_manifest_fingerprint=computed,
                manifest_self_consistent=stated == computed,
                checkpoint_matches_stated_manifest=saved == stated if saved is not None else None,
                checkpoint_matches_recomputed_manifest=saved == computed if saved is not None else None,
                candidate_manifest_fields=candidates,
                unobserved_manifest_fields=sorted(payload.keys() - observed.keys()),
                conflicting_checkpoint_fields=conflicting, substituted_fields=sorted(substitutions),
                fingerprint_with_checkpoint_fields=reconstructed, diagnosis=diagnosis)


def compare_metadata(checkpoint, manifest):
    meta = checkpoint.get("meta") or {}
    settings = checkpoint.get("settings", meta.get("settings"))
    saved_fingerprint = checkpoint.get("cache_fingerprint", meta.get("cache_fingerprint"))
    payload = {key: value for key, value in manifest.items() if key != "fingerprint"}
    aliases = episode_aliases(payload)
    config = checkpoint.get("config") or {}
    sources = {"": checkpoint, "meta.": meta, "settings.": checkpoint.get("settings") or {},
               "meta.settings.": meta.get("settings") or {},
               "config.": {key: config[key] for key in ("image_size",) if key in config}}

    observed, comparisons, alias_differences = {}, {}, set()
    for prefix, source in sources.items():
        for field in sorted(source.keys() & (payload.keys() | aliases.keys())):
            saved = json_value(source[field])
            if field in payload:
                current = payload[field]
                observed.setdefault(field, {})[sorted_json(saved)] = saved
                comparison = compare(saved, current, norm=field == "norm")
                target = field
            else:
                target, current = aliases[field]
                comparison = compare_ids(saved, current)
                if field in VAL_IDS and not comparison["equal"]:
                    alias_differences.add(target)
            comparisons[prefix + field] = dict(manifest_field=target, **comparison)

    return dict(cache_fingerprint=saved_fingerprint, step=json_value(checkpoint.get("step")),
                settings=json_value(settings), meta_keys=sorted(meta), checkpoint_keys=sorted(checkpoint),
                fields=comparisons,
                fingerprint=fingerprint_report(payload, manifest.get("fingerprint"), saved_fingerprint,
                                               observed, alias_differences))


def inspect_on_cpu():
    start = time.perf_counter()
    import torch

    checkpoint = torch.load(REMOTE_V1, map_location="cpu", weights_only=True)
    manifest = json.loads(Path(REMOTE_MANIFEST).read_text())
    return compare_metadata(checkpoint, manifest), time.perf_counter() - start


def main(argv=None):
    from core.common import atomic_write
    from infra.modal_app import RolloutConfig, modal
    from infra.spend import MARGIN, reserve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", required=True, type=Path, help="v1 checkpoint file")
    parser.add_argument("--demo-cache", type=Path, help="directory containing manifest.json (defaults to $DEMOS)",
                        default=Path(os.environ.get("DEMOS") or os.environ.get("MICROVLA_DEMO_CACHE") or DEFAULT_CACHE))
    parser.add_argument("--out", required=True, type=Path, help="JSON report outside runs/stage1")
    parser.add_argument("--spend-cap", required=True, type=float, help="cumulative Modal compute cap in USD")
    args = parser.parse_args(argv)
    from core.stage2_layout import check_destination

    check_destination(args.out)
    v1 = args.v1.expanduser().resolve()
    manifest = (args.demo_cache.expanduser() / "manifest.json").resolve()
    out = args.out.expanduser().resolve()
    for stage_runs in (Path("runs/stage1"), ROOT / "runs/stage1"):
        if out.is_relative_to(stage_runs.resolve()):
            parser.error("--out must be outside runs/stage1")
    if out in (v1, manifest) or out.is_dir():
        parser.error("--out must be a separate report file")
    for source in (v1, manifest):
        if not source.is_file():
            parser.error(f"Input file does not exist: {source}")

    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.15.0+cpu", "numpy==2.2.6", index_url="https://download.pytorch.org/whl/cpu",
                          extra_index_url="https://pypi.org/simple")
             .add_local_python_source("infra.modal_cache_check")
             .add_local_file(v1, REMOTE_V1)
             .add_local_file(manifest, REMOTE_MANIFEST))
    app = modal.App(APP_NAME)
    worker = app.function(image=image, cpu=(CPU, CPU), memory=(MEMORY, MEMORY), timeout=TIMEOUT,
                          max_containers=1, retries=0, serialized=True, include_source=False)(inspect_on_cpu)
    rate = RolloutConfig(cpu=CPU, memory=MEMORY).hourly_cost / 3600
    with reserve(args.spend_cap, TIMEOUT * rate * MARGIN, app_name=APP_NAME) as receipt:
        with modal.enable_output(), receipt.run(app):
            report, seconds = worker.remote()
        with atomic_write(out, "w") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        hashes = report["fingerprint"]
        differing = [name for name, value in report["fields"].items() if not value["equal"]]
        receipt.succeeded(seconds * rate)
    print(f"v1 step {report['step']} fingerprint {report['cache_fingerprint']}")
    print(f"Manifest fingerprint {hashes['manifest_fingerprint']} "
          f"(recomputed {hashes['recomputed_manifest_fingerprint']})")
    print(f"{len(differing)} of {len(report['fields'])} metadata comparisons differ"
          + (f" ({', '.join(differing)})" if differing else ""))
    print(hashes["diagnosis"])
    print(f"Candidate manifest fields: {', '.join(hashes['candidate_manifest_fields']) or 'none identified'}")
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
