"""Validate Stage 1 power and demo-progress reports before accepting them."""
from math import isfinite
from pathlib import Path


HF_DATASET = "yifengzhu-hf/LIBERO-datasets"
HF_REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
DEMO_MANIFEST = Path(__file__).resolve().parents[1] / "experiments/05_comparison/libero_spatial_hdf5.sha256.txt"


def demo_manifest(path):
    files = {}
    for line in path.read_text().splitlines():
        name, size, digest = line.split()
        files[name] = dict(size=int(size), sha256=digest)
    return files


def validate_power_report(report, path):
    rows = report.get("power", [])
    scenarios = {(row["sd_pp"], row["shared_fraction"], row["family"], row["alpha"]) for row in rows}
    if not ((report.get("seeds"), report.get("df"), report.get("starts")) == (7, 6, 400)
            and len(rows) == 24 and scenarios == {
                (sd, shared, family, alpha) for sd in (2, 3, 4, 5) for shared in (0., .5, 1.)
                for family, alpha in (("main", .010), ("D", .025))}
            and all(isfinite(row[key]) for row in rows for key in ("null_rejection", "power_at_4pp", "mde_80_pp"))
            and [row["tuned_recipes"] for row in report.get("cost", [])] == [0, 1, 2]):
        raise ValueError(f"Invalid Stage 1 power report at {path}")


def validate_progress_report(report, path, *, progress_sha256, per_task=2, manifest=DEMO_MANIFEST):
    dataset = report.get("dataset") if isinstance(report, dict) else None
    expected_files = demo_manifest(manifest)
    if not (isinstance(dataset, dict) and dataset.get("repo_id") == HF_DATASET
            and dataset.get("revision") == HF_REVISION and len(expected_files) == 10
            and dataset.get("files") == expected_files):
        raise ValueError(f"Invalid Stage 1 demo dataset provenance at {path}")

    demos = report.get("demos", [])
    if not (report.get("progress_sha256") == progress_sha256
            and sorted(row["task"] for row in demos) == [task for task in range(10) for _ in range(per_task)]
            and all(row["phi"] and all(isfinite(value) for value in row["phi"]) for row in demos)):
        raise ValueError(f"Invalid Stage 1 demo-progress report at {path}")
