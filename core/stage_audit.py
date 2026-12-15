"""Freeze the Stage 1 video sample and publish clips recorded by the final run."""
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random

from core.common import sync_directory
from core.protocols import STAGE_METHODS, manifest_bytes, seal_manifest, write_manifest
from core.rollout import atomic_bytes
from core.stage_evidence import is_digest


MAX_PER_METHOD = 10
DEFAULT_SEED = 0
SELECTION_PATH = Path("audit-videos/selection.json")


def check_recordings(out, rows, audit_starts):
    recorded = 0
    for row in rows:
        if (row["task_id"], row["start"]) in audit_starts:
            path = Path(row.get("video") or "")
            digest = row.get("video_sha256")
            if path.parent != Path("videos") or path.suffix != ".mp4" or not is_digest(digest):
                raise ValueError(f"Missing in-run audit recording for {row['arm']} at start {row['start']}")
            source = out / "commits" / path
            if not _has_clip(source, digest):
                raise ValueError(f"Missing or damaged in-run audit clip: {source}")
            recorded += 1
        elif row.get("video") or row.get("video_sha256"):
            raise ValueError(f"Unexpected audit recording for {row['arm']} at start {row['start']}")
    return recorded


def select_audit_episodes(rows, audit_starts, count, seed, *, methods=None):
    """Draw from the final result rows without reading the recorded clips."""
    if type(count) is not int or not 1 <= count <= MAX_PER_METHOD or type(seed) is not int:
        raise ValueError(f"Audit selection requires 1–{MAX_PER_METHOD} clips per method and an integer seed")
    tuned = sorted({row["method"] for row in rows if row["method"].endswith("-tuned")})
    by_method = {method: [] for method in ((*STAGE_METHODS, *tuned) if methods is None else methods)}
    for row in rows:
        if (row["method"] in by_method and row["success"] and not row["voided"]
                and (row["task_id"], row["start"]) in audit_starts):
            by_method[row["method"]].append(row)
    rng = random.Random(seed)
    return [row for episodes in by_method.values()
            for row in rng.sample(sorted(episodes, key=lambda row: (row["arm"], row["task_id"], row["start"])),
                                  min(count, len(episodes)))]


def selection_manifest(rows, audit_starts, run_id, results_sha256, count, seed, *, methods=None):
    selected = select_audit_episodes(rows, audit_starts, count, seed, methods=methods)
    episodes = [dict(method=row["method"], arm=row["arm"], seed=int(row["arm"].split(":")[1]),
                     task_id=row["task_id"], start=row["start"], recorded_video=row["video"],
                     video=f"episode-{i:04d}.mp4", video_sha256=row["video_sha256"])
                for i, row in enumerate(selected, 1)]
    if methods is not None:
        from core.stage2_protocol import display_arm

        for entry in episodes:
            entry.update(display_label=display_arm(entry["method"]), arm_label=display_arm(entry["arm"]))
    return seal_manifest(run_id=run_id, results_sha256=results_sha256, seed=seed,
                         requested_per_method=count, episodes=episodes)


def _has_clip(path, digest):
    try:
        if path.is_file():
            with path.open("rb") as clip:
                return file_digest(clip, "sha256").hexdigest() == digest
    except OSError:
        return False
    return False


def publish_audit_videos(out, rows, audit_starts, run_id, results_sha256, count, seed, *, methods=None):
    """The final evaluator holds the commits lock through selection and publication."""
    path = out / SELECTION_PATH
    if path.exists():
        previous = json.loads(path.read_bytes())
        if (previous.get("run_id"), previous.get("requested_per_method"), previous.get("seed")) != (run_id, count, seed):
            raise ValueError(f"Audit selection is already frozen with different parameters: {path}")
    elif any(path.parent.glob("episode-*.mp4")):
        raise ValueError(f"Published audit clips already exist without their frozen selection: {path}")
    manifest = selection_manifest(rows, audit_starts, run_id, results_sha256, count, seed, methods=methods)
    write_manifest(path, manifest)
    sync_directory(path.parent)
    sync_directory(out)
    for entry in manifest["episodes"]:
        target = path.parent / entry["video"]
        digest = entry["video_sha256"]
        if _has_clip(target, digest):
            continue
        source = out / "commits" / entry["recorded_video"]
        if not source.is_file() or sha256(data := source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or damaged in-run audit clip: {source}")
        atomic_bytes(target, data)
    return path


def audit_report(out, rows, audit_starts, run_id, results_sha256, count, seed, *, methods=None):
    recorded = check_recordings(out, rows, audit_starts)
    path = out / SELECTION_PATH
    data = path.read_bytes()
    manifest = json.loads(data)
    expected = selection_manifest(rows, audit_starts, run_id, results_sha256, count, seed, methods=methods)
    if data != manifest_bytes(expected):
        raise ValueError(f"Audit selection disagrees with the final results: {path}")
    episodes = manifest["episodes"]
    if any(not _has_clip(path.parent / entry["video"], entry["video_sha256"]) for entry in episodes):
        raise ValueError(f"Missing or damaged published audit clips: {path.parent}")
    counts = Counter(entry["method"] for entry in episodes)
    labels = {}
    if methods is None:
        methods = (*STAGE_METHODS, *sorted({row["method"] for row in rows if row["method"].endswith("-tuned")}))
    else:
        from core.stage2_protocol import display_arm

        labels["method_labels"] = {method: display_arm(method) for method in methods}
    return dict(selection=str(SELECTION_PATH), selection_sha256=manifest["sha256"], starts=len(audit_starts),
                recorded_episodes=recorded, selected_per_method={method: counts[method] for method in methods}, **labels)
