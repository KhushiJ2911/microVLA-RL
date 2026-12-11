"""Identify the Stage 1 preflight tests and the project source they certify."""
from hashlib import file_digest, sha256
import json
from pathlib import Path

from core.common import MICROVLA_REFERENCE_SOURCES, microvla_root


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TESTS = (
    "tests/test_rollout.py::test_spatial_drawer_progress_uses_existing_named_bodies_and_collision_geoms",
    "tests/test_policies.py::test_tiny_matches_eval[libero_tiny/latest.pt]",
    "tests/test_modal_submission_guards.py::test_modal_sdk_imports_use_shared_loader",
)


def source_tree_manifest(root=ROOT):
    root = Path(root)
    sources = [root / "pyproject.toml", *root.glob("*.py"), *root.glob("scripts/*.sh")]
    for directory in ("core", "infra", "methods", "scripts", "tests", "experiments"):
        sources.extend((root / directory).rglob("*.py"))
    reference = microvla_root()
    entries = [(path.relative_to(root).as_posix(), path) for path in sources]
    entries.extend((f"microvla/{name}", reference / name) for name in MICROVLA_REFERENCE_SOURCES)
    manifest = {}
    for name, path in sorted(entries):
        with path.open("rb") as file:
            manifest[name] = file_digest(file, "sha256").hexdigest()
    return manifest


def source_tree_hash(root=ROOT, *, manifest=None):
    manifest = source_tree_manifest(root) if manifest is None else manifest
    digest = sha256()
    for name, checksum in sorted(manifest.items()):
        digest.update(name.encode() + b"\0")
        digest.update(bytes.fromhex(checksum))
    return digest.hexdigest()


def approved_source(state, expected):
    from core.stage2_protocol import read_sealed

    approved = read_sealed(state / "inputs.json")
    current = source_tree_manifest()
    if (approved["source_sha256"] != expected or approved["source_files"] != current
            or source_tree_hash(manifest=current) != expected):
        raise ValueError("Stage 2 source changed since preflight")
    return current


def stage2_fixture_passed(report, request):
    return (report.get("stage") == 2 and report.get("exit_code") == 0 and report.get("skip_count") == 0
            and report.get("memory_mib") == 12288
            and report.get("source_tree_sha256") == request["source_sha256"]
            and report.get("request_sha256") == request["sha256"])


def passed_preflight(result, source_sha256):
    return (isinstance(result, dict) and result.get("exit_code") == 0
            and result.get("source_tree_sha256") == source_sha256
            and result.get("required_tests") == dict.fromkeys(REQUIRED_TESTS, "PASSED"))


def certified(path, source_sha256):
    try:
        return passed_preflight(json.loads(path.read_bytes()), source_sha256)
    except (FileNotFoundError, ValueError):
        return False
