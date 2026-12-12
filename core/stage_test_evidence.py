"""Identify the preflight tests and the project source they certify."""
import ast
from hashlib import file_digest, sha256
import json
from pathlib import Path

from core.common import MICROVLA_REFERENCE_SOURCES, RENDER_ENV, microvla_root


ROOT = Path(__file__).resolve().parents[1]
WORKER_PACKAGES = ("core", "infra", "methods", "scripts")
FIXTURE_ARGS = ("-q", "tests/test_stage2.py", "tests/test_dsrl.py", "tests/test_expo.py",
                "tests/test_ppo_dense_rewards.py", "tests/test_project_billing.py", "tests/test_spend.py")
REQUIRED_TESTS = (
    "tests/test_rollout.py::test_spatial_drawer_progress_uses_existing_named_bodies_and_collision_geoms",
    "tests/test_policies.py::test_tiny_matches_eval[libero_tiny/latest.pt]",
    "tests/test_modal_submission_guards.py::test_modal_sdk_imports_use_shared_loader",
)


def render_env_digest():
    return sha256(json.dumps(RENDER_ENV, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_tree_manifest(root=ROOT):
    root = Path(root)
    sources = [root / "pyproject.toml", *root.glob("*.py"), *root.glob("scripts/*.sh")]
    for directory in ("core", "infra", "methods", "scripts", "tests", "experiments"):
        sources.extend((root / directory).rglob("*.py"))
    reference = microvla_root()
    entries = [(path.relative_to(root).as_posix(), path) for path in sources]
    entries.extend((f"microvla/{name}", reference / name) for name in MICROVLA_REFERENCE_SOURCES)
    manifest = {"@stage2/render_env": render_env_digest()}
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


def stage2_worker_image(image):
    return image.add_local_python_source(*WORKER_PACKAGES)


def verify_worker_source(manifest):
    """Authenticate the mounted worker packages and upstream inputs before any model work."""
    if manifest.get("@stage2/render_env") != render_env_digest():
        raise ValueError("Stage 2 renderer pin differs from the source manifest")
    reference = microvla_root()
    mounted = {f"microvla/{name}": reference / name for name in MICROVLA_REFERENCE_SOURCES}
    for package in WORKER_PACKAGES:
        mounted.update((path.relative_to(ROOT).as_posix(), path) for path in (ROOT / package).rglob("*.py"))
    required = {name for name in manifest if name.startswith("microvla/")
                or name.endswith(".py") and name.split("/")[0] in WORKER_PACKAGES}
    if mounted.keys() != required:
        raise ValueError("Stage 2 mounted source inventory changed")
    for name, path in mounted.items():
        with path.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != manifest[name]:
                raise ValueError(f"Stage 2 worker source digest mismatch for {name}")
    return source_tree_hash(manifest=manifest)


def fixture_invocation():
    """Pin each pytest parameter case and unittest method in the approved modules."""
    from core import stage2_protocol as s
    from methods import progress

    cases = {
        "test_gae_success_failure_timeout": ("success", "failure", "timeout"),
        "test_zero_step_checks_the_real_method_initializer": s.FLOW_METHODS,
        "test_stage2_bounded_restarts_are_scoped_to_submission_and_run": (
            "collection", "evaluation", "fit", "recap-dense"),
        "test_stage2_interruption_during_source_verification_consumes_entry": (
            "collection", "evaluation", "fit", "recap-dense"),
        "test_fit_restarts_fresh_and_only_returning_journal_is_admitted": (False, True),
        "test_runner_host_fit_reconciliation": ("lost-2", "gate-1", "worker-1", "exhaust-3",
                                                "journal-1", "pending-1", "teardown-1", "mismatch-1"),
        "test_host_wave_retries_only_unreturned_submissions": ("collect", "evaluate"),
        "test_collection_restart_retains_reservation_and_overruns": (False, True),
        "test_evaluation_smoke_admission_and_final_refusals": (False, True),
        "test_real_zero_step_production_reload_and_task_keys": s.EULER_METHODS,
        "test_run_updates_accept_journal_and_reject": s.EULER_METHODS,
        "test_ppo_dense_ema_euler_with_strict_scoring_only": (False, True),
        "test_pbrs_telescopes_from_each_decision": tuple(f"{n}-{success}" for n in (1, 4, 44)
                                                       for success in (True, False)),
        "test_every_decision_needs_geometry": tuple(progress.FIELDS),
        "test_stage1_checks_failure_before_entering_paid_context": (False, True),
        "test_billing_without_verifiable_compute_refuses": ("volumes", "total", "partial"),
        "test_billing_requires_a_valid_project_app_id": ("missing", "invalid"),
        "test_invalid_started_id_refuses_before_work_and_keeps_hold": ("missing", "invalid"),
        "test_measured_cost_above_estimate_is_audited_as_increased": (0, 3),
        "test_exited_pid_holds_estimate_until_app_is_absent": ("missing", "running", "stopping", "active", "absent"),
        "test_malformed_listed_id_keeps_dead_pid_reservation": (
            "identity0", "identity1", "identity2", "identity3", "identity4"),
        "test_dead_pid_settles_in_full_from_observed_stop": ("app-id", "name"),
        "test_billing_unavailable_refuses": ("timeout", "invalid"),
        "test_rollouts_block_wave_when_stop_marker_appears_during_setup": (False, True),
    }
    required = []
    for path in FIXTURE_ARGS[1:]:
        for node in ast.parse((ROOT / path).read_bytes()).body:
            if isinstance(node, ast.ClassDef) and any(isinstance(base, ast.Name) and base.id == "TestCase"
                                                       for base in node.bases):
                required.extend(f"{path}::{node.name}::{method.name}" for method in node.body
                                if isinstance(method, ast.FunctionDef) and method.name.startswith("test_"))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                name = f"{path}::{node.name}"
                if node.name in cases:
                    required.extend(f"{name}[{case}]" for case in cases[node.name])
                else:
                    required.append(name)
    return dict(pytest_args=list(FIXTURE_ARGS), required_tests=sorted(required))


def stage2_fixture_passed(report, request):
    invocation = fixture_invocation()
    return (report.get("stage") == 2 and report.get("exit_code") == 0 and report.get("skip_count") == 0
            and request.get("kind") == "fixtures" and request.get("parameters") == invocation
            and report.get("pytest_args") == invocation["pytest_args"]
            and report.get("executed_tests") == invocation["required_tests"]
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
