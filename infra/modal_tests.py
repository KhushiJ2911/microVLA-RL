"""Run pytest against the current working tree on an ephemeral Modal CPU worker."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tomllib
from xml.etree import ElementTree

from core.common import atomic_write, installed_numpy_limit, microvla_root
from core.stage_test_evidence import FIXTURE_ARGS, REQUIRED_TESTS, passed_preflight, source_tree_hash
from infra.modal_app import RENDER_ENV, STAGE2_CPU_ENV, RolloutConfig, image_for, modal
from infra.spend import MARGIN, assert_no_failure, record_failure, reserve, stage_app_name, stage_step


REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/opt/microvla-rl"
TIMEOUT = 60 * 60
CONFIG = RolloutConfig(cpu=4, memory=8192)


def image_for_tests(source_files=None):
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    pytest_pin = next(spec for spec in project["dependency-groups"]["dev"] if spec.startswith("pytest=="))
    # The subprocess imports the SDK from site-packages with its own PYTHONPATH.
    modal_pin = next(spec for spec in project["project"]["dependencies"] if spec.startswith("modal=="))
    image = image_for(microvla_root(), None, CONFIG, extra_packages=(pytest_pin, modal_pin), source_files=source_files)
    if source_files is None:
        image = image.add_local_python_source("core.stage_test_evidence")
    image = image.add_local_dir(
        REPO_ROOT, REMOTE_ROOT,
        # The runner's exclusion events cite live receipts under runs/, which is omitted here.
        ignore=[".git", ".agents", ".aws", ".codex", ".env", ".env.*", ".venv", "runs", "wandb",
                "experiments/05_comparison/stage1/exclusions.*",
                "experiments/05_comparison/stage2",
                "**/__pycache__", "**/.pytest_cache"],
    )
    env = {}
    for name, target in (("MICROVLA_V1", "/opt/test-data/v1.pt"),
                         ("MICROVLA_DEMO_CACHE", "/opt/test-data/demo-cache")):
        if not (value := os.environ.get(name)):
            continue
        source = Path(value).expanduser().resolve()
        if source.is_file():
            image = image.add_local_file(source, target)
        elif name == "MICROVLA_DEMO_CACHE" and source.is_dir():
            image = image.add_local_dir(source, target)
        else:
            continue
        env[name] = target
    return image, env


def pytest_sessionstart():
    """Verify dispatch in the Stage 2 pytest interpreter before collection."""
    from infra.modal_app import stage2_cpu_runtime

    path = Path(os.environ.pop("MICROVLA_STAGE2_PYTEST_RUNTIME"))
    path.write_text(json.dumps(stage2_cpu_runtime()))


def run_pytest(pytest_args, root=REMOTE_ROOT):
    start = time.perf_counter()
    source_before = source_tree_hash(root)
    env = dict(os.environ, PYTHONPATH=str(root), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    fixtures = tuple(pytest_args) == FIXTURE_ARGS
    executed = []
    required = {test: [] for test in REQUIRED_TESTS}
    with TemporaryDirectory(prefix="modal-pytest-") as directory:
        report = Path(directory) / "results.xml"
        if fixtures:
            runtime = Path(directory) / "cpu-inference.json"
            env.update(STAGE2_CPU_ENV | RENDER_ENV)
            env["NPY_DISABLE_CPU_FEATURES"] = installed_numpy_limit()
            env.pop("PYTEST_ADDOPTS", None)
            env["PYTEST_PLUGINS"] = "infra.modal_tests"
            env["MICROVLA_STAGE2_PYTEST_RUNTIME"] = str(runtime)
        result = subprocess.run([sys.executable, "-u", "-m", "pytest", *pytest_args,
                                 f"--junitxml={report}", "-o", "junit_family=xunit1"],
                                cwd=root, env=env, check=False)
        if fixtures:
            cpu_inference = json.loads(runtime.read_bytes())
        try:
            suite = ElementTree.parse(report)
            skips = dict(Counter(node.get("message", "unspecified")
                                 for node in suite.iter("skipped") if node.get("type") != "pytest.xfail"))
            for case in suite.iter("testcase"):
                path = case.get("file", "")
                # JUnit stores unittest class names separately from method names.
                _, _, cls = case.get("classname", "").partition(Path(path).stem + ".")
                nodeid = "::".join(part for part in (path, cls, case.get("name")) if part)
                outcome = next((status for tag, status in (("error", "ERROR"), ("failure", "FAILED"),
                                                           ("skipped", "SKIPPED"))
                                if case.find(tag) is not None), "PASSED")
                if outcome == "PASSED":
                    executed.append(nodeid)
                if nodeid in required:
                    required[nodeid].append(outcome)
        except (OSError, ElementTree.ParseError):
            skips = None
    exit_code = result.returncode if result.returncode >= 0 else 128 - result.returncode
    source_after = source_tree_hash(root)
    outcomes = {test: statuses[0] if len(statuses) == 1 else "AMBIGUOUS" if statuses else "MISSING"
                for test, statuses in required.items()}
    evidence = dict(exit_code=exit_code, source_tree_sha256=source_before if source_before == source_after else None,
                    required_tests=outcomes)
    if fixtures:
        evidence.update(pytest_args=pytest_args, executed_tests=sorted(executed), cpu_inference=cpu_inference)
    return evidence, time.perf_counter() - start, skips


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--spend-cap", type=float, required=True, help="cumulative Modal compute cap in USD")
    parser.add_argument("--stage1-report", type=Path, help="require Stage 1 passes and write preflight evidence")
    parser.add_argument("--stage2-report", type=Path, help="write isolated Stage 2 fixture evidence")
    argv = sys.argv[1:] if argv is None else argv
    reporting = any(arg.partition("=")[0] in ("--stage1-report", "--stage2-report") for arg in argv)
    with stage_step("tests" if reporting else None):
        args, pytest_args = parser.parse_known_args(argv)
    from core.stage2_layout import check_destination

    if args.stage1_report is not None:
        check_destination(args.stage1_report)
        if args.stage2_report is not None:
            with stage_step("tests"):
                parser.error("Select only one stage report")
    if args.stage2_report is not None:
        check_destination(args.stage2_report, stage2=True)
    with stage_step("tests" if args.stage1_report is not None or args.stage2_report is not None else None):
        if args.stage2_report is not None:
            from core.stage2_layout import STATE
            from core.stage2_protocol import read_sealed
            from core.stage_test_evidence import approved_source, fixture_invocation

            step = Path(os.environ["MICROVLA_STAGE2_STATE"])
            args.stage2_request = read_sealed(step / "request.json")
            if (pytest_args or step != STATE / "steps/fixtures" or args.stage2_request["kind"] != "fixtures"
                    or args.stage2_request["parameters"] != fixture_invocation()
                    or args.stage2_report != Path(args.stage2_request["out"]) / "pytest.json"):
                parser.error("Stage 2 fixtures require the runner's approved request")
            pytest_args = args.stage2_request["parameters"]["pytest_args"]
            args.source_files = approved_source(STATE, args.stage2_request["source_sha256"])
            if adopt_stage2_fixture(args.stage2_report, args.stage2_request):
                return 0
        return _submit_tests(args, pytest_args)


def adopt_stage2_fixture(path, request):
    from core import protocols
    from core.stage2_protocol import read_sealed
    from core.stage_test_evidence import stage2_fixture_passed

    if path.exists():
        if not stage2_fixture_passed(read_sealed(path), request):
            raise ValueError("Stage 2 canonical fixture report is invalid")
        return True
    for attempt in sorted((path.parent / "attempts").glob("*.json")):
        report = read_sealed(attempt)
        if stage2_fixture_passed(report, request):
            protocols.write_manifest(path, report)
            return True
    return False


def _submit_tests(args, pytest_args):
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    pytest_args = pytest_args or ["-q"]
    expected_source = None
    if args.stage1_report is not None:
        expected_source = source_tree_hash(REPO_ROOT)
        pytest_args.extend(("-o", "xfail_strict=true"))

    app = modal.App(stage_app_name("microvla-tests"))
    image, env = image_for_tests(getattr(args, "source_files", None))
    config = replace(CONFIG, memory=12288) if args.stage2_report is not None else CONFIG
    worker = app.function(name="run_pytest", image=image, env=env, cpu=config.cpu, memory=config.memory,
                          timeout=TIMEOUT, max_containers=1, single_use_containers=True, retries=0,
                          serialized=True, include_source=False)(run_pytest)
    rate = config.hourly_cost / 3600
    failure = None
    with reserve(args.spend_cap, TIMEOUT * rate * MARGIN, app_name=app.name) as receipt:
        with modal.enable_output(), receipt.run(app), stage_step():
            assert_no_failure()
            evidence, seconds, skips = worker.remote(pytest_args)
            exit_code = evidence["exit_code"]
            if args.stage1_report is not None and (
                    not passed_preflight(evidence, expected_source) or expected_source != source_tree_hash(REPO_ROOT)):
                failure = "All required Stage 1 preflight tests must pass on the current source tree."
                record_failure(failure, status=exit_code or 1)
        cost = seconds * rate
        # A completed suite can report failing tests (1). Interrupts (2),
        # signals (128 + signum) and runner errors do not confirm completion.
        if type(exit_code) is int and exit_code in (0, 1):
            receipt.succeeded(cost)
        else:
            receipt(cost)
    skip_count = sum(skips.values()) if skips is not None else "unavailable"
    print(f"Modal tests: exit code {exit_code}, {skip_count} skipped, {seconds:.1f} worker seconds, "
          f"estimated compute ${cost:.4f}", flush=True)
    for reason, count in sorted((skips or {}).items()):
        print(f"  {count} skipped: {reason}", flush=True)
    if args.stage1_report is not None:
        with atomic_write(args.stage1_report, "w") as file:
            json.dump(evidence, file, indent=2)
            file.write("\n")
        for test, status in evidence["required_tests"].items():
            print(f"  {status} {test}", flush=True)
        if failure is not None:
            print(failure, file=sys.stderr)
            return exit_code or 1
    if args.stage2_report is not None:
        from core import protocols
        from core.stage_test_evidence import stage2_fixture_passed
        from uuid import uuid4

        report = protocols.seal_manifest(
            stage=2, exit_code=exit_code, skip_count=skip_count, worker_seconds=seconds,
            cpu_inference=evidence["cpu_inference"],
            memory_mib=config.memory, pytest_args=evidence["pytest_args"], executed_tests=evidence["executed_tests"],
            request_sha256=args.stage2_request["sha256"], source_tree_sha256=evidence["source_tree_sha256"])
        protocols.write_manifest(args.stage2_report.parent / "attempts" / f"{uuid4().hex}.json", report)
        if stage2_fixture_passed(report, args.stage2_request):
            protocols.write_manifest(args.stage2_report, report)
            return 0
        return exit_code or 1
    return exit_code


if __name__ == "__main__":
    sys.exit(cli())
