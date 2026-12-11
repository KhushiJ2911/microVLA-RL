"""Run pytest against the current working tree on an ephemeral Modal CPU worker."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tomllib
from xml.etree import ElementTree

from core.common import atomic_write, microvla_root
from core.stage_test_evidence import REQUIRED_TESTS, passed_preflight, source_tree_hash
from infra.modal_app import RolloutConfig, image_for, modal
from infra.spend import MARGIN, assert_no_failure, record_failure, reserve, stage_app_name, stage_step


REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/opt/microvla-rl"
TIMEOUT = 30 * 60
CONFIG = RolloutConfig(cpu=4, memory=8192)


def image_for_tests():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    pytest_pin = next(spec for spec in project["dependency-groups"]["dev"] if spec.startswith("pytest=="))
    # The subprocess imports the SDK from site-packages with its own PYTHONPATH.
    modal_pin = next(spec for spec in project["project"]["dependencies"] if spec.startswith("modal=="))
    image = (image_for(microvla_root(), None, CONFIG, extra_packages=(pytest_pin, modal_pin))
             .add_local_python_source("core.stage_test_evidence"))
    image = image.add_local_dir(
        REPO_ROOT, REMOTE_ROOT,
        # The runner's exclusion events cite live receipts under runs/, which is omitted here.
        ignore=[".git", ".agents", ".aws", ".codex", ".env", ".env.*", ".venv", "runs", "wandb",
                "experiments/05_comparison/stage1/exclusions.*",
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


def run_pytest(pytest_args, root=REMOTE_ROOT):
    start = time.perf_counter()
    source_before = source_tree_hash(root)
    env = dict(os.environ, PYTHONPATH=str(root), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    required = {test: [] for test in REQUIRED_TESTS}
    with TemporaryDirectory(prefix="modal-pytest-") as directory:
        report = Path(directory) / "results.xml"
        result = subprocess.run([sys.executable, "-u", "-m", "pytest", *pytest_args,
                                 f"--junitxml={report}", "-o", "junit_family=xunit1"],
                                cwd=root, env=env, check=False)
        try:
            suite = ElementTree.parse(report)
            skips = dict(Counter(node.get("message", "unspecified")
                                 for node in suite.iter("skipped") if node.get("type") != "pytest.xfail"))
            for case in suite.iter("testcase"):
                nodeid = f"{case.get('file')}::{case.get('name')}"
                if nodeid in required:
                    outcome = next((status for tag, status in (("error", "ERROR"), ("failure", "FAILED"),
                                                               ("skipped", "SKIPPED"))
                                    if case.find(tag) is not None), "PASSED")
                    required[nodeid].append(outcome)
        except (OSError, ElementTree.ParseError):
            skips = None
    exit_code = result.returncode if result.returncode >= 0 else 128 - result.returncode
    source_after = source_tree_hash(root)
    outcomes = {test: statuses[0] if len(statuses) == 1 else "AMBIGUOUS" if statuses else "MISSING"
                for test, statuses in required.items()}
    evidence = dict(exit_code=exit_code, source_tree_sha256=source_before if source_before == source_after else None,
                    required_tests=outcomes)
    return evidence, time.perf_counter() - start, skips


@stage_step()
def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--spend-cap", type=float, required=True, help="cumulative Modal compute cap in USD")
    parser.add_argument("--stage1-report", type=Path, help="require Stage 1 passes and write preflight evidence")
    args, pytest_args = parser.parse_known_args(argv)
    with stage_step("tests", enabled=args.stage1_report is not None):
        return _submit_tests(args, pytest_args)


def _submit_tests(args, pytest_args):
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    pytest_args = pytest_args or ["-q"]
    expected_source = None
    if args.stage1_report is not None:
        expected_source = source_tree_hash(REPO_ROOT)
        pytest_args.extend(("-o", "xfail_strict=true"))

    app = modal.App(stage_app_name("microvla-tests"))
    image, env = image_for_tests()
    worker = app.function(name="run_pytest", image=image, env=env, cpu=CONFIG.cpu, memory=CONFIG.memory,
                          timeout=TIMEOUT, max_containers=1, single_use_containers=True, retries=0,
                          serialized=True, include_source=False)(run_pytest)
    rate = CONFIG.hourly_cost / 3600
    failure = None
    with reserve(args.spend_cap, TIMEOUT * rate * MARGIN, app_name=app.name) as receipt:
        with modal.enable_output(), app.run(), stage_step():
            assert_no_failure()
            evidence, seconds, skips = worker.remote(pytest_args)
            exit_code = evidence["exit_code"]
            if args.stage1_report is not None and (
                    not passed_preflight(evidence, expected_source) or expected_source != source_tree_hash(REPO_ROOT)):
                failure = "All required Stage 1 preflight tests must pass on the current source tree."
                record_failure(failure, status=exit_code or 1)
        cost = seconds * rate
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
    return exit_code


if __name__ == "__main__":
    sys.exit(cli())
