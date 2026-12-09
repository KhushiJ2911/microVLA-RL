"""Run pytest against the current working tree on an ephemeral Modal CPU worker."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tomllib
from xml.etree import ElementTree

from core.common import microvla_root
from infra.modal_app import RolloutConfig, image_for, modal
from infra.spend import MARGIN, reserve


REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/opt/microvla-rl"
TIMEOUT = 30 * 60
CONFIG = RolloutConfig(cpu=4, memory=8192)


def image_for_tests():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    pytest_pin = next(spec for spec in project["dependency-groups"]["dev"] if spec.startswith("pytest=="))
    # The subprocess imports the SDK from site-packages with its own PYTHONPATH.
    modal_pin = next(spec for spec in project["project"]["dependencies"] if spec.startswith("modal=="))
    image = image_for(microvla_root(), None, CONFIG, extra_packages=(pytest_pin, modal_pin))
    image = image.add_local_dir(
        REPO_ROOT, REMOTE_ROOT,
        ignore=[".git", ".agents", ".aws", ".codex", ".env", ".env.*", ".venv", "runs", "wandb",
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


def run_pytest(pytest_args):
    start = time.perf_counter()
    env = dict(os.environ, PYTHONPATH=REMOTE_ROOT, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    with TemporaryDirectory(prefix="modal-pytest-") as directory:
        report = Path(directory) / "results.xml"
        result = subprocess.run([sys.executable, "-u", "-m", "pytest", f"--junitxml={report}", *pytest_args],
                                cwd=REMOTE_ROOT, env=env, check=False)
        try:
            skips = dict(Counter(node.get("message", "unspecified")
                                 for node in ElementTree.parse(report).iter("skipped")
                                 if node.get("type") != "pytest.xfail"))
        except (OSError, ElementTree.ParseError):
            skips = None
    exit_code = result.returncode if result.returncode >= 0 else 128 - result.returncode
    return exit_code, time.perf_counter() - start, skips


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--spend-cap", type=float, required=True, help="cumulative Modal compute cap in USD")
    args, pytest_args = parser.parse_known_args(argv)
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]

    app = modal.App("microvla-tests")
    image, env = image_for_tests()
    worker = app.function(name="run_pytest", image=image, env=env, cpu=CONFIG.cpu, memory=CONFIG.memory,
                          timeout=TIMEOUT, max_containers=1, single_use_containers=True, retries=0,
                          serialized=True, include_source=False)(run_pytest)
    rate = CONFIG.hourly_cost / 3600
    with reserve(args.spend_cap, TIMEOUT * rate * MARGIN, app_name=app.name) as receipt:
        with modal.enable_output(), app.run():
            exit_code, seconds, skips = worker.remote(pytest_args or ["-q"])
        cost = seconds * rate
        receipt(cost)
    skip_count = sum(skips.values()) if skips is not None else "unavailable"
    print(f"Modal tests: exit code {exit_code}, {skip_count} skipped, {seconds:.1f} worker seconds, "
          f"estimated compute ${cost:.4f}", flush=True)
    for reason, count in sorted((skips or {}).items()):
        print(f"  {count} skipped: {reason}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(cli())
