"""Write the Stage 1 planning report from a small Modal CPU worker."""
import argparse
import json
from pathlib import Path
from runpy import run_path
import time

from core.common import atomic_write
from core.stage_preflight import validate_power_report
from infra.modal_app import modal
from infra.spend import MARGIN, assert_no_failure, reserve, stage_app_name, stage_step


APP_NAME = stage_app_name("microvla-stage1-power")
TIMEOUT, CPU, MEMORY = 60, 1, 512
RATE_PER_SECOND = (.0473 * CPU + .008 * MEMORY / 1024) / 3600
app = modal.App(APP_NAME)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("scipy==1.18.1")
         .add_local_python_source("core.common", "core.stage_preflight", "infra.spend")
         .add_local_file(Path(__file__).resolve().parents[1] / "experiments/05_comparison/power.py",
                         "/opt/stage1-power.py"))


@app.function(image=image, timeout=TIMEOUT, cpu=CPU, memory=MEMORY)
def compute():
    start = time.perf_counter()
    result = run_path("/opt/stage1-power.py")["report"]()
    return result, time.perf_counter() - start


def write_report(out: str, spend_cap: float):
    from core.stage2_layout import check_destination

    check_destination(out)
    return _write_report(out, spend_cap)


@stage_step("power")
def _write_report(out, spend_cap):
    with reserve(spend_cap, TIMEOUT * RATE_PER_SECOND * MARGIN, app_name=APP_NAME) as receipt:
        with modal.enable_output(), receipt.run(app), stage_step():
            assert_no_failure()
            result, seconds = compute.remote()
        cost = seconds * RATE_PER_SECOND
        result = dict(result, modal_compute=dict(worker_seconds=seconds, estimated_usd=cost))
        validate_power_report(result, out)
        with atomic_write(Path(out), "w") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
        receipt.succeeded(cost)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spend-cap", type=float, required=True)
    with stage_step("power"):
        args = parser.parse_args(argv)
    write_report(args.out, args.spend_cap)


if __name__ == "__main__":
    main()
