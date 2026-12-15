"""Submit the Stage 2 power and cost table to one small CPU worker."""
from math import isfinite
from pathlib import Path

from infra.modal_app import RENDER_ENV, STAGE2_CPU_ENV, modal
from infra.spend import MARGIN, assert_no_failure, reserve, stage_app_name


TIMEOUT = 120
RATE = (.0473 + .008 / 2) / 3600
POWER_SOURCE = Path(__file__).resolve().parents[1] / "experiments/05_comparison/stage2_power.py"


def validate(report):
    from core import protocols as p
    from core.stage2_protocol import FINAL_ARMS, FINAL_PER_TASK

    rows = report["power"]
    expected = {(n, q, tau, shared) for n in (400, 800, 1600) for q in (.10, .20, .30)
                for tau in (0, 1, 2, 3.8, 5) for shared in (0., .5, 1.)}
    if ((report["seeds"], report["df"], report["alpha"]) != (5, 4, .05 / 6)
            or report["final_starts"] != FINAL_PER_TASK * len(p.TASKS) or report["final_arms"] != len(FINAL_ARMS)
            or report["final_mde"] != [row for row in rows if row["n"] == report["final_starts"] and row["q"] == .20
                                       and row["shared_fraction"] == 0. and row["tau_pp"] in (1, 2)]
            or len(rows) != len(expected)
            or {(row["n"], row["q"], row["tau_pp"], row["shared_fraction"]) for row in rows} != expected
            or any(not 0 <= row[key] <= 1 for row in rows for key in ("null_rejection", "power_at_4pp"))
            or any(not isfinite(row["mde_80_pp"]) or row["mde_80_pp"] < 0 for row in rows)
            or len(report["cost"]) != 6
            or any(row["final_episodes"] != len(FINAL_ARMS) * row["starts"]
                   or not 0 < row.get("shared_flow_round1_usd", 0) == row.get("shared_euler_round1_usd")
                   for row in report["cost"])):
        raise ValueError("Invalid Stage 2 power report")


def write_report(out, cap):
    from core import protocols as p

    def compute():
        from core.common import pin_stage2_numpy, verified_stage2_cpu_env
        from runpy import run_path
        import time

        import os

        # Modal sets thread variables from the container's CPU request at runtime;
        # pin the Stage 2 values before NumPy/SciPy load, as every other worker does.
        os.environ.update(STAGE2_CPU_ENV)
        pin_stage2_numpy()
        start = time.perf_counter()
        env = verified_stage2_cpu_env(STAGE2_CPU_ENV)
        report = run_path("/opt/stage2_power.py")["report"]()
        report["cpu_inference"] = dict(env=env)
        return report, time.perf_counter() - start

    app = modal.App(stage_app_name("microvla-stage2-power"))
    image = (modal.Image.debian_slim(python_version="3.12").pip_install("scipy==1.18.1", "numpy==2.2.6")
             .env(STAGE2_CPU_ENV)
             .add_local_python_source("core.common")
             .add_local_file(POWER_SOURCE, "/opt/stage2_power.py"))
    worker = app.function(image=image, env=RENDER_ENV, timeout=TIMEOUT, cpu=1, memory=512, retries=0,
                          serialized=True, include_source=False)(compute)
    with reserve(cap, TIMEOUT * RATE * MARGIN, app_name=app.name) as receipt:
        with modal.enable_output(), receipt.run(app):
            assert_no_failure()
            report, seconds = worker.remote()
        validate(report)
        p.write_manifest(Path(out), p.seal_manifest(**report, modal_compute=dict(worker_seconds=seconds,
                                                                                estimated_usd=seconds * RATE)))
        receipt.succeeded(seconds * RATE)
