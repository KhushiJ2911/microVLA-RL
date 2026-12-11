"""Canonical Stage 1 runner output names."""
import os
from pathlib import Path

from core import protocols


PILOT = protocols.STAGE_SEEDS[0]


def run_directory():
    return protocols.STAGE_FINAL_OUT.parent


def require_runner_output(out):
    from core.stage2_layout import check_destination

    check_destination(out)
    if (not os.environ.get("MICROVLA_STAGE1_STEP")
            and Path(out).expanduser().resolve().is_relative_to(protocols.REPO_ROOT / "runs/stage1")):
        raise ValueError("Stage 1 trial destinations require scripts/stage1_run.sh.")


def fit_name(variant, seed, lr, *, steps=400):
    if seed != PILOT:
        return f"{variant}-{seed}"
    rate = f"{lr:.0e}".replace("e-0", "e-") if steps else "zero"
    return f"pilot-{variant}-{rate}"


def practice_name(seed):
    return "pilot-practice" if seed == PILOT else f"practice-{seed}"
