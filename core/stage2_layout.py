"""Stage 2 namespaces and launcher boundary, without model dependencies."""
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/stage2"
REGISTRY = ROOT / "experiments/05_comparison/stage2"
STATE = RUN / ".stage2-runner"


def check_destination(path, *, stage2=False):
    path = Path(path).expanduser()
    absolute = Path(os.path.abspath(path))
    resolved = path.resolve()
    roots = (RUN, REGISTRY)
    protected = any(p.is_relative_to(root) for p in (absolute, resolved) for root in roots)
    if stage2:
        if not protected or absolute != resolved or not os.environ.get("MICROVLA_STAGE2_STEP"):
            raise ValueError("Stage 2 destinations require scripts/stage2_run.sh and canonical paths.")
    elif protected:
        raise ValueError("Stage 2 destinations require scripts/stage2_run.sh.")


def input_path(path):
    path = Path(path).expanduser()
    forbidden = ROOT.parent / "microVLA-RL-phase2"
    if Path(os.path.abspath(path)).is_relative_to(forbidden) or path.resolve().is_relative_to(forbidden):
        raise ValueError("Supply a read-only Stage 1 artifact snapshot outside the live checkout.")
    return path.resolve()
