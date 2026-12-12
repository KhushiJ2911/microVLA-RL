"""Resume only the probe's practice evaluation with a workable per-worker timeout.
Fits are reused as sealed (runs/stage2-probe/*/fit.json); committed rows are kept and only missing rows run."""
import json, sys
from pathlib import Path
REPO = Path("/workspace/microVLA-RL-stage2")
sys.path.insert(0, str(REPO))
import scripts.stage2_probe as probe
probe.pin_stage2_cpu_env() if hasattr(probe, "pin_stage2_cpu_env") else None
from core import protocols as p
from core.stage2_evaluate import evaluate
from infra.spend import DEFAULT_MAX_CONTAINERS
import os
TIMEOUT = int(sys.argv[1]) if len(sys.argv) > 1 else 1800
out = REPO / "runs/stage2-probe"
files = probe.source_tree_manifest()
source = probe.source_tree_hash(manifest=files)
summary0 = json.loads((out / "summary.json").read_text())
assert summary0["source_sha256"] == source, "source changed since probe fits"
args = probe.SimpleNamespace(run=probe.input_path(REPO / "runs/stage2"),
                             v1=probe.input_path(Path(os.environ["V1"])), demos=probe.input_path(Path(os.environ["DEMOS"])))
_, _, lock = probe.load_inputs(args.run, args.v1, args.demos, source)
assert lock["sha256"] == summary0["practice_sha256"]
arms = json.loads((out / "practice/arms.json").read_text())
os.environ.update(MICROVLA_STAGE2_STEP=f"microvla-s2-probe-{summary0['run_id'][:10]}",
                  MICROVLA_STAGE2_FAILURE=str(out / "failure-resume.json"))
summary, failure = evaluate(out / "practice", lock, arms, spend_cap=240, max_containers=DEFAULT_MAX_CONTAINERS,
                            source_sha256=source, source_files=files, starts_per_task=20, gate="collapse",
                            probe_timeout=TIMEOUT)
report = dict(summary0, arms=probe.arm_report(summary), evaluation_sha256=summary["sha256"],
              practice_timeout_resume_s=TIMEOUT, practice_modal_cost=summary["modal_cost"])
report.pop("failure", None)
(out / "summary-resumed.json").write_text(json.dumps(report, indent=2, default=str))
probe.print_tables(report)
if failure is not None:
    raise failure
