"""Exercise the bash entry point without submitting Modal work."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("sft-continue", "rft", "recap", "recap-dense", "recap-time-potential")
STUB = r"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

args = sys.argv[1:]
if args[:2] == ["-m", "scripts.stage1_runner"]:
    os.execv(sys.executable, [sys.executable, *args])


def event(action, step, **fields):
    fd = os.open("events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (json.dumps(dict(action=action, step=step, **fields)) + "\n").encode())
    finally:
        os.close(fd)


def write(path, data=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data if data is not None else {"stub": str(path)}))


def value(flag):
    return args[args.index(flag) + 1]


def progress_evidence():
    source = Path(os.environ["PYTHONPATH"]) / "methods/progress.py"
    return dict(progress_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


module = value("-m")
name = os.environ["MICROVLA_STAGE1_STEP"]
step = name.split("-", 3)[3]
failure = Path(os.environ["MICROVLA_STAGE1_FAILURE"])
event("start", step, args=args, blocked=failure.exists())
if os.environ.get("STUB_FAIL"):
    siblings = ("rft-0", "recap-0", "pool-1", "pool-2")
    if step in siblings:
        Path(f"running-{step}").touch()
        deadline = time.monotonic() + 15
        while not failure.is_file():
            assert time.monotonic() < deadline
            time.sleep(.02)
        assert json.loads(failure.read_bytes())["step"] == "sft-continue-0"
        assert not Path("runs/stage1/.stage1-runner/seeds.done").exists()
        event("draining", step)
    if step == "sft-continue-0":
        deadline = time.monotonic() + 15
        while not all(Path(f"running-{sibling}").is_file() for sibling in siblings):
            assert time.monotonic() < deadline
            time.sleep(.02)
        event("fail", step)
        sys.exit(17)

if module == "core.protocols":
    if args[2] == "stage-lock":
        for filename in ("practice.json", "final.json", "pools.json", "locks.sha256"):
            write(Path(value("--out")) / filename)
elif module == "infra.modal_power":
    assert args[:2] == ["-m", "infra.modal_power"]
    rows = [dict(sd_pp=sd, shared_fraction=shared, family=family, alpha=alpha,
                 null_rejection=alpha, power_at_4pp=.3, mde_80_pp=7.)
            for sd in (2, 3, 4, 5) for shared in (0., .5, 1.)
            for family, alpha in (("main", .010), ("D", .025))]
    write(Path(value("--out")), dict(seeds=7, df=6, starts=400, power=rows,
                                     cost=[dict(tuned_recipes=n) for n in range(3)]))
elif module == "infra.modal_tests":
    from core.stage_test_evidence import REQUIRED_TESTS, source_tree_hash

    event("assets", step, v1=os.environ["MICROVLA_V1"], demos=os.environ["MICROVLA_DEMO_CACHE"])
    required = dict.fromkeys(REQUIRED_TESTS, "PASSED")
    preflight_issue = os.environ.get("STUB_PREFLIGHT")
    test_names = ("drawer", "parity", "modal-imports")
    if preflight_issue in test_names:
        required[REQUIRED_TESTS[test_names.index(preflight_issue)]] = "SKIPPED"
    write(Path(value("--stage1-report")), dict(exit_code=0, required_tests=required,
                                               source_tree_sha256="old" if preflight_issue == "stale"
                                               else source_tree_hash()))
    print("Modal tests: exit code 0, 0 skipped, 1.0 worker seconds, estimated compute $0.0000")
elif module == "infra.modal_progress":
    from core.stage_preflight import DEMO_MANIFEST, HF_DATASET, HF_REVISION, demo_manifest

    dataset = dict(repo_id=HF_DATASET, revision=HF_REVISION,
                   source="local" if "--demos" in args else "huggingface", files=demo_manifest(DEMO_MANIFEST))
    write(Path(value("--out")), dict(**progress_evidence(), dataset=dataset,
                                     demos=[dict(task=i // 2, phi=[0., 1., 0.]) for i in range(20)]))
elif module in {"scripts.collect_pool", "infra.modal_posttrain"}:
    partners = {"pool-100": "gate-decisions", "gate-decisions": "pool-100",
                "pool-0": "pool-1", "pool-1": "pool-0"}
    if not os.environ.get("STUB_FAIL") and step in partners:
        Path(f"ready-{step}").touch()
        deadline = time.monotonic() + 10
        while not Path(f"ready-{partners[step]}").exists():
            assert time.monotonic() < deadline
            time.sleep(.02)
    time.sleep(.12)
    files = (("manifest.json", "collection.json", "collection-manifest.json", "results.jsonl")
             if module == "scripts.collect_pool" else ("latest.pt", "training.json", "train.log", "compute.json"))
    for filename in files:
        data = progress_evidence() if filename in ("collection-manifest.json", "training.json") else None
        if filename == "training.json":
            data["demo_cache_admission"] = "content"
        write(Path(value("--out")) / filename, data)
elif module == "core.evaluate":
    if args[2] == "freeze-selection":
        selection = Path(value("--locks")).parent / "selection.json"
        write(selection, dict(learning_rates={
            "sft-continue": 3e-5, "rft": 3e-4, "recap": 1e-4,
            "recap-dense": 3e-4, "recap-time-potential": 3e-5,
        }))
        write(selection.with_suffix(".sha256"))
    else:
        out = Path(value("--out"))
        for filename in ("summary.json", "results.jsonl", "arms.json", "commits/results.jsonl"):
            write(out / filename)
        if out.name == "final":
            write(out / "lock.json")
            write(out / "run-id.json", progress_evidence())
            write(out / "audit-videos/selection.json", dict(episodes=[]))
elif module == "experiments.05_comparison.analysis":
    from types import SimpleNamespace
    from core import protocols
    from core.stage_wandb import analysis_publication, publication_complete, publish

    write(Path(value("--out")))
    results = Path(value("--results"))
    digest = hashlib.sha256(results.read_bytes()).hexdigest()
    for seed in protocols.STAGE_SEEDS[1:]:
        receipt = analysis_publication(results.parent, digest, seed)
        if publication_complete(receipt):
            continue
        if os.environ.get("STUB_PUBLICATION_ERROR") == str(seed):
            def fail_publication():
                raise OSError("injected publication failure")

            publish(SimpleNamespace(wandb="online"), results.parent, fail_publication, publication=receipt)
            continue
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text("online\n")
        event("publish", step, seed=seed)
else:
    raise AssertionError(args)
event("done", step)
"""


@pytest.fixture
def runner(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    py = bin_dir / "py-stub"
    py.write_text(f"#!{sys.executable}\n{STUB}")
    py.chmod(0o755)
    (bin_dir / "modal").symlink_to(py)
    (tmp_path / "v1.pt").write_bytes(b"v1")
    (tmp_path / "demos").mkdir()
    reference = tmp_path / "reference"
    (reference / "bench").mkdir(parents=True)
    for name in ("train.py", "bench/__init__.py"):
        (reference / name).write_text("# reference fixture\n")
    (reference / "bench/eval_libero.py").write_text("MAX_STEPS = {}\n")
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", PYTHONPATH=str(ROOT), CAP="25.50",
               PY=str(py), V1="v1.pt", DEMOS="demos", MICROVLA_ROOT=str(reference))
    env.pop("RAW_SPATIAL_DEMOS", None)

    def invoke(phase, *, reviews="", fail=False, preflight="", publication_error="", raw_demos=None):
        child_env = dict(env, STUB_FAIL="1" if fail else "", STUB_PREFLIGHT=preflight,
                         STUB_PUBLICATION_ERROR=publication_error)
        if raw_demos is not None:
            child_env["RAW_SPATIAL_DEMOS"] = raw_demos
        return subprocess.run(["bash", str(ROOT / "scripts/stage1_run.sh"), phase, "--max-parallel", "3"],
                              cwd=tmp_path, env=child_env,
                              input=reviews, text=True, capture_output=True, timeout=45)

    return invoke


def events(tmp_path):
    journal = tmp_path / "events.jsonl"
    return [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []


def succeeded(result):
    assert result.returncode == 0, result.stdout + result.stderr


def test_stage1_runner_phase_order_and_resume(runner, tmp_path):
    out_of_order = runner("pilot-b")
    assert out_of_order.returncode == 2 and "complete pilot-a" in out_of_order.stderr
    assert not events(tmp_path)
    paused = runner("pilot-a", reviews="reviewed\n")
    assert paused.returncode == 2 and "Review pending" in paused.stderr
    partial = events(tmp_path)
    assert {e["step"] for e in partial if e["action"] == "done"} == {
        "stage-lock", "verify", "power", "tests", "demo-progress", "pool-sampler-parity", "pool-100", "gate-decisions"}
    succeeded(runner("pilot-a", reviews="reviewed\n"))
    for phase in ("pilot-b", "freeze", "seeds", "final"):
        succeeded(runner(phase))
    ordered = events(tmp_path)
    for phase in ("pilot-a", "pilot-b", "freeze", "seeds", "final"):
        succeeded(runner(phase))
    assert events(tmp_path) == ordered

    starts = {e["step"]: i for i, e in enumerate(ordered) if e["action"] == "start"}
    ends = {e["step"]: i for i, e in enumerate(ordered) if e["action"] == "done"}
    assert len(starts) == sum(e["action"] == "start" for e in ordered)
    assert starts.keys() == ends.keys()

    def before(first, second):
        assert ends[first] < starts[second]

    prerequisites = ["stage-lock", "verify", "power", "tests", "demo-progress", "pool-sampler-parity"]
    for first, second in zip(prerequisites, prerequisites[1:]):
        before(first, second)
    assert starts["pool-100"] < ends["gate-decisions"] and starts["gate-decisions"] < ends["pool-100"]
    pilot = {f"pilot-{mode}-{rate}" for mode in METHODS for rate in ("zero", "3e-5", "1e-4", "3e-4")}
    for fit in pilot:
        before("pool-100", fit)
        before("gate-decisions", fit)
        before(fit, "pilot-practice")
    before("pilot-practice", "freeze-selection")
    fits = set(pilot)
    for seed in range(7):
        primary = {f"{mode}-{seed}" for mode in METHODS}
        tuned = {f"recap-dense-tuned-{seed}", f"recap-time-potential-tuned-{seed}"}
        fits.update(primary | tuned)
        before("freeze-selection", f"pool-{seed}")
        for fit in primary:
            before(f"pool-{seed}", fit)
            for recipe in tuned:
                before(fit, recipe)
        for recipe in tuned:
            before(recipe, f"practice-{seed}")
        before(f"practice-{seed}", "final")
    before("final", "analysis")
    assert starts["pool-0"] < ends["pool-1"] and starts["pool-1"] < ends["pool-0"]
    peak = max(sum(starts[fit] <= i < ends[fit] for fit in fits) for i in range(len(ordered)))
    assert 1 < peak <= 3

    def argv(name):
        return ordered[starts[name]]["args"]

    assert next(e for e in ordered if e["action"] == "assets") == dict(
        action="assets", step="tests", v1="v1.pt", demos="demos")
    assert "--demos" not in argv("demo-progress")
    for name, count in (("pilot-practice", 30), ("practice-0", 13), ("final", 50)):
        args = argv(name)
        assert len(args[args.index("--policy") + 1:args.index("--out")]) == count
    for name, rate in (("recap-dense-0", "1e-4"), ("recap-time-potential-0", "1e-4"),
                       ("recap-dense-tuned-0", "3e-4"), ("recap-time-potential-tuned-0", "3e-5")):
        args = argv(name)
        assert args[args.index("--lr") + 1] == rate
        assert ("--tuned-recipe" in args) == ("-tuned-" in name)
    assert all((tmp_path / f"runs/stage1/logs/{step}.log").is_file() for step in starts)

    final = tmp_path / "runs/stage1/final"
    missing, = (final / "wandb/stage1-publications").glob("*/wandb-analysis-final-lrna-seed3.done")
    missing.unlink()
    succeeded(runner("final"))
    repair = events(tmp_path)[len(ordered):]
    assert [(e["step"], e["action"]) for e in repair] == [
        ("analysis", "start"), ("analysis", "publish"), ("analysis", "done")]
    assert repair[1]["seed"] == 3 and missing.is_file()


def test_stage1_runner_passes_raw_demo_override(runner, tmp_path):
    (tmp_path / "raw").mkdir()
    paused = runner("pilot-a", raw_demos="raw")
    assert paused.returncode == 2 and "Review pending" in paused.stderr
    args = next(e["args"] for e in events(tmp_path) if e["step"] == "demo-progress" and e["action"] == "start")
    assert args[args.index("--demos") + 1] == "raw"


@pytest.mark.parametrize("matching_receipt", [False, True], ids=["report-only", "matching-receipt"])
@pytest.mark.parametrize("stale_field", ["dataset", "progress_sha256"], ids=["missing-provenance", "old-phi"])
def test_stage1_runner_reruns_stale_demo_audit(runner, tmp_path, matching_receipt, stale_field):
    paused = runner("pilot-a")
    assert paused.returncode == 2 and "Review pending" in paused.stderr
    before = events(tmp_path)
    run = tmp_path / "runs/stage1"
    report = run / "demo-progress.json"
    receipt = run / ".stage1-runner/steps/demo-progress/complete.json"
    pinned = json.loads(report.read_bytes())
    stale = pinned.copy()
    if stale_field == "dataset":
        del stale["dataset"]
    else:
        stale["progress_sha256"] = sha256(b"previous progress implementation").hexdigest()
    report.write_text(json.dumps(stale))
    if matching_receipt:
        committed = json.loads(receipt.read_bytes())
        committed["files"][str(report.relative_to(tmp_path))] = sha256(report.read_bytes()).hexdigest()
        receipt.write_text(json.dumps(committed))
    else:
        receipt.unlink()

    resumed = runner("pilot-a")
    assert resumed.returncode == 2 and "Review pending" in resumed.stderr
    assert [(e["action"], e["step"]) for e in events(tmp_path)[len(before):]] == [
        ("start", "demo-progress"), ("done", "demo-progress")]
    assert json.loads(report.read_bytes()) == pinned
    assert json.loads(receipt.read_bytes())["files"] == {
        str(report.relative_to(tmp_path)): sha256(report.read_bytes()).hexdigest()}


@pytest.mark.parametrize(("step", "filename"), [
    ("pool-100", "collection-manifest.json"),
    ("gate-decisions", "collection-manifest.json"),
    ("pilot-recap-time-potential-1e-4", "training.json"),
])
def test_stage1_runner_recomputes_stale_progress_evidence(runner, tmp_path, step, filename):
    succeeded(runner("pilot-a", reviews="reviewed\nreviewed\n"))
    before = events(tmp_path)
    run = tmp_path / "runs/stage1"
    state = run / ".stage1-runner"
    report = run / step / filename
    receipt = state / "steps" / step / "complete.json"
    pinned = report.read_bytes()
    stale = dict(json.loads(pinned), progress_sha256=sha256(b"previous progress implementation").hexdigest())
    report.write_text(json.dumps(stale))
    committed = json.loads(receipt.read_bytes())
    relative = str(report.relative_to(tmp_path))
    committed["files"][relative] = sha256(report.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(committed))

    succeeded(runner("pilot-a"))
    assert [(e["action"], e["step"]) for e in events(tmp_path)[len(before):]] == [
        ("start", step), ("done", step)]
    assert report.read_bytes() == pinned
    assert json.loads(receipt.read_bytes())["files"][relative] == sha256(pinned).hexdigest()
    archived, = (state / "stale-progress").glob(f"*/{step}/output/{filename}")
    assert json.loads(archived.read_bytes()) == stale


def test_stage1_runner_rejects_committed_fit_without_cache_admission(runner, tmp_path):
    succeeded(runner("pilot-a", reviews="reviewed\nreviewed\n"))
    before = events(tmp_path)
    run = tmp_path / "runs/stage1"
    step = "pilot-recap-time-potential-1e-4"
    training = run / step / "training.json"
    receipt = run / ".stage1-runner/steps" / step / "complete.json"
    metadata = json.loads(training.read_bytes())
    del metadata["demo_cache_admission"]
    training.write_text(json.dumps(metadata))
    committed = json.loads(receipt.read_bytes())
    committed["files"][str(training.relative_to(tmp_path))] = sha256(training.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(committed))

    result = runner("pilot-a")
    assert result.returncode == 1 and "valid demo_cache_admission" in result.stderr
    assert events(tmp_path) == before


def test_stage1_runner_drains_active_steps_and_blocks_rerun_after_failure(runner, tmp_path):
    succeeded(runner("pilot-a", reviews="reviewed\nreviewed\n"))
    succeeded(runner("pilot-b"))
    succeeded(runner("freeze"))
    failure = runner("seeds", fail=True)
    assert failure.returncode == 17, failure.stdout + failure.stderr
    journal = events(tmp_path)
    record = json.loads((tmp_path / "runs/stage1/failure.json").read_bytes())
    assert (record["phase"], record["step"], record["status"]) == ("seeds", "sft-continue-0", 17)
    failed_at = next(i for i, e in enumerate(journal) if e["action"] == "fail")
    assert not any(e["action"] == "start" for e in journal[failed_at + 1:])
    assert not any(e.get("blocked") for e in journal)
    siblings = {"rft-0", "recap-0", "pool-1", "pool-2"}
    assert {e["step"] for e in journal[failed_at + 1:] if e["action"] == "draining"} == siblings
    assert {e["step"] for e in journal[failed_at + 1:] if e["action"] == "done"} == siblings
    run = tmp_path / "runs/stage1"
    for step in siblings:
        receipt = json.loads((run / f".stage1-runner/steps/{step}/complete.json").read_bytes())
        artifact = run / step / ("manifest.json" if step.startswith("pool-") else "latest.pt")
        assert artifact.is_file() and str(artifact.relative_to(tmp_path)) in receipt["files"]
    assert not (run / ".stage1-runner/seeds.done").exists()
    for phase in ("pilot-b", "seeds", "final"):
        blocked = runner(phase)
        assert blocked.returncode == 2 and "blocked by runs/stage1/failure.json" in blocked.stderr
    assert events(tmp_path) == journal


@pytest.mark.parametrize("preflight", ["drawer", "parity", "modal-imports", "stale"])
def test_stage1_runner_requires_current_preflight_passes(runner, tmp_path, preflight):
    result = runner("pilot-a", reviews="reviewed\nreviewed\n", preflight=preflight)
    assert result.returncode == 1, result.stdout + result.stderr
    active = {e["step"] for e in events(tmp_path) if e["action"] == "start"}
    assert active == {"stage-lock", "verify", "power", "tests"}
    failure = json.loads((tmp_path / "runs/stage1/failure.json").read_bytes())
    assert failure["step"] == "tests"


def test_stage1_final_stays_incomplete_on_publication_failure(runner, tmp_path):
    from core.stage_wandb import analysis_publication, publication_complete

    succeeded(runner("pilot-a", reviews="reviewed\nreviewed\n"))
    for phase in ("pilot-b", "freeze", "seeds"):
        succeeded(runner(phase))
    run = tmp_path / "runs/stage1"
    state = run / ".stage1-runner"
    final = run / "final"
    phase_done = state / "final.done"
    analysis_state = state / "steps/analysis"
    step_done = analysis_state / "complete.json"
    marker = run / "failure.json"

    def failed_publication():
        result = runner("final", publication_error="3")
        assert result.returncode == 1, result.stdout + result.stderr
        assert (final / "analysis.json").is_file()
        assert not phase_done.exists() and not step_done.exists()
        assert json.loads(marker.read_bytes())["step"] == "analysis"
        assert events(tmp_path)[-1] == dict(action="done", step="analysis")

    failed_publication()
    digest = sha256((final / "results.jsonl").read_bytes()).hexdigest()
    publications = [analysis_publication(final, digest, seed) for seed in range(7)]
    assert [publication_complete(path) for path in publications] == [True, True, True, False, True, True, True]
    marker.unlink()
    succeeded(runner("final"))
    assert phase_done.is_file() and step_done.is_file()
    assert all(publication_complete(path) for path in publications)

    publications[3].unlink()
    (analysis_state / publications[3].name).write_text("online\n")  # Legacy receipt has no results digest.
    failed_publication()
