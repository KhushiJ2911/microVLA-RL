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
    rows = [dict(sd_pp=sd, shared_fraction=shared, family="main", alpha=.05 / 3,
                 null_rejection=.05 / 3, power_at_4pp=.3, mde_80_pp=7.)
            for sd in (2, 3, 4, 5) for shared in (0., .5, 1.)]
    write(Path(value("--out")), dict(seeds=5, df=4, starts=400, power=rows,
                                     cost=[dict(recap_variants_in_final=n, final_arms=11 + 5*n,
                                                pilot_practice_arms=23) for n in range(3)]))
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
    for seed in protocols.ANALYSIS_SEEDS:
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
    for name in ("train.py", "bench/__init__.py", "uv.lock"):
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
        "stage-lock", "verify", "power-a7", "tests", "demo-progress", "pool-sampler-parity", "pool-100", "gate-decisions"}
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

    prerequisites = ["stage-lock", "verify", "power-a7", "tests", "demo-progress", "pool-sampler-parity"]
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
    for seed in range(5):
        primary = {f"{mode}-{seed}" for mode in METHODS}
        fits.update(primary)
        before("freeze-selection", f"pool-{seed}")
        for fit in primary:
            before(f"pool-{seed}", fit)
            before(fit, f"practice-{seed}")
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
    for name, count in (("pilot-practice", 30), ("practice-0", 9), ("final", 26)):
        args = argv(name)
        assert len(args[args.index("--policy") + 1:args.index("--out")]) == count
    for name, rate in (("recap-dense-0", "3e-4"), ("recap-time-potential-0", "3e-5")):
        args = argv(name)
        assert args[args.index("--lr") + 1] == rate
        assert "--tuned-recipe" not in args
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


@pytest.fixture
def a7_failed_fits(tmp_path, monkeypatch, stage_failure_path):
    from types import SimpleNamespace

    from scripts import stage1_runner as runner_module

    protocols = runner_module.protocols
    evidence = runner_module.stage_evidence
    ledger = runner_module.stage_exclusions
    run = tmp_path / "runs"
    exclusions = tmp_path / "experiments/05_comparison/stage1/exclusions.json"
    monkeypatch.setattr(runner_module, "RUN", run)
    monkeypatch.setattr(runner_module, "EXCLUSIONS", exclusions)
    monkeypatch.setattr(protocols, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(protocols, "STAGE_FINAL_OUT", run / "final")
    for key, value in (("PY", "unused"), ("V1", "v1.pt"), ("CAP", "1"), ("DEMOS", "demos")):
        monkeypatch.setenv(key, value)
    locks = dict(practice={"sha256": "a" * 64},
                 pools={"pools": {seed: {"sha256": "b" * 64} for seed in ("100", "0")}})
    monkeypatch.setattr(protocols, "read_stage_locks", lambda _: locks)
    runner = runner_module.Runner(SimpleNamespace(phase="pilot-a", max_parallel=3))

    async def unexpected_submission(*args, **kwargs):
        pytest.fail(f"resubmitted existing failed fit {args}")

    monkeypatch.setattr(runner, "module", unexpected_submission)
    inputs = []
    for (lr, tag), delta in zip(runner_module.RATES.items(), (.0070, .0079, .0053), strict=True):
        name = f"pilot-recap-{tag}"
        path = run / name / "training.json"
        gates = dict(passed=False, reason=evidence.FLIP_FAILURE_REASON, label_flip_passed=False,
                     mean_abs_good_bad_action_delta=delta, mean_abs_action_delta_vs_v1=.02,
                     zero_update_bit_identical=True, decisions=64, noise_seed=0)
        config = dict(mode="recap", lr=lr, seed=100, steps=400, label_lr=.001, label_dropout=.2,
                      batch_size=64, ema=.999, freeze="vision+prefix", demo_frac=.25,
                      precision="bf16", gpu_seconds_cap=3600,
                      **protocols.STAGE_RECAP_CRITIC)
        runner_module.write_json(path, dict(
            gates=gates, config=config, completed_steps=400, qualifying=False, recipe="recap",
            progress_sha256=evidence.version_sha256(), demo_cache_admission="content",
            base_sha256=protocols.V1_SHA256, pool_sampler="flow-sde",
            practice_lock_sha256="a" * 64, pool_lock_sha256="b" * 64, pool_sha256="c" * 64,
            **dict.fromkeys(evidence.COMMON_DIGESTS, "d" * 64)))
        runner_module.write_json(path.with_name("compute.json"), dict(gpu="L4", gpu_seconds=441.))
        inputs.append((tag, name, path, path.read_bytes()))

    anchor = "pilot-sft-continue-zero"
    training = json.loads(inputs[0][3])
    training.update(config=dict(mode="sft-continue", seed=100, steps=0, lr=1e-4),
                    recipe="sft-continue", completed_steps=0,
                    gates=dict(passed=True, zero_update_bit_identical=True, decisions=64, noise_seed=0,
                               mean_abs_action_delta_vs_v1=0.))
    training_path = run / anchor / "training.json"
    runner_module.write_json(training_path, training)
    key = str(training_path.relative_to(tmp_path))
    runner_module.write_json(runner.receipt(anchor), dict(files={key: runner_module.file_hash(training_path)}))
    return runner, runner_module, ledger, exclusions, inputs


def test_a7_runner_adopts_existing_pilot_flip_failures(a7_failed_fits, monkeypatch, stage_failure_path):
    import asyncio

    runner, runner_module, ledger, exclusions, inputs = a7_failed_fits
    evidence = runner_module.stage_evidence
    _, step, initial, _ = inputs[0]
    runner_module.write_json(stage_failure_path, dict(
        phase="pilot-a", step=step, status=1, error=f"{evidence.FLIP_FAILURE_REASON}. See {initial}."))
    runner.archive_pilot_flip_stop()
    assert not stage_failure_path.exists()
    assert len(list((runner.state / "prior-failures").glob("*.json"))) == 1
    events = ledger.read(exclusions)
    assert ledger.failed_rates(events, "recap") == set(runner_module.RATES)

    async def resume():
        await runner.parallel(*(runner.fit(100, "recap", tag, 400, name) for tag, name, _, _ in inputs))

    asyncio.run(resume())
    asyncio.run(resume())
    assert not stage_failure_path.exists()
    assert all(path.read_bytes() == data for _, _, path, data in inputs)
    assert ledger.read(exclusions) == events
    assert ledger.excluded_variants(events) == {"recap"}
    assert [item["values"]["mean_abs_good_bad_action_delta"] for item in events] == [.0070, .0079, .0053]
    assert exclusions.with_suffix(".sha256").read_text().strip() == sha256(exclusions.read_bytes()).hexdigest()

    async def practice(name, arms):
        assert name == "pilot-practice"
        assert len(arms) == 23
        assert not any(Path(spec).parent.name in {step for _, step, _, _ in inputs} for spec in arms)
        assert not any("/pilot-recap-zero/" in spec for spec in arms)

    monkeypatch.setattr(runner, "practice", practice)
    asyncio.run(runner.pilot_b())


def test_a7_runner_keeps_legacy_stop_when_second_sparse_receipt_is_missing(a7_failed_fits, stage_failure_path):
    import asyncio

    runner, module, ledger, exclusions, inputs = a7_failed_fits
    _, step, initial, _ = inputs[0]
    rate, missing_step, missing_receipt, _ = inputs[1]
    missing_receipt.unlink()
    module.write_json(stage_failure_path, dict(
        phase="pilot-a", step=step, status=1, error=f"{module.stage_evidence.FLIP_FAILURE_REASON}. See {initial}."))
    original_stop = stage_failure_path.read_bytes()

    runner.archive_pilot_flip_stop()
    with pytest.raises(module.SpendRefused, match="Stage 1 submission blocked"):
        asyncio.run(runner.fit(ledger.PILOT, "recap", rate, 400, missing_step))

    assert stage_failure_path.read_bytes() == original_stop
    assert not (runner.state / "prior-failures").exists()
    assert ledger.failed_rates(ledger.read(exclusions), "recap") == {3e-5, 3e-4}


def test_modal_test_image_omits_live_exclusions_after_pilot_archival(
        a7_failed_fits, monkeypatch, stage_failure_path, tmp_path):
    from unittest.mock import Mock

    from infra import modal_tests

    runner, module, ledger, exclusions, inputs = a7_failed_fits
    _, name, path, _ = inputs[0]
    reason = module.stage_evidence.FLIP_FAILURE_REASON
    module.write_json(stage_failure_path, dict(phase="pilot-a", step=name, status=1,
                                               error=f"{reason}. See {path}."))
    runner.archive_pilot_flip_stop()
    assert not stage_failure_path.exists()
    assert ledger.excluded_variants(ledger.read(exclusions)) == {"recap"}

    (tmp_path / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
    monkeypatch.setattr(modal_tests, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(modal_tests, "microvla_root", lambda: tmp_path)
    monkeypatch.delenv("MICROVLA_V1", raising=False)
    monkeypatch.delenv("MICROVLA_DEMO_CACHE", raising=False)
    image = Mock()
    image.add_local_python_source.return_value = image
    image.add_local_dir.return_value = image
    monkeypatch.setattr(modal_tests, "image_for", lambda *args, **kwargs: image)

    modal_tests.image_for_tests()
    source, target = image.add_local_dir.call_args.args
    assert (source, target) == (tmp_path, modal_tests.REMOTE_ROOT)
    ignored = modal_tests.modal.FilePatternMatcher(*image.add_local_dir.call_args.kwargs["ignore"])
    for suffix in (".json", ".sha256", ".lock", ".pending"):
        assert ignored(exclusions.with_suffix(suffix).relative_to(source))
    assert ignored(path.relative_to(source))
    assert not ignored(exclusions.relative_to(source).parent / "locks/practice.json")


@pytest.mark.parametrize("changes", [
    dict(variant="recap-dense"), dict(seed=0), dict(seed=5), dict(gate="bogus"), dict(lr=1e-4), dict(lr=.05),
    dict(values={"mean_abs_good_bad_action_delta": .005}),
])
def test_a7_ledger_rejects_resealed_flip_event_that_disagrees_with_receipt(a7_failed_fits, changes):
    runner, _, ledger, exclusions, inputs = a7_failed_fits
    tag, _, path, _ = inputs[0]
    assert runner.reuse_failed_fit(100, "recap", tag, 400, path)
    original, = ledger.read(exclusions)
    reseal_exclusions(ledger, exclusions, dict(original, **changes))
    with pytest.raises(ValueError, match="Invalid Stage 1 exclusion event|disagrees with its receipt"):
        ledger.read(exclusions)


def reseal_exclusions(ledger, exclusions, event):
    data = ledger.ledger_bytes([event])
    exclusions.write_bytes(data)
    exclusions.with_suffix(".sha256").write_text(sha256(data).hexdigest() + "\n")


def test_a7_ledger_rejects_alternate_flip_receipt_even_with_matching_hash(a7_failed_fits):
    runner, module, ledger, exclusions, inputs = a7_failed_fits
    tag, _, path, data = inputs[0]
    assert runner.reuse_failed_fit(100, "recap", tag, 400, path)
    original, = ledger.read(exclusions)
    alternate = path.parent.with_name("failed-0") / "training.json"
    alternate.parent.mkdir()
    alternate.write_bytes(data)
    path.with_name("latest.pt").write_bytes(b"passing checkpoint")
    reseal_exclusions(ledger, exclusions, dict(original, receipt=str(alternate.relative_to(module.protocols.REPO_ROOT))))

    with pytest.raises(ValueError, match="expected canonical"):
        ledger.read(exclusions)


def test_a7_ledger_checks_committed_flip_inputs_even_with_matching_hash(a7_failed_fits):
    runner, module, ledger, exclusions, inputs = a7_failed_fits
    tag, _, path, data = inputs[0]
    assert runner.reuse_failed_fit(100, "recap", tag, 400, path)
    original, = ledger.read(exclusions)
    module.write_json(path, dict(json.loads(data), demo_pack_sha256="e" * 64))
    reseal_exclusions(ledger, exclusions, dict(original, receipt_sha256=module.file_hash(path)))

    with pytest.raises(ValueError, match="disagrees with its validated pool, demo or gate inputs"):
        ledger.read(exclusions)


@pytest.mark.parametrize("field", ["pool_sha256", "demo_pack_sha256", "gate_decisions_sha256", "gate_recording_sha256"])
def test_a7_pilot_failed_fit_must_share_validated_inputs(a7_failed_fits, field):
    runner, module, _, exclusions, inputs = a7_failed_fits
    tag, _, path, data = inputs[0]
    module.write_json(path, dict(json.loads(data), **{field: "e" * 64}))
    with pytest.raises(ValueError, match="disagrees with its validated pool, demo or gate inputs"):
        runner.reuse_failed_fit(100, "recap", tag, 400, path)
    assert not exclusions.exists()


@pytest.mark.parametrize("field, value", [
    ("ema", .99), ("batch_size", 32), ("freeze", "vision"), ("demo_frac", .5),
    ("precision", "fp32"), ("gpu_seconds_cap", 3601),
])
def test_a7_runner_rejects_failed_fit_with_off_protocol_recipe(a7_failed_fits, field, value):
    runner, module, _, exclusions, inputs = a7_failed_fits
    tag, _, path, data = inputs[0]
    training = json.loads(data)
    training["config"][field] = value
    module.write_json(path, training)

    with pytest.raises(ValueError, match=f"registered recipe field {field}"):
        runner.reuse_failed_fit(100, "recap", tag, 400, path)
    assert not exclusions.exists()


@pytest.mark.parametrize("changes", [
    dict(gpu_seconds=3601), dict(gpu_seconds=-1), dict(gpu_seconds=True), dict(gpu_seconds=None), dict(gpu="T4"),
])
def test_a7_runner_rejects_invalid_or_over_cap_gpu_time(a7_failed_fits, changes):
    runner, module, _, exclusions, inputs = a7_failed_fits
    tag, _, path, _ = inputs[0]
    module.write_json(path.with_name("compute.json"), dict({"gpu": "L4", "gpu_seconds": 441.}, **changes))
    with pytest.raises(ValueError, match="GPU time within the registered cap"):
        runner.reuse_failed_fit(100, "recap", tag, 400, path)
    assert not exclusions.exists()


def test_a7_runner_rejects_flip_receipt_without_finite_movement(a7_failed_fits):
    runner, module, _, exclusions, inputs = a7_failed_fits
    tag, _, path, data = inputs[0]
    training = json.loads(data)
    training["gates"].update(mean_abs_action_delta_vs_v1=None, mean_abs_good_bad_action_delta=None)
    module.write_json(path, training)
    with pytest.raises(ValueError, match="lacks a RECAP flip-gate failure"):
        runner.reuse_failed_fit(100, "recap", tag, 400, path)
    assert not exclusions.exists()


def test_a7_analysis_failed_fit_must_share_its_committed_pool(a7_failed_fits, monkeypatch):
    runner, module, ledger, exclusions, inputs = a7_failed_fits
    tag, _, _, data = inputs[0]
    training = json.loads(data)
    training["config"]["seed"] = 0
    selection = dict(sha256="a" * 64, learning_rates={"recap": float(tag)},
                     **{field: training[field] for field in module.stage_evidence.COMMON_DIGESTS})
    monkeypatch.setattr(module.protocols, "read_stage_selection", lambda _: selection)
    training["selection_sha256"] = selection["sha256"]
    collection = module.RUN / "pool-0/collection-manifest.json"
    module.write_json(collection, dict(sha256="e" * 64))
    key = str(collection.relative_to(module.protocols.REPO_ROOT))
    module.write_json(runner.receipt("pool-0"), dict(files={key: module.file_hash(collection)}))
    path = module.RUN / "recap-0/training.json"
    module.write_json(path, training)
    module.write_json(path.with_name("compute.json"), dict(gpu="L4", gpu_seconds=3600))
    with pytest.raises(ValueError, match="disagrees with its validated pool, demo or gate inputs"):
        runner.reuse_failed_fit(0, "recap", tag, 400, path)
    assert not exclusions.exists()
    training["pool_sha256"] = "e" * 64
    module.write_json(path, training)
    assert runner.reuse_failed_fit(0, "recap", tag, 400, path)
    assert ledger.excluded_variants(ledger.read(exclusions)) == {"recap"}


@pytest.mark.parametrize("interrupted_file, sidecar_persisted", [
    (".json", False), (".sha256", False), (".json", True),
])
def test_a7_ledger_recovers_interrupted_append(a7_failed_fits, monkeypatch, interrupted_file, sidecar_persisted):
    runner, _, ledger, exclusions, inputs = a7_failed_fits
    first, second = inputs[:2]
    assert runner.reuse_failed_fit(100, "recap", first[0], 400, first[2])
    old, = ledger.read(exclusions)
    write = ledger.atomic_bytes

    def interrupted(path, data):
        if path == exclusions.with_suffix(interrupted_file):
            raise OSError("interrupted exclusion write")
        write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(ledger, "atomic_bytes", interrupted)
        with pytest.raises(OSError, match="interrupted exclusion write"):
            runner.reuse_failed_fit(100, "recap", second[0], 400, second[2])
    pending = exclusions.with_suffix(".pending")
    assert pending.is_file()
    if sidecar_persisted:
        assert exclusions.read_bytes() == ledger.ledger_bytes([old])
        new_digest = ledger.digest(json.loads(pending.read_bytes())["failures"])
        exclusions.with_suffix(".sha256").write_text(new_digest + "\n")
    recovered = ledger.read(exclusions)
    assert recovered[0] == old and len(recovered) == 2
    assert recovered[1]["lr"] == float(second[0])
    assert not pending.exists()
    assert exclusions.with_suffix(".sha256").read_text().strip() == ledger.digest(recovered)
    assert runner.reuse_failed_fit(100, "recap", second[0], 400, second[2])


def test_a7_runner_does_not_resubmit_registered_failed_fit_with_missing_receipt(a7_failed_fits):
    import asyncio

    runner, _, _, _, inputs = a7_failed_fits
    tag, name, path, _ = inputs[0]
    assert runner.reuse_failed_fit(100, "recap", tag, 400, path)
    path.unlink()
    with pytest.raises(ValueError, match="Missing Stage 1 exclusion receipt"):
        asyncio.run(runner.fit(100, "recap", tag, 400, name))


@pytest.mark.parametrize("retry", [
    "same-trial", "same-trial-new-output", "second-rate-new-output",
    "zero-step", "output-alias", "receipt-copy", "parent-output",
])
def test_a7_direct_pilot_training_blocks_registered_failure_before_reservation(
        a7_failed_fits, monkeypatch, stage_failure_path, tmp_path, retry):
    from unittest.mock import Mock

    from infra import modal_posttrain

    runner, module, ledger, exclusions, inputs = a7_failed_fits
    _, stopped_step, stopped_path, _ = inputs[0]
    tag, _, path, data = inputs[1 if retry == "second-rate-new-output" else 0]
    monkeypatch.setattr(ledger, "ledger_path", lambda: exclusions)
    monkeypatch.delenv("MICROVLA_STAGE1_STATE", raising=False)
    reason = module.stage_evidence.FLIP_FAILURE_REASON
    module.write_json(stage_failure_path, dict(phase="pilot-a", step=stopped_step, status=1,
                                               error=f"{reason}. See {stopped_path}."))
    runner.archive_pilot_flip_stop()
    assert not stage_failure_path.exists()
    pack = Mock(side_effect=AssertionError("attempted to pack a registered failed fit"))
    reserve = Mock(side_effect=AssertionError("attempted to reserve a registered failed fit"))
    monkeypatch.setattr(modal_posttrain, "read_tiny", pack)
    monkeypatch.setattr(modal_posttrain, "reserve", reserve)

    out, steps = path.parent, "0"
    fresh_output = retry in ("same-trial-new-output", "second-rate-new-output")
    if retry == "same-trial":
        steps = "400"
    elif fresh_output:
        out, steps = tmp_path / "retry", "400"
    elif retry == "output-alias":
        out = tmp_path / "alias"
        out.symlink_to(path.parent, target_is_directory=True)
    elif retry == "receipt-copy":
        out = tmp_path / "copy"
        out.mkdir()
        (out / "training.json").write_bytes(data)
    elif retry == "parent-output":
        out = path.parent.parent
    args = ["--base", "tiny:v1.pt", "--out", str(out), "--locks", str(module.LOCKS),
            "--pool", "pool", "--gate-decisions", "practice", "--demo-cache", "demos", "--mode", "recap",
            "--seed", "100", "--steps", steps, "--batch-size", "64", "--freeze", "vision+prefix",
            "--ema", ".999", "--lr", tag, "--wandb", "disabled"]
    assert modal_posttrain.main(args) is None
    pack.assert_not_called()
    reserve.assert_not_called()
    if fresh_output:
        assert not out.exists()
    assert path.read_bytes() == data
    assert not stage_failure_path.exists()

    async def resume():
        await runner.parallel(*(runner.fit(100, "recap", rate, 400, step) for rate, step, _, _ in inputs))
        return 0

    v1, demos = tmp_path / "v1.pt", tmp_path / "demos"
    v1.touch()
    demos.mkdir()
    monkeypatch.setenv("V1", str(v1))
    monkeypatch.setenv("DEMOS", str(demos))
    monkeypatch.delenv("RAW_SPATIAL_DEMOS", raising=False)
    monkeypatch.setattr(module.sys, "argv", ["stage1_runner", "pilot-a"])
    monkeypatch.setattr(module, "Runner", lambda _: runner)
    monkeypatch.setattr(runner, "run", resume)
    assert module.main() == 0
    assert ledger.excluded_variants(ledger.read(exclusions)) == {"recap"}
    assert not stage_failure_path.exists()


def test_a7_registered_fit_directory_blocks_runner_and_standalone_evaluation(
        a7_failed_fits, monkeypatch, stage_failure_path):
    import asyncio
    from unittest.mock import Mock

    from core import evaluate
    from infra import modal_app, spend

    runner, module, ledger, exclusions, inputs = a7_failed_fits
    tag, name, path, data = inputs[0]
    assert runner.reuse_failed_fit(100, "recap", tag, 400, path)
    monkeypatch.setattr(ledger, "ledger_path", lambda: exclusions)
    submit = Mock(side_effect=AssertionError("attempted evaluation into a registered fit directory"))
    reserve = Mock(side_effect=AssertionError("attempted to reserve against a registered fit directory"))
    monkeypatch.setattr(modal_app, "collect_evaluation_modal", submit)
    monkeypatch.setattr(spend, "reserve", reserve)
    asyncio.run(runner.practice(name, [runner.v1]))
    args = ["--backend", "modal", "--out", str(path.parent), "--policy", runner.v1, "--wandb", "disabled"]
    assert evaluate.main(args) is None
    assert evaluate.main([*args, "--protocol", "stage", "--lock", str(module.LOCKS / "practice.json")]) is None
    submit.assert_not_called()
    reserve.assert_not_called()
    assert path.read_bytes() == data
    assert not stage_failure_path.exists()


def test_standalone_launchers_refuse_stage1_destinations(tmp_path, monkeypatch, stage_failure_path):
    from unittest.mock import Mock

    from core import evaluate, protocols
    from infra import modal_app, modal_posttrain, modal_sft, spend
    from methods import sft

    monkeypatch.setattr(protocols, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("MICROVLA_STAGE1_STEP", raising=False)
    pack = Mock(side_effect=AssertionError("attempted packing for a Stage 1 destination"))
    reserve = Mock(side_effect=AssertionError("attempted spend reservation for a Stage 1 destination"))
    monkeypatch.setattr(modal_app, "_mount_policies", pack)
    monkeypatch.setattr(modal_posttrain, "build_rollout_pack", pack)
    monkeypatch.setattr(modal_posttrain, "cached_demo_pack", pack)
    monkeypatch.setattr(sft, "pack_subset", pack)
    monkeypatch.setattr(modal_posttrain, "reserve", reserve)
    monkeypatch.setattr(modal_sft, "reserve", reserve)
    monkeypatch.setattr(spend, "reserve", reserve)

    out = tmp_path / "runs/stage1/new-trial"
    for launch, args in (
        (evaluate.main, ["--backend", "modal", "--policy", "tiny:v1.pt"]),
        (modal_posttrain.main, ["--mode", "rft", "--base", "tiny:v1.pt", "--steps", "1"]),
        (modal_sft.cli, ["--demos-per-task", "1"]),
    ):
        with pytest.raises(ValueError, match="Stage 1 trial destinations require scripts/stage1_run.sh"):
            launch([*args, "--out", str(out)])
    pack.assert_not_called()
    reserve.assert_not_called()
    assert not out.exists()
    assert not stage_failure_path.exists()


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
    assert active == {"stage-lock", "verify", "power-a7", "tests"}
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
    publications = [analysis_publication(final, digest, seed) for seed in range(5)]
    assert [publication_complete(path) for path in publications] == [True, True, True, False, True]
    marker.unlink()
    succeeded(runner("final"))
    assert phase_done.is_file() and step_done.is_file()
    assert all(publication_complete(path) for path in publications)

    publications[3].unlink()
    (analysis_state / publications[3].name).write_text("online\n")  # Legacy receipt has no results digest.
    failed_publication()
