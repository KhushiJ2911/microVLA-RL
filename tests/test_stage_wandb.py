from contextlib import contextmanager, nullcontext
from importlib import import_module
from itertools import count
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import evaluate, protocols, stage_audit, stage_evidence, stage_wandb as wb
from core.policies import checkpoint_digest, read_tiny, torch_save
from core.stage_reporting import pool_payload
from infra import modal_app, modal_demo_cache, modal_posttrain, modal_sft, modal_wandb, spend
from infra.spend import SpendRefused
from methods import progress, recap, sft
from scripts import posttrain
from test_evaluate import final_stage, modal_workers, stage_fixture  # noqa: F401
from test_posttrain import synthetic_replay  # noqa: F401


@pytest.fixture
def tracker(tmp_path, monkeypatch):
    state = SimpleNamespace(runs=[], fail_online=False, upload_online=modal_wandb.upload_online)

    def init(**options):
        history = []
        state.runs.append((options, history))
        if options["mode"] == "offline":
            (Path(options["dir"]) / "wandb" / "offline-run-mocked").mkdir(parents=True, exist_ok=True)

        def log(event):
            if state.fail_online and options["mode"] == "online":
                raise RuntimeError("mock SDK log failure")
            history.append(event)

        return SimpleNamespace(log=log, finish=lambda **_: None, define_metric=lambda *_args, **_kwargs: None)

    sdk = SimpleNamespace(init=init, Settings=dict, Table=dict, Histogram=dict,
                          Video=lambda path, **options: dict(path=path, **options),
                          plot=SimpleNamespace(line_series=dict))
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    monkeypatch.setattr(wb, "subprocess", SimpleNamespace(check_output=lambda *_args, **_kwargs: "test-git-commit\n"))
    monkeypatch.setattr(modal_wandb, "upload_online", lambda payload, _: wb.upload(payload, tmp_path, "online"))
    return state


def metric_keys(history):
    return set().union(*(event.keys() for event in history))


def test_stage_wandb_saves_metric_journal_if_both_uploads_raise(tmp_path, tracker, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("SDK startup failed")

    monkeypatch.setattr(sys.modules["wandb"], "init", fail)
    args = SimpleNamespace(wandb="online")
    run = wb.identity("collection", "euler", 0)
    wb.publish(args, tmp_path, lambda: (run, {"test": True}, [{"pool/task_0/success_rate": .5}]))
    directory = tmp_path / "wandb"
    journal = json.loads((directory / f"{run['name']}.json").read_text())
    assert journal["events"] == [{"pool/task_0/success_rate": .5}]
    receipt = json.loads((directory / f"{run['name']}.receipt.json").read_text())
    assert receipt["mode"] == "journal" and len(receipt["warnings"]) == 2


def test_wandb_stop_during_app_startup_falls_back_locally(tmp_path, tracker, monkeypatch, stage_failure_path, fake_receipt):
    class Image:
        def with_options(self, *_args, **_kwargs):
            return self

        pip_install = env = add_local_python_source = with_options

    @contextmanager
    def cold_setup():
        assert not stage_failure_path.exists()
        spend.record_failure("sibling gate failed", step="practice")
        yield

    def remote(*_):
        pytest.fail("W&B attempted a paid upload after the shared failure was recorded")

    app = SimpleNamespace(name="test-wandb", run=cold_setup,
                          function=lambda **_: lambda _: SimpleNamespace(remote=remote))
    modal = SimpleNamespace(App=lambda _: app, Image=SimpleNamespace(debian_slim=lambda **_: Image()))
    monkeypatch.setattr(modal_app, "import_modal", lambda: modal)
    monkeypatch.setattr(modal_sft, "wandb_secrets", lambda _: [])
    monkeypatch.setattr(spend, "reserve", lambda *_, **__: nullcontext(fake_receipt))
    monkeypatch.setattr(modal_wandb, "upload_online", tracker.upload_online)
    args = SimpleNamespace(wandb="online")
    run = wb.identity("practice", "practice", 0)
    publication = tmp_path / "publication.done"
    wb.publish(args, tmp_path, lambda: (run, {}, [{"gate": True}]), publication=publication)
    (options, events), = tracker.runs
    assert options["mode"] == "offline" and events == [{"gate": True}]
    assert publication.read_text() == "offline\n"
    receipt = json.loads((tmp_path / "wandb" / f"{run['name']}.receipt.json").read_text())
    assert "SpendRefused" in receipt["warnings"][0]


@pytest.fixture
def stage_fit_cli(tmp_path, synthetic_replay, monkeypatch, fake_receipt):
    from train import Config, MicroVLA

    base, _, rollouts, data = synthetic_replay
    checkpoint, _ = read_tiny(base)
    checkpoint["config"]["horizon"] = 16
    checkpoint["meta"] = {"demo_episode_ids": [0]}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = MicroVLA(Config(**checkpoint["config"]))
        with torch.no_grad():
            model.final_norm.modulation.weight.normal_()
            model.action_out.weight.mul_(2)
    checkpoint["model"] = model.state_dict()
    meta = dict(complete=True, image_size=checkpoint["config"]["image_size"], frames=3,
                val_episodes=[], norm=checkpoint["norm"], tokenizer=checkpoint["tokenizer"],
                identity=dict(tasks=["pick"], episodes=[dict(episode_index=0, tasks=["pick"], offset=0, length=3)]))
    meta["fingerprint"] = checkpoint["cache_fingerprint"] = modal_demo_cache.manifest_fingerprint(meta)
    torch_save(base, checkpoint)
    base_hash = checkpoint_digest(base)
    monkeypatch.setattr(protocols, "V1_SHA256", base_hash)
    monkeypatch.setattr(protocols, "TASKS", range(1))
    monkeypatch.setattr(protocols, "FINAL_PER_TASK", 4)
    locks = protocols.stage_locks(list(range(50)), {}, protocols.FINAL_PER_TASK)
    locks_dir = tmp_path / "locks"
    protocols.write_stage_locks(locks_dir, locks)

    episodes, digests = [], {}
    recorded = {**data, **{name: np.zeros((3, *shape), dtype=bool if name == "bowl_pad_contacts" else float)
                           for name, shape in progress.FIELDS.items()},
                "proposal": np.pad(data["proposal"], ((0, 0), (0, 11), (0, 0))),
                "behavior_sha256": base_hash}
    for reset in range(6):
        path = rollouts / f"recorded-{reset}.npz"
        success = bool(reset % 2)
        np.savez_compressed(path, **dict(recorded, reset_seed=reset, reward=np.array([0, 0, success])))
        episodes.append(recap.Episode(str(path), 0, reset, base_hash, success, 3, 12, 220))
        digests[path.name] = checkpoint_digest(path)
    # Start at the validated recording boundary and use the real launcher packs and worker replay.
    monkeypatch.setattr(modal_posttrain, "read_stage_pool", lambda *_, **__: (episodes, "pool", digests))
    monkeypatch.setattr(modal_posttrain, "stage_recording", lambda *_: (episodes[::-1], {"sha256": "gates"}))
    cache = tmp_path / "cache"
    cache.mkdir()
    arrays = sft.mv.open_arrays(cache, meta, "w+")
    arrays["frame"][:] = np.arange(3)
    for array in arrays.values():
        array.flush()
    (cache / "manifest.json").write_text(json.dumps(meta))
    monkeypatch.setenv("MICROVLA_DEMO_PACK_CACHE", str(tmp_path / "demo-packs"))

    # Make two optimizer steps enough to exercise the real flip gate on the tiny model.
    monkeypatch.setitem(modal_posttrain.OFFLINE_SETTINGS, "steps", 2)
    monkeypatch.setitem(modal_posttrain.OFFLINE_SETTINGS, "batch_size", 4)
    monkeypatch.setitem(protocols.STAGE_RECAP_CRITIC, "value_steps", 2)
    monkeypatch.setattr(protocols, "STAGE_RECAP_LABEL_LR", .1)
    monkeypatch.setattr(recap, "GATE_DECISIONS", 8)
    train = posttrain.train

    def train_on_cpu(args):
        args.device, args.fp32, args.threads = "cpu", True, 2
        return train(args)

    monkeypatch.setattr(posttrain, "train", train_on_cpu)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test CPU")
    remote_data = tmp_path / "mounted"
    remote_data.mkdir()
    monkeypatch.setattr(modal_posttrain, "REMOTE_DATA", remote_data)
    charges, submissions = [], []
    fake_receipt.succeeded.side_effect = charges.append
    monkeypatch.setattr(modal_posttrain, "reserve", lambda *_, **__: nullcontext(fake_receipt))

    class Image:
        def __init__(self):
            self.mounts = []

        def apt_install(self, *_):
            return self

        add_local_python_source = apt_install

        def add_local_file(self, source, dest, **_):
            if Path(dest).parent == remote_data:
                self.mounts.append((source, dest))
            return self

    def function(*, image, timeout, **_):
        assert timeout == modal_posttrain.GPU_TIMEOUT

        def decorate(worker):
            def remote(*args):
                submissions.append(args)
                for source, dest in image.mounts:
                    shutil.copyfile(source, dest)
                return worker(*args)

            return SimpleNamespace(remote=remote)

        return decorate

    app = SimpleNamespace(name="microvla-posttrain", function=function, run=nullcontext)
    monkeypatch.setattr(modal_app, "import_modal", lambda: SimpleNamespace(App=lambda _: app, enable_output=nullcontext))
    monkeypatch.setattr(modal_sft, "training_image", lambda *_: Image())
    cli = ["--base", f"tiny:{base}", "--pool", str(rollouts), "--locks", str(locks_dir),
           "--gate-decisions", str(rollouts), "--demo-cache", str(cache), "--mode", "recap-time-potential",
           "--seed", "100", "--steps", "2", "--value-steps", "2", "--batch-size", "4",
           "--freeze", "vision+prefix", "--ema", ".999", "--lr", "0.0001", "--label-lr", "0.1"]
    return cli, charges, app, submissions


def test_stage_fit_is_byte_identical_with_logging_and_offline_fallback(tmp_path, stage_fit_cli, tracker, monkeypatch):
    cli, charges, _, _ = stage_fit_cli
    out = tmp_path / "fit"
    artifacts, compute_receipts, heldout_losses, heldout_forwards = [], [], [], []
    bce = recap.F.binary_cross_entropy_with_logits
    forward = recap.ValueHead.forward

    def observe_bce(*args, **kwargs):
        loss = bce(*args, **kwargs)
        if not torch.is_grad_enabled():
            heldout_losses.append(loss.item())
        return loss

    def observe_forward(head, features, context):
        if not torch.is_grad_enabled():
            heldout_forwards.append(len(features))
        return forward(head, features, context)

    monkeypatch.setattr(recap.F, "binary_cross_entropy_with_logits", observe_bce)
    monkeypatch.setattr(recap.ValueHead, "forward", observe_forward)
    loss_histories = []
    for mode, fail_online, tick in (("disabled", False, 1), ("online", False, 2), ("online", True, 3)):
        tracker.fail_online = fail_online
        path = out / "latest.pt"
        path.unlink(missing_ok=True)
        ticks = count(0, tick)
        clock = SimpleNamespace(perf_counter=ticks.__next__)
        monkeypatch.setattr(modal_posttrain, "time", clock)
        monkeypatch.setattr(posttrain, "time", clock)
        heldout_losses.clear()
        heldout_forwards.clear()
        receipt = modal_posttrain.main([*cli, "--out", str(out), "--wandb", mode])
        assert receipt["qualifying"] and receipt["checkpoint_sha256"] == checkpoint_digest(path)
        assert receipt["demo_cache_admission"] == "fingerprint"
        assert {"gpu_seconds", "modal_cost", "rollout_pack_seconds"}.isdisjoint(receipt)
        assert len(heldout_forwards) == protocols.STAGE_RECAP_CRITIC["critic_folds"]
        assert "zero_update_bit_identical" in (out / "train.log").read_text()
        artifacts.append((path.read_bytes(), (out / "training.json").read_bytes()))
        compute_receipts.append(json.loads((out / "compute.json").read_bytes()))
        loss_histories.append(heldout_losses.copy())
    assert artifacts[0] == artifacts[1] == artifacts[2]
    assert loss_histories[0] == loss_histories[1] == loss_histories[2]
    assert len(loss_histories[0]) == protocols.STAGE_RECAP_CRITIC["critic_folds"]
    assert len({receipt["gpu_seconds"] for receipt in compute_receipts}) == 3
    assert len({receipt["rollout_pack_seconds"] for receipt in compute_receipts}) == 3
    assert charges == [receipt["modal_cost"] for receipt in compute_receipts]
    assert [options["mode"] for options, _ in tracker.runs] == ["online", "online", "offline"]
    options, history = tracker.runs[-1]
    assert options["entity"] == wb.ENTITY and options["project"] == wb.PROJECT
    assert options["group"] == "stage1/pilot" and options["name"] == "recap-time-potential-pilot-lr0.0001-seed100"
    assert options["config"]["method_label"] == "RECAP + time-only progress (control)"
    assert {"git_commit", "lock_sha256s", "v1_sha256", "phi_code_sha256", "pool_sha256", "demo_pack_sha256",
            "cli_args"} <= options["config"].keys()
    assert {"policy/flow_matching_loss", "policy/demo_flow_matching_loss", "policy/rollout_flow_matching_loss",
            "policy/lr", "policy/grad_norm", "policy/ema_decay", "policy/label_embed_norm", "compute/gpu_seconds",
            "compute/gpu_seconds_cap", "critic/fold_0/train_loss", "critic/fold_1/heldout_loss", "critic/oof_auc",
            "critic/baseline_oof_brier", "recap/task_0/threshold", "recap/task_0/positive_rate", "recap/phi/values",
            "recap/phi_p/values",
            "recap/label_flip", "fit/does_it_move", "gates/passed"} <= metric_keys(history)
    assert len([event for event in history if "policy/step" in event]) == 2
    first_step, fold_event = [event for event in history if "critic/fold_1/step" in event]
    assert first_step["critic/fold_1/step"] == 1 and "critic/fold_1/heldout_loss" not in first_step
    assert fold_event["critic/fold_1/step"] == 2
    assert fold_event["critic/fold_1/heldout_loss"] == loss_histories[-1][1]
    assert history[-1]["compute/completed_gpu_seconds"] == compute_receipts[-1]["gpu_seconds"]
    assert len(list((out / "wandb").glob("offline-run-*"))) == 1
    warning, = (out / "wandb").glob("*.receipt.json")
    assert "Replaying offline" in json.loads(warning.read_text())["warnings"][0]


@pytest.mark.parametrize("admission", [None, "unknown", "fingerprint", "content"])
def test_stage_fit_reuse_requires_cache_admission(tmp_path, final_stage, monkeypatch, admission):
    out = tmp_path / "sft-continue-100-400-0.0001"
    checkpoint = out / "latest.pt"
    receipt_path = out / "training.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["config"].update(modal_posttrain.OFFLINE_SETTINGS, demo_frac=1.)
    if admission is None:
        del receipt["demo_cache_admission"]
    else:
        receipt["demo_cache_admission"] = admission
    receipt_path.write_text(json.dumps(receipt))
    (out / "train.log").touch()
    (out / "compute.json").write_text("{}")
    monkeypatch.setenv("MICROVLA_STAGE1_STATE", str(tmp_path / "fit-state"))
    monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(tmp_path / "failure.json"))
    monkeypatch.setattr(modal_app, "import_modal", lambda: None)
    monkeypatch.setattr(modal_posttrain, "stage_demo_ids", lambda *_: pytest.fail("Reopened the demo cache"))
    args = ["--base", final_stage.base, "--pool", "pool", "--gate-decisions", "practice",
            "--locks", str(tmp_path / "locks"), "--mode", "sft-continue", "--seed", "100", "--steps", "400",
            "--batch-size", "64", "--freeze", "vision+prefix", "--ema", ".999", "--wandb", "disabled",
            "--out", str(out)]
    if admission in ("fingerprint", "content"):
        lineage, _ = stage_evidence.read_training(checkpoint, checkpoint_digest(checkpoint))
        assert lineage["demo_cache_admission"] == admission
        assert modal_posttrain.main(args) == receipt
    else:
        with pytest.raises(ValueError, match="valid demo_cache_admission"):
            modal_posttrain.main(args)


@pytest.mark.parametrize("mode", ["disabled", "online"])
def test_stage_fit_over_gpu_cap_records_compute_and_rejects_checkpoint(
        tmp_path, stage_fit_cli, tracker, monkeypatch, mode, fake_receipt):
    cli, charges, _, _ = stage_fit_cli
    out = tmp_path / "over-cap"
    ticks = count(0, modal_posttrain.GPU_TIMEOUT)
    clock = SimpleNamespace(perf_counter=ticks.__next__)
    monkeypatch.setattr(modal_posttrain, "time", clock)
    monkeypatch.setattr(posttrain, "time", clock)
    with pytest.raises(SystemExit, match="GPU time"):
        modal_posttrain.main([*cli, "--out", str(out), "--wandb", mode])
    compute = json.loads((out / "compute.json").read_bytes())
    receipt = json.loads((out / "training.json").read_bytes())
    assert compute["gpu_seconds"] > modal_posttrain.GPU_TIMEOUT
    fake_receipt.assert_called_once_with(compute["modal_cost"])
    assert not charges
    assert not receipt["qualifying"] and not (out / "latest.pt").exists()


def test_failed_fit_records_stop_before_local_telemetry(tmp_path, stage_fit_cli, tracker, monkeypatch):
    cli, charges, app, _ = stage_fit_cli
    out = tmp_path / "failed-fit"
    runner = tmp_path / ".stage1-runner"
    state = runner / "steps" / "pilot-recap-time-potential"
    failure = tmp_path / "failure.json"
    monkeypatch.setenv("MICROVLA_STAGE1_STATE", str(state))
    monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(failure))
    monkeypatch.setenv("MICROVLA_STAGE1_PHASE", "pilot-a")
    monkeypatch.setattr(recap, "ActionGates", lambda *_: SimpleNamespace(zero_update=False))

    def assert_marker():
        record = json.loads(failure.read_bytes())
        assert (record["phase"], record["step"], record["status"]) == ("pilot-a", state.name, 1)
        assert "zero-update actions" in record["error"]

    @contextmanager
    def observe_app_exit():
        yield
        assert_marker()

    write = modal_posttrain.atomic_write

    def observe_write(path, mode):
        if path == state / "fit-telemetry.json":
            assert_marker()
        return write(path, mode)

    upload = wb.upload

    def observe_upload(payload, directory, mode):
        assert_marker()
        assert mode == "offline"
        upload(payload, directory, mode)

    def reject_online(*_):
        pytest.fail("A failed gate attempted an online upload")

    monkeypatch.setattr(app, "run", observe_app_exit)
    monkeypatch.setattr(modal_posttrain, "atomic_write", observe_write)
    monkeypatch.setattr(wb, "upload", observe_upload)
    monkeypatch.setattr(modal_wandb, "upload_online", reject_online)
    with pytest.raises(SystemExit, match="zero-update actions"):
        modal_posttrain.main([*cli, "--out", str(out), "--wandb", "online"])
    assert not charges
    assert not (out / "latest.pt").exists()
    assert json.loads((out / "training.json").read_bytes())["gates"]["passed"] is False
    (options, history), = tracker.runs
    assert options["mode"] == "offline" and history[-1]["gates/passed"] is False


def test_fit_blocks_submission_when_stop_marker_appears_during_setup(tmp_path, stage_fit_cli, monkeypatch):
    cli, charges, app, submissions = stage_fit_cli
    marker = tmp_path / "failure.json"
    monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(marker))

    @contextmanager
    def cold_setup():
        assert not marker.exists()
        marker.touch()
        yield

    monkeypatch.setattr(app, "run", cold_setup)
    with pytest.raises(SpendRefused, match="blocked by .*failure.json"):
        modal_posttrain.main([*cli, "--out", str(tmp_path / "blocked-fit"), "--wandb", "disabled"])
    assert not submissions and not charges


def test_sampler_evaluation_receipt_is_byte_identical_with_logging(tmp_path, monkeypatch, modal_workers, tracker):
    base, _ = stage_fixture(tmp_path, monkeypatch)
    out = tmp_path / "sampler"
    args = ["--protocol", "stage", "--lock", str(tmp_path / "locks/practice.json"), "--compare-sde",
            "--policy", base, "--out", str(out)]
    paths = [out / name for name in ("summary.json", "results.jsonl", "arms.json", "lock.json")]
    expected = evaluate.main([*args, "--wandb", "disabled"])
    artifacts = [path.read_bytes() for path in paths]
    tracker.fail_online = True
    assert evaluate.main([*args, "--wandb", "online"]) == expected
    assert [path.read_bytes() for path in paths] == artifacts
    assert len(modal_workers.calls) == protocols.PRACTICE_PER_TASK * len(protocols.TASKS)
    options, history = tracker.runs[-1]
    assert options["mode"] == "offline" and options["group"] == "stage1/pilot"
    assert options["config"]["cli_argv"] == [*args, "--wandb", "online"]
    assert history[0]["practice/pool_sampler_parity/passed"]
    assert history[0]["practice/parity_difference"] == 0.
    assert len(history[0]["practice/success_by_task"]["data"]) == 2 * len(protocols.TASKS)
    assert list((out / "wandb").glob("*.receipt.json"))


def test_failed_selection_gate_records_failure_before_offline_upload(
        final_stage, tracker, monkeypatch, stage_failure_path):
    candidate = final_stage.selection.with_name("candidate.json")
    monkeypatch.setattr(protocols, "STAGE_SELECTION", candidate)

    def fail(*_args, **_kwargs):
        raise ValueError("Stage 1 zero-step rollout parity failed")

    upload = wb.upload

    def observe_upload(payload, directory, mode):
        record = json.loads(stage_failure_path.read_text())
        assert record["step"] == "freeze-selection" and "zero-step rollout parity failed" in record["error"]
        assert mode == "offline"
        upload(payload, directory, mode)

    monkeypatch.setattr(stage_evidence, "selection_from_practice", fail)
    monkeypatch.setattr(wb, "upload", observe_upload)
    with pytest.raises(ValueError, match="zero-step rollout parity failed"):
        evaluate.main([*final_stage.freeze, "--wandb", "online"])
    assert len(tracker.runs) == 1 and not candidate.exists()


def test_completed_final_analysis_resumes_only_unpublished_seeds(
        final_stage, modal_workers, tracker, monkeypatch, stage_failure_path):
    final = final_stage.out
    report = final / "analysis.json"
    analysis = import_module("experiments.05_comparison.analysis")
    monkeypatch.setattr(analysis, "analyze", lambda *args, original=analysis.analyze, **kwargs:
                        original(*args, replicates=20, **kwargs))
    args = ["--results", str(final / "results.jsonl"), "--out", str(report)]
    with pytest.raises(FileNotFoundError):
        analysis.main([*args, "--wandb", "online"])
    stage_failure_path.unlink()
    evaluate.main([*final_stage.args, "--wandb", "online"])
    assert tracker.runs == []
    disabled_result = analysis.main([*args, "--wandb", "disabled"])
    before = report.read_bytes()
    upload_online = modal_wandb.upload_online

    def interrupted_upload(payload, cap):
        upload_online(payload, cap)
        if payload["identity"]["group"] == "stage1/seed3":
            raise KeyboardInterrupt

    monkeypatch.setattr(modal_wandb, "upload_online", interrupted_upload)
    with pytest.raises(KeyboardInterrupt):
        analysis.main([*args, "--wandb", "online"])
    assert [options["group"] for options, _ in tracker.runs] == [f"stage1/seed{s}" for s in range(4)]
    results_digest = checkpoint_digest(final / "results.jsonl")
    assert not wb.publication_complete(wb.analysis_publication(final, results_digest, 3))
    assert report.read_bytes() == before
    assert json.loads(stage_failure_path.read_text())["status"] == 130
    stage_failure_path.unlink()

    state = final.parent / "imported-analysis-state"
    state.mkdir()
    (state / "prior-output").touch()
    monkeypatch.setenv("MICROVLA_STAGE1_STATE", str(state))
    monkeypatch.setattr(modal_wandb, "upload_online", upload_online)
    assert analysis.main([*args, "--wandb", "online"]) == disabled_result
    assert analysis.main([*args, "--wandb", "online"]) == disabled_result
    assert report.read_bytes() == before
    attempts = [0, 1, 2, 3, 3, 4]
    assert [options["group"] for options, _ in tracker.runs] == [f"stage1/seed{s}" for s in attempts]
    for (options, _), seed in zip(tracker.runs, attempts, strict=True):
        expected_id = analysis.sha256(f"{results_digest}:{seed}".encode()).hexdigest()[:32]
        assert options["id"] == expected_id and options["resume"] == "allow"
        assert wb.publication_complete(wb.analysis_publication(final, results_digest, seed))
    for _, history in tracker.runs:
        event, = history
        assert {"final/arm/v1/raw_success_rate", "final/arm/recap/strict_success_rate",
                "final/arm/recap/persistent_success_rate", "final/arm/recap/gripper_flip_rate",
                "final/paired/main", "final/paired/descriptive"} <= event.keys()
        assert len(event["final/paired/main"]["data"]) == 5
        assert len(event["final/paired/descriptive"]["data"]) == 4
        assert event["final/paired/descriptive"]["data"][2][0] == "RECAP + time-only progress (control)"
    videos = [value["path"] for _, history in tracker.runs for key, value in history[0].items()
              if key.startswith("final/audit/")]
    index = final / stage_audit.SELECTION_PATH
    assert set(videos) == {str(index.parent / row["video"]) for row in json.loads(index.read_bytes())["episodes"]}


def test_standalone_analysis_requires_every_seed_receipt(final_stage, modal_workers, tracker, monkeypatch,
                                                        stage_failure_path, capsys):
    final = final_stage.out
    evaluate.main(final_stage.args)
    capsys.readouterr()
    analysis = import_module("experiments.05_comparison.analysis")
    monkeypatch.setattr(analysis, "analyze", lambda *args, original=analysis.analyze, **kwargs:
                        original(*args, replicates=20, **kwargs))

    def payload(_args, _final, _selection, _report, _arms, _rows, _expected, seed, _digest):
        if seed == 3:
            raise OSError("injected publication failure")
        if seed > 3:
            assert json.loads(stage_failure_path.read_text())["step"] == "analysis"
        return wb.identity("analysis", "final", seed), {}, [{"seed": seed}]

    monkeypatch.setattr(analysis, "final_logging_payload", payload)
    results = final / "results.jsonl"
    report = final / "analysis.json"
    results_digest = checkpoint_digest(results)
    with pytest.raises(RuntimeError, match=r"publication receipts for seeds \[3\]"):
        analysis.main(["--results", str(results), "--out", str(report)])
    assert report.is_file() and f"Wrote {report}" not in capsys.readouterr().out
    assert wb.missing_analysis_publications(final, results_digest) == [3]
    assert [(events[0]["seed"], options["mode"]) for options, events in tracker.runs] == [
        (0, "online"), (1, "online"), (2, "online"), (4, "offline")]


def test_pool_phi_curves_keep_outcomes_replicas_and_ranked_clips(tmp_path, tracker):
    locks = protocols.stage_locks(list(range(50)), {}, protocols.FINAL_PER_TASK)
    lock = dict(locks["pools"]["pools"]["100"], jobs=[{"replica_id": 0}, {"replica_id": 1}])
    trace = tmp_path / "progress.npz"
    np.savez(trace, **{name: np.zeros((2, *shape), dtype=bool if name == "bowl_pad_contacts" else float)
                       for name, shape in progress.FIELDS.items()})
    episodes = [recap.Episode(str(trace), 0, 1, "v1", success, 2, 10, 220) for success in (True, False)]
    receipt = dict(sha256="pool", per_task={"0": {"episodes": 2, "successes": 1}},
                   top_phi_failures=[dict(task_id=0, start=1, replica_id=1, video="failed.mp4", peak_phi=.1, decision=0)])
    args = SimpleNamespace(out=tmp_path, practice=False, sampler="flow-sde", wandb="online")
    wb.publish(args, tmp_path, lambda: pool_payload(args, locks, lock, episodes, receipt))
    options, history = tracker.runs[0]
    assert options["group"] == "stage1/pilot"
    event, = history
    assert event["pool/task_0/success_rate"] == .5
    assert event["pool/task_0/replica_0_count"] == event["pool/task_0/replica_1_count"] == 1
    assert {"pool/task_0/episode_length", "pool/task_0/phi/success", "pool/task_0/phi/failure",
            "pool/top_phi_failure/1"} <= event.keys()
    assert len(event["pool/task_0/phi/failure/points"]["data"]) == 2
