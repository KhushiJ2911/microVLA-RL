from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from methods import grpo
from infra import modal_app
from infra import modal_posttrain
from infra import modal_sft
from infra.spend import SpendRefused
from scripts import rl_loop
from infra.modal_posttrain import build_rollout_pack, cached_demo_pack
from scripts.rl_loop import SUITE, metrics_for, mixed_group_signal, run_loop, total_cost
from core.rollout import Results, job_key, make_jobs, read_trajectory, trajectory_bytes
from methods.sft import PinnedBatches, pack_manifest, pack_subset, training_batches
from test_sft import demo_cache


def episode(task, success):
    return trajectory_bytes(dict(images=np.zeros((2, 2, 3, 8, 8), np.uint8),
                                 state=np.zeros((2, 8), np.float32), tokens=np.zeros((2, 3), np.int64),
                                 proposal=np.arange(2 * 16 * 7, dtype=np.float16).reshape(2, 16, 7), task_id=np.full(2, task),
                                 reward=np.array([0, int(success)]), done=np.array([False, True]),
                                 executed_actions=np.zeros((2, 4, 7), np.float32), m=np.array([4, 2])))


def test_random_offset_and_resume_keys(tmp_path):
    legacy = make_jobs(SUITE, [0], "random:2", 7)
    shifted = make_jobs(SUITE, [0], "random:2-3", 7)
    assert legacy == make_jobs(SUITE, [0], "random:0-1", 7)
    assert [job["init"] for job in shifted] == [("random", 2), ("random", 3)]
    spec = "test:policy"
    with Results(tmp_path) as results:
        for job in legacy:
            results.commit(dict(job, policy_spec=spec, success=True, checkpoint_sha256=None))
    with Results(tmp_path) as results:
        assert list(results.pending(spec, legacy + shifted)) == shifted
        assert set(results.rows).isdisjoint(job_key(spec, job) for job in shifted)
    for inits in ("random:0", "random:4-3", "random:2-4294967296"):
        with pytest.raises(ValueError, match="random:START-END"):
            make_jobs(SUITE, [0], inits, 7)


def test_rollout_pack_keeps_complete_success_episodes(tmp_path):
    shards = tmp_path / "shards"
    shards.mkdir()
    (shards / "success.npz").write_bytes(episode(0, True))
    (shards / "failure.npz").write_bytes(episode(1, False))
    packed = tmp_path / "pack.zip"
    stats = build_rollout_pack([shards], "rft", packed)
    assert stats == dict(rollout_episodes=1, kept_decisions=2, rollout_pack_bytes=packed.stat().st_size,
                         trained_shard_ids=["success.npz"],
                         trained_shard_sha256={"success.npz": sha256((shards / "success.npz").read_bytes()).hexdigest()})
    with ZipFile(packed) as pack:
        assert len(pack.namelist()) == 1
        from core.replay import RolloutReplay

        assert pack.read(pack.namelist()[0]) == (shards / "success.npz").read_bytes()
        remote = tmp_path / "remote"
        pack.extractall(remote)
        replay = RolloutReplay([remote], "rft")
        _, proposal, _ = replay.sample(1, np.random.default_rng(1))[0]
        assert proposal.shape == (16, 7)
        np.testing.assert_array_equal(proposal, np.arange(16 * 7).reshape(16, 7))
    assert build_rollout_pack([shards], "all", packed)["kept_decisions"] == 4
    assert build_rollout_pack([shards], "awr", packed)["kept_decisions"] == 4
    assert build_rollout_pack([shards], "demo", packed)["kept_decisions"] == 0


def loop_args(tmp_path):
    base = tmp_path / "base.pt"
    base.write_bytes(b"mock base")
    return SimpleNamespace(base=f"tiny:{base}", out=tmp_path / "loop", demo_cache=tmp_path,
                           mode="rft", rounds=2, episodes_per_task=2, steps=1, lr=1e-4, batch_size=2,
                           freeze="none", ema=None, demo_frac=.25, replay_demos_per_task=5,
                           seed=7, eval_noise_seed=0, save_every=50, dev_inits="bench:10",
                           train_from="current", include_previous=True, gpu="L4",
                           budget=10., group="test", wandb="disabled")


def modal_mocks():
    collected, trained = [], []

    def collect(results, spec, jobs, *, record, success_only, **_):
        pending = list(results.pending(spec, jobs, record, success_only))
        collected.append((results.out.name, spec, pending))
        digest = sha256(Path(spec[5:]).read_bytes()).hexdigest()
        for job in pending:
            success = job["replica_id"] < 2 if "replica_id" in job else job["task_id"] % 2 == 0
            shard = episode(job["task_id"], success) if record and (success or not success_only) else None
            results.commit(dict(job, policy_spec=spec, checkpoint_sha256=digest, success=success, policy_calls=14 if "group_id" in job else 2,
                                modal_cost=.01, settled_pose_sha256="poses", settled_obs_sha256="obs"), shard)

    def train(args, *, quiet):
        trained.append(args)
        # The mock collector writes legacy shards. GRPO pack fields are covered separately.
        mode = "all" if args.mode == "grpo" else args.mode
        stats = build_rollout_pack(args.rollouts, mode, args.out.parent / "pack.zip", quiet=quiet)
        stats.update(modal_cost=.2, gpu_seconds=1., replay_episode_ids=[1, 5, 9])
        if args.mode == "awr":
            stats["awr_metrics"] = {"value/heldout_brier": .1, "value/task_mean_brier": .2, "weights/mean": 1.}
        args.out.mkdir()
        (args.out / "training.json").write_text(json.dumps(stats))
        (args.out / "train.log").write_text("mock training")
        (args.out / "latest.pt").write_bytes(b"mock checkpoint")
        return stats

    return collect, train, collected, trained


def test_loop_resumes_missing_episodes_and_reuses_training_receipt(tmp_path):
    args = loop_args(tmp_path)
    collect, train, collected, trained = modal_mocks()

    def interrupt_collection(results, spec, jobs, **kwargs):
        collect(results, spec, jobs[:3], **kwargs)
        raise InterruptedError

    with pytest.raises(InterruptedError):
        run_loop(args, collect=interrupt_collection, train=train)

    def interrupt_after_training(settings, **kwargs):
        train(settings, **kwargs)
        raise InterruptedError

    with pytest.raises(InterruptedError):
        run_loop(args, collect=collect, train=interrupt_after_training)
    assert [len(entry[2]) for entry in collected] == [3, 17]
    assert len(trained) == 1

    state = run_loop(args, collect=collect, train=train)
    assert [entry[0] for entry in collected] == ["collect", "collect", "dev", "collect", "dev"]
    assert len(trained) == 2
    first_checkpoint = str(trained[0].out / "latest.pt")
    assert trained[0].base == args.base
    assert trained[1].base == collected[3][1] == f"tiny:{first_checkpoint}"
    assert trained[1].rollouts[0] == trained[0].rollouts[0]
    assert {job["init"][1] for job in collected[3][2]} == {2, 3}
    assert {job["noise_seed"] for job in collected[3][2]} == {8}
    assert collected[2][2] == collected[4][2]
    assert metrics_for(state, 1)["rollouts_used_so_far"] == 20
    assert metrics_for(state, 1)["kept_decisions"] == 40
    assert total_cost(state) == pytest.approx(1.)
    assert run_loop(args, collect=collect, train=train) == state
    assert len(collected) == 5 and len(trained) == 2


def test_loop_budget_stops_between_stages_and_can_be_raised(tmp_path):
    args = loop_args(tmp_path)
    args.rounds, args.budget = 1, .1
    collect, train, collected, trained = modal_mocks()
    state = run_loop(args, collect=collect, train=train)
    assert list(state["rounds"][0]) == ["collect"]
    assert total_cost(state) == pytest.approx(.2)
    assert not trained
    args.budget = .45
    state = run_loop(args, collect=collect, train=train)
    assert state["rounds"][0]["logged"]
    assert [entry[0] for entry in collected] == ["collect", "dev"]
    assert len(trained) == 1
    assert total_cost(state) == pytest.approx(.5)


def test_grouped_controls_share_the_right_batches_and_resume(tmp_path):
    args = loop_args(tmp_path)
    args.mode, args.rounds, args.include_previous = "grpo", 1, False
    args.groups_per_task = args.hard_groups_per_task = 1
    args.min_mixed_groups = 6
    collect, train, collected, trained = modal_mocks()
    source = args.out
    run_loop(args, collect=collect, train=train)
    matched = SimpleNamespace(**(vars(args) | dict(mode="rft", rounds=2, out=tmp_path / "matched",
                                                  rft_from_grpo_data=source)))
    first = run_loop(matched, collect=collect, train=train)
    assert first["rounds"][0]["collect"]["modal_cost"] == 0
    assert first["rounds"][1] == {}

    args.rounds = 2
    grpo_state = run_loop(args, collect=collect, train=train)
    assert [r["collect"]["episodes"] for r in grpo_state["rounds"]] == [40, 40]
    assert all("dev" not in r for r in grpo_state["rounds"])
    assert len(json.loads((source / "dev-manifest.json").read_text())) == 240
    assert len(json.loads((source / "test-manifest.json").read_text())) == 300
    matched_state = run_loop(matched, collect=collect, train=train)
    assert [r["train"]["rollout_episodes"] for r in matched_state["rounds"]] == [20, 20]
    assert len(collected) == 2 and len(trained) == 4
    assert [settings.rollouts for settings in trained[:4]] == [
        [source / f"round-{index:03d}" / "collect"] for index in (0, 0, 1, 1)
    ]

    online = SimpleNamespace(**(vars(args) | dict(mode="rft", out=tmp_path / "online",
                                                 online_rft_from_grpo_data=source)))
    online_state = run_loop(online, collect=collect, train=train)
    own_checkpoint = f"tiny:{trained[4].out / 'latest.pt'}"
    assert len(collected) == 3 and collected[2][2] == collected[1][2]
    assert collected[2][1] == trained[5].base == own_checkpoint
    assert trained[4].rollouts == trained[0].rollouts
    assert online_state["rounds"][0]["train"]["source_shard_ids"] == grpo_state["rounds"][0]["train"]["source_shard_ids"]
    assert online_state["rounds"][0]["train"]["replay_episode_ids"] == grpo_state["rounds"][0]["train"]["replay_episode_ids"]
    assert trained[4].fixed_demo_ids == [1, 5, 9]
    assert trained[5].rollouts == [online.out / "round-001" / "collect"]
    assert run_loop(online, collect=collect, train=train) == online_state
    assert len(collected) == 3 and len(trained) == 6


def test_wandb_resumes_unlogged_round_after_budget_crossing(tmp_path, monkeypatch):
    args = loop_args(tmp_path)
    args.wandb, args.budget = "online", .95
    collect, train, collected, trained = modal_mocks()
    sessions, logs = [], []

    def log(payload, *, step):
        if len(sessions) == 1 and step == 1:
            raise InterruptedError
        logs.append((step, payload))

    def init(**settings):
        sessions.append(settings)
        return SimpleNamespace(log=log, finish=lambda: None)

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init, Table=SimpleNamespace))
    with pytest.raises(InterruptedError):
        run_loop(args, collect=collect, train=train)
    state = run_loop(args, collect=collect, train=train)
    assert len(collected) == 4 and len(trained) == 2
    assert sessions[0]["id"] == sessions[1]["id"] == state["wandb_id"]
    assert sessions[0]["project"] == "microvla-rl" and sessions[0]["group"] == args.group
    assert [step for step, _ in logs] == [0, 1]
    assert logs[-1][1]["collect/success/task_0"] == 1.
    assert logs[-1][1]["dev/success/task_1"] == 0.
    assert len(logs[-1][1]["results"].data) == 2


def test_awr_loop_records_all_episodes_and_logs_round_metrics(tmp_path, monkeypatch):
    args = loop_args(tmp_path)
    args.mode, args.wandb = "awr", "online"
    collect, train, _, trained = modal_mocks()
    logs = {}
    run = SimpleNamespace(log=lambda metrics, step: logs.update({step: metrics}), finish=lambda: None)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **_: run, Table=SimpleNamespace))
    state = run_loop(args, collect=collect, train=train)
    assert len(trained[1].rollouts) == 2
    assert state["rounds"][1]["train"]["rollout_episodes"] == 40
    assert [logs[i]["kept_decisions"] for i in range(2)] == [40, 80]
    for log in logs.values():
        assert log["value/heldout_brier"] < log["value/task_mean_brier"]
        assert log["weights/mean"] == 1.


def test_fast_sft_batches_match_packed_replay_with_explicit_demo_ids(demo_cache, tmp_path):
    cache, _ = demo_cache
    sample = pack_subset(cache, 2, 5, tmp_path / "sample.npz")
    selected = pack_manifest(sample)["episode_ids"][::2]
    path = pack_subset(cache, 2, 5, tmp_path / "explicit.npz", episode_ids=selected)
    meta = pack_manifest(path)
    assert meta["episode_ids"] == selected
    args = SimpleNamespace(pack=path, demos_per_task=2, seed=5)
    device = torch.device("cpu")
    fast = PinnedBatches(path, meta, 4, args.seed, device)
    with training_batches(args, 4) as (packed, _):
        for _ in range(3):
            torch.testing.assert_close(fast.batch(5, device), packed.batch(5, device), rtol=0, atol=0)


def test_signal_gate_counts_groups_and_stops_before_training(tmp_path):
    rows = [dict(task_id=task, group_id=f"{task}:{group}", success=replica % 2)
            for task in range(5) for group in range(20) for replica in range(4)]
    signal = mixed_group_signal(rows)
    assert signal["mixed_groups"] == 100 and signal["mixed_tasks"] == 5 and not signal["passed"]
    args = loop_args(tmp_path)
    args.mode, args.rounds, args.include_previous = "grpo", 1, False
    args.groups_per_task = args.hard_groups_per_task = 1
    collect, train, _, trained = modal_mocks()
    state = run_loop(args, collect=collect, train=train)
    assert not trained
    assert state["stop_reason"]["reason"] == "insufficient_mixed_groups"
    assert state["stop_reason"]["mixed_groups"] == 10
    assert json.loads((args.out / "state.json").read_text()) == state


def test_demo_pack_cache_is_shared_by_selection(tmp_path, demo_cache, monkeypatch):
    cache, _ = demo_cache
    monkeypatch.setenv("MICROVLA_DEMO_PACK_CACHE", str(tmp_path / "packs"))
    pack, selected = cached_demo_pack(cache, 2, 0)
    assert selected and pack.exists()
    from infra import modal_posttrain

    monkeypatch.setattr(modal_posttrain, "pack_subset", lambda *_args, **_kwargs: pytest.fail("cache rebuilt"))
    assert cached_demo_pack(cache, 2, 0, selected) == (pack, selected)


@pytest.mark.parametrize("check", [False, True])
def test_modal_grpo_records_config_or_blocks_check_on_stop_marker(tmp_path, monkeypatch, check, fake_receipt):
    marker = tmp_path / "failure.json"
    monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(marker))

    class Image:
        def apt_install(self, *args, **kwargs):
            return self

        add_local_python_source = add_local_file = apt_install

    def remote(settings, *args):
        assert not check, "A stop marker appeared during setup"
        assert settings["grpo_rollout_batch"] == 128 and settings["grpo_demo_batch"] == 32
        assert settings["grpo_passes"] == 3
        return b"checkpoint", "training log", None, 1., {}

    @contextmanager
    def cold_setup():
        if check:
            marker.touch()
        yield

    app = SimpleNamespace(name="microvla-posttrain", run=cold_setup,
                          function=lambda **_: lambda _: SimpleNamespace(remote=remote))
    monkeypatch.setattr(modal_app, "import_modal", lambda: SimpleNamespace(App=lambda name: app))
    monkeypatch.setattr(modal_posttrain, "read_tiny", lambda _: ({}, "digest"))
    monkeypatch.setattr(modal_app, "slim_weights", lambda _: {})
    monkeypatch.setattr(modal_sft, "training_image", lambda *_: Image())
    monkeypatch.setattr(modal_sft, "wandb_secrets", lambda _: [])
    monkeypatch.setattr(modal_posttrain, "reserve", lambda *_, **__: nullcontext(fake_receipt))
    args = loop_args(tmp_path)
    args.mode, args.demo_frac, args.lr = "grpo", 0., grpo.LR
    args.grpo_rollout_batch, args.grpo_demo_batch = 128, 32
    args.grpo_passes = 3
    args.rollouts = [tmp_path / "shards"]
    args.rollouts[0].mkdir()
    (args.rollouts[0] / "data.npz").write_bytes(episode(0, True))

    if check:
        with pytest.raises(SpendRefused, match="blocked by .*failure.json"):
            modal_posttrain.run_modal_posttrain(args, quiet=True, check=True)
        return

    modal_posttrain.run_modal_posttrain(args, quiet=True)
    config = json.loads((args.out / "training.json").read_text())["config"]
    assert config == grpo.GRPO_SETTINGS | dict(lr=grpo.LR, grpo_rollout_batch=128, grpo_demo_batch=32, grpo_passes=3)


def test_grpo_expansion_halts_after_a_rejected_first_step(tmp_path):
    args = loop_args(tmp_path)
    args.mode = "grpo"
    args.groups_per_task = args.hard_groups_per_task = 1
    args.min_mixed_groups = 6
    args.steps, args.include_previous = 400, False
    collect, mock_train, collected, trained = modal_mocks()

    def training(settings, *, quiet):
        stats = mock_train(settings, quiet=quiet)
        stats["grpo_metrics"] = dict(accepted_steps=0, stop_reason="kl_overshoot", max_high_clip_streak=0)
        return stats

    state = run_loop(args, collect=collect, train=training)
    assert len(collected) == len(trained) == 1
    assert state["stop_reason"]["reason"] == "insufficient_accepted_steps"
    assert state["rounds"][0]["update_gate"]["passed"] is False
    assert (args.out / "round-000" / "train" / "latest.pt").is_file()


@pytest.mark.parametrize("status", ["pending", "overshot", "incomplete", "unmixed", "reset_mismatch"])
def test_online_rft_gates_on_shared_collection(tmp_path, status):
    args = loop_args(tmp_path)
    args.mode, args.rounds, args.include_previous = "grpo", 1, False
    args.groups_per_task = args.hard_groups_per_task = 1
    args.min_mixed_groups, args.budget = 6, .3
    collect, train, collected, trained = modal_mocks()
    source = run_loop(args, collect=collect, train=train)
    assert len(collected) == 1 and not trained
    data = source["rounds"][0]
    if status == "overshot":
        data["train"] = {"grpo_metrics": {"accepted_steps": 0, "stop_reason": "kl_overshoot"}}
        data["update_gate"] = {"passed": False, "reason": "insufficient_accepted_steps"}
        source["stop_reason"] = {"round": 0, "reason": "insufficient_accepted_steps"}
    elif status == "incomplete":
        data["collect"]["complete"] = False
    elif status == "unmixed":
        data["collect"]["signal_gate"]["passed"] = False
    elif status == "reset_mismatch":
        results = args.out / "round-000" / "collect" / "results.jsonl"
        results.write_text(results.read_text().replace('"poses"', '"different pose"', 1))
    rl_loop.save_state(args.out, source)
    online = SimpleNamespace(**(vars(args) | dict(mode="rft", budget=10., out=tmp_path / "online",
                                                 online_rft_from_grpo_data=args.out)))

    def no_collection(*args, **kwargs):
        pytest.fail("Online RFT should only read the shared collection in round zero")

    if status in ("unmixed", "reset_mismatch"):
        with pytest.raises(ValueError, match="mixed-group gate|settled poses"):
            run_loop(online, collect=no_collection, train=train)
        assert not trained
    else:
        state = run_loop(online, collect=no_collection, train=train)
        if status == "incomplete":
            assert state["rounds"][0] == {} and not trained
        else:
            assert len(trained) == 1 and trained[0].rollouts == [args.out / "round-000" / "collect"]
            assert not hasattr(trained[0], "expected_replay_episode_ids")
            assert state["rounds"][0]["train"]["rollout_episodes"] == 20


def test_grpo_retry_archives_old_training_and_resumes_without_collection(tmp_path, monkeypatch):
    args = loop_args(tmp_path)
    args.mode, args.rounds, args.include_previous = "grpo", 1, False
    args.groups_per_task = args.hard_groups_per_task = 1
    args.min_mixed_groups, args.steps, args.lr = 6, 400, 1e-5
    collect, train, collected, trained = modal_mocks()

    def old_attempt(settings, *, quiet):
        result = train(settings, quiet=quiet)
        return dict(result, grpo_metrics=dict(accepted_steps=4, max_high_clip_streak=0, stop_reason="kl_overshoot"))

    previous = run_loop(args, collect=collect, train=old_attempt)
    previous["rounds"][0].pop("logged")
    previous["rounds"][0]["update_gate"] = {"passed": False, "reason": "insufficient_accepted_steps"}
    previous["stop_reason"] = dict(round=0, reason="insufficient_accepted_steps")
    for key in ("grpo_rollout_batch", "grpo_demo_batch", "grpo_passes"):
        previous["config"].pop(key)
    rl_loop.save_state(args.out, previous)

    def retry(settings, *, quiet):
        result = train(settings, quiet=quiet)
        result["grpo_metrics"] = dict(accepted_steps=1, max_high_clip_streak=0, stop_reason="kl_target_reached")
        (settings.out / "training.json").write_text(json.dumps(result))
        raise InterruptedError

    retry_args = ["--mode", "grpo", "--rounds", "1", "--base", args.base, "--out", str(args.out),
                  "--demo-cache", str(args.demo_cache), "--groups-per-task", "1", "--hard-groups-per-task", "1",
                  "--min-mixed-groups", "6", "--grpo-rollout-batch", "128", "--grpo-demo-batch", "32",
                  "--grpo-passes", "3"]
    with monkeypatch.context() as parser:
        parser.setattr(rl_loop, "run_loop", lambda options: {"rounds": [{"logged": True}], "options": options})
        settings = rl_loop.main([*retry_args, "--retrain-round", "0"])["options"]
    assert settings.lr == grpo.LR and settings.grpo_rollout_batch == 128 and settings.grpo_demo_batch == 32

    args.retrain_round, args.lr = 0, settings.lr
    args.grpo_rollout_batch, args.grpo_demo_batch = settings.grpo_rollout_batch, settings.grpo_demo_batch
    args.grpo_passes = settings.grpo_passes
    with pytest.raises(InterruptedError):
        run_loop(args, collect=collect, train=retry)
    work = args.out / "round-000"
    archive, = work.glob("train-before-retry-*")
    assert json.loads((archive / "state.json").read_text()) == previous
    assert (archive / "train" / "train.log").read_text() == "mock training"
    assert trained[1].base == trained[0].base == args.base
    assert trained[1].rollouts == trained[0].rollouts == [work / "collect"]
    assert trained[1].grpo_rollout_batch == 128 and trained[1].grpo_demo_batch == 32
    assert trained[1].grpo_passes == 3

    args.retrain_round = None
    state = run_loop(args, collect=collect, train=train)
    assert len(collected) == 1 and len(trained) == 2
    data = state["rounds"][0]
    assert data["collect"] == previous["rounds"][0]["collect"]
    assert data["logged"] and data["update_gate"]["passed"] and "stop_reason" not in state
    assert total_cost(state) == pytest.approx(total_cost(previous) + .2)


def test_grpo_passes_can_change_between_completed_rounds(tmp_path):
    args = loop_args(tmp_path)
    args.mode, args.rounds, args.include_previous = "grpo", 1, False
    args.groups_per_task = args.hard_groups_per_task = 1
    args.min_mixed_groups = 6
    collect, train, collected, trained = modal_mocks()
    previous = run_loop(args, collect=collect, train=train)
    assert previous["config"].pop("grpo_passes") == 1
    rl_loop.save_state(args.out, previous)

    args.rounds, args.grpo_passes = 2, 3
    state = run_loop(args, collect=collect, train=train)
    assert state["rounds"][0] == previous["rounds"][0]
    assert state["rounds"][1]["logged"] and state["config"]["grpo_passes"] == 3
    assert len(collected) == len(trained) == 2
    assert trained[1].grpo_passes == 3 and trained[1].base == f"tiny:{trained[0].out / 'latest.pt'}"
    assert run_loop(args, collect=collect, train=train) == state

    state["rounds"][1].pop("logged")
    rl_loop.save_state(args.out, state)
    args.grpo_passes = 2
    with pytest.raises(ValueError, match="Loop settings"):
        run_loop(args, collect=collect, train=train)
