from collections import Counter
from contextlib import nullcontext
import json
import random
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from core import evaluate
from infra import modal_app
from infra import modal_posttrain
from core import protocols
from methods import recap
from core.common import V1_CHECKPOINT
from core.policies import checkpoint_digest, load_policy, read_tiny
from methods.recap_policy import RecapVLA, conditioning
from core.rollout import chunk_seed, shard_metadata
from test_evaluate import modal_workers  # noqa: F401
from test_posttrain import synthetic_replay  # noqa: F401


@pytest.fixture
def offline_pool(tmp_path, monkeypatch, synthetic_replay):
    base, _, _, _ = synthetic_replay
    v1 = checkpoint_digest(base)
    run = tmp_path / "recorded"
    for index, pool in enumerate(recap.POOLS):
        folder = run / pool
        shards = folder / "collect/shards"
        shards.mkdir(parents=True)
        manifest = []
        rows = []
        behavior = v1 if index == 0 else f"behavior-{index}"
        # The behaviors share starts, and one task has more episodes than the other.
        for task, n in ((0, 2), (1, 1)):
            for replica in range(n):
                reset = 123 + task
                job = dict(suite=protocols.SUITE, init=["random", reset], task_id=task, reset_seed=reset,
                           group_id=f"{index}:{task}:{reset}", replica_id=replica, noise_seed=replica,
                           max_steps=220)
                manifest.append(job)
                name = f"{index}-{task}-{replica}.npz"
                success = index % 2 == 0
                m = np.array([5, 2]) if success else np.array([5])
                count = len(m)
                proposal = np.full((count, 16, 7), .25, np.float16)
                proposal[-1, m[-1]:] = 99
                np.savez_compressed(shards / name, images=np.zeros((count, 2, 3, 16, 16), np.uint8),
                                    state=np.zeros((count, 8), np.float32), tokens=np.tile([2, 0, 0], (count, 1)),
                                    task_id=np.full(count, task), m=m, proposal=proposal,
                                    executed_actions=np.full((count, 5, 7), .75), done=np.arange(count) == count - 1,
                                    reward=(np.arange(count) == count - 1) & success, reset_seed=reset,
                                    behavior_sha256=behavior)
                rows.append(dict(job, trajectory=f"shards/{name}", checkpoint_sha256=behavior, success=success,
                                 policy_calls=count, episode_length=int(m.sum()), max_episode_steps=220,
                                 n_action_steps=5))
        (folder / "manifest.json").write_text(json.dumps(manifest))
        (folder / "collect/results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    monkeypatch.setattr(recap, "POOL_SIZES", (3,) * 4)
    return run, base, v1


def test_readonly_pool_pack_and_balanced_executed_proposals(tmp_path, offline_pool):
    run, _, v1 = offline_pool
    files = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}
    stats = {}
    for mode in recap.OFFLINE_MODES:
        path = tmp_path / f"{mode}.zip"
        stats[mode] = modal_posttrain.build_rollout_pack([], mode, path, recap_run=run, base_sha256=v1)
        with ZipFile(path) as pack:
            pack.extractall(tmp_path / mode)
        replay = recap.RecapReplay(tmp_path / mode, successes_only=mode == "matched-rft")
        if mode == "recap":
            replay.labels = np.ones(replay.ends[-1], dtype=bool)
        samples = replay.sample(4000, np.random.default_rng(35))
        assert len(replay.episodes) == (12 if mode == "recap" else 6)
        assert replay.counts == ({0: 12, 1: 6} if mode == "recap" else {0: 8, 1: 4})
        for obs, proposal, _ in samples:
            m = obs["executed_count"]
            assert (proposal[:m] == .25).all() and (proposal[m:] == 0).all()
            assert (obs.get("label") == 1) == (mode == "recap")
        short = np.mean([obs["executed_count"] == 2 for obs, _, _ in samples])
        assert short == pytest.approx(.25 if mode == "recap" else .5, abs=.025)
        # Probe the three sampling stages directly. Task 1 has half as many episodes.
        replay.observations_at = lambda data, i: dict(task=int(data["task_id"][i]), decision=int(i))
        counts = Counter(obs["task"] for obs, _, _ in replay.sample(2048, np.random.default_rng(49)))
        assert counts[0] / sum(counts.values()) == pytest.approx(.5, abs=.04)
    assert stats["recap"]["pool_sha256"] == stats["matched-rft"]["pool_sha256"]
    assert stats["matched-rft"]["pool_starts"] == 2
    assert {path: path.read_bytes() for path in run.rglob("*") if path.is_file()} == files


def test_grouped_folds_and_out_of_fold_behavior_baseline(monkeypatch):
    episodes = [recap.Episode("", task, reset, str(behavior), bool(behavior), 3, 15, 220)
                for task in range(2) for reset in range(5) for replica in range(2) for behavior in range(2)]
    folds = recap.grouped_folds(episodes, 6)
    assert np.array_equal(folds, recap.grouped_folds(episodes, 6))
    groups = {}
    for episode, fold in zip(episodes, folds, strict=True):
        assert groups.setdefault(episode.start, fold) == fold
    assert Counter(folds) == {i: 8 for i in range(5)}
    # Check fold scoring and the baseline without updating the head.
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self: None)
    values, metrics = recap.cross_fit(torch.zeros(120, 4), episodes, torch.ones(120), seed=6, steps=1)
    assert values.shape == (120,) and np.all((values > 0) & (values < 1))
    assert metrics["baseline_oof_auc"] == 1 and metrics["baseline_oof_brier"] == 0
    assert all(fold == {"episodes": 8, "starts": 2} for fold in metrics["folds"])


def test_advantages_use_future_or_terminal_and_strict_thresholds():
    episodes = [recap.Episode("", 0, 12, "a", True, 5, 25, 220),
                recap.Episode("", 0, 13, "b", False, 2, 10, 220),
                recap.Episode("", 1, 12, "a", True, 2, 10, 220)]
    values = np.array([.125, .25, .75, .625, .875, .25, .5, .5, .5])
    labels, metrics = recap.advantage_labels(values, episodes)
    np.testing.assert_array_equal(labels, [True, True, False, False, False, False, False, False, False])
    assert metrics["thresholds"] == {"0": pytest.approx(.4), "1": .5}
    assert metrics["by_outcome"]["failure"]["positive_rate"] == 0
    assert metrics["by_phase"]["early"]["success"]["decisions"] == 3
    assert metrics["terminal_bootstrap"]["decisions"] == 7


def test_zero_init_matches_v1_forward_and_cached_sampler(tmp_path, synthetic_replay):
    # Use the real v1 weights when available and a synthetic observation without a simulator.
    fallback, _, _, _ = synthetic_replay
    v1 = V1_CHECKPOINT if V1_CHECKPOINT.is_file() else fallback
    base = load_policy(f"tiny:{v1}", "cpu")
    conditioned = RecapVLA.load(v1, initialize=True)
    model = conditioned.model_config
    batch = dict(images=torch.ones(2, model.num_cameras, 3, model.image_size, model.image_size, dtype=torch.uint8),
                 state=torch.zeros(2, model.state_dim), tokens=torch.full((2, conditioned.adapter.tok["length"]), 2))
    noise = base.sample_noise(2, torch.Generator().manual_seed(4))
    inputs = batch["images"], batch["state"], batch["tokens"]
    t = torch.tensor([.2, .8])
    with torch.no_grad():
        expected = base.model(*inputs, noise, t)
        expected_actions = base.act(batch, noise=noise)
        for label in (0, 1):
            labels = torch.full((2,), label)
            with conditioning(labels):
                assert torch.equal(conditioned.model(*inputs, noise, t), expected)
            proposal, commands = conditioned.act(dict(batch, label=labels), noise=noise)
            assert torch.equal(proposal, expected_actions[0])
            np.testing.assert_array_equal(commands, expected_actions[1])

        # Simulate a trained EMA offset and round-trip the exact format mounted by Modal.
        conditioned.model.label_offset[1, ::2] = 1
    params = conditioned.trainable("vision+prefix")[0]["params"]
    assert any(param is conditioned.model.label_offset for param in params)
    assert not conditioned.model.tokens.weight.requires_grad
    path, slim = tmp_path / "recap.pt", tmp_path / "slim.pt"
    conditioned.save(path, {"ema": {"label_offset": conditioned.model.label_offset * 2}})
    digest = modal_app.slim_checkpoint(path, slim)
    assert digest == checkpoint_digest(path)
    deployed = load_policy(f"recap:{slim}", "cpu")
    assert torch.equal(deployed.model.label_offset, conditioned.model.label_offset * 2)
    proposal, _ = deployed.act(batch, noise=noise)
    for label in (0, 1):
        explicit, _ = deployed.act(dict(batch, label=torch.full((2,), label)), noise=noise)
        assert torch.equal(proposal, explicit) == bool(label)


def test_masked_flow_loss_ignores_unexecuted_suffix(synthetic_replay):
    path, _, _, data = synthetic_replay
    policy = RecapVLA.load(path, initialize=True)
    with torch.no_grad():
        action = policy.model.layers[0].action
        action.attn_norm.modulation.bias[-policy.model_config.expert_width:].fill_(1)
    batch = policy.collate([{k: data[k][i] for k in ("images", "state", "tokens")} for i in range(3)])
    actions = torch.from_numpy(data["proposal"].astype(np.float32))
    batch.update(actions=actions, label=torch.tensor([0, 1, 1]), executed_count=torch.tensor([5, 2, 1]))
    change = actions.clone()
    change[1, 2:] += 100
    change[2, 1:] -= 100
    torch.manual_seed(5)
    loss = policy.loss(batch)
    torch.manual_seed(5)
    assert torch.equal(loss, policy.loss(dict(batch, actions=change)))
    loss.mean().backward()
    assert policy.model.label_offset.grad.abs().sum() > 0


def test_label_flip_reports_only_executed_actions():
    class Policy:
        n_exec = 5

        def collate(self, observations):
            return dict(label=torch.zeros(len(observations), dtype=torch.long),
                        executed_count=torch.full((len(observations),), 2))

        def sample_noise(self, n, generator):
            self.noise = torch.randn(n, 16, 7, generator=generator)
            return self.noise

        def act(self, batch, *, noise):
            assert noise is self.noise
            actions = np.full((len(noise), 16, 7), 20.)
            actions[:, :2] = .5
            return None, actions * int(batch["label"][0])

    replay = SimpleNamespace(sample=lambda n, _: [(None, None, None)] * n)
    assert recap.label_flip(Policy(), replay, 0) == dict(
        decisions=64, mean_abs_executed_action_delta=.5, max_abs_executed_action_delta=.5)


def test_offline_cli_submits_matched_l4_arms_and_measured_receipts(tmp_path, monkeypatch, offline_pool):
    run, base, _ = offline_pool
    calls, receipts = [], []
    demo = tmp_path / "demo.npz"
    demo.write_bytes(b"mock demo")
    monkeypatch.setattr(modal_posttrain, "cached_demo_pack", lambda *a, **kw: (demo, [1, 2]))
    monkeypatch.setattr(modal_posttrain, "reserve", lambda *_, **__: nullcontext(receipts.append))

    class Image:
        def apt_install(self, *_):
            return self

        def add_local_python_source(self, *modules):
            assert {"methods.recap", "methods.recap_policy"}.issubset(modules)
            return self

        def add_local_file(self, *_args, **_kwargs):
            return self

    class App:
        name = "microvla-posttrain"
        run = staticmethod(nullcontext)

        def function(self, **kwargs):
            assert kwargs["gpu"] == "L4"

            def remote(settings, name, gpu, rollouts, demos):
                assert gpu == "L4" and rollouts and demos
                calls.append(settings)
                metrics = {"recap": {"critic": {"oof_auc": .5}}} if settings["mode"] == "recap" else {}
                return name.encode(), "worker log", None, 12, metrics

            return lambda _: SimpleNamespace(remote=remote)

    from infra import modal_sft
    monkeypatch.setattr(modal_sft, "training_image", lambda *_: Image())
    monkeypatch.setattr(modal_app, "import_modal",
                        lambda: SimpleNamespace(App=lambda _: App(), enable_output=nullcontext))
    for mode in recap.OFFLINE_MODES:
        modal_posttrain.main(["--base", f"tiny:{base}", "--recap-run", str(run), "--mode", mode,
                              "--out", str(tmp_path / mode), "--steps", "400", "--batch-size", "64",
                              "--demo-frac", ".25", "--lr", ".0001", "--freeze", "vision+prefix", "--ema", ".999"])
    assert len(receipts) == 2 and receipts[0] == receipts[1]
    for settings in calls:
        assert {key: settings[key] for key in modal_posttrain.OFFLINE_SETTINGS} == modal_posttrain.OFFLINE_SETTINGS
    specs = [f"{kind}:{tmp_path / mode / 'latest.pt'}"
             for kind, mode in zip(("recap", "tiny"), recap.OFFLINE_MODES, strict=True)]
    assert len(evaluate.recap_arm_manifest(specs)) == 2
    assert json.loads((tmp_path / "recap/training.json").read_text())["recap"]["critic"]["oof_auc"] == .5


def test_fresh_lock_and_mocked_eval(tmp_path, monkeypatch, modal_workers):
    run = tmp_path / "recorded"
    rng = random.Random(protocols.RECAP_TEST_SEED)
    collision = rng.randrange(protocols.DEV_START, 2**32)
    pools = (*recap.POOLS, "rft/round-000")
    for pool in pools:
        folder = run / pool
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps([{"init": ["random", collision]}]))
    dev = run / "dev-previous"
    dev.mkdir()
    (dev / "manifest.json").write_text(json.dumps([{"init": ["random", rng.randrange(protocols.DEV_START, 2**32)]}]))
    lock = protocols.fresh_test_lock(run)
    assert lock == protocols.fresh_test_lock(run)
    assert Counter(job["task_id"] for job in lock["jobs"]) == {task: 60 for task in range(10)}
    assert collision not in {job["init"][1] for job in lock["jobs"]}
    assert len(lock["source_manifests"]) == len(pools) + 1
    assert Counter(job["task_id"] for job in protocols.recap_dev_jobs()) == dict.fromkeys(protocols.HARD_TASKS, 24)

    # Same protocol and Modal path at two starts per task. The mock never starts a simulator.
    monkeypatch.setattr(protocols, "RECAP_TEST_PER_TASK", 2)
    lock_path = tmp_path / "fresh-lock.json"
    protocols.main(["--recap-run", str(run), "--out", str(lock_path)])
    specs = []
    for kind, mode in zip(("recap", "tiny"), recap.OFFLINE_MODES, strict=True):
        path = tmp_path / mode / "latest.pt"
        path.parent.mkdir()
        path.write_text(mode)
        (path.parent / "training.json").write_text(json.dumps(dict(
            config=dict(mode=mode), checkpoint_sha256=checkpoint_digest(path), base_sha256="base",
            pool_sha256="pool", replay_episode_ids=[1], demo_pack_sha256="demo", trained_shard_sha256={})))
        specs.append(f"{kind}:{path}")
    secondary = run / "rft/round-001/train/latest.pt"
    secondary.parent.mkdir()
    secondary.write_text("secondary")
    v1 = tmp_path / "v1.pt"
    v1.write_text("v1")
    (run / "grpo").mkdir(exist_ok=True)
    (run / "grpo/state.json").write_text(json.dumps(dict(config=dict(base=f"tiny:{v1}"))))
    args = ["--recap-run", str(run), "--fresh-lock", str(lock_path), "--out", str(tmp_path / "eval"),
            "--backend", "modal", "--protocol", "recap-test", "--policy", *specs, "--wandb", "disabled"]
    summary = evaluate.main(args)
    assert summary["shared_noise_starts_verified"] == summary["settled_jobs_checked"] == 20
    assert len(summary["paired"]) == 6  # recap, matched RFT, RFT r2, v1
    primary = summary["paired"][summary["primary_comparison"]]
    assert primary["mcnemar_exact_p"] == 1 and primary["task_stratified_paired95"] == [0, 0]
    assert sum("mcnemar_exact_p" in pair for pair in summary["paired"].values()) == 1
    assert any(spec.startswith("recap:") for spec in modal_workers.loads)
    assert all(len({chunk_seed(job, 0) for _, job in bundle}) == 1
               for _, shard, _ in modal_workers.calls for bundle in shard)


def test_recap_summary_uses_paired_task_intervals_and_checks_noise():
    specs = ["recap", "matched", "secondary"]
    jobs = protocols.recap_dev_jobs()[:2] + protocols.recap_dev_jobs()[24:26]
    rows = [dict(job, policy_spec=spec, **shard_metadata(), settled_pose_sha256="pose",
                 settled_obs_sha256="obs", noise_sha256=[str(chunk_seed(job, 0))], policy_calls=1,
                 task_text="pick", success=(spec == "recap" and i != 3))
            for i, job in enumerate(jobs) for spec in specs]
    # Reuse one shard identity within every paired start.
    for i in range(0, len(rows), 3):
        for row in rows[i:i+3]:
            row["shard_id"] = rows[i]["shard_id"]
    pair = evaluate.summarize_recap(rows, specs, jobs, fresh_test=True)["paired"]["recap vs matched"]
    assert pair["mcnemar_exact_p"] == .25
    assert pair["rate_difference_a_minus_b"] == .75
    assert pair["task_stratified_paired95"] == pytest.approx([.75 - 1.96 * .25, 1])
    rows[-1]["noise_sha256"] = ["different"]
    with pytest.raises(ValueError, match="different noise"):
        evaluate.summarize_recap(rows, specs, jobs, fresh_test=True)
