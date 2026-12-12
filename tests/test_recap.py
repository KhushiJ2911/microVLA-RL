from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import random
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from core import evaluate
from infra import modal_app, modal_demo_cache, modal_posttrain
from core import protocols
from methods import recap
from methods import progress
from core.policies import (checkpoint_digest, flow_sde_mean, flow_sde_variance, gaussian_logprob, load_policy,
                           read_tiny, sde_indices)
from methods.recap_policy import (BAD, EMBED, GOOD, NULL, RecapModel, RecapVLA, drop_labels,
                                  update_recap_ema)
from core.rollout import chunk_seed, shard_metadata, trajectory_bytes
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


@pytest.mark.parametrize("variant", protocols.RECAP_VARIANTS)
def test_stage_critic_shares_affine_bce_and_fold_potential_for_targets_and_labels(monkeypatch, variant):
    episodes = [recap.Episode("", task, reset, "base", bool(replica), reset + 1, 5 * (reset + 1), 220)
                for task in range(2) for reset in range(2) for replica in range(2)]
    dense = [np.arange(ep.decisions) * .1 + .1 + .2 * ep.task + .2 * ep.reset + .02 * ep.success for ep in episodes]
    assignment = recap.grouped_folds(episodes, seed=3, folds=2)
    binary = np.repeat([ep.success for ep in episodes], [ep.decisions for ep in episodes]).astype(float)
    partitions = np.cumsum([0, *(ep.decisions for ep in episodes)])
    indices = [np.arange(i, j) for i, j in zip(partitions[:-1], partitions[1:], strict=True)]
    fitted_indices, fitted_batches = [], []

    class Head(torch.nn.Module):
        def __init__(self, *_):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.zeros(()))

        def forward(self, features, _):
            if torch.is_grad_enabled():
                fitted_indices.append(features[:, 0].numpy().astype(int))
            return self.logit.expand(len(features))

    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def capture(logits, target):
        if torch.is_grad_enabled():
            fitted_batches.append(target.numpy().copy())
        return bce(logits, target)

    monkeypatch.setattr(recap, "ValueHead", Head)
    monkeypatch.setattr(recap.F, "binary_cross_entropy_with_logits", capture)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self: None)
    monkeypatch.setattr(torch, "multinomial", lambda weights, n, **_: torch.arange(n) % len(weights))
    values, metrics = recap.cross_fit(torch.arange(len(binary), dtype=torch.float32)[:, None], episodes,
                                      torch.ones(len(binary)), seed=3, steps=1, folds=2, variant=variant,
                                      phi=dense if variant != "recap" else None)
    expected_values = np.empty(len(binary))
    expected_terminal = []
    for fold in range(2):
        expected_phi = np.zeros(len(binary))
        for i, episode in enumerate(episodes):
            if variant == "recap-dense":
                expected_phi[indices[i]] = dense[i]
            elif variant == "recap-time-potential":
                members = [dense[j] for j, ep in enumerate(episodes) if ep.task == episode.task and assignment[j] != fold]
                # The only training start for this task contributes its two replicas.
                mean = (members[0] + members[1]) / 2
                expected_phi[indices[i]] = [mean[min(t, len(mean) - 1)] for t in range(episode.decisions)]
            if assignment[i] == fold:
                expected_values[indices[i]] = .15 + expected_phi[indices[i]]
                expected_terminal.append(-expected_phi[indices[i][-1]])
        selected = fitted_indices[fold]
        assert set(selected) == set(np.concatenate([idx for idx, f in zip(indices, assignment, strict=True) if f != fold]))
        np.testing.assert_allclose(fitted_batches[fold], (binary[selected] - expected_phi[selected] + .7) / 1.7,
                                   atol=1e-7)
    np.testing.assert_allclose(values, expected_values, atol=1e-7)
    assert metrics["oof_brier"] == pytest.approx(np.mean((expected_values - binary)**2))
    assert metrics["baseline_oof_brier"] == pytest.approx(.25)
    if variant != "recap":
        assert sum(metrics["phi"]["values"]["counts"]) == len(binary)
        assert sum(metrics["phi"]["start_values"]["counts"]) == len(episodes)
    else:
        assert metrics["phi"]["values"]["counts"] == [len(binary), 0, 0, 0, 0, 0, 0]
    if variant == "recap-time-potential":
        distribution = metrics["phi_time_potential"]
        assert distribution["terminal_jumps"]["mean"] == pytest.approx(np.mean(expected_terminal))
        assert sum(distribution["increments"]["counts"]) == len(binary)
        assert sum(distribution["terminal_jumps"]["counts"]) == len(episodes)
        assert len(distribution["fold_bins"]) == 2
        for f, table in enumerate(distribution["fold_bins"]):
            for task, bins in table["tasks"].items():
                assert bins["counts"] == [2] * max(ep.decisions for ep, fold in zip(episodes, assignment, strict=True)
                                                   if ep.task == int(task) and fold != f)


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


@pytest.fixture
def tiny_models(synthetic_replay):
    path, base, _, data = synthetic_replay
    inputs = tuple(torch.from_numpy(data[key]) for key in ("images", "state", "tokens"))
    noise = torch.from_numpy(data["proposal"]).float()
    t = torch.tensor([.2, .8, .5])
    with torch.no_grad():
        # Make conditioning visible with randomly initialized expert weights.
        base.final_norm.modulation.weight.normal_(generator=torch.Generator().manual_seed(11))
    ckpt, _ = read_tiny(path)
    ckpt["model"] = base.state_dict()
    return base.eval(), RecapVLA(ckpt, initialize=True), ckpt, inputs, noise, t


def test_zero_init_matches_v1_forward_and_cached_velocity(tiny_models):
    base, policy, _, inputs, noise, t = tiny_models
    assert isinstance(policy.model, RecapModel)
    assert policy.model.label_embed.weight.shape == (3, base.config.expert_width)
    assert torch.count_nonzero(policy.model.label_embed.weight) == 0
    with torch.no_grad():
        expected = base(*inputs, noise, t).view(torch.uint8)
        expected_cached = base.cached_velocity(noise, t, *base.prefix_cache(*inputs)).view(torch.uint8)
        prefix = policy.model.prefix_cache(*inputs)
        for label in (BAD, GOOD, NULL):
            labels = torch.full((len(t),), label)
            assert torch.equal(policy.model(*inputs, noise, t, labels=labels).view(torch.uint8), expected)
            assert torch.equal(policy.model.cached_velocity(noise, t, *prefix, labels=labels).view(torch.uint8),
                               expected_cached)


def test_label_dropout_uses_seeded_training_rng():
    labels = torch.arange(10_000) % 2
    p = .2
    torch.manual_seed(7)
    result = drop_labels(labels, p)
    torch.manual_seed(7)
    assert torch.equal(result, drop_labels(labels, p))
    null = result == NULL
    expected = len(labels) * p
    assert abs(null.sum().item() - expected) < 4 * (expected * (1 - p)) ** .5
    assert torch.equal(result[~null], labels[~null])
    assert torch.equal(drop_labels(labels, 0.), labels)
    assert torch.all(drop_labels(labels, 1.) == NULL)


def test_label_group_and_ema_exclusion(tiny_models):
    _, policy, _, _, _, _ = tiny_models
    lr, label_lr = 3e-5, 1e-3
    optimizer = torch.optim.AdamW(policy.trainable("vision+prefix", label_lr=label_lr), lr=lr)
    normal, label = optimizer.param_groups
    embed = policy.model.label_embed.weight
    assert label["lr"] == label_lr and len(label["params"]) == 1 and label["params"][0] is embed
    assert normal["lr"] == lr
    assert {id(p) for p in normal["params"]} == {id(p) for p in policy.parameters() if p.requires_grad and p is not embed}
    assert not policy.model.tokens.weight.requires_grad
    ema = {key: value.clone() for key, value in policy.model.state_dict().items()}
    with torch.no_grad():
        embed.fill_(2)
        policy.model.action_out.bias.add_(1)
    previous = ema["action_out.bias"].clone()
    update_recap_ema(ema, policy.model, .999)
    assert torch.equal(ema[EMBED], embed)
    torch.testing.assert_close(ema["action_out.bias"], previous + .001)


def test_cfg_endpoints_and_shared_prefix(tmp_path, tiny_models):
    _, policy, _, inputs, noise, _ = tiny_models
    with torch.no_grad():
        policy.model.label_embed.weight[GOOD, ::2] = 1
        policy.model.label_embed.weight[NULL, 1::2] = -.5
    path = tmp_path / "recap.pt"
    policy.save(path, {})
    default = load_policy(f"recap:{path}", "cpu")
    null = load_policy(f"recap:{path}@beta=0", "cpu")
    guided = load_policy(f"recap:{path}@beta=1.5", "cpu")
    bad = load_policy(f"recap-bad:{path}", "cpu")
    batch = dict(zip(("images", "state", "tokens"), inputs, strict=True))
    good_output, _ = default.act(dict(batch, label=torch.full((len(noise),), GOOD)), noise=noise)
    null_output, _ = default.act(dict(batch, label=torch.full((len(noise),), NULL)), noise=noise)
    bad_output, _ = default.act(dict(batch, label=torch.full((len(noise),), BAD)), noise=noise)
    assert not torch.equal(good_output, null_output)
    assert torch.equal(default.act(batch, noise=noise)[0], good_output)
    assert torch.equal(null.act(batch, noise=noise)[0], null_output)
    assert torch.equal(bad.act(batch, noise=noise)[0], bad_output)
    calls = Counter()

    def track(name):
        def count(*_):
            calls[name] += 1
        return count

    for model, multiplier in ((default, 1), (null, 2), (guided, 2)):
        calls.clear()
        with model.model.vision.register_forward_hook(track("prefix")), \
                model.model.action_in.register_forward_hook(track("expert")):
            model.act(batch, noise=noise)
        assert calls == {"prefix": 1, "expert": multiplier * model.flow_steps}
    arms, digests, files = modal_app._mount_policies([f"recap:{path}@beta=1.5", f"recap:{path}"], tmp_path)
    assert len(files) == 1 and len(set(digests.values())) == 1
    assert arms[f"recap:{path}@beta=1.5"][0].endswith("@beta=1.5")
    assert arms[f"recap:{path}"][0].endswith("@beta=1.0")


def test_legacy_checkpoint_layout_loads(tmp_path, tiny_models):
    from core.policies import torch_save

    base, _, ckpt, inputs, noise, _ = tiny_models
    offset = torch.zeros(2, base.config.width)
    offset[GOOD, ::2] = 1
    with torch.no_grad():
        base.layers[0].action.attn_norm.modulation.bias[-base.config.expert_width:].fill_(1)
    path, slim = tmp_path / "recap.pt", tmp_path / "slim.pt"
    torch_save(path, {**ckpt, "model": {**ckpt["model"], "label_offset": offset},
                      "ema": {"label_offset": offset * 2}})
    digest = modal_app.slim_checkpoint(path, slim)
    assert digest == checkpoint_digest(path)
    deployed = load_policy(f"recap-legacy:{slim}", "cpu")
    assert torch.equal(deployed.model.label_offset, offset * 2)
    batch = dict(zip(("images", "state", "tokens"), inputs, strict=True))
    proposal, _ = deployed.act(batch, noise=noise)
    for label in (BAD, GOOD):
        explicit, _ = deployed.act(dict(batch, label=torch.full((len(noise),), label)), noise=noise)
        assert torch.equal(proposal, explicit) == bool(label)


def test_masked_flow_loss_ignores_unexecuted_suffix(synthetic_replay):
    path, _, _, data = synthetic_replay
    policy = RecapVLA.load(path, initialize=True, label_dropout=0.)
    with torch.no_grad():
        policy.model.final_norm.modulation.weight.normal_(generator=torch.Generator().manual_seed(11))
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
    assert policy.model.label_embed.weight.grad.abs().sum() > 0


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
            actions = torch.full((len(noise), 16, 7), 20.)
            actions[:, :2] = .5
            return actions * int(batch["label"][0]), None

    replay = SimpleNamespace(sample=lambda n, _: [(None, None, None)] * n)
    assert recap.label_flip(Policy(), replay, 0) == dict(
        decisions=64, mean_abs_executed_action_delta=.5, max_abs_executed_action_delta=.5)


def test_offline_cli_submits_matched_l4_arms_and_measured_receipts(tmp_path, monkeypatch, offline_pool, fake_receipt):
    run, base, _ = offline_pool
    calls, receipts = [], []
    demo = tmp_path / "demo.npz"
    demo.write_bytes(b"mock demo")
    monkeypatch.setattr(modal_posttrain, "cached_demo_pack", lambda *a, **kw: (demo, [1, 2]))
    fake_receipt.succeeded.side_effect = receipts.append
    monkeypatch.setattr(modal_posttrain, "reserve", lambda *_, **__: nullcontext(fake_receipt))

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


@pytest.mark.parametrize("lr", modal_posttrain.STAGE_LRS)
def test_stage_offline_settings_match_apart_from_data_and_recap_knobs(lr):
    budget = dict(modal_posttrain.OFFLINE_SETTINGS, lr=lr)
    settings = {}
    for mode in modal_posttrain.STAGE_MODES:
        args = SimpleNamespace(mode=mode, seed=100, value_steps=300, label_lr=1e-3, label_dropout=.2, **budget)
        config = modal_posttrain.offline_settings(args, stage=True)
        expected_knobs = (dict(value_steps=300, critic_folds=5, critic_lr=1e-3, critic_batch_size=256,
                               critic_feature_precision="bf16", label_lr=1e-3, label_dropout=.2)
                          if mode in protocols.RECAP_VARIANTS else {})
        assert {k: config.pop(k) for k in expected_knobs} == expected_knobs
        assert config.pop("mode") == mode
        assert config.pop("demo_frac") == (1. if mode == "sft-continue" else .25)
        settings[mode] = config
    assert all(settings[mode] == settings["sft-continue"] for mode in protocols.STAGE_METHODS)


def test_stage_recap_refuses_pilot_critic_step_override():
    args = SimpleNamespace(mode="recap", seed=100, value_steps=301, label_lr=1e-3, label_dropout=.2,
                           **modal_posttrain.OFFLINE_SETTINGS)
    with pytest.raises(ValueError, match="pinned critic budget"):
        modal_posttrain.offline_settings(args, stage=True)
    assert modal_posttrain.offline_settings(args, stage=False)["value_steps"] == 301


@pytest.mark.parametrize("case, error", [("valid", None), ("stale", "recomputed fingerprint"),
                                         ("wrong-stored-digest", "recomputed fingerprint"),
                                         ("wrong-size", "96 px image size"),
                                         ("stale-wrong-size", "96 px image size")])
def test_stage_demo_cache_fingerprint_admission(tmp_path, case, error):
    manifest = dict(image_size=128 if case == "wrong-size" else 96, val_episodes=[2],
                    identity=dict(episodes=[dict(episode_index=i) for i in range(4)]))
    digest = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    checkpoint = dict(config=dict(image_size=96), cache_fingerprint=digest)
    manifest["fingerprint"] = "0" * 64 if case == "wrong-stored-digest" else digest
    if case == "stale":
        manifest["val_episodes"] = [1]
    if case == "stale-wrong-size":
        manifest["image_size"] = 128
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    if error:
        with pytest.raises(ValueError, match=error):
            modal_posttrain.stage_demo_ids(tmp_path, None, checkpoint)
    else:
        assert modal_posttrain.stage_demo_ids(tmp_path, None, checkpoint) == ([0, 1, 3], "fingerprint")
        assert modal_posttrain.stage_demo_ids(tmp_path, [1], checkpoint) == ([1], "fingerprint")


@pytest.mark.parametrize("case, error", [
    ("valid", None),
    ("stale-v1-fingerprint", None),
    ("wrong-size", "96 px image size"),
    ("normalization", "normalization and tokenizer"),
    ("tokenizer", "normalization and tokenizer"),
    ("episode-order", "pinned Spatial reference"),
    ("episode-record", "pinned Spatial reference"),
    ("validation-split", "pinned Spatial reference"),
    ("untrusted-reference", "pinned Spatial reference"),
    ("missing-check", "passed demo cache pixel check"),
    ("unequal-pixels", "passed demo cache pixel check"),
    ("missing-frame", "passed demo cache pixel check"),
    ("missing-camera", "passed demo cache pixel check"),
    ("wrong-cache", "passed demo cache pixel check"),
    ("bad-check-digest", "passed demo cache pixel check"),
])
def test_stage_demo_cache_content_admission(tmp_path, monkeypatch, case, error):
    from train import CAMERAS

    norm = {"state": {"center": [0.], "scale": [1.]}}
    tokenizer = {"length": 1, "vocab": ["<pad>", "pick"]}
    episodes = [dict(episode_index=i, tasks=["pick"], offset=i, length=1) for i in range(4)]
    reference = dict(image_size=128, norm=norm, tokenizer=tokenizer, val_episodes=[2, 3],
                     identity=dict(tasks=["pick"], episodes=episodes, files={}))
    reference["fingerprint"] = sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()
    reference_cache = tmp_path / "reference"
    reference_cache.mkdir()
    monkeypatch.setattr(modal_demo_cache, "REFERENCE_CACHE", reference_cache)
    monkeypatch.setattr(modal_demo_cache, "REFERENCE_FINGERPRINT", reference["fingerprint"])
    if case == "untrusted-reference":
        reference["image_size"] = 96
    (reference_cache / "manifest.json").write_text(json.dumps(reference))

    checkpoint = dict(config=dict(image_size=96), cache_fingerprint="0" * 64, norm=norm, tokenizer=tokenizer)
    manifest = dict(reference, image_size=96, identity=reference["identity"].copy())
    if case == "wrong-size":
        manifest["image_size"] = 128
    elif case == "normalization":
        manifest["norm"] = {"state": {"center": [0.], "scale": [1.000000000001]}}
    elif case == "tokenizer":
        manifest["tokenizer"] = dict(tokenizer, length=2)
    elif case == "episode-order":
        manifest["identity"]["episodes"] = episodes[::-1]
    elif case == "episode-record":
        manifest["identity"]["episodes"] = [dict(episodes[0], length=2), *episodes[1:]]
    elif case == "validation-split":
        manifest["val_episodes"] = [3, 2]
    computed = modal_demo_cache.manifest_fingerprint(manifest)
    manifest["fingerprint"] = checkpoint["cache_fingerprint"] if case == "stale-v1-fingerprint" else computed
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    if case != "missing-check":
        check = modal_demo_cache.pixel_check_result(computed, CAMERAS)
        if case == "unequal-pixels":
            check["equal"] = False
        elif case == "missing-frame":
            check["frames"].pop()
        elif case == "missing-camera":
            check["cameras"].pop()
        elif case == "wrong-cache":
            check["cache_fingerprint"] = "0" * 64
        check["sha256"] = sha256(json.dumps(check, sort_keys=True).encode()).hexdigest()
        if case == "bad-check-digest":
            check["sha256"] = "0" * 64
        (tmp_path / modal_demo_cache.PIXEL_CHECK).write_text(json.dumps(check))
    if error:
        with pytest.raises(ValueError, match=error):
            modal_posttrain.stage_demo_ids(tmp_path, None, checkpoint)
    else:
        assert modal_posttrain.stage_demo_ids(tmp_path, None, checkpoint) == ([0, 1], "content")
        assert modal_posttrain.stage_demo_ids(tmp_path, [1], checkpoint) == ([1], "content")


@pytest.mark.parametrize("sampler, corrupt", [
    ("euler", None), ("flow-sde", None), ("flow-sde", "logp_old"), ("flow-sde", "s2"),
    ("flow-sde", "replica_id"), ("flow-sde", "chunk_seed"), ("flow-sde", "wrong_variance"),
    ("flow-sde", "executed_actions"), ("flow-sde", "nonfinite_logp"), ("flow-sde", "mu_old"),
    ("flow-sde", "proposal"), ("euler", "proposal"), ("euler", "proposal_shape"),
    ("flow-sde", "proposal_overflow"), ("euler", "proposal_overflow"),
    ("flow-sde", "eef_position"), ("euler", "bowl_pose"), ("euler", "initial_bowl_plate_z"),
])
def test_collect_stage_pool_resumes_and_packs_both_samplers(tmp_path, monkeypatch, synthetic_replay, sampler, corrupt):
    from scripts import collect_pool

    base, _, _, replay_arrays = synthetic_replay
    v1 = checkpoint_digest(base)
    monkeypatch.setattr(protocols, "V1_SHA256", v1)
    monkeypatch.setattr(protocols, "TASKS", range(1))
    monkeypatch.setattr(protocols, "POOL_PER_TASK", 2)
    monkeypatch.setattr(protocols, "ROUND_ONE_PER_TASK", 1)
    monkeypatch.setattr(protocols, "PRACTICE_PER_TASK", 2)
    monkeypatch.setattr(protocols, "FINAL_PER_TASK", 1)
    monkeypatch.setattr(protocols, "STAGE_AUDIT_PER_TASK", 1)
    locks = protocols.stage_locks(list(range(50)), {}, 1)
    locks_dir = tmp_path / "locks"
    protocols.write_stage_locks(locks_dir, locks)
    directory = tmp_path / "pool"
    calls = []

    def collect(results, spec, jobs, record, **kwargs):
        assert record and kwargs["spend_cap"] == 4.
        pending = list(results.pending(spec, jobs, record=True))
        calls.append(len(pending))
        metadata = shard_metadata()
        worker = modal_app._worker_signature(kwargs["config"])
        for job in pending[:4]:
            actual_sampler = "flow-sde" if job.get("sde") else "euler"
            done = np.arange(8) == 7
            success = job.get("replica_id", 0) % 2 == 0
            observations = {key: np.repeat(replay_arrays[key][:1], 8, axis=0) for key in recap.RecapReplay.obs_fields}
            seeds = [chunk_seed(job, i) for i in range(8)]
            shard = dict(**observations, task_id=np.zeros(8, dtype=int), m=np.full(8, 5),
                         proposal=np.zeros((8, 16, 7), np.float16), executed_actions=np.zeros((8, 5, 7), np.float32),
                         done=done, reward=done & success, reset_seed=job["init"][1], behavior_sha256=v1,
                         sampler=actual_sampler, flow_steps=10, sampler_settings=json.dumps(job.get("sde"), sort_keys=True),
                         settled_pose_sha256="pose", settled_obs_sha256="obs", chunk_seed=np.array(seeds, dtype=np.uint64))
            if "group_id" in job:
                shard.update(group_id=job["group_id"], replica_id=job["replica_id"])
            if job.get("_progress"):
                shard.update({name: np.zeros((8, *shape), dtype=bool if name == "bowl_pad_contacts" else float)
                              for name, shape in progress.FIELDS.items()})
                shard["eef_position"][:, 0] = np.arange(8, 0, -1) * .01 * job["replica_id"]
                if corrupt in progress.FIELDS:
                    shard[corrupt][0, 0] = np.nan
            if actual_sampler == "flow-sde":
                # A full Flow-SDE transition for a synthetic denoiser with zero velocity.
                generators = [torch.Generator().manual_seed(seed) for seed in seeds]
                indices = sde_indices(**job["sde"])
                x = torch.stack([torch.randn(16, 7, generator=g) for g in generators])
                t_index = torch.tensor([indices[torch.randint(len(indices), (), generator=g).item()] for g in generators])
                t = (10 - t_index).float() / 10
                s2 = flow_sde_variance(t_index, job["sde"]["sigma_scale"], 10)
                mu = flow_sde_mean(x, torch.zeros_like(x), t, s2, 10)
                eps = torch.stack([torch.randn(16, 7, generator=g) for g in generators])
                y = mu + s2.sqrt()[:, None, None] * eps
                transition = dict(x=x, y=y, mu_old=mu, s2=s2, t_index=t_index, logp_old=gaussian_logprob(y, mu, s2))
                shard.update({field: tensor.numpy() for field, tensor in transition.items()})
                shard["proposal"] = y.numpy().astype(np.float16)
                if corrupt == "logp_old":
                    del shard[corrupt]
                elif corrupt == "s2":
                    shard[corrupt] = shard[corrupt][:-1]
                elif corrupt == "replica_id":
                    shard[corrupt] = 4
                elif corrupt == "chunk_seed":
                    shard[corrupt] = shard[corrupt][::-1]
                elif corrupt == "wrong_variance":
                    shard["s2"][0] *= 2
                elif corrupt == "executed_actions":
                    shard[corrupt][0, 0, 0] = np.inf
                elif corrupt == "nonfinite_logp":
                    shard["logp_old"][0] = np.nan
                elif corrupt == "mu_old":
                    shard[corrupt][0, 0, 0] = np.nan
            if corrupt == "proposal":
                shard["proposal"][0, 0, 0] = np.nan
            elif corrupt == "proposal_shape":
                shard["proposal"] = shard["proposal"][:, :, :-1]
            elif corrupt == "proposal_overflow":
                shard["proposal"] = shard["proposal"].astype(np.float64)
                shard["proposal"][0, 0, 0] = 1e100
            video = b"pilot failure" if job.get("_failure_video") and not success else None
            results.commit(dict(job, **metadata, policy_spec=spec, checkpoint_sha256=v1, behavior_sha256=v1,
                                device="cpu", modal_worker=worker, mujoco_gl=worker["mujoco_gl"],
                                success=success, sampler=actual_sampler, settled_pose_sha256="pose",
                                settled_obs_sha256="obs", steps=10, policy_calls=8, episode_length=40,
                                progress_sha256=progress.version_sha256() if job.get("_progress") else None,
                                video_sha256=sha256(video).hexdigest() if video else None,
                                max_episode_steps=220, n_action_steps=5), trajectory_bytes(shard), video)
        if len(pending) > 4:
            raise RuntimeError("interrupted mock collection")

    monkeypatch.setattr(modal_app, "collect_modal", collect)
    args = ["--base", f"tiny:{base}", "--locks", str(locks_dir), "--spend-cap", "4", "--wandb", "disabled"]
    pool_args = [*args, "--seed", "100", "--out", str(directory)]
    if sampler == "euler":
        pool_args += ["--sampler", "euler"]
    with pytest.raises(RuntimeError, match="interrupted"):
        collect_pool.main(pool_args)
    if corrupt:
        reason = {"logp_old": "missing fields: logp_old", "s2": "wrong decision count for s2",
                  "replica_id": "mismatched replica_id", "chunk_seed": "mismatched chunk seeds",
                  "wrong_variance": "incorrect transition variance s2", "executed_actions": "nonfinite executed actions",
                  "nonfinite_logp": "invalid logp_old", "mu_old": "invalid mu_old",
                  "proposal": "nonfinite proposal prefix", "proposal_shape": "invalid proposal shape",
                  "proposal_overflow": "must use float16 proposals",
                  **{field: f"Invalid progress field {field}" for field in progress.FIELDS}}[corrupt]
        with pytest.raises(ValueError, match=reason):
            collect_pool.main(pool_args)
        assert not (directory / "collection-manifest.json").exists()
        return
    receipt = collect_pool.main(pool_args)
    assert collect_pool.main(pool_args) == receipt
    with pytest.raises(ValueError, match="CPU worker configuration"):
        collect_pool.main([*pool_args, "--rollout-cpu", "4"])
    results_path = directory / "results.jsonl"
    receipt_path = directory / "collection-manifest.json"
    original_results = results_path.read_bytes()
    rows = [json.loads(line) for line in original_results.splitlines()]
    first = rows[0]
    for update, reason in ((dict(device="cuda"), "recorded CPU device"),
                           (dict(progress_sha256="0" * 64), "progress implementation"),
                           (dict(modal_worker=dict(first["modal_worker"], gpu="L4")), "CPU worker configuration")):
        tampered_results = "".join(json.dumps(row) + "\n" for row in (dict(first, **update), *rows[1:])).encode()
        results_path.write_bytes(tampered_results)
        forged = protocols.seal_manifest(**{**receipt, "results_sha256": sha256(tampered_results).hexdigest()})
        receipt_path.write_bytes(protocols.manifest_bytes(forged))
        with pytest.raises(ValueError, match=reason):
            collect_pool.main(pool_args)
        with pytest.raises(ValueError, match=reason):
            recap.read_stage_pool(directory, v1, 100, locks["pools"])
    results_path.write_bytes(original_results)
    receipt_path.write_bytes(protocols.manifest_bytes(receipt))
    assert calls == [8, 4]
    assert receipt["sampler"] == sampler and receipt["per_task"] == {"0": {"episodes": 8, "successes": 4}}
    assert len(receipt["shard_sha256"]) == 8
    assert receipt["progress_sha256"] == progress.version_sha256()
    assert receipt["failure_videos"] == len(receipt["top_phi_failures"]) == 4
    assert [entry["replica_id"] for entry in receipt["top_phi_failures"]] == [1, 1, 3, 3]
    assert all(entry["decision"] == 7 for entry in receipt["top_phi_failures"])
    clip = directory / receipt["top_phi_failures"][0]["video"]
    original_clip = clip.read_bytes()
    clip.write_bytes(b"changed clip")
    with pytest.raises(ValueError, match="Pilot failure video hash"):
        recap.read_stage_pool(directory, v1, 100, locks["pools"])
    clip.write_bytes(original_clip)
    shard_path = directory / rows[0]["trajectory"]
    original_shard = shard_path.read_bytes()
    with np.load(shard_path, allow_pickle=False) as data:
        altered = dict(data)
    altered["eef_position"][0, 0] += .01
    shard_path.write_bytes(trajectory_bytes(altered))
    with pytest.raises(ValueError, match="shard or results hashes"):
        recap.read_stage_pool(directory, v1, 100, locks["pools"])
    shard_path.write_bytes(original_shard)
    pool = recap.read_stage_pool(directory, v1, 100, locks["pools"])
    if sampler == "euler":
        with pytest.raises(ValueError, match="requires a Flow-SDE seed pool"):
            recap.read_stage_pool(directory, v1, 100, locks["pools"], require_flow_sde=True)
    else:
        assert pool == recap.read_stage_pool(directory, v1, 100, locks["pools"], require_flow_sde=True)
    stats = {}
    for mode in ("rft", *protocols.RECAP_VARIANTS):
        pack_path = tmp_path / f"{mode}.zip"
        stats[mode] = modal_posttrain.build_rollout_pack([], mode, pack_path, stage_pool=pool)
        with ZipFile(pack_path) as pack:
            pack.extractall(tmp_path / mode)
        replay = recap.RecapReplay(tmp_path / mode, successes_only=mode == "rft")
        assert bool(replay.sample(1, np.random.default_rng(0)))
        assert len(replay.episodes) == (4 if mode == "rft" else 8)
    assert all(item["pool_sha256"] == pool[1] for item in stats.values())
    gate_path = tmp_path / "gate.npz"
    recap.pack_gate_decisions(pool[0], gate_path)
    with np.load(gate_path) as decisions:
        assert decisions["m"].tolist() == [5] * 64

    manifest_path = directory / "manifest.json"
    locked = locks["pools"]["pools"]["100"]
    for tampered in (locked["jobs"], {k: v for k, v in locked.items() if k != "seed"},
                     dict(locked, seed=0), dict(locked, sha256="wrong"),
                     protocols.seal_manifest(**{**locked, "jobs": list(reversed(locked["jobs"]))})):
        manifest_path.write_bytes(protocols.manifest_bytes(tampered))
        with pytest.raises(ValueError, match="manifest seed, sha256 or job list"):
            recap.read_stage_pool(directory, v1, 100, locks["pools"])
    manifest_path.write_bytes(protocols.manifest_bytes(locked))
    with pytest.raises(ValueError, match="manifest seed, sha256 or job list"):
        recap.read_stage_pool(directory, v1, 0, locks["pools"])
    with pytest.raises(ValueError, match="preregistered v1"):
        recap.read_stage_pool(directory, "other-base", 100, locks["pools"])
    results = directory / "results.jsonl"
    original = results.read_text()
    row = json.loads(original.splitlines()[0])
    results.write_text(json.dumps(dict(row, behavior_sha256="other-base")) + "\n" + original)
    with pytest.raises(ValueError, match="preregistered v1 behavior"):
        recap.read_stage_pool(directory, v1, 100, locks["pools"])

    practice = tmp_path / "practice"
    collect_pool.main([*args, "--practice", "--out", str(practice)])
    assert len(recap.stage_recording(practice, locks["practice"])[0]) == 2
    with pytest.raises(ValueError, match="manifest seed, sha256 or job list"):
        recap.stage_recording(directory, locks["practice"])
    (practice / "manifest.json").write_bytes(protocols.manifest_bytes(dict(locks["practice"], sha256="wrong")))
    with pytest.raises(ValueError, match="manifest seed, sha256 or job list"):
        recap.stage_recording(practice, locks["practice"])


def test_stage_gates_compare_ema_proposals_on_the_same_noise(tmp_path, tiny_models):
    _, policy, ckpt, inputs, _, _ = tiny_models
    path = tmp_path / "gates.npz"
    np.savez_compressed(path, **{key: value[:1].expand(64, *value.shape[1:]).numpy()
                                for key, value in zip(recap.RecapReplay.obs_fields, inputs, strict=True)},
                        m=np.full(64, 2))
    from core.policies import TinyVLA
    from scripts.posttrain import deployment

    base = TinyVLA(ckpt)
    gates = recap.ActionGates(path, base, policy)
    assert gates.zero_update
    assert gates.measure(policy, conditioned=True) == dict(
        decisions=64, noise_seed=recap.GATE_SEED, zero_update_bit_identical=True, mean_abs_action_delta_vs_v1=0.,
        mean_abs_good_bad_action_delta=0., mean_abs_good_null_action_delta=0., label_flip_passed=False)
    ema = {key: value.clone() for key, value in policy.model.state_dict().items()}
    with torch.no_grad():
        policy.model.label_embed.weight[GOOD, ::2] = 1
    # Only the raw label row changes initially, so the deployed EMA must still match v1.
    assert gates.measure(deployment(policy, ema, "cpu"), conditioned=True)["mean_abs_action_delta_vs_v1"] == 0.
    update_recap_ema(ema, policy.model, .999)
    metrics = gates.measure(deployment(policy, ema, "cpu"), conditioned=True)
    assert metrics["mean_abs_action_delta_vs_v1"] > 0
    assert metrics["mean_abs_good_bad_action_delta"] == metrics["mean_abs_good_null_action_delta"]


@pytest.mark.parametrize("variant", protocols.RECAP_VARIANTS)
@pytest.mark.parametrize("zero_passes", [False, True], ids=["zero-update", "label-flip"])
def test_stage_gate_failure_never_publishes_latest(tmp_path, monkeypatch, synthetic_replay, zero_passes, variant):
    from scripts import posttrain

    base, _, rollouts, data = synthetic_replay
    sample = dict({key: data[key][0] for key in recap.RecapReplay.obs_fields}, label=GOOD), data["proposal"][0], 1.
    replay = SimpleNamespace(ends=[1], shards=[], fingerprint="pool", counts={0: 1},
                             sample=lambda count, _: [sample] * count)
    monkeypatch.setattr(recap, "RecapReplay", lambda _: replay)
    def prepare(*_, **kwargs):
        assert kwargs["variant"] == variant
        return {}

    monkeypatch.setattr(recap, "prepare_recap", prepare)

    def measure(*_, **kwargs):
        assert kwargs["conditioned"]
        assert not (tmp_path / "worker/latest.pt").exists()
        return dict(zero_update_bit_identical=True, label_flip_passed=False, mean_abs_good_bad_action_delta=0.)

    monkeypatch.setattr(recap, "ActionGates", lambda *_: SimpleNamespace(zero_update=zero_passes, measure=measure))
    args = SimpleNamespace(base=f"tiny:{base}", out=tmp_path / "worker", stage_pool=True, mode=variant,
                           gate_pack=tmp_path / "gate-decisions.npz",
                           device="cpu", seed=0, label_dropout=.2, label_lr=.001, demo_cache=None,
                           demo_episodes_from_base=False, demo_frac=0., rollouts=[rollouts], value_steps=1,
                           steps=2, batch_size=2, lr=.0001, fp32=True, freeze="vision+prefix", ema=.999,
                           original_base_sha256=checkpoint_digest(base), resume=False, wandb="disabled", save_every=1)
    with pytest.raises(posttrain.GateFailure) as failure:
        posttrain.train(args)
    receipt = json.loads((args.out / "training.json").read_text())
    assert receipt == failure.value.receipt and receipt["gates"]["passed"] is False
    assert receipt["completed_steps"] == (2 if zero_passes else 0)
    assert not (args.out / "latest.pt").exists()
    launcher = tmp_path / "launcher"
    with pytest.raises(SystemExit, match=receipt["gates"]["reason"]):
        modal_posttrain.publish_training_result(launcher, receipt, "worker log", b"unqualified weights")
    assert json.loads((launcher / "training.json").read_text()) == receipt
    assert not (launcher / "latest.pt").exists()


def test_stage_launcher_requires_explicit_gate_source(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(modal_posttrain, "run_modal_posttrain", lambda args: args)
    common = ["--base", "tiny:v1.pt", "--pool", "pool", "--locks", "locks", "--mode", "rft",
              "--steps", "400", "--out", str(tmp_path / "fit")]
    with pytest.raises(SystemExit) as fail:
        modal_posttrain.main(common)
    assert fail.value.code == 2 and "--gate-decisions or --smoke-gates" in capsys.readouterr().err
    assert modal_posttrain.main([*common, "--gate-decisions", "practice"]).gate_decisions.name == "practice"
    assert modal_posttrain.main([*common, "--smoke-gates"]).smoke_gates
    with pytest.raises(SystemExit) as fail:
        modal_posttrain.main([*common, "--gate-decisions", "practice", "--selection", "alternate.json"])
    assert fail.value.code == 2 and "unrecognized arguments: --selection" in capsys.readouterr().err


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
