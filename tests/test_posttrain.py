import numpy as np
import pytest
import torch

from core.policies import load_policy, read_tiny, torch_save
from core.replay import RolloutReplay
from core.rollout import trajectory_bytes
from methods import awr
from scripts.posttrain import main


@pytest.fixture
def synthetic_replay(tmp_path):
    from train import Config, MicroVLA

    torch.set_num_threads(2)
    cfg = Config(image_size=16, num_cameras=2, vocab_size=8, horizon=5, action_dim=7, state_dim=8,
                 width=24, depth=1, heads=2, head_dim=12, mlp=32, expert_width=16, expert_mlp=24,
                 vit_width=24, vit_depth=1, vit_heads=2)
    base = tmp_path / "base.pt"
    model = MicroVLA(cfg)
    torch_save(base, dict(phase="train", config=vars(cfg), model=model.state_dict(),
                          tokenizer={"length": 3, "vocab": {"<pad>": 0, "<unk>": 1, "pick": 2}},
                          norm={k: {"center": [0.] * n, "scale": [1.] * n} for k, n in (("state", 8), ("action", 7))}))
    rollouts = tmp_path / "rollouts"
    rollouts.mkdir()
    rng = np.random.default_rng(7)
    data = dict(images=rng.integers(256, size=(3, 2, 3, 16, 16), dtype=np.uint8),
                state=np.zeros((3, 8), np.float32), tokens=np.tile([2, 0, 0], (3, 1)),
                task_id=np.zeros(3, np.int64), proposal=rng.normal(size=(3, 5, 7)).astype(np.float16),
                executed_actions=np.zeros((3, 5, 7), np.float32), m=np.array([5, 5, 2]),
                reward=np.array([0, 0, 1]), done=np.array([False, False, True]))
    (rollouts / "success.npz").write_bytes(trajectory_bytes(data))
    (rollouts / "failure.npz").write_bytes(trajectory_bytes({**data, "reward": np.zeros(3), "task_id": np.ones(3)}))
    return base, model, rollouts, data


def test_posttrain_and_resume(tmp_path, synthetic_replay):
    base, model, rollouts, data = synthetic_replay
    assert RolloutReplay([rollouts], "rft").counts == {0: 3, 1: 0}
    assert RolloutReplay([rollouts], "all").counts == {0: 3, 1: 3}
    policy = load_policy(f"tiny:{base}", "cpu")
    batch = policy.collate([{k: data[k][i] for k in ("images", "state", "tokens")} for i in range(3)])
    batch["actions"] = torch.from_numpy(data["proposal"].astype(np.float32))
    torch.manual_seed(1)
    per_sample = policy.loss(batch)
    torch.manual_seed(1)
    assert per_sample.shape == (3,)
    torch.testing.assert_close(per_sample.mean(), policy.loss(batch, reduction="mean"))

    opts = ["--base", f"tiny:{base}", "--rollouts", str(rollouts), "--mode", "rft", "--batch-size", "2",
            "--ema", "0.9", "--freeze", "vision+prefix", "--device", "cpu", "--wandb", "disabled"]
    path = main([*opts, "--steps", "3", "--out", str(tmp_path / "run")])
    ckpt, _ = read_tiny(path)
    assert ckpt["step"] == 3
    trained = load_policy(f"tiny:{path}", "cpu")
    assert not torch.equal(trained.model.action_out.weight, model.action_out.weight)
    torch.testing.assert_close(trained.model.vision.patch.weight, model.vision.patch.weight, atol=0, rtol=0)
    assert torch.equal(trained.model.action_out.weight, ckpt["ema"]["action_out.weight"])

    path = main([*opts, "--steps", "4", "--out", str(tmp_path / "run"), "--resume"])
    resumed, _ = read_tiny(path)
    direct, _ = read_tiny(main([*opts, "--steps", "4", "--out", str(tmp_path / "direct")]))
    assert resumed["step"] == 4
    for key in direct["model"]:
        assert torch.equal(resumed["model"][key], direct["model"][key])


def test_awr_posttrain_and_resume(tmp_path, synthetic_replay, monkeypatch):
    base, model, rollouts, data = synthetic_replay
    # Hold out several whole episodes while still fitting on both outcomes.
    for i in range(4):
        (rollouts / f"success_{i}.npz").write_bytes(trajectory_bytes(data))
        (rollouts / f"failure_{i}.npz").write_bytes(trajectory_bytes({**data, "reward": np.zeros(3)}))
    assert RolloutReplay([rollouts], "awr").counts == {0: 27, 1: 3}
    opts = ["--base", f"tiny:{base}", "--rollouts", str(rollouts), "--mode", "awr", "--batch-size", "2",
            "--value-steps", "12", "--device", "cpu", "--wandb", "disabled"]
    path = main([*opts, "--steps", "3", "--out", str(tmp_path / "awr")])
    ckpt, _ = read_tiny(path)
    assert ckpt["step"] == 3
    assert not torch.equal(ckpt["model"]["action_out.weight"], model.action_out.weight)
    weights, metrics = (ckpt["awr"][key] for key in ("weights", "metrics"))
    assert weights.shape == (30,) and not weights.requires_grad and (weights > 0).all()
    assert metrics["weights/mean"] == pytest.approx(1.)
    assert metrics["value/heldout_episodes"] == 2
    assert metrics["value/heldout_bce"] > 0
    assert 0 <= metrics["value/task_mean_brier"] <= 1
    direct, _ = read_tiny(main([*opts, "--steps", "4", "--out", str(tmp_path / "direct")]))

    def fail_if_refit(*args):
        pytest.fail("AWR resume refit the round's value head")

    monkeypatch.setattr(awr, "prepare_awr", fail_if_refit)
    resumed, _ = read_tiny(main([*opts, "--steps", "4", "--out", str(tmp_path / "awr"), "--resume"]))
    torch.testing.assert_close(resumed["model"], direct["model"], rtol=0, atol=0)
    torch.testing.assert_close(resumed["awr"]["weights"], weights, rtol=0, atol=0)


def test_tiny_features_exclude_padding(synthetic_replay):
    base, _, _, data = synthetic_replay
    policy = load_policy(f"tiny:{base}", "cpu")
    batch = policy.collate([{k: data[k][i] for k in ("images", "state", "tokens")} for i in range(3)])
    features = policy.features(batch)
    assert features.shape == (3, policy.model_config.width) and not features.requires_grad
    torch.testing.assert_close(features, policy.features({**batch, "tokens": batch["tokens"][:, :1]}))
