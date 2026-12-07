import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from methods import sft
from methods.sft import mv


@pytest.fixture
def demo_cache(tmp_path):
    tasks = ["pick up the bowl", "open the drawer"]
    episodes = [dict(episode_index=i, tasks=[tasks[i % 2]], length=3, offset=i * 3) for i in range(8)]
    meta = dict(complete=True, image_size=8, frames=24, fingerprint="test-cache",
                identity=dict(tasks=tasks, episodes=episodes), val_episodes=[2, 7],
                tokenizer=mv.tokenizer(tasks), norm={
                    "state": dict(center=[1.] * 8, scale=[2.] * 8),
                    "action": dict(center=[0.] * 7, scale=[2.] * 7),
                })
    cache = tmp_path / "cache"
    cache.mkdir()
    arrays = mv.open_arrays(cache, meta, "w+")
    for ep in episodes:
        i = ep["episode_index"]
        rows = slice(ep["offset"], ep["offset"] + ep["length"])
        arrays["episode"][rows] = i
        arrays["task"][rows] = i % 2
        arrays["frame"][rows] = np.arange(ep["length"])
        arrays["images"][rows] = i
        arrays["state"][rows] = 3
        arrays["actions"][rows] = i / 4
    for array in arrays.values():
        array.flush()
    (cache / "manifest.json").write_text(json.dumps(meta))
    return cache, meta


def test_select_episodes(demo_cache):
    _, meta = demo_cache
    selected = sft.select_episodes(meta, 2, seed=5)
    assert selected == sft.select_episodes(meta, 2, seed=5)
    assert set(selected).isdisjoint(meta["val_episodes"])
    tasks = {ep["episode_index"]: ep["tasks"][0] for ep in meta["identity"]["episodes"]}
    for task in meta["identity"]["tasks"]:
        assert sum(tasks[i] == task for i in set(selected)) == 2
    assert len(selected) == 4
    with pytest.raises(ValueError, match="has 3 training demos, need 4"):
        sft.select_episodes(meta, 4, seed=5)


class TinyTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.patch = nn.Conv2d(3, self.config.hidden_size, 16, stride=16)

    def forward(self, *, pixel_values, interpolate_pos_encoding):
        assert interpolate_pos_encoding
        return SimpleNamespace(last_hidden_state=self.patch(pixel_values).flatten(2).transpose(1, 2))


@pytest.mark.parametrize("interrupted_after", [("distill", 1), ("distill", 2), ("train", 2)])
def test_train_resume_and_tiny_policy(demo_cache, tmp_path, monkeypatch, interrupted_after):
    cache, meta = demo_cache
    config = mv.Config(image_size=8, num_cameras=2, vocab_size=len(meta["tokenizer"]["vocab"]), horizon=2,
                       action_dim=7, state_dim=8, width=8, depth=1, heads=2, head_dim=4, mlp=16,
                       expert_width=8, expert_mlp=16, vit_width=8, vit_depth=1, vit_heads=2)
    args = SimpleNamespace(cache=cache, out=tmp_path / "reference", device="cpu", seed=5, demos_per_task=1,
                           steps=3, distill_steps=2, batch_size=2, distill_batch_size=1, lr=3e-4,
                           ema=.999, color_jitter=True, resume=False, compile=False, wandb="offline")
    selected = sft.select_episodes(meta, args.demos_per_task, args.seed)
    sampled_sizes = []
    events = []
    original_batch = mv.Batches.batch

    def init_wandb(**kwargs):
        assert kwargs["project"] == "microvla-rl"
        assert kwargs["group"] == "sft"
        return SimpleNamespace(log=lambda metrics, step: events.append((step, metrics)), finish=lambda: None)

    def check_batch(self, size, device, split="train", rng=None):
        images, state, instr, actions = original_batch(self, size, device, split, rng)
        ids = images[:, 0, 0, 0, 0]
        allowed = selected if split == "train" else meta["val_episodes"]
        assert set(ids.tolist()) <= set(allowed)
        torch.testing.assert_close(state, torch.ones_like(state))
        torch.testing.assert_close(actions, (ids.float() / 8)[:, None, None].expand_as(actions))
        if split == "train":
            sampled_sizes.append(size)
        return images, state, instr, actions

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init_wandb))
    monkeypatch.setattr(sft, "load_teacher", lambda device: TinyTeacher().to(device).eval().requires_grad_(False))
    monkeypatch.setattr(mv.Batches, "batch", check_batch)
    monkeypatch.setattr(sft, "SAVE_EVERY", 1)
    reference_path = sft.run_sft(args, config=config)
    assert sampled_sizes == [1, 1, 2, 2, 2]
    assert events[0][0] == args.distill_steps
    assert events[-1][0] == args.distill_steps + args.steps
    assert {"train/loss", "train/lr", "train/steps_per_s", "val/loss"} <= events[-1][1].keys()

    original_save = mv.save_checkpoint

    def interrupt(path, model, opt, phase, step, *rest):
        original_save(path, model, opt, phase, step, *rest)
        if (phase, step) == interrupted_after:
            raise RuntimeError("simulated interruption")

    args.out = tmp_path / "resumed"
    with monkeypatch.context() as patch:
        patch.setattr(mv, "save_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            sft.run_sft(args, config=config)
    args.resume = True
    path = sft.run_sft(args, config=config)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    assert checkpoint["phase"] == "train"
    assert checkpoint["step"] == 3
    assert {state["step"].item() for state in checkpoint["opt"]["state"].values()} == {3}
    assert checkpoint["norm"] == meta["norm"]
    assert checkpoint["settings"]["episode_ids"] == selected
    sidecar = json.loads(path.with_name("episodes.json").read_text())
    assert sidecar["episode_ids"] == selected
    for key in ("model", "ema", "torch_rng"):
        torch.testing.assert_close(checkpoint[key], reference[key], rtol=0, atol=0)
    assert checkpoint["numpy_rng"] == reference["numpy_rng"]

    policy = mv.TinyPolicy(checkpoint, device="cpu")
    for name, weight in policy.model.state_dict().items():
        torch.testing.assert_close(weight, checkpoint["ema"][name], rtol=0, atol=0)
    batch = {camera: torch.zeros(1, 8, 8, 3, dtype=torch.uint8) for camera in mv.CAMERAS}
    batch.update({"observation.state": torch.zeros(1, 8), "task": [meta["identity"]["tasks"][0]]})
    actions = policy.predict_action_chunk(batch, noise=torch.zeros(1, config.horizon, 7), num_steps=10)
    assert actions.shape == (1, config.horizon, 7)
    assert torch.isfinite(actions).all()
