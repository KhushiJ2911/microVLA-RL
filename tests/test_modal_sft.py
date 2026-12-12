from contextlib import contextmanager, nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from methods import sft
from methods.sft import mv
from test_sft import TinyTeacher, demo_cache


def test_pack_round_trip_and_size(demo_cache, tmp_path, capsys):
    cache, manifest = demo_cache
    args = SimpleNamespace(cache=cache, pack=tmp_path / "subset.npz", demos_per_task=2, seed=5)
    selected = sft.select_episodes(manifest, args.demos_per_task, args.seed)
    arrays = mv.open_arrays(cache, manifest)
    rows = np.flatnonzero(np.isin(arrays["episode"], selected))

    assert sft.pack_subset(cache, args.demos_per_task, args.seed, args.pack) == args.pack
    report = json.loads(capsys.readouterr().out)
    assert report["pack_bytes"] == args.pack.stat().st_size
    assert report["uncompressed_bytes"] == sum(array[rows].nbytes for array in arrays.values())
    assert report["training_frames"] == len(rows)
    assert report["selected_episodes"] == len(selected)
    assert report["pack_bytes"] < report["uncompressed_bytes"]

    with np.load(args.pack, allow_pickle=False) as pack:
        assert set(pack.files) == {*arrays, "manifest"}
        for name, array in arrays.items():
            assert pack[name].dtype == array.dtype
            np.testing.assert_array_equal(pack[name], array[rows])
    with sft.training_batches(args, horizon=4) as (packed, episode_ids):
        assert episode_ids == selected
        assert packed.meta["norm"] == manifest["norm"]
        assert packed.meta["tokenizer"] == manifest["tokenizer"]
        assert packed.meta["fingerprint"] == manifest["fingerprint"]
        assert not packed.indices["val"].size
        np.testing.assert_array_equal(packed.ends, np.repeat([2, 5, 8, 11], 3))
    args.seed += 1
    with pytest.raises(ValueError, match="must match the pack"), sft.training_batches(args, horizon=4):
        pytest.fail("Accepted a mismatched seed")


def test_pack_and_cache_train_identically(demo_cache, tmp_path, monkeypatch):
    cache, manifest = demo_cache
    arrays = mv.open_arrays(cache, manifest, "r+")
    source_rows = np.arange(manifest["frames"])
    # Give each frame a unique pixel and action so sampling and padding are observable.
    arrays["images"][:, 0, 0, 0, 0] = source_rows
    arrays["state"][:] += arrays["frame"][:, None]
    arrays["actions"][:] = source_rows[:, None]
    for array in arrays.values():
        array.flush()
    config = mv.Config(image_size=8, num_cameras=2, vocab_size=len(manifest["tokenizer"]["vocab"]), horizon=4,
                       action_dim=7, state_dim=8, width=8, depth=1, heads=2, head_dim=4, mlp=16,
                       expert_width=8, expert_mlp=16, vit_width=8, vit_depth=1, vit_heads=2)
    args = SimpleNamespace(cache=cache, pack=None, out=tmp_path / "from-cache", device="cpu", seed=5,
                           demos_per_task=2, steps=3, distill_steps=2, batch_size=3, distill_batch_size=2,
                           lr=3e-4, ema=.999, color_jitter=True, resume=False, compile=False, wandb="disabled")
    selected = sft.select_episodes(manifest, args.demos_per_task, args.seed)
    selected_rows = source_rows[np.isin(arrays["episode"], selected)]
    expected_rng = np.random.default_rng(args.seed)
    original_batch = mv.Batches.batch
    batches = []

    def record_batch(self, size, device, split="train", rng=None):
        batch = original_batch(self, size, device, split, rng)
        if split == "train":
            rows = expected_rng.choice(selected_rows, size)
            np.testing.assert_array_equal(batch[0][:, 0, 0, 0, 0].numpy(), rows)
            ends = rows - arrays["frame"][rows] + 2
            future = np.minimum(rows[:, None] + np.arange(config.horizon), ends[:, None])
            expected = torch.from_numpy(arrays["actions"][future]) / 2
            torch.testing.assert_close(batch[3], expected, rtol=0, atol=0)
            batches.append(batch)
        return batch

    monkeypatch.setattr(mv.Batches, "batch", record_batch)
    monkeypatch.setattr(sft, "load_teacher", lambda device: TinyTeacher().to(device).eval().requires_grad_(False))
    from_cache = sft.run_sft(args, config=config)
    cache_batches, batches = batches, []
    expected_rng = np.random.default_rng(args.seed)
    args.pack = sft.pack_subset(cache, args.demos_per_task, args.seed, tmp_path / "subset.npz")
    args.out = tmp_path / "from-pack"
    from_pack = sft.run_sft(args, config=config)

    assert len(cache_batches) == len(batches) == args.distill_steps + args.steps
    for cached, packed in zip(cache_batches, batches, strict=True):
        torch.testing.assert_close(cached, packed, rtol=0, atol=0)
    cached = torch.load(from_cache, map_location="cpu", weights_only=True)
    packed = torch.load(from_pack, map_location="cpu", weights_only=True)
    assert packed["phase"] == "train" and packed["step"] == 3
    for key in ("model", "ema", "torch_rng"):
        torch.testing.assert_close(cached.pop(key), packed.pop(key), rtol=0, atol=0)
    cached_opt, packed_opt = cached.pop("opt"), packed.pop("opt")
    assert cached_opt["param_groups"] == packed_opt["param_groups"]
    torch.testing.assert_close(cached_opt["state"], packed_opt["state"], rtol=0, atol=0)
    assert cached == packed
    assert from_cache.with_name("episodes.json").read_bytes() == from_pack.with_name("episodes.json").read_bytes()


@pytest.mark.parametrize("after_first_fit", [False, True])
def test_modal_sft_checks_stop_marker_before_each_submission(tmp_path, monkeypatch, after_first_fit, fake_receipt):
    from infra import modal_sft
    from infra.spend import SpendRefused

    marker = tmp_path / "failure.json"
    monkeypatch.setenv("MICROVLA_STAGE1_FAILURE", str(marker))
    submissions = []

    @contextmanager
    def cold_setup():
        if not after_first_fit:
            marker.touch()
        yield

    def spawn(settings, *_):
        submissions.append(settings["demos_per_task"])
        marker.touch()
        return SimpleNamespace(get=lambda: (b"checkpoint", b"{}", "log", 1.))

    app = SimpleNamespace(name="test-sft", run=cold_setup,
                          function=lambda **_: lambda _: SimpleNamespace(spawn=spawn))
    monkeypatch.setattr(modal_sft, "modal", SimpleNamespace(App=lambda _: app, enable_output=nullcontext))
    monkeypatch.setattr(modal_sft, "microvla_root", lambda: tmp_path)
    monkeypatch.setattr(modal_sft, "image_for",
                        lambda _: SimpleNamespace(add_local_file=lambda *_, **__: None))
    monkeypatch.setattr(modal_sft, "reserve", lambda *_, **__: nullcontext(fake_receipt))
    monkeypatch.setattr(sft, "pack_subset", lambda _cache, _count, _seed, target: target)
    out = tmp_path / "sweep"
    with pytest.raises(SpendRefused, match="blocked by .*failure.json"):
        modal_sft.main(demos_per_task="1,2", out=str(out))
    assert submissions == ([1] if after_first_fit else [])
    assert (out / "k1/latest.pt").is_file() == after_first_fit
    assert not (out / "k2/latest.pt").exists()
    fake_receipt.succeeded.assert_not_called()
