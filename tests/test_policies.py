import os
from pathlib import Path

import numpy as np
import pytest
import torch

from core.common import MICROVLA_ROOT, V1_CHECKPOINT
from core.policies import checkpoint_digest, load_policy, read_tiny
from core.protocols import V1_SHA256

CHECKPOINTS = (
    pytest.param(V1_CHECKPOINT, True, id="libero_tiny/latest.pt"),
    pytest.param(Path(os.environ.get("MICROVLA_V3", MICROVLA_ROOT / "runs/libero_tiny_v3/step_10000.pt"))
                 .expanduser().resolve(), False, id="libero_tiny_v3/step_10000.pt"),
)


@pytest.mark.parametrize(("path", "is_v1"), CHECKPOINTS)
def test_tiny_matches_eval(path, is_v1):
    if not path.is_file():
        pytest.skip(f"Mujuco checkpoint unavailable: {path}")
    if is_v1:
        assert checkpoint_digest(path) == V1_SHA256, f"Checkpoint is not the preregistered v1: {path}"
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.utils import prepare_canonical_observation
    from train import TinyPolicy

    torch.set_num_threads(2)
    policy = load_policy(f"tiny:{path}", "cpu")
    rng = np.random.default_rng(12)
    raw = {f"observation.images.{key}": rng.integers(256, size=(1, 256, 256, 3), dtype=np.uint8)
           for key in ("image", "image2")}
    raw["observation.state"] = rng.normal(size=(1, 8)).astype(np.float32)
    task = "pick up the black bowl between the plate and the ramekin and place it on the plate"
    obs = policy.observe(raw, task)
    size = policy.model_config.image_size
    assert obs["images"].shape == (2, 3, size, size)
    assert obs["images"].dtype == np.uint8
    batch = policy.collate([obs])
    noise = torch.randn((1, policy.horizon, 7), generator=torch.Generator().manual_seed(57))
    proposal, actions = policy.act(batch, noise=noise)
    generated, generated_actions = policy.act(batch, generator=torch.Generator().manual_seed(57))
    assert proposal.shape == actions.shape == (1, policy.horizon, 7)
    assert torch.equal(generated, proposal)
    np.testing.assert_array_equal(generated_actions, actions)

    ckpt, _ = read_tiny(path)
    if is_v1:
        from core.rollout import _observation_hash
        from infra.modal_render_probe import observation_processor

        observe = observation_processor({key: ckpt[key] for key in ("config", "norm", "tokenizer")})
        assert _observation_hash(observe(raw, task)) == _observation_hash(obs)
    original = TinyPolicy(ckpt, device="cpu")
    pre, post = make_env_pre_post_processors(LiberoEnvConfig(), original.config)
    canonical = pre({**prepare_canonical_observation(raw), "task": [task]})
    with torch.inference_mode():
        expected = original.predict_action_chunk(canonical, noise=noise, num_steps=10)
        expected_action = post({"action": original.postprocess(expected)})["action"]
    torch.testing.assert_close(proposal, expected, atol=0, rtol=0)
    np.testing.assert_array_equal(actions, expected_action.numpy())


def test_v1_parity_rejects_a_different_checkpoint(tmp_path):
    supplied = tmp_path / "v1.pt"
    supplied.write_bytes(b"a different checkpoint")
    with pytest.raises(AssertionError, match="not the preregistered v1"):
        test_tiny_matches_eval(supplied, is_v1=True)
