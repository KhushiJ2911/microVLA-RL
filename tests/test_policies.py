import os
from pathlib import Path

import numpy as np
import pytest
import torch

from core.common import MICROVLA_ROOT, V1_CHECKPOINT
from core.policies import load_policy, read_tiny

CHECKPOINTS = (
    pytest.param(V1_CHECKPOINT, id="libero_tiny/latest.pt"),
    pytest.param(Path(os.environ.get("MICROVLA_V3", MICROVLA_ROOT / "runs/libero_tiny_v3/step_10000.pt"))
                 .expanduser().resolve(), id="libero_tiny_v3/step_10000.pt"),
)


@pytest.mark.parametrize("path", CHECKPOINTS)
def test_tiny_matches_eval(path):
    if not path.is_file():
        pytest.skip(f"Mujuco checkpoint unavailable: {path}")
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
    original = TinyPolicy(ckpt, device="cpu")
    pre, post = make_env_pre_post_processors(LiberoEnvConfig(), original.config)
    canonical = pre({**prepare_canonical_observation(raw), "task": [task]})
    with torch.inference_mode():
        expected = original.predict_action_chunk(canonical, noise=noise, num_steps=10)
        expected_action = post({"action": original.postprocess(expected)})["action"]
    torch.testing.assert_close(proposal, expected, atol=0, rtol=0)
    np.testing.assert_array_equal(actions, expected_action.numpy())
