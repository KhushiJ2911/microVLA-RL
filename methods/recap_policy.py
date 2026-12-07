"""microVLA conditioning shared by the flow objective and cached Euler sampling."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

from core.policies import TinyVLA
from train import MicroVLA


_labels = ContextVar("recap_labels", default=None)
OFFSET = "label_offset"


class RecapModel(MicroVLA):
    def __init__(self, config):
        super().__init__(config)
        self.label_offset = nn.Parameter(torch.zeros(2, config.width))

    def embed_prefix(self, images, state, instr):
        prefix, valid = super().embed_prefix(images, state, instr)
        labels = _labels.get()
        offset = self.label_offset[1] if labels is None else self.label_offset[labels]
        first = prefix.shape[1] - instr.shape[1] - state.shape[1]
        prefix = prefix.clone()
        prefix[:, first] = prefix[:, first] + offset.to(prefix.dtype)
        return prefix, valid


@contextmanager
def conditioning(labels):
    token = _labels.set(labels)
    try:
        yield
    finally:
        _labels.reset(token)


class RecapVLA(TinyVLA):
    name = "recap"

    def __init__(self, ckpt, device="cpu", *, use_ema=True, initialize=False):
        weights = {**ckpt["model"], **((ckpt.get("ema") or {}) if use_ema else {})}
        if (OFFSET in weights) == initialize:
            raise ValueError("RECAP initialization requires v1 weights, and deployment requires learned offsets")
        unconditioned = {key: value for key, value in weights.items() if key != OFFSET}
        # Construction itself must leave the matched arms with the same training RNG state.
        with torch.random.fork_rng(devices=[]):
            super().__init__({**ckpt, "model": unconditioned, "ema": None}, device)
            model = RecapModel(self.model_config)
        model.load_state_dict({**model.state_dict(), **weights}, strict=True)
        self.adapter.model = model.to(self.device).eval()

    def loss(self, batch_with_actions, reduction="none"):
        with conditioning(batch_with_actions["label"]):
            return super().loss(batch_with_actions, reduction=reduction)

    def act(self, batch, noise=None, generator=None, *, sde=None):
        if sde is not None:
            raise ValueError("RECAP deployment uses the Euler sampler")
        with conditioning(batch.get("label")):
            return super().act(batch, noise=noise, generator=generator)
