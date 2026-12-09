"""microVLA conditioning shared by the flow objective and cached Euler sampling."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

from core.policies import TinyVLA
from train import MicroVLA


_labels = ContextVar("recap_labels", default=None)
_beta = ContextVar("recap_beta", default=1.)
OFFSET = "label_offset"
EMBED = "label_embed.weight"
BAD, GOOD, NULL = range(3)
LABEL_LR, LABEL_DROPOUT = 1e-3, .2


class RecapModel(MicroVLA):
    def __init__(self, config):
        super().__init__(config)
        self.label_embed = nn.Embedding(3, config.expert_width)
        nn.init.zeros_(self.label_embed.weight)

    def time_condition(self, t):
        condition = super().time_condition(t)
        labels = _labels.get()
        offset = self.label_embed.weight[GOOD] if labels is None else self.label_embed(labels)
        return condition + offset.to(condition.dtype)

    def forward(self, images, state, instr, noisy, t, *, labels=None):
        with conditioning(labels if labels is not None else _labels.get()):
            return super().forward(images, state, instr, noisy, t)

    def cached_velocity(self, noisy, t, cache, valid, *, labels=None):
        beta = _beta.get()
        if labels is not None or beta == 1:
            with conditioning(labels if labels is not None else _labels.get()):
                return super().cached_velocity(noisy, t, cache, valid)
        with conditioning(torch.full_like(t, NULL, dtype=torch.long)):
            null = super().cached_velocity(noisy, t, cache, valid)
        good = super().cached_velocity(noisy, t, cache, valid)
        return null if beta == 0 else null + beta * (good - null)


class LegacyRecapModel(MicroVLA):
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


def drop_labels(labels, probability):
    if probability == 0:
        return labels
    return labels.masked_fill(torch.rand(labels.shape, device=labels.device) < probability, NULL)


@torch.no_grad()
def update_recap_ema(ema, model, decay):
    from train import update_ema

    update_ema(ema, model, decay)
    ema[EMBED].copy_(model.label_embed.weight)


class RecapVLA(TinyVLA):
    name = "recap"
    model_class = RecapModel
    label_key = EMBED

    def __init__(self, ckpt, device="cpu", *, use_ema=True, initialize=False, beta=1.,
                 label_dropout=LABEL_DROPOUT, evaluation_label=None):
        weights = {**ckpt["model"], **((ckpt.get("ema") or {}) if use_ema else {})}
        if (self.label_key in weights) == initialize:
            raise ValueError(f"{self.name} initialization requires v1 weights; deployment requires {self.label_key}")
        unconditioned = {key: value for key, value in weights.items() if key != self.label_key}
        # Construction itself must leave the matched arms with the same training RNG state.
        with torch.random.fork_rng(devices=[]):
            super().__init__({**ckpt, "model": unconditioned, "ema": None}, device)
            model = self.model_class(self.model_config)
        model.load_state_dict({**model.state_dict(), **weights}, strict=True)
        self.adapter.model = model.to(self.device).eval()
        self.beta, self.label_dropout = beta, label_dropout
        self.evaluation_label = evaluation_label

    def loss(self, batch_with_actions, reduction="none"):
        labels = batch_with_actions["label"]
        if self.training:
            labels = drop_labels(labels, self.label_dropout)
        with conditioning(labels):
            return super().loss(batch_with_actions, reduction=reduction)

    def trainable(self, mode, *, label_lr=LABEL_LR):
        group, = super().trainable(mode)
        label = self.model.label_embed.weight
        group["params"] = [param for param in group["params"] if param is not label]
        return [group, {"params": [label], "lr": label_lr}]

    def act(self, batch, noise=None, generator=None, *, sde=None):
        if sde is not None:
            raise ValueError("RECAP deployment uses the Euler sampler")
        labels = batch.get("label")
        if labels is None and self.evaluation_label is not None:
            labels = torch.full((len(batch["state"]),), self.evaluation_label, dtype=torch.long, device=self.device)
        token = _beta.set(self.beta if labels is None else 1.)
        try:
            with conditioning(labels):
                return super().act(batch, noise=noise, generator=generator)
        finally:
            _beta.reset(token)


class LegacyRecapVLA(RecapVLA):
    name = "recap-legacy"
    model_class = LegacyRecapModel
    label_key = OFFSET

    def loss(self, batch_with_actions, reduction="none"):
        with conditioning(batch_with_actions["label"]):
            return TinyVLA.loss(self, batch_with_actions, reduction=reduction)

    def trainable(self, mode):
        return TinyVLA.trainable(self, mode)
