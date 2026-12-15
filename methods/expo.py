"""One base proposal and one Gaussian edit, shared by EXPO interaction and TD backup."""
import math

import torch
from torch import nn
from torch.nn import functional as F


EDIT_BOUND = .05


class NonfiniteCandidate(ValueError):
    pass


def checked(*values):
    if not torch.stack([torch.isfinite(value).all() for value in values]).all().item():
        raise NonfiniteCandidate("Nonfinite EXPO candidate or critic output")
    return values[0]


def head(features, outputs):
    model = nn.Sequential(nn.Linear(features + 35, 128), nn.SiLU(),
                          nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, outputs))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


class EditPolicy(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.net = head(features, 70)
        with torch.no_grad():
            self.net[-1].bias[35:].fill_(-2)

    def forward(self, features, base):
        mean, log_std = self.net(torch.cat((features, base.flatten(1)), dim=-1)).chunk(2, dim=-1)
        return mean, log_std.clamp(-5, 1)

    def sample(self, features, base, eta):
        mean, log_std = self(features, base)
        raw = mean + log_std.exp() * eta
        unit = raw.tanh()
        log_jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        log_density = (-.5 * (eta.square() + math.log(2 * math.pi)) - log_std - log_jacobian).mean(-1)
        return base + EDIT_BOUND * unit.reshape_as(base), log_density, unit


class TwinQ(nn.Module):
    def __init__(self, features, *, seed=0):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed * 10 + 1)
            self.first = head(features, 1)
            torch.random.default_generator.manual_seed(seed * 10 + 2)
            self.second = head(features, 1)

    def forward(self, features, action):
        inputs = torch.cat((features, action.flatten(1)), dim=-1)
        return torch.cat((self.first(inputs), self.second(inputs)), dim=-1)


def select_action(editor, critics, features, base, eta):
    edit, density, unit = editor.sample(features, base, eta)
    checked(base, edit, unit, density)
    scores = critics(torch.cat((features, features)), torch.cat((base, edit)))
    twin_scores = torch.stack(checked(scores).chunk(2), dim=1)
    conservative = twin_scores.amin(dim=-1)
    winner = conservative[:, 1] > conservative[:, 0]
    selected = torch.where(winner[:, None, None], edit, base)
    return selected, dict(edited_prefix=edit, twin_scores=twin_scores, winner=winner, unit_edit=unit)


def td_target(reward, done, executed, next_values):
    return reward + .99 ** executed * torch.where(done, 0., next_values)


def prefix_mse(predicted, target, executed):
    mask = torch.arange(predicted.shape[1], device=predicted.device) < executed[:, None]
    error = (predicted.float() - target.float()).square().mean(dim=-1)
    return (error.masked_fill(~mask, 0).sum(dim=-1) / executed).mean()


def expert_flow_loss(base, observations, prefix, executed):
    from train import autocast

    padded = F.pad(prefix, (0, 0, 0, base.horizon - prefix.shape[1]))
    with autocast(base.device):
        return base.loss(dict(observations, actions=padded, executed_count=executed), reduction="mean")
