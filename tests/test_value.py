import pytest
import torch

from core.value import discounted_returns, fit_value, success_auc
from methods.awr import advantage_weights


def test_discounted_returns():
    torch.testing.assert_close(discounted_returns(4, True), torch.tensor([.95**3, .95**2, .95, 1.]))
    torch.testing.assert_close(discounted_returns(4, False), torch.zeros(4))
    torch.testing.assert_close(discounted_returns(1, True), torch.ones(1))


def test_weights_clamp_before_dataset_normalization():
    returns = torch.tensor([1., 0.9, 0.6, 0.], requires_grad=True)
    values = torch.tensor([0., 0.2, 0.5, 0.1], requires_grad=True)
    weights = advantage_weights(returns, values, beta=.1, w_max=20)
    expected = torch.tensor([20., 20., torch.e, 1 / torch.e])
    torch.testing.assert_close(weights, expected / expected.mean())
    assert weights.mean().item() == pytest.approx(1.)
    assert not weights.requires_grad


def test_value_learns_success_and_weights_failures_less():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    successes = [0, 1] * 10
    labels = torch.tensor(successes).repeat_interleave(3).bool()
    features = ((labels.float() * 2 - 1)[:, None]).repeat(1, 4)
    returns, values, metrics = fit_value(features, list(range(3, 61, 3)), [0] * 20, successes,
                                         gamma=.95, steps=100, seed=7)
    assert metrics["value/heldout_episodes"] == 4
    assert metrics["value/heldout_auc"] == 1.
    assert metrics["value/heldout_brier"] < metrics["value/task_mean_brier"]
    weights = advantage_weights(returns, values, beta=.1, w_max=20)
    assert weights[~labels].mean() < weights[labels].mean()


def test_auc_counts_ties_and_handles_single_class():
    scores = torch.tensor([0.1, 0.2, 0.2, 0.3])
    assert success_auc(scores, torch.tensor([0., 0., 1., 1.])) == .875
    assert success_auc(scores, torch.ones(4)) is None
