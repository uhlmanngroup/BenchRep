"""Check loss values and gradients on small batches with known answers."""

import math

import pytest
import torch

from benchrep.architecture.losses.contrastive import (
    NTXentContrastiveLoss,
    TripletMarginContrastiveLoss,
)
from benchrep.architecture.losses.regression import MSERegressionLoss


@pytest.mark.parametrize("temperature", [0.5, 1.0])
def test_ntxent_pairs_corresponding_rows_and_uses_both_views(temperature):
    # For each anchor, one positive has cosine 1 and two negatives have cosine 0.
    a = torch.eye(2, requires_grad=True)
    b = torch.diag(torch.tensor([2.0, 3.0])).requires_grad_()
    loss = NTXentContrastiveLoss(temperature)
    value = loss(a, b)
    assert value.item() == pytest.approx(math.log1p(2 * math.exp(-1 / temperature)))
    assert loss(a, b.flip(0)).item() > value.item()
    value.backward()
    for view in (a, b):
        assert torch.isfinite(view.grad).all() and view.grad.abs().sum() > 0


@pytest.mark.parametrize("temperature", [0.0, -1.0, math.inf, math.nan])
def test_ntxent_requires_finite_positive_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        NTXentContrastiveLoss(temperature)


def test_ntxent_requires_matching_batches_with_negatives():
    loss = NTXentContrastiveLoss()
    with pytest.raises(ValueError, match="at least two"):
        loss(torch.ones(1, 3), torch.ones(1, 3))
    with pytest.raises(ValueError, match="shape"):
        loss(torch.ones(2, 3), torch.ones(3, 3))
    with pytest.raises(ValueError, match="shape"):
        loss(torch.ones(2, 1, 3), torch.ones(2, 1, 3))


@pytest.mark.parametrize("reduction,expected,gradient", [
    ("mean", 2.5, [1.0, -2.0]), ("sum", 5.0, [2.0, -4.0]),
])
def test_mse_reduction_scales_loss_and_gradient(reduction, expected, gradient):
    prediction = torch.tensor([2.0, 1.0], requires_grad=True)
    value = MSERegressionLoss(reduction)(prediction, torch.tensor([1.0, 3.0]))
    assert value.item() == pytest.approx(expected)
    value.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor(gradient))


def test_regression_rejects_broadcasting_into_pairwise_errors():
    with pytest.raises(ValueError, match="same shape"):
        MSERegressionLoss()(torch.ones(3, 1), torch.ones(3))


@pytest.mark.parametrize("loss", [MSERegressionLoss, TripletMarginContrastiveLoss])
def test_objective_requires_a_scalar_reduction(loss):
    with pytest.raises(ValueError, match="reduction"):
        loss(reduction="none")
