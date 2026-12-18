"""CPU checks for vector encoders, decoders and heads."""

import pytest
import torch
from torch import nn

from benchrep.architecture.decoders.mlp import MLPDecoder
from benchrep.architecture.encoders.mlp import MLPEncoder
from benchrep.architecture.heads import GaussianVariationalHead, MLPHead


def test_mlp_roundtrip_preserves_batch_and_backpropagates():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(137)
        encoder = MLPEncoder((2, 3), 4, hidden_dims=[8], normalization="batchnorm", dropout=0.1)
        head = MLPHead(4, 3, hidden_dims=[6, 5], normalization="layernorm", dropout=0.1)
        decoder = MLPDecoder(
            3, (2, 3), hidden_dims=[8], normalization="rmsnorm",
            dropout=0.1, output_activation="sigmoid",
        )
        model = nn.Sequential(encoder, head, decoder)
        x = torch.randn(4, 2, 3, requires_grad=True)
        reconstruction = model(x)
        assert reconstruction.shape == x.shape
        assert torch.all((reconstruction >= 0) & (reconstruction <= 1))
        reconstruction.square().mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

        model.eval()
        torch.testing.assert_close(model(x), model(x.flatten(1)))


@pytest.mark.parametrize("factory", [
    lambda **kw: MLPEncoder((2, 3), 4, **kw),
    lambda **kw: MLPDecoder(4, (2, 3), **kw),
    lambda **kw: MLPHead(4, 2, **kw),
], ids=["encoder", "decoder", "head"])
@pytest.mark.parametrize("params,message", [
    ({"hidden_dims": [4, 0]}, "hidden_dims"),
    ({"dropout": 1.0}, "dropout"),
    ({"hidden_dims": [4], "normalization": "groupnorm"}, "normalization"),
    ({"hidden_dims": [4], "activation": "unknown"}, "activation"),
])
def test_invalid_mlp_configuration(factory, params, message):
    with pytest.raises(ValueError, match=message):
        factory(**params)


@pytest.mark.parametrize("kwargs", [
    {"dropout": 0.2}, {"activation": "relu"}, {"normalization": "layernorm"},
])
def test_linear_head_rejects_unused_hidden_layer_options(kwargs):
    with pytest.raises(ValueError, match="hidden layer"):
        MLPHead(4, 2, **kwargs)


@pytest.mark.parametrize("factory", [MLPHead, GaussianVariationalHead])
def test_head_requires_a_batch_of_feature_vectors(factory):
    head = factory(4, 2)
    with pytest.raises(TypeError, match="Tensor"):
        head([1, 2, 3, 4])
    with pytest.raises(ValueError, match="2D"):
        head(torch.ones(4))
    with pytest.raises(ValueError, match="feature dimension"):
        head(torch.ones(2, 3))


@pytest.mark.parametrize("factory", [MLPHead, GaussianVariationalHead])
@pytest.mark.parametrize("dims,error", [
    ((True, 2), TypeError), ((4, 2.5), TypeError), ((0, 2), ValueError), ((4, -1), ValueError),
])
def test_head_requires_positive_integer_dimensions(factory, dims, error):
    with pytest.raises(error):
        factory(*dims)


def test_reparameterization_uses_standard_deviation_and_preserves_gradients(monkeypatch):
    # Fix epsilon so variances 4 and 9 give offsets +2 and -3.
    mu = torch.tensor([[1.0, 5.0]], requires_grad=True)
    logvar = torch.tensor([[4.0, 9.0]]).log().requires_grad_()
    monkeypatch.setattr(torch, "randn_like", lambda x: x.new_tensor([[1.0, -1.0]]))

    sample = GaussianVariationalHead.reparameterize(mu, logvar)
    torch.testing.assert_close(sample, torch.tensor([[3.0, 2.0]]))
    sample.sum().backward()
    torch.testing.assert_close(mu.grad, torch.ones_like(mu))
    torch.testing.assert_close(logvar.grad, torch.tensor([[1.0, -1.5]]))


def test_reparameterization_rejects_broadcastable_shapes():
    with pytest.raises(ValueError, match="identical shapes"):
        GaussianVariationalHead.reparameterize(torch.zeros(3, 2), torch.zeros(1, 2))
