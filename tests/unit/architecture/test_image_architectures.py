"""Small CPU checks for the built-in image encoders and decoder."""

import copy

import pytest
import torch
from torch import nn

from benchrep.architecture.encoders.conv2d import Conv2DEncoder
from benchrep.architecture.encoders.torchvision_resnets import TorchvisionResNet
from benchrep.architecture.decoders.upsample_conv2d import UpsampleConv2DDecoder


@pytest.fixture(scope="module", autouse=True)
def small_cpu_workload():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(137)
        yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "normalization,pooling,upsampling",
    [(None, None, "nearest"), ("batchnorm", "max", "bilinear"),
     ("instancenorm", "avg", "nearest"), ("groupnorm", None, "bilinear")],
)
def test_image_roundtrip_shapes_and_gradients(normalization, pooling, upsampling):
    norm = dict(normalization=normalization)
    if normalization == "groupnorm":
        norm["normalization_groups"] = 2
    encoder = Conv2DEncoder(
        (2, 8, 12), 3, channels=[4], padding=1,
        stride=2 if pooling is None else 1, pooling=pooling, **norm,
    )
    assert encoder.feature_shape == (4, 4, 6)
    decoder = UpsampleConv2DDecoder(
        3, (2, 8, 12), initial_shape=encoder.feature_shape,
        channels=[4], upsample_mode=upsampling,
        output_activation="sigmoid", **norm,
    )
    inputs = torch.randn(2, 2, 8, 12, requires_grad=True)
    encoded = encoder(inputs)
    reconstructed = decoder(encoded)
    assert encoded.shape == (2, 3)
    assert reconstructed.shape == inputs.shape
    assert torch.all((reconstructed >= 0) & (reconstructed <= 1))
    reconstructed.square().mean().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    for model in (encoder, decoder):
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters())
    with pytest.raises(ValueError, match="Expected input shape"):
        encoder(torch.zeros(2, 2, 9, 12))
    with pytest.raises(ValueError, match="input feature dimension"):
        decoder(torch.zeros(2, 4))


def test_block_overrides_preserve_defaults_and_authored_mappings():
    blocks = [{"out_channels": 4},
              {"out_channels": 4, "normalization": None,
               "activation": "tanh", "dropout": 0.2}]
    original = copy.deepcopy(blocks)
    encoder = Conv2DEncoder(
        (1, 8, 8), 3, blocks=blocks, padding=1, stride=2,
        normalization="batchnorm", activation="leaky_relu",
    )
    decoder = UpsampleConv2DDecoder(
        3, (1, 8, 8), initial_shape=encoder.feature_shape,
        blocks=blocks, normalization="batchnorm", activation="leaky_relu",
    )
    assert blocks == original
    for model, stack in [(encoder, encoder.conv_stack), (decoder, decoder.conv_stack)]:
        assert model.block_specs[0].normalization == "batchnorm"
        assert model.block_specs[1].normalization is None
        assert any(isinstance(m, nn.LeakyReLU) for m in stack[0].modules())
        assert any(isinstance(m, nn.Tanh) for m in stack[1].modules())
        assert any(isinstance(m, nn.Dropout2d) for m in stack[1].modules())
    assert decoder(encoder(torch.randn(2, 1, 8, 8))).shape == (2, 1, 8, 8)


@pytest.mark.parametrize("training", [True, False])
def test_dummy_shape_inference_preserves_mode_and_batchnorm_state(training):
    encoder = Conv2DEncoder((1, 4, 4), 3, channels=[4], kernel_size=4,
                            normalization="batchnorm")
    decoder = UpsampleConv2DDecoder(3, (1, 2, 2), initial_shape=(4, 1, 1),
                                    channels=[4], normalization="batchnorm")
    for model, infer in [(encoder, encoder._infer_feature_shape),
                         (decoder, decoder._infer_output_shape)]:
        bn = next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
        assert bn.num_batches_tracked.item() == 0
        torch.testing.assert_close(bn.running_mean, torch.zeros_like(bn.running_mean))
        torch.testing.assert_close(bn.running_var, torch.ones_like(bn.running_var))
        model.train(training)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        infer()
        assert all(m.training == training for m in model.modules())
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key])


@pytest.mark.parametrize("factory", [
    lambda **kw: Conv2DEncoder((1, 8, 8), 3, padding=1, **kw),
    lambda **kw: UpsampleConv2DDecoder(3, (1, 8, 8), initial_shape=(4, 4, 4), **kw),
], ids=["encoder", "decoder"])
@pytest.mark.parametrize("params,message", [
    ({}, "requires either"),
    ({"channels": [4], "blocks": [{"out_channels": 4}]}, "not both"),
    ({"channels": []}, "at least one"),
    ({"blocks": [{"out_channels": 4, "strdie": 2}]}, "Unknown.*block keys"),
    ({"blocks": [{"stride": 2}]}, "must define 'out_channels'"),
    ({"channels": [4], "normalization": "groupnorm", "normalization_groups": 3},
     "divisible"),
])
def test_invalid_image_architecture_configuration(factory, params, message):
    with pytest.raises(ValueError, match=message):
        factory(**params)


def test_decoder_rejects_incompatible_geometry():
    with pytest.raises(ValueError, match="shape"):
        UpsampleConv2DDecoder(3, (1, 9, 9), initial_shape=(4, 4, 4), channels=[4])
    with pytest.raises(ValueError, match="align_corners"):
        UpsampleConv2DDecoder(3, (1, 8, 8), initial_shape=(4, 4, 4),
                              channels=[4], upsample_align_corners=True)


@pytest.mark.parametrize("channels,small_stem", [(1, False), (2, True)])
def test_resnet_adapts_channels_without_downloading_weights(channels, small_stem):
    model = TorchvisionResNet((channels, 16, 16), 3, weights=None, small_stem=small_stem)
    assert model.feature_extractor[0].in_channels == channels
    assert model.feature_extractor[0].kernel_size == ((3, 3) if small_stem else (7, 7))
    assert all(m.num_batches_tracked.item() == 0 for m in model.modules()
               if isinstance(m, nn.BatchNorm2d))
    model.eval()
    with torch.no_grad():
        inputs = torch.ones(1, channels, 16, 16)
        assert tuple(model.feature_extractor(inputs).shape[1:]) == model.feature_shape
        output = model(inputs)
    assert output.shape == (1, 3) and torch.isfinite(output).all()


def test_pretrained_resnet_rejects_non_rgb_before_weight_loading():
    with pytest.raises(ValueError, match="require input_shape"):
        TorchvisionResNet((1, 16, 16), 3, weights="DEFAULT")
