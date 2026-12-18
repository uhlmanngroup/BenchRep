"""Exercise geometry inference through the registered convolutional builders."""

import pytest
import torch

from benchrep.assembly.builders.architecture_builder import build_decoder, build_encoder
from benchrep.assembly.schemas import TrainingDecoderConfig, TrainingEncoderConfig


@pytest.fixture(scope="module", autouse=True)
def small_cpu_workload():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(previous)


def _encoder(**options):
    params = dict(input_shape=(2, 8, 12), output_dim=3, channels=[4], stride=2, padding=1)
    return build_encoder(TrainingEncoderConfig(name="conv2d", params={**params, **options}))


def _decoder(**options):
    params = dict(output_shape=(2, 8, 12), channels=[4], padding=1)
    return TrainingDecoderConfig(name="upsample_conv2d", params={**params, **options})


@pytest.mark.parametrize("explicit", [False, True])
def test_configured_and_inferred_shapes_agree_without_mutating_config(explicit):
    encoder = _encoder()
    config = _decoder(initial_shape=[4, 4, 6], input_dim=3) if explicit else _decoder()
    authored = config.model_dump()
    decoder = build_decoder(config, input_dim=encoder.output_dim, encoder=encoder)
    assert config.model_dump() == authored
    assert decoder.initial_shape == encoder.feature_shape == (4, 4, 6)
    x = torch.ones(2, 2, 8, 12)
    assert decoder(encoder(x)).shape == x.shape
    with pytest.raises(ValueError, match="4D"):
        encoder(x[0])


@pytest.mark.parametrize("params,error,message", [
    ({"initial_shape": [4, 6, 4]}, ValueError, "feature_shape"),
    ({"initial_shape": 96}, TypeError, "initial_shape"),
    ({"input_dim": 5}, ValueError, "input_dim"),
])
def test_decoder_rejects_conflicts_even_when_flattened_sizes_match(params, error, message):
    with pytest.raises(error, match=message):
        build_decoder(_decoder(**params), input_dim=3, encoder=_encoder())


def test_decoder_reports_missing_geometry_without_an_encoder():
    with pytest.raises(ValueError, match="input_dim"):
        build_decoder(_decoder())
    with pytest.raises(ValueError, match="initial_shape"):
        build_decoder(_decoder(), input_dim=3)


@pytest.mark.parametrize("factory", [
    _encoder,
    lambda **kw: build_decoder(_decoder(**kw), input_dim=3, encoder=_encoder()),
], ids=["encoder", "decoder"])
@pytest.mark.parametrize("options,error,message", [
    ({"channels": [0]}, ValueError, "out_channels"),
    ({"channels": [2.5]}, TypeError, "channels"),
    ({"channels": None, "blocks": []}, ValueError, "blocks"),
    ({"channels": None, "blocks": [{"out_channels": 1.5}]}, TypeError, "out_channels"),
    ({"dropout": 1.0}, ValueError, "dropout"),
    ({"stride": (1, 0)}, ValueError, "stride"),
    ({"padding": (-1, 0)}, ValueError, "padding"),
    ({"normalization": "groupnorm"}, ValueError, "num_groups"),
    ({"normalization": "groupnorm", "normalization_groups": 0}, ValueError, "num_groups"),
    ({"normalization_groups": 2}, ValueError, "num_groups"),
    ({"normalization": "batchnorm", "normalization_groups": 2}, ValueError, "num_groups"),
    ({"normalization": True}, TypeError, "normalization"),
    ({"activation": 42}, TypeError, "activation"),
    ({"kernel_size": 25}, ValueError, "dummy"),
])
def test_invalid_convolution_options_fail_at_construction(factory, options, error, message):
    with pytest.raises(error, match=message):
        factory(**options)


@pytest.mark.parametrize("params,message", [
    ({"input_shape": (2, 8)}, "input_shape"),
    ({"input_shape": (2, 0, 8)}, "input_shape"),
    ({"output_dim": 0}, "output_dim"),
    ({"pooling": "unsupported"}, "pooling"),
])
def test_invalid_encoder_geometry(params, message):
    with pytest.raises(ValueError, match=message):
        _encoder(**params)


@pytest.mark.parametrize("params,message", [
    ({"input_dim": 0}, "input_dim"),
    ({"output_shape": (8, 12)}, "output_shape"),
    ({"output_shape": (2, 8, 0)}, "output_shape"),
    ({"initial_shape": (4, 4)}, "initial_shape"),
    ({"initial_shape": (4, 0, 6)}, "initial_shape"),
    ({"upsample_mode": "cubic"}, "upsample_mode"),
    ({"upsample_mode": "nearest", "upsample_align_corners": True}, "align_corners"),
])
def test_invalid_decoder_geometry(params, message):
    defaults = {"input_dim": 3, "initial_shape": (4, 4, 6)}
    with pytest.raises(ValueError, match=message):
        build_decoder(_decoder(**{**defaults, **params}))
