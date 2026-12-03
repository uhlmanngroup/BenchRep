"""Hand-calculated expectations, including mixed-sign and constant images."""

import numpy as np
import pytest

from benchrep.evaluation.reconstructions.data import ReconstructionEvaluationInput
from benchrep.evaluation.reconstructions.error_maps import compute_error_maps
from benchrep.evaluation.reconstructions.reconstruction_metrics import compute_reconstruction_metrics


@pytest.mark.parametrize("reduction", ["per_channel", "both"])
def test_reconstruction_metrics_preserve_channel_names_and_values(reduction):
    inputs = np.zeros((1, 2, 1, 2), dtype=np.float32)
    reconstructed = np.array([[[[1., -1.]], [[2., -4.]]]])
    bundle = ReconstructionEvaluationInput(inputs, reconstructed, None,
                                            metadata={"channel_names": ["DAPI", "membrane"]})
    result = compute_reconstruction_metrics(bundle, selected=["mse", "mae"], reduction=reduction)
    metrics = result["metrics"]
    assert list(metrics["per_channel"]) == ["DAPI", "membrane"]
    for channel, expected_mse, expected_mae in [("DAPI", 1., 1.), ("membrane", 10., 3.)]:
        assert metrics["per_channel"][channel]["mse"]["value"] == expected_mse
        assert metrics["per_channel"][channel]["mae"]["value"] == expected_mae
    if reduction == "both":
        assert metrics["global"]["mse"]["value"] == 5.5
        assert metrics["global"]["mae"]["value"] == 2.
    else:
        assert "global" not in metrics


@pytest.mark.parametrize("kind,expected", [
    ("absolute", [1., 2., 2., 4.]),
    ("signed", [-1., 2., -2., 4.]),
    ("squared", [1., 4., 4., 16.]),
    ("relative", [2., 1., 0.5, 0.5]),
    ("normalized_absolute_global", [0.1, 0.2, 0.2, 0.4]),
    ("normalized_absolute_per_channel", [0.5, 1., 0.5, 1.]),
])
def test_error_maps_match_known_values(kind, expected):
    inputs = np.array([[[[0., -2.]], [[4., 8.]]]])
    reconstructed = np.array([[[[-1., 0.]], [[2., 12.]]]])
    result = compute_error_maps(
        ReconstructionEvaluationInput(inputs, reconstructed, None),
        kinds=[kind], denominator_floor=0.5,
    )
    np.testing.assert_allclose(result[kind]["error_maps"], np.array(expected).reshape(inputs.shape))


@pytest.mark.parametrize("shape", [(2, 2, 2), (2, 2, 2, 2)])
@pytest.mark.parametrize("kind", ["normalized_absolute_global", "normalized_absolute_per_channel"])
def test_constant_images_use_denominator_floor(shape, kind):
    inputs = np.zeros(shape)
    with pytest.warns(RuntimeWarning, match="denominator_floor"):
        result = compute_error_maps(ReconstructionEvaluationInput(inputs, inputs + 1, None),
                                    kinds=[kind], denominator_floor=0.25, n_examples=1)
    values = result[kind]["error_maps"]
    assert values.shape == (1, *shape[1:])
    np.testing.assert_array_equal(values, np.full(values.shape, 4.))
