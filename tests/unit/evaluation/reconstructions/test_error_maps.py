from __future__ import annotations

import warnings

import numpy as np
import pytest

from benchrep.evaluation.reconstructions.data import (
    ReconstructionEvaluationInput,
)
from benchrep.evaluation.reconstructions.error_maps import (
    compute_error_maps,
)
from benchrep.evaluation.utils import RecoverableEvaluationStepError


def _make_reconstruction_input() -> ReconstructionEvaluationInput:
    inputs = np.array(
        [
            [
                [[0.0, 1.0], [2.0, 3.0]],
                [[10.0, 12.0], [14.0, 16.0]],
            ]
        ],
        dtype=np.float32,
    )

    return ReconstructionEvaluationInput(
        inputs=inputs,
        reconstructions=inputs + 2.0,
        obs=None,
    )


def test_explicit_data_range_applies_only_to_global_normalization() -> None:
    reconstruction_input = _make_reconstruction_input()

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        results = compute_error_maps(
            reconstruction_input,
            kinds=[
                "normalized_absolute_global",
                "normalized_absolute_per_channel",
            ],
            data_range=10.0,
        )

    assert set(results) == {
        "normalized_absolute_global",
        "normalized_absolute_per_channel",
    }

    np.testing.assert_allclose(
        results["normalized_absolute_global"]["error_maps"],
        np.full_like(reconstruction_input.inputs, 0.2),
    )

    expected_per_channel = np.empty_like(reconstruction_input.inputs)
    expected_per_channel[:, 0] = 2.0 / 3.0
    expected_per_channel[:, 1] = 2.0 / 6.0

    np.testing.assert_allclose(
        results["normalized_absolute_per_channel"]["error_maps"],
        expected_per_channel,
    )

    assert (
        results["normalized_absolute_global"]["params"]["data_range"]
        == 10.0
    )
    assert (
        results["normalized_absolute_per_channel"]["params"]["data_range"]
        is None
    )


@pytest.mark.parametrize(
    "kind",
    [
        "absolute",
        "normalized_absolute_per_channel",
    ],
)
def test_unused_data_range_warns_and_is_ignored(kind: str) -> None:
    with pytest.warns(
        UserWarning,
        match="data_range.*ignored",
    ):
        results = compute_error_maps(
            _make_reconstruction_input(),
            kinds=[kind],
            data_range=10.0,
        )

    assert set(results) == {kind}
    assert results[kind]["params"]["data_range"] is None


def test_squared_residual_overflow_preserves_other_error_maps():
    # A finite float32 residual can overflow when squared.
    inputs = np.zeros((1, 2, 2), dtype=np.float32)
    residual = np.full_like(inputs, -1e20)
    data = ReconstructionEvaluationInput(inputs, residual, obs=None)
    with np.errstate(over="ignore"):
        with pytest.warns(RuntimeWarning, match="Skipped.*squared.*non-finite"):
            results = compute_error_maps(data, kinds=["squared", "signed", "absolute"])
        assert set(results) == {"signed", "absolute"}
        np.testing.assert_array_equal(results["signed"]["error_maps"], residual)
        np.testing.assert_array_equal(results["absolute"]["error_maps"], -residual)

        with pytest.raises(RecoverableEvaluationStepError, match="All requested.*squared"):
            compute_error_maps(data, kinds=["squared"])


@pytest.mark.parametrize("options,match", [
    ({"kinds": []}, "at least one"),
    ({"kinds": ["unknown"]}, "Unsupported"),
    ({"n_examples": 0}, "n_examples"),
    ({"denominator_floor": 0}, "denominator_floor"),
    ({"kinds": ["normalized_absolute_global"], "data_range": -1}, "data_range"),
])
def test_error_maps_reject_invalid_options(options, match):
    with pytest.raises(ValueError, match=match):
        compute_error_maps(_make_reconstruction_input(), **options)


@pytest.mark.parametrize("field", ["inputs", "reconstructions"])
@pytest.mark.parametrize("value,error,match", [
    (1j, TypeError, "real numeric"),
    (np.nan, ValueError, "finite"),
    (np.inf, ValueError, "finite"),
    (1e100, ValueError, "float32"),
])
def test_invalid_intensities_fail_before_error_map_arithmetic(field, value, error, match):
    arrays = {"inputs": np.zeros((1, 2, 2)), "reconstructions": np.zeros((1, 2, 2))}
    arrays[field] = np.full((1, 2, 2), value)
    with pytest.raises(error, match=match):
        compute_error_maps(ReconstructionEvaluationInput(**arrays, obs=None))
