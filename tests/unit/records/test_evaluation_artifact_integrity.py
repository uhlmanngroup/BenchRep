"""Small on-disk checks for metric serialization and reconstruction export."""

from dataclasses import replace
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile

from benchrep.evaluation.reconstructions.data import ReconstructionEvaluationInput
from benchrep.records.evaluation_exports import (
    export_reconstruction_tiffs, save_evaluation_metrics_json,
    _resolve_reconstruction_grid_pages, _resolve_reconstruction_grid_channels,
    _resolve_reconstruction_grid_row_labels,
)


def test_metrics_json_converts_numpy_and_nonfinite_values_without_mutating_results(tmp_path):
    values = np.array([1.5, np.nan, np.inf, -np.inf])
    data = ad.AnnData(np.zeros((1, 1)))
    data.uns["benchrep"] = {"metrics": {"example": {
        "values": values, "count": np.int64(4), "path": Path("relative/file"),
        "flags": (np.bool_(True), None),
    }}}
    path = save_evaluation_metrics_json(output_dir=tmp_path, adata=data)

    def reject_nonstandard_number(value):
        raise AssertionError(f"Non-standard JSON number: {value}")

    decoded = json.loads(path.read_text(), parse_constant=reject_nonstandard_number)
    assert decoded == {"example": {"values": [1.5, None, None, None], "count": 4,
                                    "path": str(Path("relative/file")), "flags": [True, None]}}
    np.testing.assert_equal(values, [1.5, np.nan, np.inf, -np.inf])
    assert data.uns["benchrep"]["metrics"]["example"]["values"] is values
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_evaluation_metrics_json(output_dir=tmp_path, adata=data)
    assert path.read_bytes() == before
    data.uns["benchrep"]["metrics"] = {"replacement": 2.0}
    save_evaluation_metrics_json(output_dir=tmp_path, adata=data, overwrite=True)
    assert json.loads(path.read_text()) == {"replacement": 2.0}


@pytest.mark.parametrize("failure", ["conflict", "unserializable"])
def test_bad_metrics_do_not_destroy_an_existing_export(tmp_path, failure):
    data = ad.AnnData(np.zeros((1, 1)))
    data.uns["benchrep"] = {"metrics": {"reconstruction": {"mse": 1.0}}}
    path = save_evaluation_metrics_json(output_dir=tmp_path, adata=data)
    before = path.read_bytes()
    if failure == "conflict":
        outputs = {"reconstruction_metrics": {"mse": 2.0}}
        error, message = ValueError, "Refusing to overwrite"
    else:
        outputs = None
        data.uns["benchrep"]["metrics"]["bad"] = object()
        error, message = TypeError, "not JSON serializable"
    with pytest.raises(error, match=message):
        save_evaluation_metrics_json(output_dir=tmp_path, adata=data,
                                      reconstruction_outputs=outputs, overwrite=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize("channels", [None, 1, 2], ids=["NHW", "N1HW", "NCHW"])
def test_tiffs_preserve_samples_axes_values_and_safe_unique_filenames(tmp_path, channels):
    shape = (3, 5, 6) if channels is None else (3, channels, 5, 6)
    inputs = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    # Distinct IDs can sanitize to the same token; row prefixes must keep files unique.
    obs = pd.DataFrame({"sample_id": ["../same", "..\\same", "unused"]}, index=[90, 80, 70])
    bundle = ReconstructionEvaluationInput(inputs, inputs + 2, obs, n_examples=2)
    error_maps = {"error_maps": {"signed": {"error_maps": np.full(shape, 2.)}}}
    paths = export_reconstruction_tiffs(output_dir=tmp_path, reconstruction_input=bundle,
                                        reconstruction_outputs=error_maps)
    for key, expected in [("inputs", inputs), ("predictions", inputs + 2),
                          ("signed", np.full(shape, 2.))]:
        exported = paths["error_maps"][key] if key == "signed" else paths[key]
        assert len(exported) == len(set(exported)) == 2
        for index, path in enumerate(exported):
            assert path.is_relative_to(tmp_path) and "\\" not in path.name
            assert f"example_{index:04d}" in path.name
            with tifffile.TiffFile(path) as handle:
                assert handle.series[0].axes == ("CYX" if channels == 2 else "YX")
                values = handle.asarray()
            expected_image = expected[index, 0] if channels == 1 else expected[index]
            assert values.dtype == np.float32
            np.testing.assert_array_equal(values, expected_image)
    first = paths["inputs"][0]
    before = first.read_bytes()
    with pytest.raises(FileExistsError):
        export_reconstruction_tiffs(output_dir=tmp_path, reconstruction_input=bundle)
    assert first.read_bytes() == before
    changed = replace(bundle, reconstructions=inputs + 50)
    export_reconstruction_tiffs(output_dir=tmp_path, reconstruction_input=changed, overwrite=True)
    expected_image = changed.reconstructions[0, 0] if channels == 1 else changed.reconstructions[0]
    np.testing.assert_array_equal(tifffile.imread(paths["predictions"][0]), expected_image)


@pytest.mark.parametrize("shape,message", [((1, 1, 5, 6), "at least as many"),
                                           ((2, 2, 5, 6), "same shape")])
def test_misaligned_error_maps_are_rejected(tmp_path, shape, message):
    inputs = np.zeros((2, 1, 5, 6))
    with pytest.raises(ValueError, match=message):
        export_reconstruction_tiffs(
            output_dir=tmp_path,
            reconstruction_input=ReconstructionEvaluationInput(inputs, inputs, None),
            reconstruction_outputs={"error_maps": {"absolute": {"error_maps": np.zeros(shape)}}},
        )


def test_stratified_grid_selection_keeps_rare_and_missing_groups_and_row_labels():
    groups = ["common"] * 5 + ["rare", None, np.nan]
    obs = {"group": groups, "sample_id": [f"cell_{i}" for i in range(8)]}
    kwargs = dict(obs=obs, n_available=8, stratify_by="group", random_state=137, page_size=2)
    pages = _resolve_reconstruction_grid_pages(**kwargs)
    assert [len(page) for page in pages] == [2, 1]
    selected = np.concatenate(pages).tolist()
    assert len(set(selected)) == 3 and 5 in selected
    assert sum(i < 5 for i in selected) == 1
    assert sum(i in {6, 7} for i in selected) == 1
    labels = _resolve_reconstruction_grid_row_labels(obs=obs, selected_indices=selected, stratify_by="group")
    assert all(f"sample_id=cell_{index}" in label for index, label in zip(selected, labels, strict=True))
    for first, repeated in zip(pages, _resolve_reconstruction_grid_pages(**kwargs), strict=True):
        np.testing.assert_array_equal(first, repeated)


def test_unstratified_grid_selection_is_bounded_unique_and_reproducible():
    kwargs = dict(obs=None, n_available=8, stratify_by=None, random_state=137, page_size=3)
    first, = _resolve_reconstruction_grid_pages(**kwargs)
    repeated, = _resolve_reconstruction_grid_pages(**kwargs)
    assert len(set(first)) == 3 and all(0 <= i < 8 for i in first)
    np.testing.assert_array_equal(first, repeated)


@pytest.mark.parametrize("obs,error,message", [
    ({}, KeyError, "not available"),
    ({"group": ["a"]}, ValueError, "exactly 2"),
    ({"group": "ab"}, TypeError, "sequence of per-example"),
    ({"group": [[1], [2]]}, TypeError, "scalar, hashable"),
])
def test_invalid_grid_stratification_fails_clearly(obs, error, message):
    with pytest.raises(error, match=message):
        _resolve_reconstruction_grid_pages(obs=obs, n_available=2, stratify_by="group", random_state=137)


@pytest.mark.parametrize("selection,expected", [(None, [0]), ("all", [0, 1, 2]),
                                                (2, [2]), ([2, 0, 2], [2, 0])])
def test_grid_channel_selection_preserves_requested_order(selection, expected):
    assert _resolve_reconstruction_grid_channels(n_channels=3, channel_selection=selection) == expected


@pytest.mark.parametrize("selection,error", [(True, TypeError), ([False], TypeError),
                                            ([], ValueError), (-1, IndexError), (3, IndexError)])
def test_invalid_grid_channels_fail_instead_of_selecting_the_wrong_channel(selection, error):
    with pytest.raises(error):
        _resolve_reconstruction_grid_channels(n_channels=3, channel_selection=selection)
