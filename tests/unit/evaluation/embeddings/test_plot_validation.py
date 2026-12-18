import anndata as ad
import numpy as np
import pandas as pd
import pytest

from benchrep.evaluation.embeddings import plotting


@pytest.mark.parametrize(
    "values, expected",
    [
        ([np.nan, 2.0, 2.0], "categorical"),
        (["a", "b", "c"], "categorical"),
        ([True, False], "categorical"),
        ([1, 2, 1], "categorical"),
        ([1.0, np.nan, 2.0], "categorical"),
        ([1, 2, 3], "continuous"),
        ([0.1, 0.2], "continuous"),
    ],
)
def test_auto_coloring_distinguishes_class_codes_from_measurements(values, expected):
    assert plotting._infer_color_kind(pd.Series(values), max_categorical_levels=2) == expected


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"basis": "missing"}, KeyError, "missing"),
        ({"basis": "one_dim"}, ValueError, "shape"),
        ({"color_by": "missing"}, KeyError, "missing"),
        ({"color_kind": "binary"}, ValueError, "color_kind"),
        ({"max_categorical_levels": 0}, ValueError, "max_categorical_levels"),
        ({"dpi": 72.5}, TypeError, "dpi"),
        ({"dpi": 30}, ValueError, "dpi"),
    ],
)
def test_invalid_projection_request_leaves_no_file(tmp_path, options, error, message):
    data = ad.AnnData(np.ones((3, 2)))
    data.obsm["coords"] = data.X
    data.obsm["one_dim"] = data.X[:, :1]
    path = tmp_path / "projection.png"
    with pytest.raises(error, match=message):
        plotting.plot_2d_projection(data, output_path=path, **{"basis": "coords", **options})
    assert not path.exists()


@pytest.mark.parametrize(
    "ratios, message",
    [
        ([], "at least one"),
        ([np.nan], "NaN"),
        ([-0.5], "non-negative"),
        ([50, 25], "percentages"),
        ([0.6, 0.6], "sums to more than"),
    ],
)
def test_pca_plot_rejects_invalid_variance_fractions(tmp_path, ratios, message):
    path = tmp_path / "scree.png"
    with pytest.raises(ValueError, match=message):
        plotting.plot_pca_variance(explained_variance_ratio=ratios, kind="scree", output_path=path)
    assert not path.exists()
