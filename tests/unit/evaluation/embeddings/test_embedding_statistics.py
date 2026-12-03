"""Check numeric values, dimension alignment, persistence, and partial failures."""

from copy import deepcopy
import json

import anndata as ad
import numpy as np
import pytest

from benchrep.evaluation.embeddings.embedding_metrics import (
    compute_embedding_metrics, dimensionwise_quantiles, dimensionwise_standard_deviation,
)
from benchrep.evaluation.utils import RecoverableEvaluationStepError
from benchrep.records.anndata_io import read_h5ad, write_h5ad
from benchrep.records.evaluation_exports import save_evaluation_metrics_json


def _data():
    data = ad.AnnData(np.array([[0., 10., -2.], [2., 10., 0.], [4., 10., 2.]]))
    data.var_names = ["z", "b", "a"]
    return data


def _result(data):
    return data.uns["benchrep"]["metrics"]["embedding"]


def test_statistics_keep_dimension_order_and_survive_h5ad_and_json(tmp_path):
    data = _data()
    before = data.X.copy()
    params = {"std": {"ddof": 1}, "quantile": {"q": [0.75, 0.25]}}
    assert compute_embedding_metrics(
        data, selected=["mean", "median", "std", "min", "max", "quantile"],
        metric_params=params,
    ) is data
    expected = {
        "mean": [2., 10., 0.], "median": [2., 10., 0.],
        "standard_deviation": [2., 0., 2.], "minimum": [0., 10., -2.],
        "maximum": [4., 10., 2.],
    }
    result = _result(data)
    assert result["dimension_names"] == ["z", "b", "a"]
    assert result["n_samples"] == result["n_dimensions"] == 3
    for name, values in expected.items():
        metric = result["metrics"][name]
        assert metric["kind"] == "vector"
        assert metric["axis"] == {"name": "embedding_dimension", "labels": ["z", "b", "a"]}
        np.testing.assert_allclose(metric["values"], values)
    quantiles = result["metrics"]["quantiles"]
    assert quantiles["keys"] == ["0.75", "0.25"]
    assert quantiles["axis"] == {"name": "embedding_dimension", "labels": ["z", "b", "a"]}
    np.testing.assert_allclose(quantiles["values"], [[3., 10., 1.], [1., 10., -1.]])
    assert result["params"] == {"standard_deviation": {"ddof": 1}, "quantiles": {"q": [0.75, 0.25]}}
    assert params == {"std": {"ddof": 1}, "quantile": {"q": [0.75, 0.25]}}
    np.testing.assert_array_equal(data.X, before)
    json_before = save_evaluation_metrics_json(output_dir=tmp_path / "before", adata=data)
    path = tmp_path / "evaluated.h5ad"
    write_h5ad(data, path)
    loaded = read_h5ad(path)
    np.testing.assert_array_equal(loaded.X, before)
    assert loaded.var_names.tolist() == ["z", "b", "a"]
    json_after = save_evaluation_metrics_json(output_dir=tmp_path / "after", adata=loaded)
    assert json.loads(json_before.read_text()) == json.loads(json_after.read_text())


def test_metric_overwrite_is_explicit_and_replaces_previous_results():
    data = _data()
    compute_embedding_metrics(data, selected=["mean", "median"])
    previous = deepcopy(_result(data))
    with pytest.raises(RecoverableEvaluationStepError, match="already contain results"):
        compute_embedding_metrics(data, selected=["minimum"])
    assert _result(data) == previous
    compute_embedding_metrics(data, selected=["minimum"], overwrite=True)
    assert set(_result(data)["metrics"]) == {"minimum"}


def test_partial_metric_failure_keeps_successful_results():
    data = _data()
    with pytest.warns(RuntimeWarning, match="Skipped embedding metric.*standard_deviation"):
        compute_embedding_metrics(data, selected=["mean", "std"], metric_params={"std": {"ddof": 3}})
    assert set(_result(data)["metrics"]) == {"mean"}
    assert _result(data)["metrics"]["mean"]["values"] == [2., 10., 0.]


@pytest.mark.parametrize("existing", [False, True])
def test_total_metric_failure_does_not_publish_or_replace_results(existing):
    data = _data()
    if existing:
        compute_embedding_metrics(data, selected=["mean"])
    before = deepcopy(data.uns)
    with pytest.raises(RecoverableEvaluationStepError, match="All selected embedding metrics failed"):
        compute_embedding_metrics(data, selected=["std"], metric_params={"std": {"ddof": 3}},
                                  overwrite=True)
    assert data.uns == before


@pytest.mark.parametrize("ddof,error", [(True, TypeError), (0.5, TypeError), (-1, ValueError),
                                        (3, RecoverableEvaluationStepError)])
def test_standard_deviation_rejects_invalid_degrees_of_freedom(ddof, error):
    with pytest.raises(error, match="ddof"):
        dimensionwise_standard_deviation(_data().X, ddof=ddof)


def test_population_standard_deviation_and_scalar_quantile():
    np.testing.assert_allclose(dimensionwise_standard_deviation(_data().X),
                               [np.sqrt(8 / 3), 0., np.sqrt(8 / 3)])
    quantiles = dimensionwise_quantiles(_data().X, q=0.5)
    assert list(quantiles) == ["0.5"]
    np.testing.assert_allclose(quantiles["0.5"], [2., 10., 0.])


@pytest.mark.parametrize("q,error,message", [
    ([], ValueError, "at least one"), ([[0.5]], ValueError, "at least one"),
    ([np.nan], ValueError, "non-finite"), ([np.inf], ValueError, "non-finite"),
    ([-0.1], ValueError, "between 0 and 1"), ([1.1], ValueError, "between 0 and 1"),
    ([0.5, 0.5], ValueError, "duplicate"), (["bad"], TypeError, "numeric"),
])
def test_quantiles_reject_ambiguous_or_invalid_requests(q, error, message):
    with pytest.raises(error, match=message):
        dimensionwise_quantiles(_data().X, q=q)
