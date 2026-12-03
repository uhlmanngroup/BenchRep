"""Check Scanpy plumbing without JIT startup, and run tiny real HDBSCAN fits."""

from types import SimpleNamespace
from unittest.mock import Mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from benchrep.evaluation.embeddings import clustering, reductions
from benchrep.evaluation.utils import RecoverableEvaluationStepError


@pytest.fixture
def scanpy_stub(monkeypatch):
    def neighbors(data, **kwargs):
        data.uns[kwargs["key_added"] or "neighbors"] = {"test_graph": True}

    def coordinates(data, **kwargs):
        data.obsm[kwargs["key_added"]] = np.arange(data.n_obs * 2).reshape(-1, 2)

    def labels(data, **kwargs):
        data.obs[kwargs["key_added"]] = pd.Categorical(["left", "right"] * (data.n_obs // 2))

    backend = SimpleNamespace(
        pp=SimpleNamespace(neighbors=Mock(side_effect=neighbors)),
        tl=SimpleNamespace(umap=Mock(side_effect=coordinates),
                           tsne=Mock(side_effect=coordinates), leiden=Mock(side_effect=labels)),
    )
    for module in (clustering, reductions):
        monkeypatch.setattr(module, "load_scanpy_backend", lambda **kwargs: backend)
    return backend


def _run_scanpy(data, method, **kwargs):
    common = dict(key_added="custom", use_rep="X_other", random_state=42, **kwargs)
    if method == "tsne":
        return reductions.run_tsne(data, perplexity=2, **common)
    common.update(n_neighbors=2, neighbors_key="custom_graph",
                  neighbors_kwargs={"method": "gauss"})
    if method == "umap":
        return reductions.run_umap(data, min_dist=0.2, umap_kwargs={"spread": 1.5}, **common)
    return clustering.run_leiden(data, resolution=0.5,
                                 leiden_kwargs={"n_iterations": 3}, **common)


@pytest.mark.parametrize("method", ["umap", "tsne", "leiden"])
def test_scanpy_parameters_outputs_provenance_and_overwrite(scanpy_stub, method):
    data = ad.AnnData(np.arange(24, dtype=float).reshape(8, 3))
    data.obsm["X_other"] = np.ones((8, 2))
    original = data.X.copy()
    assert _run_scanpy(data, method) is data
    call = getattr(scanpy_stub.tl, method)
    params = call.call_args.kwargs
    assert call.call_args.args[0] is data
    assert params["key_added"] == "custom" and params["random_state"] == 42
    if method == "tsne":
        assert params["use_rep"] == "X_other" and params["perplexity"] == 2
    else:
        graph_params = scanpy_stub.pp.neighbors.call_args.kwargs
        assert graph_params["use_rep"] == "X_other"
        assert graph_params["key_added"] == params["neighbors_key"] == "custom_graph"
        assert graph_params["method"] == "gauss" and graph_params["n_neighbors"] == 2
        if method == "umap":
            assert params["min_dist"] == 0.2 and params["spread"] == 1.5
        else:
            assert params["resolution"] == 0.5 and params["n_iterations"] == 3
            assert params["flavor"] == "igraph" and params["directed"] is False
    category = "clustering" if method == "leiden" else "reductions"
    provenance = data.uns["benchrep"][category]["custom"]
    assert provenance["method"] == method and provenance["use_rep"] == "X_other"
    if method == "leiden":
        assert data.obs["custom"].tolist() == ["left", "right"] * 4
        assert provenance["n_clusters"] == 2
    else:
        np.testing.assert_array_equal(data.obsm["custom"], np.arange(16).reshape(8, 2))
    with pytest.raises(RecoverableEvaluationStepError, match="already contains"):
        _run_scanpy(data, method)
    assert call.call_count == 1
    _run_scanpy(data, method, overwrite=True)
    assert call.call_count == 2
    np.testing.assert_array_equal(data.X, original)


@pytest.mark.parametrize("method", ["umap", "tsne", "leiden"])
def test_scanpy_small_dataset_rejected_before_backend_execution(scanpy_stub, method):
    with pytest.raises(RecoverableEvaluationStepError, match="smaller than adata.n_obs"):
        _run_scanpy(ad.AnnData(np.ones((2, 3))), method)
    scanpy_stub.pp.neighbors.assert_not_called()
    getattr(scanpy_stub.tl, method).assert_not_called()


@pytest.mark.parametrize("method", ["umap", "tsne"])
@pytest.mark.parametrize("failure", ["missing", "nonfinite"])
def test_bad_reduction_output_is_not_recorded_as_success(scanpy_stub, method, failure):
    data = ad.AnnData(np.ones((8, 3)))

    def bad_output(data, **kwargs):
        if failure == "nonfinite":
            data.obsm[kwargs["key_added"]] = np.full((8, 2), np.nan)

    getattr(scanpy_stub.tl, method).side_effect = bad_output
    error = RuntimeError if failure == "missing" else RecoverableEvaluationStepError
    with pytest.raises(error, match="did not create|non-finite"):
        _run_scanpy(data, method)
    assert "benchrep" not in data.uns


def test_hdbscan_records_clusters_noise_and_probabilities():
    offsets = np.array([[0, 0], [0.01, 0], [0, 0.01], [-0.01, 0], [0, -0.01]])
    data = ad.AnnData(np.vstack([offsets - 5, offsets + 5, [[100., 100.]]]))
    clustering.run_hdbscan(data, min_cluster_size=3, min_samples=3, key_added="density")
    labels = data.obs["density"].astype(int).to_numpy()
    assert len(set(labels[:5])) == len(set(labels[5:10])) == 1
    assert labels[0] != labels[5] and labels[0] >= 0 and labels[5] >= 0
    assert labels[-1] == -1
    probabilities = data.obs["density_probability"].to_numpy()
    assert probabilities.shape == (11,) and np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    metadata = data.uns["benchrep"]["clustering"]["density"]
    assert metadata["n_clusters"] == 2 and metadata["n_noise"] == 1
    assert metadata["noise_fraction"] == pytest.approx(1 / 11)
    with pytest.raises(RecoverableEvaluationStepError, match="already contains"):
        clustering.run_hdbscan(data, key_added="density")


def test_hdbscan_all_noise_is_reported_without_inventing_a_cluster():
    data = ad.AnnData(np.arange(8, dtype=float).reshape(4, 2))
    with pytest.warns(RuntimeWarning, match="no non-noise clusters"):
        clustering.run_hdbscan(data, min_cluster_size=5, min_samples=2)
    assert data.obs["hdbscan"].tolist() == ["-1"] * 4
    metadata = data.uns["benchrep"]["clustering"]["hdbscan"]
    assert metadata["n_clusters"] == 0 and metadata["noise_fraction"] == 1
