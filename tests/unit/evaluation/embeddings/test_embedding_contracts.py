"""Distinguish invalid settings from steps that are infeasible on a given dataset."""

from unittest.mock import Mock

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from benchrep.evaluation.embeddings import clustering, reductions
from benchrep.evaluation.utils import RecoverableEvaluationStepError, validate_embedding_matrix


@pytest.mark.parametrize(
    "matrix, error, message",
    [
        (np.ones(3), ValueError, "shape"),
        (np.empty((0, 2)), ValueError, "sample"),
        (np.empty((2, 0)), ValueError, "dimension"),
        (np.array([[1j]]), TypeError, "real numeric"),
        (np.array([[np.inf]]), ValueError, "non-finite"),
    ],
)
def test_invalid_embedding_matrix(matrix, error, message):
    with pytest.raises(error, match=message):
        validate_embedding_matrix(matrix)


@pytest.mark.parametrize(
    "run, params, key",
    [
        (clustering.run_kmeans, {"n_clusters": 0}, "n_clusters"),
        (clustering.run_kmeans, {"n_clusters": 2, "copy_x": False}, "copy_x"),
        (clustering.run_hdbscan, {"metric": "precomputed", "copy": False}, "copy"),
        (clustering.run_hdbscan, {"min_cluster_size": 1}, "min_cluster_size"),
        (clustering.run_hdbscan, {"min_samples": 0}, "min_samples"),
        (clustering.run_hdbscan, {"cluster_selection_epsilon": -1}, "epsilon"),
        (reductions.run_pca, {"n_components": 0}, "n_components"),
        (reductions.run_pca, {"copy": False}, "copy"),
        (reductions.run_umap, {"n_neighbors": 0}, "n_neighbors"),
        (reductions.run_tsne, {"perplexity": 0}, "perplexity"),
    ],
)
def test_invalid_parameters_fail_before_fitting(run, params, key, monkeypatch):
    monkeypatch.setattr(reductions, "load_scanpy_backend", lambda **kwargs: None)
    with pytest.raises(ValueError, match=key):
        run(ad.AnnData(np.eye(4)), **params)


@pytest.mark.parametrize(
    "run, n_obs, params, message",
    [
        (clustering.run_kmeans, 3, {"n_clusters": 4}, "n_clusters"),
        (clustering.run_hdbscan, 1, {}, "at least 2"),
        (clustering.run_hdbscan, 3, {"min_cluster_size": 4}, "min_samples"),
        (clustering.run_hdbscan, 3, {"min_samples": 4}, "min_samples"),
        (reductions.run_pca, 3, {"n_components": 3}, "n_components"),
    ],
)
def test_insufficient_data_is_recoverable_and_leaves_no_results(run, n_obs, params, message):
    data = ad.AnnData(np.ones((n_obs, 2)))
    with pytest.raises(RecoverableEvaluationStepError, match=message):
        run(data, **params)
    assert data.obs.empty and not data.obsm and not data.uns


@pytest.mark.parametrize(
    "run, params",
    [
        (reductions.run_pca, {"svd_solver": "full"}),
        (reductions.run_pca, {"copy": True}),
        (clustering.run_kmeans, {"n_clusters": 2}),
        (clustering.run_kmeans, {"n_clusters": 2, "copy_x": True}),
    ],
)
def test_pca_and_kmeans_preserve_the_original_features(run, params):
    features = np.random.default_rng(137).normal(size=(12, 3)).astype(np.float32)
    data = ad.AnnData(features.copy())
    run(data, **params)
    np.testing.assert_array_equal(data.X, features)


@pytest.mark.parametrize("params", [{}, {"copy": True}])
def test_hdbscan_preserves_precomputed_distances(params):
    points = np.array([0., 1., 2., 10., 11., 12.])
    distances = np.abs(points[:, None] - points)
    data = ad.AnnData(distances.copy())
    clustering.run_hdbscan(
        data, metric="precomputed", min_cluster_size=2, min_samples=3, **params,
    )
    np.testing.assert_array_equal(data.X, distances)
    metadata = data.uns["benchrep"]["clustering"]["hdbscan"]
    assert metadata["params"]["copy"] is True


@pytest.mark.parametrize("params", [{}, {"copy": False}, {"copy": True}])
def test_hdbscan_accepts_either_copy_setting_for_features(params):
    features = np.array([[0.], [1.], [2.], [10.], [11.], [12.]])
    data = ad.AnnData(features.copy())
    clustering.run_hdbscan(data, min_cluster_size=2, **params)
    np.testing.assert_array_equal(data.X, features)
    metadata = data.uns["benchrep"]["clustering"]["hdbscan"]
    assert metadata["params"]["copy"] is params.get("copy", False)


def test_default_pca_is_bounded_by_input_shape_and_protects_existing_coordinates():
    data = ad.AnnData(np.array([[0., 1.], [1., 0.], [1., 2.]]))
    reductions.run_pca(data)
    coords = data.obsm["X_pca"].copy()
    assert coords.shape == (3, 2)
    with pytest.raises(RecoverableEvaluationStepError, match="X_pca"):
        reductions.run_pca(data, n_components=1)
    np.testing.assert_array_equal(data.obsm["X_pca"], coords)
    reductions.run_pca(data, n_components=1, overwrite=True)
    assert data.obsm["X_pca"].shape == (3, 1)


@pytest.mark.parametrize(
    "matrix_type, shape, params, expected",
    [
        (sparse.csr_matrix, (4, 8), {}, 3),
        (sparse.csc_matrix, (35, 32), {"svd_solver": "auto"}, 30),
        (np.asarray, (8, 4), {"svd_solver": "arpack"}, 3),
        (sparse.csr_matrix, (8, 4), {"svd_solver": "covariance_eigh"}, 4),
        (sparse.csr_matrix, (8, 4), {"n_components": 2}, 2),
    ],
)
def test_pca_component_count_respects_solver_and_request(
    matrix_type, shape, params, expected
):
    data = ad.AnnData(matrix_type(np.random.default_rng(137).normal(size=shape)))
    reductions.run_pca(data, **params)
    assert data.obsm["X_pca"].shape == (shape[0], expected)
    metadata = data.uns["benchrep"]["reductions"]["X_pca"]
    assert metadata["n_components"] == expected
    assert metadata["requested_n_components"] == params.get("n_components")


@pytest.mark.parametrize(
    "shape, params",
    [
        ((8, 4), {"n_components": 4}),
        ((4, 8), {"n_components": 4}),
        ((8, 1), {}),
        ((1, 8), {}),
    ],
)
def test_infeasible_arpack_pca_is_recoverable(shape, params):
    data = ad.AnnData(sparse.csr_matrix(np.ones(shape)))
    with pytest.raises(RecoverableEvaluationStepError, match="ARPACK"):
        reductions.run_pca(data, **params)
    assert not data.obsm and not data.uns


@pytest.mark.parametrize(
    "labels, message",
    [
        ([[1], [2]], "one-dimensional"),
        ([1], "observations"),
        ([1, np.nan], "missing"),
        ([0., 0.5], "integer"),
        ([0, -1], "negative"),
    ],
)
def test_malformed_kmeans_labels_are_never_stored(monkeypatch, labels, message):
    model = Mock()
    model.fit_predict.return_value = labels
    monkeypatch.setattr(clustering, "KMeans", lambda **kwargs: model)
    data = ad.AnnData(np.eye(2))
    with pytest.raises(RuntimeError, match=message):
        clustering.run_kmeans(data, n_clusters=2)
    assert "kmeans" not in data.obs and not data.uns


@pytest.mark.parametrize(
    "coords, error, message",
    [
        ([[1], [1, 2]], TypeError, "converted"),
        (np.ones(2), ValueError, "two-dimensional"),
        (np.ones((2, 1)), ValueError, "shape"),
        (np.eye(2, dtype=complex), TypeError, "real numeric"),
        (np.full((2, 2), np.nan), RecoverableEvaluationStepError, "non-finite"),
    ],
)
def test_malformed_pca_output_cannot_replace_valid_results(monkeypatch, coords, error, message):
    model = Mock()
    model.fit_transform.return_value = coords
    monkeypatch.setattr(reductions, "PCA", lambda **kwargs: model)
    data = ad.AnnData(np.eye(2))
    data.obsm["X_pca"] = np.eye(2)
    with pytest.raises(error, match=message):
        reductions.run_pca(data, n_components=2, overwrite=True)
    np.testing.assert_array_equal(data.obsm["X_pca"], np.eye(2))
    assert not data.uns
