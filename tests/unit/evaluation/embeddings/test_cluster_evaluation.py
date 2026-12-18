"""Clustering metrics must score the right observations and isolate failed metrics."""

import anndata as ad
import numpy as np
import pytest

from benchrep.assembly.registries.core import Registry
from benchrep.evaluation.embeddings import clustering_metrics as metrics
from benchrep.evaluation.metrics import EvaluationMetric
from benchrep.evaluation.utils import RecoverableEvaluationStepError


@pytest.fixture
def clustered():
    # The two outliers have distinct true labels. Grouping them together would lower ARI.
    data = ad.AnnData(np.array([[0.], [101.], [1.], [10.], [11.], [-99.]]))
    data.obs["groups"] = ["0", "-1", "0", "1", "1", "-1"]
    data.obs["label"] = ["A", "B", "A", "B", "B", "A"]
    data.uns["benchrep"] = {"clustering": {"groups": {"method": "hdbscan"}}}
    return data


def test_hdbscan_noise_exclusion_preserves_alignment_and_source_rows(clustered):
    metrics.compute_external_clustering_metrics(
        clustered, cluster_key="groups", selected=["adjusted_rand_index"],
    )
    metrics.compute_internal_clustering_metrics(
        clustered, cluster_key="groups", selected=["calinski_harabasz"],
    )
    results = clustered.uns["benchrep"]["metrics"]["clustering"]
    external = results["external"]["groups"]
    internal = results["internal"]["groups"]
    assert internal["n_obs"] == external["n_obs"] == 4
    assert internal["n_clusters"] == external["n_clusters"] == 2
    assert external["metrics"]["adjusted_rand_index"]["value"] == pytest.approx(1.0)
    # Between-cluster sum of squares = 100, within-cluster sum = 1, df = 1 and 2.
    assert internal["metrics"]["calinski_harabasz"]["value"] == pytest.approx(200.0)
    assert clustered.obs["groups"].tolist() == ["0", "-1", "0", "1", "1", "-1"]


def test_noise_filter_is_specific_to_hdbscan_and_overwrite_is_explicit(clustered):
    clustered.uns["benchrep"]["clustering"].clear()
    options = dict(cluster_key="groups", selected=["adjusted_rand_index"])
    metrics.compute_external_clustering_metrics(clustered, **options)
    results = clustered.uns["benchrep"]["metrics"]["clustering"]["external"]
    assert results["groups"]["n_obs"] == 6
    with pytest.raises(RecoverableEvaluationStepError, match="overwrite"):
        metrics.compute_external_clustering_metrics(clustered, **options)
    clustered.uns["benchrep"]["clustering"]["groups"] = {"method": "hdbscan"}
    metrics.compute_external_clustering_metrics(clustered, overwrite=True, **options)
    assert results["groups"]["n_obs"] == 4


@pytest.mark.parametrize("groups,fn,message", [
    ([-1] * 6, metrics.compute_external_clustering_metrics, "non-noise"),
    ([0] * 5 + [-1], metrics.compute_internal_clustering_metrics, "at least 2"),
    ([0, 1, 2, 3, 4, -1], metrics.compute_internal_clustering_metrics, "fewer clusters"),
])
def test_undefined_cluster_scores_are_recoverable(clustered, groups, fn, message):
    clustered.obs["groups"] = groups
    with pytest.raises(RecoverableEvaluationStepError, match=message):
        fn(clustered, cluster_key="groups")
    assert "metrics" not in clustered.uns["benchrep"]


def test_partial_and_total_metric_failure(clustered, monkeypatch):
    def unavailable(x, labels):
        raise RecoverableEvaluationStepError("insufficient data")

    registry = Registry("test metric", entry_type=EvaluationMetric)
    registry.register("size", EvaluationMetric(lambda x, labels: len(labels), "scalar"))
    registry.register("missing", EvaluationMetric(unavailable, "scalar"))
    monkeypatch.setattr(metrics, "EVAL_INTERNAL_CLUSTERING_METRICS", registry)
    with pytest.raises(RecoverableEvaluationStepError, match="All selected.*insufficient data"):
        metrics.compute_internal_clustering_metrics(clustered, cluster_key="groups", selected=["missing"])
    with pytest.warns(RuntimeWarning, match="Skipped.*missing.*insufficient data"):
        metrics.compute_internal_clustering_metrics(clustered, cluster_key="groups", selected=["missing", "size"])
    result = clustered.uns["benchrep"]["metrics"]["clustering"]["internal"]["groups"]
    assert list(result["metrics"]) == ["size"]
    assert result["metrics"]["size"]["value"] == 4
