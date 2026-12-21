"""AnnData names shared by evaluation settings, inputs, and exported results."""

import anndata as ad
import numpy as np
import pytest

from benchrep.assembly.resolvers import resolve_evaluation_config
from benchrep.assembly.schemas import EvaluationConfig
from benchrep.evaluation.embeddings import clustering, reductions
from benchrep.evaluation.utils import RecoverableEvaluationStepError
from benchrep.runtime.evaluate_run_validation import prepare_evaluate_source_inputs


def _step(key, **params):
    return {"enabled": True, "params": {"key_added": key, "overwrite": True, **params}}


def _resolve(path="cells.h5ad", **settings):
    config = EvaluationConfig(source={"anndata_path": path}, **settings)
    return resolve_evaluation_config(config)


@pytest.mark.parametrize("key", ["density", "density_probability"])
def test_clusterers_cannot_replace_each_others_outputs(key):
    with pytest.raises(ValueError, match=key):
        _resolve(clustering={"hdbscan": _step("density"), "kmeans": _step(key, n_clusters=2)})


@pytest.mark.parametrize("key", ["oof_phase_linear_prediction", "oof_phase_linear_fold"])
def test_generated_probe_columns_are_reserved_only_for_enabled_probes(key):
    clustering = {"kmeans": _step(key, n_clusters=2)}
    probes = {"targets": {"phase": {"task": "classification", "selected": ["linear"]}}}
    _resolve(clustering=clustering, metrics={"predictability": dict(probes, enabled=False)})
    with pytest.raises(ValueError, match=key):
        _resolve(clustering=clustering, metrics={"predictability": dict(probes, enabled=True)})


def test_resolved_defaults_and_legitimate_reads():
    # Automatic PCA supplies X_pca. UMAP can read it, and obs is a separate namespace.
    _resolve(
        reductions={"umap": _step("coords", use_rep="X_pca")},
        clustering={"kmeans": _step("coords", n_clusters=2)},
    )
    with pytest.raises(ValueError, match="obsm.*X_pca"):
        _resolve(reductions={"tsne": _step("X_pca")})
    with pytest.raises(ValueError, match="use_rep"):
        _resolve(reductions={"umap": _step("features", use_rep="features")})


def test_leiden_graph_overwrite_applies_only_to_the_shared_graph():
    reductions_config = {"umap": _step("coords", neighbors_key="graph")}
    _resolve(
        reductions=reductions_config,
        clustering={"leiden": _step("groups", neighbors_key="graph")},
    )
    for key in ("coords", "graph", "benchrep"):
        with pytest.raises(ValueError, match=f"uns.*{key}"):
            _resolve(
                reductions=reductions_config,
                clustering={"leiden": _step(key, neighbors_key="graph")},
            )


def test_external_label_protected_before_loading_explicitly_enabled_metrics():
    with pytest.raises(ValueError, match="label_key"):
        _resolve(
            clustering={"hdbscan": _step("density")},
            metrics={
                "clustering": {"external": {"enabled": True, "label_key": "density_probability"}}
            },
        )


def test_auto_labels_depend_on_the_original_columns(tmp_path):
    path = tmp_path / "cells.h5ad"
    data = ad.AnnData(np.eye(6))
    clustering_config = {"kmeans": _step("label", n_clusters=2)}
    spec = _resolve(path, clustering=clustering_config)
    data.write_h5ad(path)
    prepare_evaluate_source_inputs(spec)

    data.obs["label"] = [0, 1] * 3
    data.write_h5ad(path)
    with pytest.raises(ValueError, match="label_key"):
        prepare_evaluate_source_inputs(spec)
    disabled = {"clustering": {"external": {"enabled": False}}}
    prepare_evaluate_source_inputs(_resolve(path, clustering=clustering_config, metrics=disabled))


@pytest.mark.parametrize("key", ["phase", "donor"])
def test_clustering_cannot_replace_probe_inputs(tmp_path, key):
    path = tmp_path / "cells.h5ad"
    data = ad.AnnData(np.eye(6))
    data.obs["phase"] = [0, 1] * 3
    data.obs["donor"] = [0, 0, 1, 1, 2, 2]
    data.write_h5ad(path)
    target = {
        "task": "classification",
        "selected": ["dummy"],
        "cv": {"method": "group_kfold", "group_key": "donor", "n_splits": 3},
    }
    spec = _resolve(
        path,
        clustering={"kmeans": _step(key, n_clusters=2)},
        metrics={"predictability": {"enabled": True, "targets": {"phase": target}}},
    )
    with pytest.raises(ValueError, match=key):
        prepare_evaluate_source_inputs(spec)


def test_dropped_probe_cannot_delete_another_targets_group_column(tmp_path):
    path = tmp_path / "cells.h5ad"
    data = ad.AnnData(np.eye(6))
    fold = "oof_phase_dummy_fold"
    data.obs[fold] = [0, 0, 1, 1, 2, 2]
    data.obs["phase"] = data.obs["type"] = [0, 1] * 3
    probe = {"oof_fold_key": fold, "oof_prediction_key": "oof_phase_dummy_prediction"}
    previous = {"phase": {"probes": {"dummy": probe}}}
    data.uns["benchrep"] = {"metrics": {"predictability": previous}}
    data.write_h5ad(path)
    targets = {
        "phase": {"task": "classification", "selected": ["linear"], "overwrite": True},
        "type": {
            "task": "classification",
            "selected": ["dummy"],
            "cv": {"method": "group_kfold", "group_key": fold, "n_splits": 3},
        },
    }
    spec = _resolve(path, metrics={"predictability": {"enabled": True, "targets": targets}})
    with pytest.raises(ValueError, match=fold):
        prepare_evaluate_source_inputs(spec)


@pytest.mark.parametrize(
    "graph, key", [("neighbors", "distances"), ("graph", "graph_connectivities")]
)
def test_scanpy_cannot_replace_existing_graph_matrices(monkeypatch, graph, key):
    data = ad.AnnData(np.eye(6))
    data.obsp[key] = np.eye(6)
    monkeypatch.setattr(reductions, "load_scanpy_backend", lambda **kwargs: None)
    with pytest.raises(RecoverableEvaluationStepError, match=key):
        reductions.run_umap(data, neighbors_key=graph, n_neighbors=2)
    np.testing.assert_array_equal(data.obsp[key], np.eye(6))


def test_existing_scanpy_metadata_is_protected_even_without_coordinates(monkeypatch):
    data = ad.AnnData(np.eye(6))
    data.uns["saved"] = {"source": "external"}
    monkeypatch.setattr(reductions, "load_scanpy_backend", lambda **kwargs: None)
    with pytest.raises(RecoverableEvaluationStepError, match="uns.*saved"):
        reductions.run_tsne(data, key_added="saved", perplexity=2)
    with pytest.raises(RecoverableEvaluationStepError, match="uns.*saved"):
        clustering.run_leiden(data, key_added="saved")
    assert data.uns["saved"] == {"source": "external"}
