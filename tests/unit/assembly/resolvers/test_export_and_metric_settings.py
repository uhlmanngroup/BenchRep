"""Validate export selections and evaluation settings before any data is processed."""

import pytest
from pydantic import ValidationError

from benchrep.assembly.resolvers.evaluation_config_resolver import resolve_step_spec
from benchrep.assembly.schemas import EvaluationConfig, PredictionConfig


_PAIR = {"input": "x", "reconstruction": "reconstruction"}


@pytest.mark.parametrize("group,settings,message", [
    ("anndata", {"mode": "all", "keys": ["z"]}, "keys"),
    ("anndata", {"mode": "custom", "keys": []}, "non-empty"),
    ("anndata", {"mode": "custom", "keys": ["z", "z"]}, "duplicate"),
    ("anndata", {"mode": "custom", "keys": ["z"], "primary_key": "other"}, "primary_key"),
    ("reconstructions", {"mode": "all", "pairs": {"one": _PAIR}}, "pairs"),
    ("reconstructions", {"mode": "custom", "pairs": {}}, "non-empty"),
    ("reconstructions", {"mode": "custom", "pairs": {"one": _PAIR, "two": _PAIR}}, "duplicate"),
    ("reconstructions", {"include_input": False, "include_reconstruction": False}, "at least one"),
    ("reconstructions", {"selection": "first", "stratify_by": "label"}, "random"),
])
def test_prediction_requires_consistent_export_selection(group, settings, message):
    with pytest.raises(ValidationError, match=message):
        PredictionConfig(source={"training_manifest_path": "training.yaml"},
                         exports={group: {"enabled": True, **settings}})


def _resolve(**settings):
    config = EvaluationConfig(source={"anndata_path": "cells.h5ad"}, **settings)
    return resolve_step_spec(config, has_embeddings=True, has_reconstructions=False)


@pytest.mark.parametrize("section,method,params,option", [
    ("reductions", "pca", {"copy": False}, "copy"),
    ("clustering", "kmeans", {"n_clusters": 2, "copy_x": False}, "copy_x"),
    ("clustering", "hdbscan", {"metric": "precomputed", "copy": False}, "copy"),
])
def test_only_enabled_methods_reject_unsafe_copy_settings(section, method, params, option):
    step = {"enabled": True, "params": params}
    with pytest.raises(ValueError, match=rf"{section}\.{method}\.params\.{option}.*adata\.X"):
        _resolve(**{section: {method: step}})

    step["enabled"] = False
    _resolve(**{section: {method: step}})


def test_automatic_pca_also_protects_the_input_matrix():
    with pytest.raises(ValueError, match=r"pca\.params\.copy"):
        _resolve(reductions={"pca": {"params": {"copy": False}}})


@pytest.mark.parametrize("kind", ["internal", "external"])
def test_explicit_cluster_metrics_need_a_clusterer_and_a_metric(kind):
    request = {"enabled": True}
    with pytest.raises(ValueError, match="no clustering method"):
        _resolve(metrics={"clustering": {kind: request}})
    request["selected"] = []
    with pytest.raises(ValueError, match=f"{kind}.selected"):
        _resolve(metrics={"clustering": {kind: request}},
                 clustering={"kmeans": {"enabled": True, "params": {"n_clusters": 3}}})


@pytest.mark.parametrize("method", ["pca", "umap", "tsne"])
def test_explicit_reductions_cannot_run_on_reconstructions_only(method):
    config = EvaluationConfig(source={"reconstructions_path": "images"},
                              reductions={method: {"enabled": True}})
    with pytest.raises(ValueError, match="explicitly enabled"):
        resolve_step_spec(config, has_embeddings=False, has_reconstructions=True)


def test_umap_and_leiden_cannot_silently_replace_each_others_graph():
    params = {"neighbors_key": "shared"}
    with pytest.raises(ValueError, match="same neighbors_key"):
        _resolve(reductions={"umap": {"enabled": True, "params": params}},
                 clustering={"leiden": {"enabled": True, "params": params}})


@pytest.mark.parametrize("probe,settings,message", [
    ("linear", {"cv": {"method": "stratified_kfold"}}, "cv.method"),
    ("linear", {"cv": {"method": "group_kfold"}}, "group_key"),
    ("dummy", {"params": {"dummy": {"strategy": "uniform"}}}, "strategy"),
    ("linear", {"params": {"linear": {"model": "logistic_regression"}}}, "ridge"),
    ("random_forest", {"params": {"random_forest": {"class_weight": "balanced"}}}, "class_weight"),
    ("knn", {"tuning": {"enabled": True}}, "no list-valued"),
    ("knn", {"params": {"knn": {"n_neighbors": [1, 3]}}}, "list-valued"),
])
def test_regression_probes_reject_incompatible_settings(probe, settings, message):
    target = {"task": "regression", "selected": [probe], **settings}
    with pytest.raises(ValueError, match=message):
        _resolve(metrics={"predictability": {"enabled": True, "targets": {"area": target}}})
