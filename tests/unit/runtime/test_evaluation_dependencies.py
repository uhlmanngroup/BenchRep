import sys
from types import ModuleType

import anndata as ad
import numpy as np
import pytest

from benchrep.assembly.resolvers import resolve_evaluation_config
from benchrep.assembly.schemas import EvaluationConfig
from benchrep.evaluation import utils
from benchrep.runtime import evaluate_run_validation as validation


def _prepare(path, **options):
    config = EvaluationConfig(source={"anndata_path": path}, **options)
    return validation.prepare_evaluate_source_inputs(resolve_evaluation_config(config))


def test_missing_and_corrupt_embedding_inputs_have_distinct_errors(tmp_path):
    path = tmp_path / "embeddings.h5ad"
    with pytest.raises(FileNotFoundError, match="embeddings.h5ad"):
        _prepare(path)
    path.write_bytes(b"incomplete")
    with pytest.raises(RuntimeError, match="Could not load.*embeddings.h5ad") as error:
        _prepare(path)
    assert error.value.__cause__ is not None


@pytest.mark.parametrize(
    "installed, message",
    [(False, "requires Scanpy"), (True, "could not be imported")],
)
def test_scanpy_errors_name_both_requested_reductions(tmp_path, monkeypatch, installed, message):
    path = tmp_path / "embeddings.h5ad"
    ad.AnnData(np.eye(3)).write_h5ad(path)
    monkeypatch.setattr(utils, "find_spec", lambda name: object() if installed else None)
    monkeypatch.setitem(sys.modules, "scanpy", None)
    reductions = {name: {"enabled": True} for name in ("umap", "tsne")}
    with pytest.raises(ImportError, match=f"UMAP, t-SNE.*{message}.*scverse") as error:
        _prepare(path, reductions=reductions)
    assert isinstance(error.value.__cause__, ImportError) == installed


def test_existing_neighbors_are_preserved_on_umap_key_collision(monkeypatch):
    from benchrep.evaluation.embeddings.reductions import run_umap
    scanpy = ModuleType("scanpy")
    monkeypatch.setattr(utils, "find_spec", lambda name: object())
    monkeypatch.setitem(sys.modules, "scanpy", scanpy)
    data = ad.AnnData(np.eye(3))
    data.uns["graph"] = {"source": "external"}
    with pytest.raises(utils.RecoverableEvaluationStepError, match="graph"):
        run_umap(data, neighbors_key="graph", n_neighbors=2)
    assert data.uns["graph"] == {"source": "external"}
    assert "X_umap" not in data.obsm


def test_missing_xgboost_identifies_requested_target(tmp_path, monkeypatch):
    path = tmp_path / "embeddings.h5ad"
    data = ad.AnnData(np.eye(4))
    data.obs["label"] = ["a", "b", "a", "b"]
    data.write_h5ad(path)
    monkeypatch.setattr(validation, "find_spec", lambda name: None)
    targets = {"label": {"task": "classification", "selected": ["xgboost"]}}
    with pytest.raises(ImportError, match="xgboost.*label.*not installed"):
        _prepare(path, metrics={"predictability": {"enabled": True, "targets": targets}})
