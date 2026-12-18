"""Check linked workflow inputs without training, prediction or tensor loading."""

from pathlib import Path

import pytest
import yaml

from benchrep.assembly.resolvers.evaluation_config_resolver import resolve_evaluation_config
from benchrep.assembly.resolvers.prediction_config_resolver import (
    _resolve_checkpoint_path,
    resolve_prediction_config,
)
from benchrep.assembly.schemas import EvaluationConfig, PredictionConfig
from benchrep.interfaces.model_families import AUTOENCODER_FAMILY


def _evaluate(path, *, pair=None, **fields):
    manifest = {"stage": "prediction", "status": "completed", **fields}
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    source = {"prediction_manifest_path": path, "reconstruction_pair_id": pair}
    return resolve_evaluation_config(EvaluationConfig(source=source))


@pytest.mark.parametrize("fields,error,message", [
    ({"stage": "training"}, ValueError, "requires a prediction manifest"),
    ({"status": "failed"}, ValueError, "manifest status"),
    ({}, ValueError, "usable AnnData"),
    ({"exports": {"reconstructions": {"pairs": []}}}, TypeError, "pairs.*mapping"),
    ({"exports": {"reconstructions": {"pairs": {1: {}}}}}, TypeError, "identifiers"),
    ({"exports": {"reconstructions": {"pairs": {"dna": []}}}}, TypeError, "dna.*mapping"),
])
def test_invalid_prediction_manifest(tmp_path, fields, error, message):
    with pytest.raises(error, match=message):
        _evaluate(tmp_path / "prediction.yaml", **fields)


def test_partial_prediction_preserves_embeddings_if_all_pairs_are_incomplete(tmp_path):
    (tmp_path / "partial").mkdir()
    pairs = {"dna": {}, "protein": {"paths": {"bundle_dir": "partial"}}}
    exports = {"anndata": {"path": "cells.h5ad"}, "reconstructions": {"pairs": pairs}}
    with pytest.warns(UserWarning) as warnings:
        run = _evaluate(tmp_path / "prediction.yaml", status="partially_completed", exports=exports)
    messages = [str(w.message) for w in warnings]
    assert any("partially completed" in m for m in messages)
    assert any("dna" in m and "protein" in m and "incomplete" in m for m in messages)
    assert run.input_spec.anndata.path == (tmp_path / "cells.h5ad").resolve()
    assert run.input_spec.reconstructions is None
    assert run.run_identity.output_root == Path("outputs").resolve()


def test_explicit_pair_never_falls_back_to_a_different_channel(tmp_path):
    path = tmp_path / "prediction.yaml"
    with pytest.raises(ValueError, match="does not contain reconstruction-pair"):
        _evaluate(path, pair="protein")

    bundle = tmp_path / "dna"
    bundle.mkdir()
    for name in ("input.pt", "reconstruction.pt", "obs.pt"):
        (bundle / name).touch()
    pairs = {
        "dna": {"paths": {"bundle_dir": "dna"}, "n_examples_exported": False},
        "protein": {"paths": {"bundle_dir": "missing"}},
    }
    exports = {"reconstructions": {"pairs": pairs}}
    with pytest.raises(ValueError, match="unknown.*not recorded"):
        _evaluate(path, pair="unknown", exports=exports)
    with pytest.raises(FileNotFoundError, match="protein.*directory"):
        _evaluate(path, pair="protein", exports=exports)

    with pytest.warns(UserWarning, match="n_examples_exported"):
        run = _evaluate(path, exports=exports, run={"output_dir": "prediction/run"})
    selected = run.input_spec.reconstructions
    assert selected.pair_id == "dna" and selected.bundle_dir == bundle.resolve()
    assert selected.n_examples is None
    assert "reconstruction.n_examples" not in run.inherited_config_fields


@pytest.mark.parametrize("field,bad,error,message", [
    ("stage", "evaluation", ValueError, "requires a training manifest"),
    ("status", "failed", ValueError, "manifest status"),
    ("construction", None, TypeError, "construction"),
    ("construction.model", [], TypeError, "construction.model"),
    ("construction.datamodule", None, TypeError, "construction.datamodule"),
    ("appendix", [], TypeError, "appendix"),
    ("appendix.resolved_config", "config.yaml", TypeError, "appendix.resolved_config"),
])
def test_training_manifest_structure_is_checked_before_loading_weights(tmp_path, field, bad, error, message):
    manifest = {
        "stage": "training", "status": "completed",
        "construction": {"model": {"source": "config"}, "datamodule": {"source": "config"}},
        "records": {"resolved_config_path": "config.yaml"},
        "appendix": {"resolved_config": {}},
    }
    section, _, key = field.rpartition(".")
    target = manifest[section] if section else manifest
    target[key] = bad
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    config = PredictionConfig(source={"training_manifest_path": path})
    with pytest.raises(error, match=message):
        resolve_prediction_config(config, AUTOENCODER_FAMILY)


@pytest.mark.parametrize("name,error,message", [
    ("training.json", ValueError, "YAML"),
    ("missing.yaml", FileNotFoundError, "missing.yaml"),
    ("list.yaml", TypeError, "mapping"),
])
def test_prediction_rejects_invalid_manifest_overrides(tmp_path, name, error, message):
    (tmp_path / "list.yaml").write_text("- item\n", encoding="utf-8")
    config = PredictionConfig(source={"training_manifest_path": tmp_path / "training.yaml"})
    with pytest.raises(error, match=message):
        resolve_prediction_config(config, AUTOENCODER_FAMILY, training_manifest_path_override=tmp_path / name)


def test_named_checkpoints_are_relative_to_the_recorded_directory(tmp_path, monkeypatch):
    directory = tmp_path / "weights"
    directory.mkdir()
    (directory / "epoch.ckpt").touch()
    (directory / "epoch.pt").touch()
    (directory / "folder.ckpt").mkdir()
    monkeypatch.chdir(directory)
    options = {
        "training_manifest": {"checkpoints": {"checkpoint_dir": "weights"}},
        "manifest_path": tmp_path / "training.yaml",
    }
    path, source = _resolve_checkpoint_path(checkpoint=Path("epoch.ckpt"), **options)
    assert path == (directory / "epoch.ckpt").resolve()
    assert source == "training_checkpoint_filename"
    for name, message in [("../epoch.ckpt", "bare filenames"), ("folder.ckpt", "file"),
                          ("epoch.pt", "end with")]:
        with pytest.raises(ValueError, match=message):
            _resolve_checkpoint_path(checkpoint=Path(name), **options)
