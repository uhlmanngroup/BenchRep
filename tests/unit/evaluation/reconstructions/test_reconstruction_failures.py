"""Validate saved reconstruction pairs and keep usable per-channel results."""

import numpy as np
import pytest
import torch

from benchrep.assembly.registries.core import Registry
from benchrep.evaluation.metrics import EvaluationMetric
from benchrep.evaluation.reconstructions import reconstruction_metrics as metrics
from benchrep.evaluation.reconstructions.data import (
    ReconstructionEvaluationInput,
    load_reconstruction_evaluation_input,
)
from benchrep.evaluation.utils import RecoverableEvaluationStepError


@pytest.fixture
def artifacts(tmp_path):
    paths = {f"{key}_path": tmp_path / f"{key}.pt"
             for key in ("input", "reconstruction", "obs", "metadata")}
    torch.save(torch.zeros(2, 2, 4, 4), paths["input_path"])
    torch.save(torch.ones(2, 2, 4, 4), paths["reconstruction_path"])
    torch.save({"sample_id": ["a", "b"]}, paths["obs_path"])
    torch.save({"channel_names": ["dna", "protein"]}, paths["metadata_path"])
    return paths


@pytest.mark.parametrize("field,value,error,message", [
    ("metadata_path", ["dna", "protein"], TypeError, "metadata"),
    ("input_path", torch.ones(2, 4, 4), ValueError, "matching shapes"),
    ("reconstruction_path", [1, 2], TypeError, "Tensor"),
])
def test_invalid_saved_reconstruction_artifacts(artifacts, field, value, error, message):
    torch.save(value, artifacts[field])
    with pytest.raises(error, match=message):
        load_reconstruction_evaluation_input(**artifacts)


def test_bfloat16_reconstruction_bundle_preserves_values(artifacts):
    images = torch.arange(64, dtype=torch.bfloat16).reshape(2, 2, 4, 4)
    torch.save(images, artifacts["input_path"])
    torch.save(images + 2, artifacts["reconstruction_path"])

    pair = load_reconstruction_evaluation_input(**artifacts)
    np.testing.assert_array_equal(pair.inputs, images.float().numpy())
    result = metrics.compute_reconstruction_metrics(pair, selected=["mse"])
    assert result["metrics"]["global"]["mse"]["value"] == 4


def test_reconstruction_loading_checks_count_and_required_files(artifacts, tmp_path):
    batch = load_reconstruction_evaluation_input(**artifacts, n_examples=10)
    assert batch.n_examples == 2
    assert batch.obs["sample_id"] == ["a", "b"]
    with pytest.raises(ValueError, match="n_examples"):
        load_reconstruction_evaluation_input(**artifacts, n_examples=0)
    artifacts["obs_path"] = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        load_reconstruction_evaluation_input(**artifacts)


@pytest.mark.parametrize("shape,metadata,options,message", [
    ((2, 4), None, {}, "shape"),
    ((2, 0, 4), None, {}, "empty axes"),
    ((2, 2, 4, 4), {"channel_names": ["dna"]}, {}, "2 channel names"),
    ((2, 4, 4), None, {"selected": []}, "at least one"),
    ((2, 4, 4), None, {"reduction": "mean"}, "reduction"),
])
def test_invalid_metric_requests(shape, metadata, options, message):
    pair = ReconstructionEvaluationInput(np.zeros(shape), np.ones(shape), None, metadata)
    with pytest.raises(ValueError, match=f"(?i){message}"):
        metrics.compute_reconstruction_metrics(pair, **options)


def test_constant_channel_does_not_discard_valid_results(monkeypatch):
    def normalized_mae(inputs, reconstructions):
        span = np.ptp(inputs)
        if span == 0:
            raise RecoverableEvaluationStepError("constant input")
        return float(np.mean(np.abs(inputs - reconstructions)) / span)

    registry = Registry("test metric", entry_type=EvaluationMetric)
    registry.register("normalized_mae", EvaluationMetric(normalized_mae, "scalar"))
    monkeypatch.setattr(metrics, "EVAL_RECONSTRUCTION_METRICS", registry)
    images = np.array([[[[0., 2.]], [[0., 0.]]]])
    metadata = {"channel_names": ["dna", "protein"]}
    pair = ReconstructionEvaluationInput(images, images + 1, None, metadata)
    with pytest.warns(RuntimeWarning, match="per_channel.protein.normalized_mae.*constant"):
        result = metrics.compute_reconstruction_metrics(pair, reduction="both")
    scores = result["metrics"]
    assert scores["global"]["normalized_mae"]["value"] == 0.5
    assert scores["per_channel"]["dna"]["normalized_mae"]["value"] == 0.5
    assert scores["per_channel"]["protein"] == {}

    constant = ReconstructionEvaluationInput(images * 0, images, None, metadata)
    with pytest.raises(RecoverableEvaluationStepError, match="All requested.*global.normalized_mae"):
        metrics.compute_reconstruction_metrics(constant, reduction="both")


@pytest.mark.parametrize("names,error", [
    (["DNA", "DNA"], ValueError),
    ([1, "1"], ValueError),
    ("PI", TypeError),
    (b"PI", TypeError),
    ({"DNA": 0, "protein": 1}, TypeError),
    ({"DNA", "protein"}, TypeError),
    ([["DNA"], ["protein"]], ValueError),
    (np.array([["DNA"], ["protein"]]), ValueError),
])
def test_invalid_channel_names_cannot_hide_per_channel_scores(names, error):
    images = np.zeros((1, 2, 2, 2))
    reconstructed = images.copy()
    reconstructed[:, 1] = 3
    pair = ReconstructionEvaluationInput(
        images, reconstructed, None, {"channel_names": names},
    )
    with pytest.raises(error, match="channel_names"):
        metrics.compute_reconstruction_metrics(pair, selected=["mse"], reduction="per_channel")


@pytest.mark.parametrize("metadata,expected", [
    (None, "channel_0"),
    ({"channel_names": ["PI"]}, "PI"),
    ({"channel_names": np.array(["PI"])}, "PI"),
])
def test_single_channel_name_is_kept_intact(metadata, expected):
    images = np.zeros((1, 2, 2))
    pair = ReconstructionEvaluationInput(images, images + 2, None, metadata)
    result = metrics.compute_reconstruction_metrics(pair, selected=["mse"], reduction="per_channel")
    assert result["metrics"]["per_channel"][expected]["mse"]["value"] == 4
