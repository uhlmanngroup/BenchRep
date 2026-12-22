"""Keep observation identities, vectors and annotations aligned across batches."""

import numpy as np
import pandas as pd
import pytest
import torch

from benchrep.assembly.resolvers.prediction_config_resolver import (
    PredictionAnnDataExportSpec,
    PredictionAnnDataObservationSpec,
)
from benchrep.interfaces.contracts import CompositePredictionOutput
from benchrep.records.anndata_io import package_matrix_as_anndata, read_h5ad, write_h5ad
from benchrep.records.prediction_exports import _export_anndata, _select_reconstruction_indices


def test_anndata_roundtrip_preserves_order_and_protects_existing_file(tmp_path):
    path = tmp_path / "nested" / "data.h5ad"
    with pytest.raises(FileNotFoundError):
        read_h5ad(path)
    frame = pd.DataFrame({"well": ["B2", "A1"]}, index=[7, 3])
    data = package_matrix_as_anndata(
        np.eye(2), sample_ids=["b", "a"], labels=torch.tensor([9, 1]), metadata=frame,
    )
    write_h5ad(data, path)
    with pytest.raises(FileExistsError):
        write_h5ad(data[:1].copy(), path)
    restored = read_h5ad(path)
    assert list(restored.obs_names) == ["b", "a"]
    assert restored.obs.index.name == "sample_id"
    assert restored.obs["well"].tolist() == ["B2", "A1"]
    assert restored.obs["label"].tolist() == [9, 1]
    assert frame.index.tolist() == [7, 3] and "label" not in frame


def test_sample_id_label_column_preserves_supplied_row_ids(tmp_path):
    data = package_matrix_as_anndata(
        np.eye(2), sample_ids=["a", "b"], labels=[7, 7], label_key="sample_id",
    )
    path = tmp_path / "data.h5ad"
    write_h5ad(data, path)
    restored = read_h5ad(path)
    assert restored.obs.index.name is None
    assert list(restored.obs_names) == ["a", "b"]
    assert restored.obs["sample_id"].tolist() == [7, 7]


@pytest.mark.parametrize("fields,error,message", [
    ({"matrix": np.zeros(2)}, ValueError, "2D"),
    ({"sample_ids": ["one"]}, ValueError, "sample_ids length"),
    ({"sample_ids": [1, "1"]}, ValueError, "unique"),
    ({"labels": np.ones((2, 1))}, ValueError, "1D"),
    ({"labels": [1]}, ValueError, "labels length"),
    ({"metadata": {"gene": ["A"]}}, ValueError, "metadata length"),
    ({"metadata": ["A", "B"]}, TypeError, "metadata"),
])
def test_matrix_rejects_ambiguous_or_misaligned_rows(fields, error, message):
    with pytest.raises(error, match=message):
        package_matrix_as_anndata(**{"matrix": np.eye(2), **fields})


def _export(directory, predictions, observations=()):
    spec = PredictionAnnDataExportSpec(
        enabled=True, mode="custom", keys=("embedding", "projection"),
        output_structures_by_key={"embedding": "vector", "projection": "vector"},
        primary_key="embedding", observations=observations,
    )
    return _export_anndata(predictions=predictions, anndata_spec=spec,
                           tensor_keys=set(spec.keys), output_dir=directory)


def test_composite_sample_id_group_preserves_generated_row_ids(tmp_path):
    predictions = [
        CompositePredictionOutput(
            model_inputs={},
            model_outputs={"embedding": torch.eye(2), "projection": torch.ones(2, 1)},
            batch_metadata={"sample_id": ["patient_A", "patient_A"]},
        )
    ]
    observations = (PredictionAnnDataObservationSpec("sample_id", "batch_metadata"),)
    data = read_h5ad(_export(tmp_path, predictions, observations))
    assert data.obs.index.name is None
    assert list(data.obs_names) == ["sample_0", "sample_1"]
    assert data.obs["sample_id"].tolist() == ["patient_A", "patient_A"]


def test_composite_column_vectors_become_aligned_scalar_observations(tmp_path):
    predictions = []
    for ids in ([7, 3], [5]):
        rows = torch.tensor(ids, dtype=torch.float32)[:, None]
        predictions.append(CompositePredictionOutput(
            model_inputs={"target": rows},
            model_outputs={"embedding": rows + 10, "projection": rows + 20, "estimate": rows + 1},
            batch_metadata={"cell": [f"c{i}" for i in ids]},
        ))
    observations = (
        PredictionAnnDataObservationSpec("cell", "batch_metadata", use_as_index=True),
        PredictionAnnDataObservationSpec("target", "model_input"),
        PredictionAnnDataObservationSpec("estimate", "model_output"),
    )
    data = read_h5ad(_export(tmp_path, predictions, observations))
    assert data.obs.index.name == "cell" and list(data.obs_names) == ["c7", "c3", "c5"]
    np.testing.assert_array_equal(data.X[:, 0], [17, 13, 15])
    np.testing.assert_array_equal(data.obsm["projection"][:, 0], [27, 23, 25])
    assert data.obs["target"].tolist() == [7, 3, 5]
    assert data.obs["estimate"].tolist() == [8, 4, 6]


@pytest.mark.parametrize("changes,error,message", [
    ({"embedding": torch.tensor(1)}, ValueError, "batch dimension"),
    ({"embedding": torch.ones(1, 3)}, ValueError, "concatenate"),
    ({"projection": torch.ones(2, 1)}, ValueError, "per-batch sizes"),
    ({"label": "one"}, TypeError, "annotation"),
    ({"label": 3}, TypeError, "annotation"),
    ({"metadata": None}, TypeError, "metadata"),
    ({"metadata": {"plate": [1]}}, ValueError, "columns"),
])
def test_invalid_later_batch_does_not_replace_previous_export(tmp_path, changes, error, message):
    def batch(n):
        return {"embedding": torch.ones(n, 2), "projection": torch.ones(n, 1),
                "label": [1] * n, "metadata": {"well": ["A"] * n}}

    path = tmp_path / "anndata.h5ad"
    path.write_bytes(b"previous export")
    with pytest.raises(error, match=message):
        _export(tmp_path, [batch(2), {**batch(1), **changes}])
    assert path.read_bytes() == b"previous export"


@pytest.mark.parametrize("changes,error,message", [
    ({"seed": None}, ValueError, "seed"),
    ({"selection": "first"}, ValueError, "random"),
    ({"stratify_values": None}, ValueError, "stratify_values"),
    ({"stratify_values": ["one"]}, ValueError, "expected 3"),
    ({"stratify_values": [[1], [2], [3]]}, TypeError, "hashable"),
])
def test_stratification_rejects_invalid_selection(changes, error, message):
    args = dict(n_samples=3, n_examples=2, selection="random", seed=137,
                stratify_by="class", stratify_values=["a", "a", "b"])
    with pytest.raises(error, match=message):
        _select_reconstruction_indices(**{**args, **changes})


def test_stratification_fills_budget_after_rare_groups_run_out():
    args = dict(n_samples=6, n_examples=5, selection="random", seed=137,
                stratify_by="class", stratify_values=["a"] * 4 + ["b", "c"])
    selected = _select_reconstruction_indices(**args)
    indices = set(selected.indices.tolist())
    assert len(indices) == 5 and {4, 5} <= indices
    assert selected.n_represented_strata == 3 and selected.n_omitted_strata == 0
    torch.testing.assert_close(selected.indices, _select_reconstruction_indices(**args).indices)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_anndata_export_preserves_prediction_values_and_precision(tmp_path, dtype):
    embedding = torch.tensor([[1.5, -2.], [4., 0.25]], dtype=dtype)
    spec = PredictionAnnDataExportSpec(
        enabled=True, mode="custom", keys=("embedding", "projection", "score"),
        output_structures_by_key={}, primary_key="embedding", observations=(),
    )
    batch = {"embedding": embedding, "projection": -embedding, "score": embedding[:, 0]}
    path = _export_anndata(
        predictions=[batch], anndata_spec=spec, tensor_keys=set(spec.keys), output_dir=tmp_path,
    )
    data = read_h5ad(path)
    expected = embedding.float().numpy() if dtype == torch.bfloat16 else embedding.numpy()
    np.testing.assert_array_equal(data.X, expected, strict=True)
    np.testing.assert_array_equal(data.obsm["projection"], -expected, strict=True)
    np.testing.assert_array_equal(data.obs["score"].to_numpy(), expected[:, 0], strict=True)
