"""Prediction must detect bad checkpoints and misaligned samples before export."""

from types import SimpleNamespace

import pytest
import torch

from benchrep.assembly.resolvers.composite_model_resolver import (
    CompositeModelDeclarationsSpec,
    CompositeModelSpec,
)
from benchrep.interfaces.contracts import CompositePredictionOutput
from benchrep.interfaces.model_families import COMPOSITE_FAMILY
from benchrep.runtime.predict_run_validation import (
    infer_prediction_observation_count,
    prepare_predict_source_inputs,
    validate_prediction_outputs,
)


@pytest.mark.parametrize("content,error,message", [
    ([], TypeError, "checkpoint must be a mapping"),
    ({}, KeyError, "state_dict"),
    ({"state_dict": []}, TypeError, "state_dict.*mapping"),
])
def test_invalid_checkpoint_structure(tmp_path, content, error, message):
    path = tmp_path / "model.ckpt"
    torch.save(content, path)
    with pytest.raises(error, match=message):
        prepare_predict_source_inputs(SimpleNamespace(checkpoint_path=path))


def test_unreadable_checkpoint_names_the_file_and_retains_the_cause(tmp_path):
    path = tmp_path / "truncated.ckpt"
    path.write_bytes(b"")
    with pytest.raises(RuntimeError, match="truncated.ckpt") as caught:
        prepare_predict_source_inputs(SimpleNamespace(checkpoint_path=path))
    assert caught.value.__cause__ is not None


@pytest.fixture
def run_spec():
    declarations = CompositeModelDeclarationsSpec(
        model_input_roles_by_name={"image": "sample_image"},
        model_output_roles_by_name={"z": "embedding_vector"},
        batch_metadata_roles_by_name={"id": "index"},
    )
    return SimpleNamespace(model_family=COMPOSITE_FAMILY,
                           composite_model_spec=CompositeModelSpec(declarations, {}, {}))


def _batch(n, **changes):
    fields = dict(model_inputs={"image": torch.zeros(n, 2, 4, 4)},
                  model_outputs={"z": torch.ones(n, 3)}, batch_metadata={"id": torch.arange(n)})
    return CompositePredictionOutput(**{**fields, **changes})


def test_count_includes_short_final_batch(run_spec):
    batches = [_batch(3), _batch(1, batch_metadata={"id": [3]})]
    validate_prediction_outputs(predictions=batches, run_spec=run_spec)
    assert infer_prediction_observation_count(predictions=batches, run_spec=run_spec) == 4
    assert infer_prediction_observation_count(predictions=[], run_spec=run_spec) is None
    with pytest.raises(ValueError, match="no batches"):
        validate_prediction_outputs(predictions=[], run_spec=run_spec)


def test_composite_accepts_one_metadata_value_per_observation(run_spec):
    run_spec.composite_model_spec.declarations.batch_metadata_roles_by_name["plate"] = "group"
    batch = _batch(2, batch_metadata={"id": ["a", "b"], "plate": torch.tensor([[1], [2]])})
    validate_prediction_outputs(predictions=[batch], run_spec=run_spec)


@pytest.mark.parametrize("shape", [(2, 0), (2, 2), (2, 1, 1)])
def test_composite_rejects_nonscalar_annotations_before_export(run_spec, shape):
    run_spec.composite_model_spec.declarations.batch_metadata_roles_by_name["plate"] = "group"
    batch = _batch(2, batch_metadata={"id": ["a", "b"], "plate": torch.ones(shape)})
    with pytest.raises(ValueError, match="plate.*shape.*scalar"):
        validate_prediction_outputs(predictions=[batch], run_spec=run_spec)


@pytest.mark.parametrize("changes,error,message", [
    ({"model_inputs": []}, TypeError, "mapping"),
    ({"model_outputs": {"wrong": torch.ones(1, 3)}}, ValueError, "missing=.*z.*unexpected=.*wrong"),
    ({"model_inputs": {"image": torch.ones(1, 4, 4)}}, ValueError, "channels"),
    ({"model_outputs": {"z": [0]}}, TypeError, "Tensor"),
    ({"model_outputs": {"z": torch.ones(1)}}, ValueError, "features"),
    ({"model_outputs": {"z": torch.ones(2, 3)}}, ValueError, "observations"),
    ({"batch_metadata": {"id": torch.tensor(5)}}, ValueError, "batch dimension"),
    ({"batch_metadata": {"id": [1, 2]}}, ValueError, "observations"),
    ({"batch_metadata": {"id": "cell"}}, TypeError, "Tensor or list"),
])
def test_composite_rejects_invalid_second_batch(run_spec, changes, error, message):
    with pytest.raises(error, match=f"batch 1.*{message}"):
        validate_prediction_outputs(predictions=[_batch(2), _batch(1, **changes)], run_spec=run_spec)
