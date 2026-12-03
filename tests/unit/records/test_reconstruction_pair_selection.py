"""Explicit pair resolution and tensor/observation alignment across batches."""

from dataclasses import asdict

import pytest
import torch

from benchrep.assembly.resolvers.prediction_config_resolver import (
    _resolve_prediction_reconstruction_pairs,
    PredictionReconstructionsExportSpec,
    PredictionReconstructionObservationSpec,
)
from benchrep.assembly.schemas import (
    TrainingConfig, CompositeModelDeclarationsConfig, PredictionReconstructionsExportConfig,
)
from benchrep.interfaces.contracts import CompositePredictionOutput
from benchrep.interfaces.model_families import AUTOENCODER_FAMILY, VAE_FAMILY, COMPOSITE_FAMILY
from benchrep.records.prediction_exports import _export_reconstruction_pair


def _selection(input_name, output_name):
    return PredictionReconstructionsExportConfig(
        enabled=True, mode="custom",
        pairs={"selected": {"input": input_name, "reconstruction": output_name}},
    )


def _training_config():
    # Only declarations are consumed by pair resolution; no model is constructed.
    return TrainingConfig.model_construct(
        composite_model_declarations=CompositeModelDeclarationsConfig(
            expects={"dapi": "sample_image", "membrane": "sample_image",
                     "label": "categorical_prediction_target_scalar"},
            produces={"dapi_recon": "reconstruction_image", "membrane_recon": "reconstruction_image",
                      "embedding": "embedding_vector"},
        ),
    )


@pytest.mark.parametrize("family", [AUTOENCODER_FAMILY, VAE_FAMILY])
def test_canonical_explicit_pair_accepts_only_canonical_fields(family):
    pairs = _resolve_prediction_reconstruction_pairs(
        reconstruction_config=_selection("input", "reconstruction"),
        model_family=family, training_config=None,
    )
    assert [asdict(pair) for pair in pairs] == [
        {"id": "selected", "input": "input", "reconstruction": "reconstruction"}]
    for input_name, output_name in [("wrong", "reconstruction"), ("input", "wrong")]:
        with pytest.raises(ValueError, match="Invalid pair IDs.*selected"):
            _resolve_prediction_reconstruction_pairs(
                reconstruction_config=_selection(input_name, output_name),
                model_family=family, training_config=None,
            )


@pytest.mark.parametrize("input_name,output_name,message", [
    ("unknown", "dapi_recon", "not declared"),
    ("label", "dapi_recon", "image-valued model input"),
    ("dapi", "unknown", "not declared"),
    ("dapi", "embedding", "reconstruction_image"),
])
def test_composite_explicit_pair_rejects_invalid_names_and_roles(input_name, output_name, message):
    with pytest.raises(ValueError, match=message):
        _resolve_prediction_reconstruction_pairs(
            reconstruction_config=_selection(input_name, output_name),
            model_family=COMPOSITE_FAMILY, training_config=_training_config(),
        )


@pytest.mark.parametrize("selection", ["first", "random"])
def test_explicit_pair_exports_selected_tensors_and_matching_observations(tmp_path, selection):
    config = _selection("membrane", "dapi_recon")
    before = config.model_dump()
    pairs = _resolve_prediction_reconstruction_pairs(
        reconstruction_config=config, model_family=COMPOSITE_FAMILY,
        training_config=_training_config(),
    )
    assert config.model_dump() == before
    spec = PredictionReconstructionsExportSpec(
        enabled=True, mode="custom", pairs=pairs,
        observations=(PredictionReconstructionObservationSpec("sample_id", "batch_metadata"),),
        n_examples=3, selection=selection, stratify_by=None, seed=137,
        include_input=True, include_reconstruction=True,
    )
    rows = torch.arange(5, dtype=torch.float32).reshape(5, 1, 1, 1)
    predictions = [
        CompositePredictionOutput(
            model_inputs={"dapi": rows[part] + 10, "membrane": rows[part] + 20},
            model_outputs={"dapi_recon": rows[part] + 30, "membrane_recon": rows[part] + 40},
            batch_metadata={"sample_id": [f"cell_{i}" for i in range(5)[part]]},
        ) for part in [slice(0, 2), slice(2, 5)]
    ]
    paths = _export_reconstruction_pair(
        predictions=predictions, reconstruction_spec=spec, pair=pairs[0],
        tensor_keys={"membrane", "dapi_recon"}, output_dir=tmp_path,
    )
    obs = torch.load(paths.obs_path, weights_only=False)
    indices = obs["source_index"]
    assert len(set(indices)) == paths.n_examples_exported == 3
    if selection == "first":
        assert indices == [0, 1, 2]
    torch.testing.assert_close(torch.load(paths.input_path, weights_only=True), rows[indices] + 20)
    torch.testing.assert_close(torch.load(paths.reconstruction_path, weights_only=True), rows[indices] + 30)
    assert obs["sample_id"] == [f"cell_{i}" for i in indices]
    metadata = torch.load(paths.metadata_path, weights_only=False)
    assert metadata["pair"] == {"id": "selected", "input": "membrane", "reconstruction": "dapi_recon"}
    assert metadata["n_samples_total"] == 5
