"""Reject incompatible objectives and invalid Composite references before training."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from benchrep.assembly.schemas import TrainingConfig


@pytest.fixture
def composite():
    path = Path(__file__).resolve().parents[2] / "fixtures/configs/training_mnist_composite_multitask.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("model,losses,message", [
    ({"name": "autoencoder"}, {}, "requires at least one loss"),
    ({"name": "autoencoder"}, {"regularization": "gaussian_kld"}, "regularization"),
    ({"name": "autoencoder"}, {"classification": "cross_entropy"}, "only by Composite"),
    ({"name": "autoencoder", "params": {"latent_dim": 2}}, {"reconstruction": "mse"}, "model.params"),
    ({"name": "vae"}, {"reconstruction": "mse"}, "latent_dim"),
    ({"name": "vae", "params": {"latent_dim": 2}}, {"reconstruction": "mse"}, "regularization"),
    ({"name": "vae", "params": {"latent_dim": 2}}, {"regularization": "gaussian_kld"}, "reconstruction"),
])
def test_canonical_objectives_must_match_the_family(model, losses, message):
    with pytest.raises(ValidationError, match=message):
        TrainingConfig.model_validate({
            "model": model, "encoder": {"name": "mlp"}, "decoder": {"name": "mlp"},
            "optimizer": {"name": "adam"}, "overrides": {"datamodule": {}},
            "losses": {role: [{"name": name}] for role, name in losses.items()},
        })


@pytest.mark.parametrize("section,key,value,message", [
    ("encode", "component", "missing_encoder", "undefined components.*missing_encoder"),
    ("encode", "outputs", "expects.x", "encode.outputs"),
    ("classify", "outputs", "produces.reconstruction", "only one.*reconstruction"),
    ("parameterize", "outputs", {"z_mu": "produces.z_mu"}, "no assembly step.*z_sample"),
])
def test_composite_requires_one_producer_per_declared_output(composite, section, key, value, message):
    composite["composite_model_assembly"][section][key] = value
    with pytest.raises(ValidationError, match=message):
        TrainingConfig.model_validate(composite)


@pytest.mark.parametrize("source", ["x", "batch.x", "expects.unknown", "produces.unknown"])
def test_bad_references_identify_both_assembly_and_loss_arguments(composite, source):
    composite["composite_model_assembly"]["encode"]["inputs"]["x"] = source
    composite["losses"]["reconstruction"][0]["composite_wiring"]["target"] = source
    with pytest.raises(ValidationError, match="invalid runtime source") as caught:
        TrainingConfig.model_validate(composite)
    message = caught.value.errors()[0]["msg"]
    assert "encode.x" in message and "losses.reconstruction[0].composite_wiring.target" in message
    assert source in message


@pytest.mark.parametrize("section,role", [
    ("expects", "continuous_condition_scalar"),
    ("batch_metadata", "group"),
])
def test_composite_reserves_metadata_container_name(composite, section, role):
    composite["composite_model_declarations"][section]["metadata"] = role
    with pytest.raises(ValidationError, match="metadata.*reserved"):
        TrainingConfig.model_validate(composite)


def test_composite_rejects_multiple_observation_indices(composite):
    composite["composite_model_declarations"]["batch_metadata"]["cell_id"] = "index"
    with pytest.raises(ValidationError, match="at most one.*index"):
        TrainingConfig.model_validate(composite)


@pytest.mark.parametrize("losses,message", [
    ({}, "at least one configured loss"),
    ({"reconstruction": [{"name": "mse"}]}, "composite_wiring"),
    ({"custom_objective": [{"name": "custom", "composite_wiring": {"x": "expects.x"}}]},
     "Custom objective losses do not accept"),
])
def test_composite_objectives_require_the_correct_wiring(composite, losses, message):
    composite["losses"] = losses
    with pytest.raises(ValidationError, match=message):
        TrainingConfig.model_validate(composite)
