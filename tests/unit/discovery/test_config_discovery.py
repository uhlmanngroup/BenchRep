"""Inspect authored field semantics without validating or instantiating configs."""

from io import StringIO
import re

import pytest
from pydantic import BaseModel, ConfigDict, Field

from benchrep.assembly.schemas import TrainingDataModuleConfig, TrainingEncoderConfig, TrainingLossTermConfig
from benchrep.discovery.config import inspect_config, config_customization, config_registries


def expensive_default():
    raise AssertionError("Inspection must describe a default factory without calling it")


class ExampleConfig(BaseModel):
    """An illustrative schema with distinct omission and null behavior."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "extra_field_behavior": "Unrecognized configuration keys are rejected."})
    count: int = Field(gt=0, description="Number of samples to retain.")
    optional_count: int | None = Field(default=None, json_schema_extra={
        "omit_behavior": "Inherit the available count.",
        "null_behavior": "Explicitly disable the count limit.",
        "notes": ["Applies after sample selection.", "Does not reorder samples."],
    })
    labels: list[str] = Field(default_factory=expensive_default, min_length=1,
                              json_schema_extra={"notes": "Labels retain their supplied order."})


def test_config_inspection_preserves_required_defaults_constraints_and_presence(capsys):
    output = StringIO()
    inspect_config(ExampleConfig, file=output)
    text = output.getvalue()
    # Check semantic content, not whitespace, line wrapping, or a full snapshot.
    for expected in ["count", "required: yes", "required: no", "default: None",
                     "expensive_default()", "> 0", "minimum length 1",
                     "Number of samples to retain.", "Inherit the available count.",
                     "Explicitly disable the count limit.", "Applies after sample selection.",
                     "Does not reorder samples.", "Labels retain their supplied order.",
                     "Unrecognized configuration keys are rejected."]:
        assert expected in text
    assert re.search(r"\bcount\s*\n\s*type: int\s*\n\s*required: yes", text)
    assert re.search(r"\boptional_count\s*\n\s*type: int \| None\s*\n\s*required: no", text)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("value", [ExampleConfig.model_construct(labels=[]), dict, 42])
def test_config_inspection_requires_a_schema_class(value):
    with pytest.raises(TypeError, match="Pydantic BaseModel class"):
        inspect_config(value, file=StringIO())


def test_custom_schema_subclasses_inherit_discovery_routes_but_namesakes_do_not():
    class CustomEncoderConfig(TrainingEncoderConfig):
        pass

    namesake = type("TrainingEncoderConfig", (BaseModel,), {"__module__": __name__})
    assert config_registries(CustomEncoderConfig) == ("encoder",)
    assert config_customization(CustomEncoderConfig) == config_customization(TrainingEncoderConfig)
    assert config_registries(namesake) == ()
    assert config_customization(namesake) == []


@pytest.mark.parametrize("schema,registries", [
    (TrainingEncoderConfig, {"encoder"}),
    (TrainingLossTermConfig, {"reconstruction_loss", "regularization_loss", "contrastive_loss",
                             "classification_loss", "regression_loss", "custom_objective_loss"}),
    (TrainingDataModuleConfig, {None}),
])
def test_customization_guidance_distinguishes_registration_from_runtime_overrides(schema, registries):
    entries = config_customization(schema)
    assert {entry["registry"] for entry in entries} == registries
    is_datamodule = schema is TrainingDataModuleConfig
    assert all(entry["custom_registration"] is not is_datamodule for entry in entries)
    assert all(entry["runtime_instance_override"] is is_datamodule for entry in entries)
    output = StringIO()
    inspect_config(schema, file=output)
    text = output.getvalue()
    if is_datamodule:
        assert "TrainingOverrides(datamodule=...)" in text
        assert "PredictionOverrides(datamodule=...)" in text
    else:
        for name in registries:
            assert f"inspect_registry('{name}')" in text
