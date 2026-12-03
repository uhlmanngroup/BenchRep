"""Discovery must describe implementations without constructing or executing them."""

from io import StringIO

import pytest
from torch import nn

from benchrep.architecture.composite_model_component_contracts import (
    ArchitectureComponent, ComponentMappingResult, ComponentPort, ComponentTensorResult,
)
from benchrep.architecture.losses.composite_model_contracts import LossComponent, LossTensorPort
from benchrep.assembly.registries.core import Registry
from benchrep.discovery import registry as discovery
from benchrep.evaluation.metrics import EvaluationMetric


class DescribedModule(nn.Module):
    """A component whose construction must remain separate from discovery."""

    def __init__(self, *, width: int = 7):
        raise AssertionError("Discovery must not instantiate a component")

    def forward(self, x):
        raise AssertionError("Discovery must not execute forward")


def described_function(values, *, scale: float = 2.0):
    """A callable whose execution must remain separate from discovery."""
    raise AssertionError("Discovery must not execute a callable")


@pytest.fixture(params=["tensor", "mapping", "loss", "canonical_loss", "metric", "callable"])
def component(request, monkeypatch):
    kind = request.param
    if kind in {"tensor", "mapping"}:
        entry = ArchitectureComponent(
            DescribedModule,
            runtime_inputs=(ComponentPort("x", ("vector",)),),
            runtime_result=(ComponentTensorResult(("vector",)) if kind == "tensor"
                            else ComponentMappingResult((ComponentPort("scores", ("vector",)),))),
        )
        contract = {
            "inputs": [{"name": "x", "structures": ("vector",)}],
            "result_kind": kind,
            "outputs": [{"name": "Result" if kind == "tensor" else "scores",
                         "structures": ("vector",)}],
        }
    elif kind in {"loss", "canonical_loss"}:
        entry = LossComponent(DescribedModule, runtime_inputs=(
            (LossTensorPort("x", ("embedding_vector",)),) if kind == "loss" else None))
        contract = {"input_policy": "declared" if kind == "loss" else "not declared",
                    "inputs": ([{"name": "x", "roles": ("embedding_vector",)}]
                               if kind == "loss" else None),
                    "result_kind": "scalar tensor"}
    elif kind == "metric":
        entry = EvaluationMetric(described_function, "vector_mapping", "embedding_dimension")
        contract = None
    else:
        entry, contract = described_function, None
    registry = Registry("discovery fixture", entry_type=None if kind == "callable" else type(entry))
    registry.register("example", entry, "alternate")
    monkeypatch.setitem(discovery._COMPONENT_REGISTRIES, "test_components",
                        discovery.ComponentRegistryInfo(
                            symbol="TEST_COMPONENTS", registry=registry,
                            config_locations=("TrainingConfig.example",),
                            contract="Fixture runtime contract.",
                        ))
    return kind, registry, contract


def test_aliases_and_runtime_contracts_describe_the_underlying_implementation(component):
    kind, registry, expected_contract = component
    data = discovery.registry_documentation(" TEST-COMPONENTS ", " ALTERNATE ")
    selected = data["selected_component"]
    assert selected["name"] == "example" and selected["aliases"] == ("alternate",)
    target = described_function if kind in {"metric", "callable"} else DescribedModule
    assert selected["target"] == f"{target.__module__}.{target.__qualname__}"
    assert ("scale" if target is described_function else "width") in selected["signature"]
    assert selected["description"] == target.__doc__
    if expected_contract is not None:
        assert selected["runtime_contract"] == expected_contract
    elif kind == "metric":
        assert selected["result_kind"] == "vector_mapping"
        assert selected["vector_axis"] == "embedding_dimension"
    assert data["custom_registration"] is registry.custom_registration_supported
    assert data["config_locations"] == ("TrainingConfig.example",)
    assert discovery.list_registered_components("test_components") == ("example",)
    assert discovery.list_registered_components("test_components", include_aliases=True) == {
        "example": ("alternate",)}
    summary = discovery.registry_documentation("test_components", include_component_details=True)
    assert summary["selected_component"] is None
    assert summary["components"][0]["target"] == selected["target"]
    # Consumers may edit their copy without changing future discovery results.
    selected["name"] = "changed"
    assert discovery.registry_documentation("test_components", "alternate")["selected_component"]["name"] == "example"


def test_console_inspection_exposes_usable_component_information(component, capsys):
    kind, _, _ = component
    output = StringIO()
    discovery.inspect_registry("test_components", "alternate", file=output)
    text = output.getvalue()
    for expected in ["example", "alternate", "TrainingConfig.example", "Fixture runtime contract."]:
        assert expected in text
    if kind in {"tensor", "mapping"}:
        assert "vector" in text and "x" in text
        if kind == "mapping":
            assert "scores" in text
    elif kind in {"loss", "canonical_loss"}:
        assert "scalar tensor" in text
        assert ("embedding_vector" if kind == "loss" else "not declared") in text
    elif kind == "metric":
        assert "vector_mapping" in text and "embedding_dimension" in text
    assert ("scale" if kind in {"metric", "callable"} else "width") in text
    listing = StringIO()
    discovery.inspect_registry("test_components", file=listing)
    assert "example" in listing.getvalue() and "alternate" in listing.getvalue()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("registry,component,error,message", [
    (None, "cnn", ValueError, "without a registry"),
    ("missing_registry", None, ValueError, "Unknown registry.*missing_registry"),
    (42, None, TypeError, "registry must be a string"),
    ("encoder", "missing_encoder", KeyError, "missing_encoder"),
])
def test_invalid_discovery_requests_fail_clearly(registry, component, error, message):
    with pytest.raises(error, match=message):
        discovery.inspect_registry(registry, component, file=StringIO())
