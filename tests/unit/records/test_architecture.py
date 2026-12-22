"""Model graph inputs and export behavior without running a trainer or Graphviz."""

import sys
from unittest.mock import Mock

import pytest
import torch

from benchrep.assembly.resolvers.composite_model_resolver import (
    CompositeModelDeclarationsSpec,
    CompositeModelSpec,
)
from benchrep.records.architecture import (
    ModelGraphDependencyError,
    export_torchview_graph,
    infer_dummy_input_size,
    prepare_composite_torchview_input_data,
)


def _datamodule(batch):
    module = Mock()
    module.train_dataloader.return_value = [batch]
    return module


def test_canonical_graph_replaces_the_training_batch_size_with_one():
    module = _datamodule({"x": torch.zeros(5, 2, 8, 12)})
    assert infer_dummy_input_size(module) == (1, 2, 8, 12)
    module.setup.assert_called_once_with("fit")
    with pytest.raises(KeyError, match="does not contain key 'x'"):
        infer_dummy_input_size(_datamodule({"label": torch.ones(5)}))


@pytest.fixture
def spec():
    declarations = CompositeModelDeclarationsSpec(
        model_input_roles_by_name={"left": "sample_image", "right": "sample_image"},
        batch_metadata_roles_by_name={"sample_id": "index"},
        model_output_roles_by_name={"embedding": "embedding_vector"},
    )
    return CompositeModelSpec(declarations, {}, {})


def test_composite_graph_passes_one_aligned_sample_as_a_single_mapping(spec):
    batch = {
        "left": torch.arange(12).reshape(3, 1, 2, 2),
        "right": torch.arange(24).reshape(3, 2, 2, 2),
        "sample_id": ["a", "b", "c"],
    }
    inputs = prepare_composite_torchview_input_data(datamodule=_datamodule(batch), model_spec=spec)
    # Torchview unpacks the list into positional arguments to CompositeModel.forward.
    assert isinstance(inputs, list) and len(inputs) == 1
    assert set(inputs[0]) == {"left", "right"}
    for key in inputs[0]:
        torch.testing.assert_close(inputs[0][key], batch[key][:1])


def test_composite_graph_slices_nested_conditions_without_requiring_annotations(spec):
    spec.declarations.model_input_roles_by_name["position"] = "continuous_condition_vector"
    batch = {
        "left": torch.ones(2, 1, 2, 2),
        "right": torch.zeros(2, 1, 2, 2),
        "metadata": {"position": torch.tensor([[1.0, 2.0], [3.0, 4.0]])},
    }
    (inputs,) = prepare_composite_torchview_input_data(
        datamodule=_datamodule(batch), model_spec=spec,
    )
    assert set(inputs) == {"left", "right", "position"}
    torch.testing.assert_close(inputs["position"], torch.tensor([[1.0, 2.0]]))


@pytest.mark.parametrize("batch,error,match", [
    ((), TypeError, "mapping"),
    ({"left": torch.ones(2)}, KeyError, "right"),
    ({"left": torch.ones(2), "right": [1, 2]}, TypeError, "right.*Tensor"),
])
def test_composite_graph_rejects_invalid_batches(spec, batch, error, match):
    with pytest.raises(error, match=match):
        prepare_composite_torchview_input_data(datamodule=_datamodule(batch), model_spec=spec)


@pytest.fixture
def graph_options(tmp_path):
    return dict(model=torch.nn.Identity(), output_path=tmp_path / "graphs" / "model",
                expand_nested=True, depth=2)


def test_graph_requires_exactly_one_input_source(graph_options):
    with pytest.raises(ValueError, match="Exactly one"):
        export_torchview_graph(**graph_options)
    with pytest.raises(ValueError, match="Exactly one"):
        export_torchview_graph(**graph_options, input_size=(1, 2), input_data=torch.ones(1, 2))


@pytest.mark.parametrize("suffix,format_name", [("", "png"), (".svg", "svg")])
def test_graph_export_creates_directory_and_selects_format(monkeypatch, graph_options, suffix, format_name):
    torchview = Mock()
    monkeypatch.setitem(sys.modules, "torchview", torchview)
    base = graph_options["output_path"]
    graph_options["output_path"] = base.with_suffix(suffix)
    render = torchview.draw_graph.return_value.visual_graph.render
    expected = base.with_suffix("." + format_name)
    render.return_value = str(expected)

    path = export_torchview_graph(**graph_options, input_size=[1, 2])
    assert base.parent.is_dir() and path == expected.resolve()
    torchview.draw_graph.assert_called_once_with(
        graph_options["model"], expand_nested=True, depth=2, input_size=(1, 2)
    )
    render.assert_called_once_with(str(base.resolve()), format=format_name, cleanup=True)


def test_graph_reports_missing_extra(monkeypatch, graph_options):
    monkeypatch.setitem(sys.modules, "torchview", None)
    with pytest.raises(ModelGraphDependencyError, match="model_graph"):
        export_torchview_graph(**graph_options, input_size=(1, 2))


def test_graph_preserves_real_input_and_reports_root_cause(monkeypatch, graph_options):
    torchview = Mock()
    monkeypatch.setitem(sys.modules, "torchview", torchview)
    error = RuntimeError("tracing failed")
    error.__cause__ = ValueError("wrong input width")
    torchview.draw_graph.side_effect = error
    inputs = [{"image": torch.ones(1, 2)}]

    with pytest.raises(RuntimeError, match="ValueError: wrong input width") as caught:
        export_torchview_graph(**graph_options, input_data=inputs)
    assert caught.value.__cause__ is error
    assert torchview.draw_graph.call_args.kwargs["input_data"] is inputs
