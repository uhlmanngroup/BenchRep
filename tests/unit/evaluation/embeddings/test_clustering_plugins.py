"""Test clustering plugin discovery, validation and execution."""

from unittest.mock import Mock

import anndata as ad
import pytest

from benchrep.evaluation import utils
from benchrep.evaluation.embeddings import clustering


@pytest.fixture
def entry_points_stub(monkeypatch):
    """Control plugin discovery independently of installed packages."""

    discovery = Mock(return_value=[])
    monkeypatch.setattr(utils, "entry_points", discovery)
    return discovery


def test_missing_plugin_provides_installation_instructions(entry_points_stub):
    with pytest.raises(ImportError, match="`benchrep-leiden` plugin") as exc:
        utils.load_clustering_plugin("leiden")

    assert str(exc.value).splitlines()[-1] == (
        'python -m pip install "benchrep-leiden @ '
        'git+https://github.com/uhlmanngroup/benchrep-leiden.git@main"'
    )

    entry_points_stub.assert_called_once_with(
        group="benchrep.clustering",
        name="leiden",
    )


def test_unknown_plugin_does_not_suggest_an_install_command(entry_points_stub):
    with pytest.raises(ImportError, match="Clustering plugin 'other'") as exc:
        utils.load_clustering_plugin("other")

    assert "pip install" not in str(exc.value)


def test_duplicate_plugins_are_rejected(entry_points_stub):
    first = Mock(value="first.clustering:run_leiden")
    second = Mock(value="second.clustering:run_leiden")
    entry_points_stub.return_value = [first, second]

    with pytest.raises(RuntimeError, match="Multiple clustering plugins"):
        utils.load_clustering_plugin("leiden")

    first.load.assert_not_called()
    second.load.assert_not_called()


@pytest.mark.parametrize("error_type", [ImportError, AttributeError])
def test_plugin_loading_failure_preserves_cause(entry_points_stub, error_type):
    plugin = Mock(value="benchrep_leiden.clustering:run_leiden")
    error = error_type("Broken plugin")
    plugin.load.side_effect = error
    entry_points_stub.return_value = [plugin]

    with pytest.raises(ImportError, match="Could not load clustering plugin") as exc:
        utils.load_clustering_plugin("leiden")

    assert exc.value.__cause__ is error


def test_non_callable_plugin_is_rejected(entry_points_stub):
    plugin = Mock(value="benchrep_leiden.clustering:run_leiden")
    plugin.load.return_value = 42
    entry_points_stub.return_value = [plugin]

    with pytest.raises(TypeError, match="must expose a callable"):
        utils.load_clustering_plugin("leiden")


def test_leiden_wrapper_forwards_parameters_and_returns_result(entry_points_stub):
    data = ad.AnnData()
    result = ad.AnnData()
    runner = Mock(return_value=result)

    plugin = Mock(value="benchrep_leiden.clustering:run_leiden")
    plugin.load.return_value = runner
    entry_points_stub.return_value = [plugin]

    params = {
        "n_neighbors": 25,
        "n_pcs": 10,
        "use_rep": "X_custom",
        "metric": "cosine",
        "neighbors_kwargs": {"method": "gauss"},
        "resolution": 0.5,
        "key_added": "custom_leiden",
        "leiden_kwargs": {"n_iterations": 3},
        "neighbors_key": "custom_neighbors",
        "random_state": 42,
        "overwrite": True,
    }

    assert clustering.run_leiden(data, **params) is result

    entry_points_stub.assert_called_once_with(
        group="benchrep.clustering",
        name="leiden",
    )
    plugin.load.assert_called_once_with()
    runner.assert_called_once_with(data, **params)