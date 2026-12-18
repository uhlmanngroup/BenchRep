from types import SimpleNamespace
from unittest.mock import Mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from benchrep.evaluation.reconstructions.data import ReconstructionEvaluationInput
from benchrep.records import evaluation_exports as exports


def test_export_uses_custom_basis_and_skips_unavailable_colors_and_reductions(tmp_path):
    data = ad.AnnData(np.ones((3, 2)))
    data.obsm["custom"] = np.array([[0, 1], [1, 2], [2, 1]])
    data.obs["intensity"] = [0.1, 0.5, 1.25]
    step = SimpleNamespace(
        plots_enabled=True,
        plot_params={
            "dpi": 72,
            "formats": ["PNG", "png"],
            "color_by": [{"key": "absent"}, {"key": "intensity"}],
        },
        pca_enabled=True, pca_params={},
        umap_enabled=True, umap_params={"key_added": "custom"},
        tsne_enabled=True, tsne_params={},
    )
    paths = exports.export_reduction_plots(output_dir=tmp_path, adata=data, step_spec=step)

    assert set(paths) == {"custom:uncolored", "custom:colored_by:intensity"}
    for files in paths.values():
        assert len(files) == 1
        assert files[0].read_bytes().startswith(b"\x89PNG")
    with pytest.raises(FileExistsError, match="already exists"):
        exports.export_reduction_plots(output_dir=tmp_path, adata=data, step_spec=step)


@pytest.mark.parametrize("clustering", [None, {1: {}, "stale": {}, "invalid": None}])
def test_cluster_diagnostics_skip_stale_or_malformed_metadata(tmp_path, clustering):
    data = ad.AnnData(np.ones((2, 2)))
    data.uns["benchrep"] = {"clustering": clustering}
    step = SimpleNamespace(plots_enabled=True, plot_params={})
    assert exports.export_cluster_size_plots(output_dir=tmp_path, adata=data, step_spec=step) == {}


def test_grid_keeps_images_and_fallback_ids_aligned_after_stratification(tmp_path, monkeypatch):
    images = np.arange(24, dtype=float).reshape(3, 2, 2, 2)
    obs = pd.DataFrame(
        {"group": ["a", "b", "c"], "sample_id": [None, "x", np.nan],
         "source_index": [14, 12, None]},
        index=[23, 14, 56], dtype=object,
    )
    batch = ReconstructionEvaluationInput(images, images + 1, obs)
    step = SimpleNamespace(
        plots_enabled=True,
        plot_params={"reconstruction_grid": {"stratify_by": "group", "include_error_maps": False}},
    )
    render = Mock()
    monkeypatch.setattr(exports, "plot_reconstruction_grid_page", render)
    with pytest.warns(UserWarning, match="only channel 0"):
        paths = exports.export_reconstruction_grids(
            output_dir=tmp_path, reconstruction_input=batch, step_spec=step,
        )

    render.assert_called_once()
    page = render.call_args.kwargs
    assert paths == {"channel_0000": [page["output_path"]]}
    assert page["error_maps"] == {}
    labels = ["group=a | source_index=14", "group=b | sample_id=x", "group=c | index=2"]
    assert sorted(page["row_labels"]) == labels
    order = [labels.index(label) for label in page["row_labels"]]
    np.testing.assert_array_equal(page["inputs"], images[order, 0])
    np.testing.assert_array_equal(page["reconstructions"], images[order, 0] + 1)


@pytest.mark.parametrize(
    "namespace, outputs, key",
    [
        ([], None, "benchrep"),
        ({"metrics": []}, None, "metrics"),
        ({"metrics": None}, {"reconstruction_metrics": []}, "reconstruction_metrics"),
    ],
)
def test_invalid_metrics_namespaces_never_create_json(tmp_path, namespace, outputs, key):
    data = ad.AnnData(np.ones((2, 2)))
    data.uns["benchrep"] = namespace
    with pytest.raises(TypeError, match=key):
        exports.save_evaluation_metrics_json(
            output_dir=tmp_path, adata=data, reconstruction_outputs=outputs,
        )
    assert not (tmp_path / "metrics.json").exists()
