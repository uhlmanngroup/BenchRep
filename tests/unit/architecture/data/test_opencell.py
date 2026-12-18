"""Exercise the OpenCell index and projection loader without network access."""

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import tifffile
import torch
from pydantic import TypeAdapter, ValidationError

from benchrep.architecture.data import OpenCellDataset
from benchrep.architecture.data.builtins import opencell
from benchrep.assembly.builders.data_builder import build_dataset
from benchrep.assembly.schemas import OpenCellDatasetConfig, SupportedDatasetConfig


@pytest.fixture
def cache(tmp_path, monkeypatch):
    # Two crops from FID02, two distinct fields of the same gene, a multi-label
    # protein and one protein without a grade 3 localization.
    rows = [
        ("FID02", "B", "golgi", "2"),
        ("FID04", "C", "er;golgi", "1"),
        ("FID01", "A", "er", "1"),
        ("FID02", "B", "golgi", "1"),
        ("FID05", "D", "", "1"),
        ("FID03", "B", "golgi", "1"),
    ]
    data = [
        [fov, gene, "ENSG1", loc, f"OC-FOV_{gene}_ENSG1_CID1_{fov}_crop_{crop}_resized.png"]
        for fov, gene, loc, crop in rows
    ]
    path = tmp_path / "opencell.metadata.formatted.csv"
    columns = ["image_id", "gene_names", "ensembl_ids", "locations", "resized_image_name"]
    pd.DataFrame(data, columns=columns).to_csv(path, index=False)
    monkeypatch.setattr(opencell, "_INDEX_SHA256", sha256(path.read_bytes()).hexdigest())
    return tmp_path


def _projection(root, gene, fov):
    path = root / "images" / f"OC-FOV_{gene}_ENSG1_CID1_{fov}_proj.tif"
    path.parent.mkdir(exist_ok=True)
    image = np.zeros((2, 600, 600), dtype=np.uint16)
    image[:, 3, 8] = [1000, 55000]
    tifffile.imwrite(path, image, photometric="minisblack")
    return path


def test_one_sample_per_field_and_default_channels(cache):
    for gene, fov in [("B", "FID02"), ("A", "FID01"), ("B", "FID03")]:
        _projection(cache, gene, fov)
    ds = OpenCellDataset(cache, show_progress=False)
    assert len(ds) == 3
    assert ds.classes == ("er", "golgi")
    assert ds.sample_ids == ["FID01", "FID02", "FID03"]
    assert ds.labels == [0, 1, 1]
    assert ds.channels == ("DNA", "protein")
    assert ds[1]["metadata"] == {
        "gene": "B", "ensembl_id": "ENSG1", "localization": "golgi", "fov_id": "FID02"
    }
    assert ds[1]["x"].shape == (2, 600, 600)
    assert ds[1]["x"].dtype == torch.uint16
    assert ds[1]["x"][:, 3, 8].tolist() == [1000, 55000]


@pytest.mark.parametrize("channels,values", [(["protein", "DNA"], [55000, 1000]), (["protein"], [55000])])
def test_builder_selects_fields_before_download_and_keeps_label_ids(cache, monkeypatch, channels, values):
    def download(files, *, download, max_workers, show_progress):
        assert download and max_workers == 2 and not show_progress
        assert len(files) == 1
        field = files[0].path.stem.split("_")[-2]
        assert field in ("FID02", "FID03")
        assert files[0].url == (
            "https://czb-opencell.s3.amazonaws.com/microscopy/raw/B_ENSG1/"
            f"OC-FOV_B_ENSG1_CID1_{field}_proj.tif"
        )
        assert files[0].path == _projection(cache, "B", field)

    monkeypatch.setattr(opencell, "ensure_dataset_files", download)
    params = {
        "root": str(cache),
        "channels": channels,
        "filters": {"genes": {"exclude": ["A"]}, "localizations": {"include": ["golgi"]}},
        "subset": {"mode": "random", "max_samples": 1, "stratify_by": "gene"},
        "download": True, "max_workers": 2, "show_progress": False,
    }
    cfg = TypeAdapter(SupportedDatasetConfig).validate_python({"name": "opencell", "params": params})
    assert isinstance(cfg, OpenCellDatasetConfig)
    ds = build_dataset(dataset_config=cfg)
    assert isinstance(ds, OpenCellDataset)
    assert ds.classes == ("er", "golgi")
    assert ds[0]["label"] == 1
    assert ds[0]["sample_id"] == ds[0]["metadata"]["fov_id"]
    assert ds[0]["x"][:, 3, 8].tolist() == values


def test_bad_projection_or_index(cache):
    path = _projection(cache, "A", "FID01")
    ds = OpenCellDataset(cache, filters={"genes": {"include": ["A"]}})
    tifffile.imwrite(path, np.zeros((600, 600), dtype=np.uint16))
    with pytest.raises(ValueError, match="projection"):
        ds[0]
    (cache / opencell._INDEX).write_bytes(b"broken")
    with pytest.raises(OSError, match="Invalid cached"):
        OpenCellDataset(cache)


@pytest.mark.parametrize("field,value", [("locations", "er"), ("resized_image_name", "../file.png")])
def test_conflicting_or_invalid_fov_metadata(cache, field, value):
    path = cache / opencell._INDEX
    rows = pd.read_csv(path)
    rows.loc[0 if field == "locations" else 2, field] = value
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="OpenCell"):
        opencell._field_index(path)


@pytest.mark.parametrize(
    "params",
    [
        {"channels": []},
        {"channels": ["DNA", "DNA"]},
        {"channels": ["GFP"]},
        {"channels": "protein"},
        {"max_workers": 0},
        {"filters": {"gene": {"include": ["B"]}}},
        {"subset": {"mode": "random", "max_samples": 2, "stratify_by": "fov_id"}},
        {"subset": {"mode": "balanced", "max_samples": 1}},
    ],
)
def test_invalid_settings(cache, params):
    with pytest.raises(ValidationError):
        OpenCellDatasetConfig(params={"root": str(cache), **params})
    with pytest.raises(ValueError):
        OpenCellDataset(cache, **params)
