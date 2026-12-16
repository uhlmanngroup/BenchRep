"""Exercise BBBC051 with small, offline replicas of its nested ZIPs."""

from hashlib import sha256
from io import BytesIO
from statistics import pstdev
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
import tifffile
import torch
from pydantic import TypeAdapter, ValidationError

from benchrep.architecture.data import BBBC051Dataset
from benchrep.architecture.data.builtins import bbbc051
from benchrep.assembly.builders.data_builder import build_dataset
from benchrep.assembly.schemas import BBBC051DatasetConfig, SupportedDatasetConfig

# The median intensity (3) differs from the middle plane's intensity (4).
_CENTER_VALUES = [0, 1, 2, 4, 3, 5, 21]


def _stack(context):
    stack = np.zeros((7, 32, 32), dtype=np.uint8)
    stack[:, 16, 16] = _CENTER_VALUES
    if context:
        stack[:, 0, 0] = 80  # Neighboring nucleus
    stream = BytesIO()
    tifffile.imwrite(stream, stack, photometric="minisblack")
    return stream.getvalue()


@pytest.fixture
def kidney(tmp_path, monkeypatch):
    folders = {
        "F33": ["S1S2", "TAL", "DCT", "CD", "CD45.0", "Nestin", "CD31_glom", "CD31_inter"],
        "F44": ["S2S3", "CNT", "CD45.1", "CD31glom", "CD31int"],
        "F59": ["CD_CNT", "CD45.2"],
    }
    full, masked = _stack(True), _stack(False)
    archive = tmp_path / "Images.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as outer:
        outer.writestr("__MACOSX/F33/._CD.zip", b"ignored")
        for tissue, labels in folders.items():
            for i, label in enumerate(labels):
                name = f"object_{i}_22__31__9_1.tif"
                group = BytesIO()
                with ZipFile(group, "w", ZIP_DEFLATED) as inner:
                    inner.writestr(f"{label}/All_3D/{name}", full)
                    inner.writestr(f"{label}/Mask_3D/{name}", masked)
                    # A 2D projection alone cannot supply the missing masked stack.
                    inner.writestr(f"{label}/All_3D/unpaired.tif", full)
                    inner.writestr(f"{label}/Mask_2D_Maximum/unpaired.tif", b"ignored")
                outer.writestr(f"{tissue}/{label}.zip", group.getvalue())
    monkeypatch.setattr(bbbc051, "_SHA256", sha256(archive.read_bytes()).hexdigest())
    return tmp_path


def test_both_views_have_the_same_paired_nuclei_and_eight_classes(kidney):
    full = BBBC051Dataset(kidney, show_progress=False)
    masked = BBBC051Dataset(kidney, context=False, show_progress=False)
    expected = [
        {"S1S2", "S2S3"},
        {"TAL"},
        {"DCT"},
        {"CD", "CNT", "CD_CNT"},
        {"CD45.0", "CD45.1", "CD45.2"},
        {"Nestin"},
        {"CD31_glom", "CD31glom"},
        {"CD31_inter", "CD31int"},
    ]
    assert len(full) == len(masked) == 15
    ids = set()
    for a, b in zip(full, masked, strict=True):
        assert a["sample_id"] == b["sample_id"]
        ids.add(a["sample_id"])
        assert a["label"] == b["label"]
        assert a["metadata"] == b["metadata"]
        assert a["metadata"]["fine_label"] in expected[a["label"]]
        assert a["metadata"]["cell_type"] == full.classes[a["label"]]
        assert a["x"][0, 0, 0] == 80
        assert b["x"][0, 0, 0] == 0
        assert a["x"][0, 16, 16] == b["x"][0, 16, 16] == 21
    assert len(ids) == 15


@pytest.mark.parametrize(
    "projection, value, dtype",
    [
        ("max", 21, torch.uint8),
        ("mean", 36 / 7, torch.float32),
        ("median", 3, torch.uint8),
        ("std", pstdev(_CENTER_VALUES), torch.float32),
        ("middle", 4, torch.uint8),
        (0, 0, torch.uint8),
        (6, 21, torch.uint8),
    ],
)
def test_builder_extracts_only_the_requested_crop(kidney, projection, value, dtype):
    params = {
        "root": str(kidney),
        "context": False,
        "projection": projection,
        "filters": {"tissues": {"include": ["F59"]}, "cell_types": {"include": ["Leuk"]}},
        "show_progress": False,
    }
    config = TypeAdapter(SupportedDatasetConfig).validate_python(
        {"name": "bbbc051", "params": params}
    )
    assert isinstance(config, BBBC051DatasetConfig)
    dataset = build_dataset(dataset_config=config)
    assert isinstance(dataset, BBBC051Dataset)
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["label"] == 4
    assert sample["metadata"] == {"tissue": "F59", "cell_type": "Leuk", "fine_label": "CD45.2"}
    assert sample["sample_id"] == "F59_object_1_22__31__9_1"
    assert sample["x"].shape == (1, 32, 32)
    assert sample["x"].dtype == dtype
    assert sample["x"][0, 16, 16].item() == pytest.approx(value)
    assert list(kidney.rglob("*.tif")) == [kidney / "Mask_3D/F59/object_1_22__31__9_1.tif"]


def test_tissue_holdout_precedes_reproducible_stratification(kidney):
    filters = {"tissues": {"exclude": ["F33"]}}
    subset = {"mode": "random", "max_samples": 5, "stratify_by": "cell_type"}
    full = BBBC051Dataset(kidney, filters=filters, subset=subset, show_progress=False)
    masked = BBBC051Dataset(
        kidney, context=False, filters=filters, subset={**subset, "seed": 137}, show_progress=False
    )
    assert len(full) == 5
    assert set(full.labels) == {0, 3, 4, 6, 7}
    assert "F33" not in set(full.metadata["tissue"])
    assert [x["sample_id"] for x in full] == [x["sample_id"] for x in masked]


def test_changing_projection_reuses_index_and_stacks(kidney, monkeypatch):
    subset = {"mode": "random", "max_samples": 3, "stratify_by": "tissue"}
    first = BBBC051Dataset(kidney, subset=subset, show_progress=False)
    assert set(first.metadata["tissue"]) == {"F33", "F44", "F59"}

    def unexpected_read(*args, **kwargs):
        pytest.fail("Already indexed and extracted")

    monkeypatch.setattr(ZipFile, "read", unexpected_read)
    second = BBBC051Dataset(kidney, projection=1, subset=subset, show_progress=False)
    assert second.paths == first.paths
    assert second[0]["x"][0, 16, 16] == 1


@pytest.mark.parametrize("projection", [-1, 7, True, 1.0, "3", "sum"])
def test_invalid_projection_rejected_before_download(tmp_path, projection):
    with pytest.raises(ValidationError, match="projection"):
        BBBC051DatasetConfig(params={"root": str(tmp_path), "projection": projection})
    with pytest.raises(ValueError, match="projection"):
        BBBC051Dataset(tmp_path, projection=projection)


def test_fine_labels_are_metadata_only(kidney):
    filters = {"fine_labels": {"include": ["CD"]}}
    with pytest.raises(ValidationError, match="fine_labels"):
        BBBC051DatasetConfig(params={"root": str(kidney), "filters": filters})
    with pytest.raises(ValueError, match="stratify_by"):
        BBBC051Dataset(
            kidney, subset={"mode": "random", "max_samples": 1, "stratify_by": "fine_label"}
        )
