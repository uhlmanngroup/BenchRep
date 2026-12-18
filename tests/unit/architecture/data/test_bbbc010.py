"""Exercise BBBC010 through the public dataset and config builder, entirely offline."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
import tifffile
import torch
from PIL import Image
from pydantic import TypeAdapter, ValidationError
from torch.utils.data import DataLoader

from benchrep.architecture.data import BBBC010Dataset
from benchrep.architecture.data.builtins import bbbc010
from benchrep.assembly.builders.data_builder import build_dataset
from benchrep.assembly.schemas import BBBC010DatasetConfig, SupportedDatasetConfig

_IMAGES = "BBBC010_v2_images.zip"
_MASKS = "BBBC010_v1_foreground_eachworm.zip"
_SHAPE = (520, 696)


def _tiff(array):
    stream = BytesIO()
    tifffile.imwrite(stream, array)
    return stream.getvalue()


def _png(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


def _digest(path, monkeypatch):
    monkeypatch.setitem(bbbc010._SHA256, path.name, sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def cache(tmp_path, monkeypatch):
    # Deliberately interleave wells, channels and mask IDs across the column boundary.
    with ZipFile(tmp_path / _IMAGES, "w") as images, ZipFile(tmp_path / _MASKS, "w") as masks:
        images.writestr("__MACOSX/._plate_A12_w1_ignored.tif", b"ignored")
        masks.writestr("BBBC010_v1_foreground_eachworm/.svn/worm.png.svn-base", b"ignored")
        for well, value in [("B13", 3000), ("A12", 1000), ("A13", 2000)]:
            for channel, offset in [("w1", 100), ("w2", 0)]:
                plane = np.full(_SHAPE, value + offset, dtype=np.uint16)
                plane[1, 2] += 1
                images.writestr(f"plate_{well}_{channel}_uid.tif", _tiff(plane))

            # Two masks share a pixel. One lies against the top and left edges.
            for number in ("02", "01"):
                mask = np.zeros(_SHAPE, dtype=np.uint8)
                if number == "01":
                    mask[:2, :3] = 255
                else:
                    mask[1:4, 2] = 255
                masks.writestr(
                    f"BBBC010_v1_foreground_eachworm/{well}_{number}_ground_truth.png",
                    _png(mask),
                )
    for name in (_IMAGES, _MASKS):
        _digest(tmp_path / name, monkeypatch)
    return tmp_path


def test_image_defaults_use_brightfield_without_mask_archive(cache):
    (cache / _MASKS).unlink()
    dataset = BBBC010Dataset(cache, show_progress=False)
    assert dataset.classes == ("mostly_dead", "mostly_live")
    assert dataset.sample_ids == ["A12", "A13", "B13"]
    assert dataset.labels == [1, 0, 0]
    assert dataset[0]["metadata"] == {
        "well": "A12",
        "treatment": "ampicillin",
        "well_label": "mostly_live",
    }
    batch = next(iter(DataLoader(dataset, batch_size=3)))
    assert batch["x"].dtype == torch.uint16
    assert batch["x"].shape == (3, 1, 520, 696)
    assert batch["x"][:, 0, 0, 0].tolist() == [1000, 2000, 3000]
    assert len(list(cache.rglob("*.tif"))) == 3
    with pytest.raises(FileNotFoundError, match=_MASKS):
        BBBC010Dataset(cache, sample_level="worm")


def test_worm_builder_preserves_overlap_ids_and_well_labels(cache):
    params = {
        "root": str(cache),
        "sample_level": "worm",
        "channels": ["sytox", "brightfield"],
        "filters": {"wells": {"include": ["A13", "A12"]}},
        "show_progress": False,
    }
    config = TypeAdapter(SupportedDatasetConfig).validate_python(
        {"name": "bbbc010", "params": params}
    )
    assert isinstance(config, BBBC010DatasetConfig)
    dataset = build_dataset(dataset_config=config)
    assert isinstance(dataset, BBBC010Dataset)
    assert dataset.sample_ids == ["A12_01", "A12_02", "A13_01", "A13_02"]
    assert dataset.labels == [1, 1, 0, 0]
    assert len(list(cache.rglob("*.tif"))) == 4  # two wells, two channels
    assert dataset[2]["metadata"] == {
        "well": "A13",
        "treatment": "untreated",
        "well_label": "mostly_dead",
        "worm_id": "A13_01",
    }
    batch = next(iter(DataLoader(dataset, batch_size=4)))
    assert batch["sample_id"] == dataset.sample_ids
    assert batch["x"].shape == (4, 2, 160, 160)
    assert batch["x"].dtype == torch.uint16
    crops = batch["x"].numpy()
    assert np.count_nonzero(crops[:, 0], axis=(1, 2)).tolist() == [6, 3, 6, 3]
    assert crops[2, :, 79, 78].tolist() == [2100, 2000]
    assert crops[2, :, 80, 80].tolist() == crops[3, :, 78, 79].tolist() == [2101, 2001]


def test_filters_preserve_class_ids_and_extract_selected_images_once(cache, monkeypatch):
    options = dict(
        filters={"treatments": {"exclude": ["untreated"]}},
        channels=["sytox"],
        show_progress=False,
    )
    first = BBBC010Dataset(cache, **options)
    assert first.sample_ids == ["A12"]
    assert first.labels == [1]
    assert [p.name for p in cache.rglob("*.tif")] == ["plate_A12_w1_uid.tif"]

    def unexpected_read(*args, **kwargs):
        pytest.fail("A cached TIFF was extracted again")

    monkeypatch.setattr(ZipFile, "read", unexpected_read)
    assert torch.equal(first[0]["x"], BBBC010Dataset(cache, **options)[0]["x"])


def test_sampling_operates_at_selected_level_after_filtering(cache):
    options = dict(
        sample_level="worm",
        show_progress=False,
        filters={"wells": {"exclude": ["B13"]}},
    )
    subset = {"mode": "random", "max_samples": 2, "stratify_by": "well"}
    dataset = BBBC010Dataset(cache, **options, subset=subset)
    assert dataset.metadata["well"].tolist() == ["A12", "A13"]
    assert (
        dataset.sample_ids
        == BBBC010Dataset(cache, **options, subset={**subset, "seed": 137}).sample_ids
    )
    images = BBBC010Dataset(
        cache, subset={**subset, "stratify_by": "well_label"}, show_progress=False
    )
    assert len(images) == 2
    assert images.labels == [1, 0]


def test_crop_handles_distant_mask_specks_without_rescaling():
    mask = np.zeros(_SHAPE, dtype=np.uint8)
    mask[0, :156] = 255
    mask[400, 600] = 255
    plane = np.full(_SHAPE, 4095, dtype=np.uint16)
    crop = bbbc010._worm_crop([plane], _png(mask), "A01_01")
    assert np.all(crop[0, 79, 2:158] == 4095)
    assert np.count_nonzero(crop) == 156
    mask[0, :161] = 255
    with pytest.raises(ValueError, match="exceeds the crop size"):
        bbbc010._worm_crop([plane], _png(mask), "A01_01")


@pytest.mark.parametrize("shape", [_SHAPE, (10, 10)])
def test_empty_or_misaligned_mask_rejected(shape):
    mask = np.zeros(shape, dtype=np.uint8)
    if shape != _SHAPE:
        mask[0, 0] = 255
    with pytest.raises(ValueError, match="Invalid BBBC010 mask"):
        bbbc010._worm_crop([], _png(mask), "A01_01")


@pytest.mark.parametrize(
    "options",
    [
        {"sample_level": "plate"},
        {"channels": []},
        {"channels": ["GFP"]},
        {"channels": ["sytox", "sytox"]},
        {"channels": "brightfield"},
    ],
)
def test_bad_options_fail_before_download(tmp_path, options):
    with pytest.raises(ValidationError):
        BBBC010DatasetConfig(params={"root": str(tmp_path), **options})
    with pytest.raises((TypeError, ValueError)):
        BBBC010Dataset(tmp_path, **options)


@pytest.mark.parametrize(
    "options",
    [
        {"filters": {"wells": {"include": ["A12"], "exclude": ["A13"]}}},
        {"filters": {"worm_labels": {"include": ["live"]}}},
        {"subset": {"mode": "balanced", "max_samples": 3}},
        {"subset": {"mode": "random", "max_samples": 2, "stratify_by": "worm_id"}},
    ],
)
def test_invalid_selection(cache, options):
    with pytest.raises(ValidationError):
        BBBC010DatasetConfig(params={"root": str(cache), **options})
    with pytest.raises(ValueError):
        BBBC010Dataset(cache, **options)


@pytest.mark.parametrize(
    "archive, extra, error",
    [
        (_IMAGES, "plate_A12_w2_duplicate.tif", "Duplicate BBBC010 channel"),
        (_IMAGES, "plate_C13_w1_unpaired.tif", "Incomplete BBBC010"),
        (_MASKS, "BBBC010_v1_foreground_eachworm/C13_01_ground_truth.png", "disagree"),
    ],
)
def test_invalid_archive_members(cache, monkeypatch, archive, extra, error):
    with ZipFile(cache / archive, "a") as data:
        data.writestr(extra, b"invalid")
    _digest(cache / archive, monkeypatch)
    with pytest.raises(ValueError, match=error):
        BBBC010Dataset(cache, sample_level="worm")


def test_duplicate_mask_id_is_rejected(cache, monkeypatch):
    with ZipFile(cache / _MASKS, "a") as masks, pytest.warns(UserWarning, match="Duplicate"):
        masks.writestr("BBBC010_v1_foreground_eachworm/A12_01_ground_truth.png", b"duplicate")
    _digest(cache / _MASKS, monkeypatch)
    with pytest.raises(ValueError, match="Duplicate BBBC010 mask for A12_01"):
        BBBC010Dataset(cache, sample_level="worm")


def test_cache_and_plane_validation(cache):
    dataset = BBBC010Dataset(cache, show_progress=False)
    tifffile.imwrite(dataset.paths["A12"][0], np.zeros((64, 64), dtype=np.uint16))
    with pytest.raises(ValueError, match="BBBC010 planes"):
        dataset[0]
    (cache / _MASKS).write_bytes(b"corrupt")
    with pytest.raises(OSError, match="Invalid cached dataset file"):
        BBBC010Dataset(cache, sample_level="worm")
