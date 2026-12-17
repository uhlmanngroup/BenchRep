"""Exercise BBBC048 offline with a small CellCycle.zip and DeepFlow split lists."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest
import torch
from PIL import Image
from pydantic import TypeAdapter, ValidationError
from torch.utils.data import DataLoader

from benchrep.architecture.data import BBBC048Dataset
from benchrep.architecture.data.builtins import bbbc048
from benchrep.assembly.builders.data_builder import build_dataset
from benchrep.assembly.schemas import BBBC048DatasetConfig, SupportedDatasetConfig


_PHASES = ("G1", "S", "G2", "Prophase", "Metaphase", "Anaphase", "Telophase")


def _jpeg(value, size=(66, 66)):
    stream = BytesIO()
    Image.new("L", size, value).save(stream, format="JPEG", quality=100)
    return stream.getvalue()


def _split(root, monkeypatch, split, rows):
    records = root / f"{split}_fold_1.lst"
    records.write_text("".join(rows), encoding="utf-8")
    monkeypatch.setitem(bbbc048._SPLIT_SHA256, split, sha256(records.read_bytes()).hexdigest())


@pytest.fixture
def jurkat(tmp_path, monkeypatch):
    # Source IDs are sparse. The two G1 cells have identical images.
    archive = tmp_path / "CellCycle.zip"
    records = {"train": [], "test": []}
    pi, brightfield = _jpeg(130), _jpeg(30)
    with ZipFile(archive, "w") as images:
        images.writestr("CellCycle/img.lst~", b"ignored backup")
        for i, phase in reversed(list(enumerate(_PHASES))):
            for j in (0, 1, 2):
                cell = (1336 + j) if i == 0 else 2000 + i * 10 + j
                stem = f"CellCycle/{phase}/{cell}"
                # Vary the darkfield image while retaining the source duplicate pair.
                darkfield = _jpeg(60 if cell in (1336, 1337) else 61 + 3 * i + j)
                planes = {"Ch4": pi, "Ch6": darkfield, "Ch3": brightfield}
                for channel, payload in planes.items():
                    images.writestr(f"{stem}_{channel}.ome.jpg", payload)
                images.writestr(f"{stem}_merged.jpg", b"unused RGB composite")
                # Neither numeric column is the BenchRep label or the cell ID.
                row = f"{j}\t{6 - i}\t../data/{stem}_merged.jpg\n"
                split = "test" if j == 2 else "train"
                records[split].append(row)
                if phase == "Anaphase" and split == "train":
                    records[split].append(row)

    monkeypatch.setattr(bbbc048, "_SHA256", sha256(archive.read_bytes()).hexdigest())
    for split, rows in records.items():
        _split(tmp_path, monkeypatch, split, rows)
    return tmp_path


def test_all_needs_no_split_files_and_preserves_duplicate_ids(jurkat):
    for path in jurkat.glob("*.lst"):
        path.unlink()
    dataset = BBBC048Dataset(jurkat, show_progress=False)
    assert dataset.classes == _PHASES
    assert len(dataset) == 21
    assert dataset.sample_ids[:2] == ["1336", "1337"]
    assert torch.equal(dataset[0]["x"], dataset[1]["x"])
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    assert batch["x"].shape == (2, 2, 66, 66)
    assert batch["x"].dtype == torch.uint8
    assert batch["x"][0, :, 0, 0].tolist() == [30, 60]
    assert not list(jurkat.rglob("*_Ch4.ome.jpg"))
    assert not list(jurkat.rglob("*_merged.jpg"))


def test_split_lists_are_disjoint_and_repeated_training_ids_count_once(jurkat):
    train = BBBC048Dataset(jurkat, split="train", show_progress=False)
    test = BBBC048Dataset(jurkat, split="test", show_progress=False)
    assert len(train) == len(set(train.sample_ids)) == 14
    assert len(test) == len(set(test.sample_ids)) == 7
    assert set(train.sample_ids).isdisjoint(test.sample_ids)
    assert test.labels == list(range(7))
    assert train.sample_ids[:2] == ["1336", "1337"]


@pytest.mark.parametrize(
    "mode, labels, names",
    [
        ("seven_class", [0, 1, 2, 3, 4, 5, 6], _PHASES),
        ("five_class", [0, 0, 0, 1, 2, 3, 4], ("Interphase", *_PHASES[3:])),
        ("four_class", [0, 1, 2, 3, 3, 3, 3], (*_PHASES[:3], "Mitosis")),
    ],
)
def test_label_modes_retain_original_phase(jurkat, mode, labels, names):
    dataset = BBBC048Dataset(jurkat, split="test", label_mode=mode, show_progress=False)
    assert dataset.classes == names
    for sample, phase, label in zip(dataset, _PHASES, labels, strict=True):
        assert sample["label"] == label
        assert sample["metadata"] == {"phase": phase, "class_name": names[label]}


def test_builder_selects_only_requested_cells_and_channels(jurkat, monkeypatch):
    params = {
        "root": str(jurkat),
        "channels": ["PI", "brightfield"],
        "label_mode": "five_class",
        "split": "test",
        "filters": {"phases": {"include": ["Anaphase"]}},
        "subset": {"mode": "random", "max_samples": 1},
        "show_progress": False,
    }
    config = TypeAdapter(SupportedDatasetConfig).validate_python(
        {"name": "bbbc048", "params": params}
    )
    assert isinstance(config, BBBC048DatasetConfig)
    dataset = build_dataset(dataset_config=config)
    assert isinstance(dataset, BBBC048Dataset)
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["sample_id"] == "2052"
    assert sample["label"] == 3
    assert sample["x"][:, 0, 0].tolist() == [130, 30]
    assert {p.name for p in jurkat.rglob("*.jpg")} == {"2052_Ch4.ome.jpg", "2052_Ch3.ome.jpg"}

    def unexpected_read(*args, **kwargs):
        pytest.fail("A cached channel was extracted again")

    monkeypatch.setattr(ZipFile, "read", unexpected_read)
    assert torch.equal(build_dataset(dataset_config=config)[0]["x"], sample["x"])


def test_stratification_can_follow_original_or_grouped_labels(jurkat):
    options = {"root": jurkat, "label_mode": "four_class", "show_progress": False}
    subset = {"mode": "random", "max_samples": 4, "stratify_by": "class_name"}
    first = BBBC048Dataset(**options, subset=subset)
    second = BBBC048Dataset(**options, subset={**subset, "seed": 137})
    assert first.sample_ids == second.sample_ids
    assert sorted(first.labels) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="7 groups"):
        BBBC048Dataset(**options, subset={**subset, "stratify_by": "phase"})
    selected = BBBC048Dataset(
        **options,
        filters={"phases": {"exclude": ["G1", "S", "G2"]}},
        subset={**subset, "stratify_by": "phase"},
    )
    assert selected.labels == [3] * 4
    assert set(selected.metadata["phase"]) == set(_PHASES[3:])


@pytest.mark.parametrize(
    "options",
    [
        {"channels": []},
        {"channels": ["PI", "PI"]},
        {"channels": ["MPM2"]},
        {"channels": ["merged"]},
        {"label_mode": "coarse"},
        {"split": "validation"},
    ],
)
def test_invalid_options_fail_before_download(tmp_path, options):
    with pytest.raises(ValidationError):
        BBBC048DatasetConfig(params={"root": str(tmp_path), **options})
    with pytest.raises(ValueError):
        BBBC048Dataset(tmp_path, **options)


@pytest.mark.parametrize(
    "options",
    [
        {"filters": {"phases": {"include": ["G1"], "exclude": ["S"]}}},
        {"filters": {"cell_types": {"include": ["G1"]}}},
        {"subset": {"mode": "balanced", "max_samples": 5}},
        {"subset": {"mode": "random", "max_samples": 5, "stratify_by": "plate"}},
    ],
)
def test_invalid_sampling_and_filters(jurkat, options):
    with pytest.raises(ValidationError):
        BBBC048DatasetConfig(params={"root": str(jurkat), **options})
    with pytest.raises(ValueError):
        BBBC048Dataset(jurkat, **options)


def test_train_only_needs_its_own_verified_list(jurkat):
    (jurkat / "test_fold_1.lst").unlink()
    assert len(BBBC048Dataset(jurkat, split="train", show_progress=False)) == 14
    with pytest.raises(FileNotFoundError, match="test_fold_1.lst"):
        BBBC048Dataset(jurkat, split="test")
    (jurkat / "train_fold_1.lst").write_bytes(b"corrupt")
    with pytest.raises(OSError, match="Invalid cached dataset file"):
        BBBC048Dataset(jurkat, split="train")


def test_split_must_match_source_ids_and_phases(jurkat, monkeypatch):
    _split(jurkat, monkeypatch, "test", ["0\t0\t../data/CellCycle/G2/1336_merged.jpg\n"])
    with pytest.raises(ValueError, match="do not match"):
        BBBC048Dataset(jurkat, split="test")


def test_missing_channel_detected_before_extraction(jurkat, monkeypatch):
    archive = jurkat / "CellCycle.zip"
    with ZipFile(archive, "a") as images:
        images.writestr("CellCycle/G1/99_Ch3.ome.jpg", _jpeg(0))
    monkeypatch.setattr(bbbc048, "_SHA256", sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="Incomplete.*99"):
        BBBC048Dataset(jurkat)
    assert not list(jurkat.rglob("*.jpg"))


def test_unexpected_image_shape_is_rejected(jurkat):
    dataset = BBBC048Dataset(jurkat, show_progress=False)
    dataset.paths[0][0].write_bytes(_jpeg(0, size=(64, 66)))
    with pytest.raises(ValueError, match="66"):
        dataset[0]
