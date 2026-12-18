"""Check public dataset imports, registrations and offline torchvision adapters."""

import pytest
import torch
from PIL import Image

from benchrep.architecture import data
from benchrep.architecture.data import builtins
from benchrep.architecture.data.builtins import torchvision
from benchrep.assembly.registries.core import DATASETS


@pytest.mark.parametrize(
    ("name", "dataset"),
    [
        ("mnist", data.MNISTDataset),
        ("cifar10", data.CIFAR10Dataset),
        ("cifar_10", data.CIFAR10Dataset),
        ("stl10", data.STL10Dataset),
        ("stl_10", data.STL10Dataset),
        ("bbbc010", data.BBBC010Dataset),
        ("bbbc037", data.BBBC037Dataset),
        ("bbbc048", data.BBBC048Dataset),
        ("bbbc051", data.BBBC051Dataset),
        ("opencell", data.OpenCellDataset),
    ],
)
def test_registered_dataset_is_public_implementation(name, dataset):
    assert DATASETS.get(name) is dataset
    assert getattr(builtins, dataset.__name__) is dataset
    assert issubclass(dataset, data.BaseDataset)


@pytest.mark.parametrize(
    ("source", "split", "expected_split", "mode", "label"),
    [
        ("MNIST", "train", {"train": True}, "L", 7),
        ("CIFAR10", "test", {"train": False}, "RGB", 2),
        ("STL10", "unlabeled", {"split": "unlabeled"}, "RGB", -1),
    ],
)
def test_torchvision_adapter(
    monkeypatch, tmp_path, source, split, expected_split, mode, label
):
    image = Image.new(mode, (4, 3), "white")

    def fake_dataset(*, root, transform, download, **kwargs):
        assert root == str(tmp_path)
        assert not download
        assert kwargs == expected_split
        return [(transform(image), label)]

    monkeypatch.setattr(torchvision, source, fake_dataset)
    dataset = DATASETS.get(source.lower())(root=str(tmp_path), split=split)
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["label"] == label
    assert sample["sample_id"] == 0
    assert sample["x"].shape == (len(image.getbands()), 3, 4)
    assert sample["x"].dtype == torch.uint8
    assert torch.all(sample["x"] == 255)
