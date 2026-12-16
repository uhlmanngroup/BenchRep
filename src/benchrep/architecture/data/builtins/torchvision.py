"""BenchRep adapters for torchvision classification datasets."""

from __future__ import annotations

from collections.abc import Sized
from typing import Any, Literal

from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10, MNIST, STL10
from torchvision.transforms import v2

from benchrep.architecture.data.datasets import BaseDataset


class _TorchvisionClassificationDataset(BaseDataset):
    """Adapt a torchvision-style classification dataset to BenchRep.

    The wrapped dataset must return each sample as an ``(image, label)`` tuple,
    with the image already converted to a tensor.
    """

    def __init__(
        self,
        dataset: Dataset[tuple[Any, int]],
    ) -> None:
        super().__init__()

        self.dataset = dataset

    def __len__(self) -> int:
        """Return the number of samples in the selected torchvision split.
        """
        assert isinstance(self.dataset, Sized)

        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return x, label, and the split-local sample_id for one index.

        Images are tensors in their original uint8 scale; transform pipelines
        are applied separately. The STL-10 unlabeled split uses label -1.
        """
        x, y = self.dataset[index]

        sample = {
            "x": x,
            "label": y,
            "sample_id": index,
        }

        return self.validate_sample(sample)


class MNISTDataset(_TorchvisionClassificationDataset):
    """Adapt torchvision MNIST to the BenchRep sample contract.

    Each sample is a dictionary containing a grayscale image under ``"x"``,
    its digit label (0–9) under ``"label"``, and its index within the selected
    split under ``"sample_id"``. The image tensor has shape ``(1, 28, 28)``
    in channels-first order, dtype ``torch.uint8``, and values in ``[0, 255]``.

    Parameters
    ----------
    root:
        Directory containing or receiving the MNIST files.
    split:
        Dataset split to load: ``"train"`` contains 60,000 labeled images;
        ``"test"`` contains 10,000 labeled images.
    download:
        Whether torchvision should download the dataset when it is unavailable
        under ``root``.

    Notes
    -----
    Configured transform pipelines run afterward and may change the image's
    shape, dtype, and value range. Set the model's ``input_shape`` to match
    the transformed image, excluding the batch dimension.

    Split sizes refer to the original dataset, before any datamodule
    partitioning into training and validation subsets.
    """

    def __init__(
        self,
        root: str,
        split: Literal["train", "test"] = "train",
        download: bool = False,
    ) -> None:
        dataset = MNIST(
            root=root,
            train=split == "train",
            transform=v2.ToImage(),
            download=download,
        )

        super().__init__(dataset)


class CIFAR10Dataset(_TorchvisionClassificationDataset):
    """Adapt torchvision CIFAR-10 to the BenchRep sample contract.

    Each sample is a dictionary containing an RGB image under ``"x"``,
    its class index (0–9) under ``"label"``, and its index within the selected
    split under ``"sample_id"``. The image tensor has shape ``(3, 32, 32)``
    in channels-first order, dtype ``torch.uint8``, and values in ``[0, 255]``.

    Parameters
    ----------
    root:
        Directory containing or receiving the CIFAR-10 files.
    split:
        Dataset split to load: ``"train"`` contains 50,000 labeled images;
        ``"test"`` contains 10,000 labeled images. Both cover 10 classes.
    download:
        Whether torchvision should download the dataset when it is unavailable
        under ``root``.

    Notes
    -----
    Configured transform pipelines run afterward and may change the image's
    shape, dtype, and value range. Set the model's ``input_shape`` to match
    the transformed image, excluding the batch dimension.

    Split sizes refer to the original dataset, before any datamodule
    partitioning into training and validation subsets.
    """

    def __init__(
        self,
        root: str,
        split: Literal["train", "test"] = "train",
        download: bool = False,
    ) -> None:
        dataset = CIFAR10(
            root=root,
            train=split == "train",
            transform=v2.ToImage(),
            download=download,
        )

        super().__init__(dataset)


class STL10Dataset(_TorchvisionClassificationDataset):
    """Adapt torchvision STL-10 to the BenchRep sample contract.

    Each sample is a dictionary containing an RGB image under ``"x"``,
    its class index under ``"label"``, and its index within the selected
    split under ``"sample_id"``. The image tensor has shape ``(3, 96, 96)``
    in channels-first order, dtype ``torch.uint8``, and values in ``[0, 255]``.
    Labeled samples use class indices 0–9; unlabeled samples use ``-1``.

    Parameters
    ----------
    root:
        Directory containing or receiving the STL-10 files.
    split:
        Dataset split to load: ``"train"`` contains 5,000 labeled images;
        ``"test"`` contains 8,000 labeled images; ``"unlabeled"`` contains
        100,000 unlabeled images; ``"train+unlabeled"`` combines the training
        and unlabeled splits into 105,000 images.
    download:
        Whether torchvision should download the dataset when it is unavailable
        under ``root``.

    Notes
    -----
    Configured transform pipelines run afterward and may change the image's
    shape, dtype, and value range. Set the model's ``input_shape`` to match
    the transformed image, excluding the batch dimension.

    Split sizes refer to the original dataset, before any datamodule
    partitioning into training and validation subsets. The unlabeled split
    comes from a broader distribution than the 10 labeled classes.
    """

    def __init__(
        self,
        root: str,
        split: Literal[
            "train",
            "test",
            "unlabeled",
            "train+unlabeled",
        ] = "train",
        download: bool = False,
    ) -> None:
        dataset = STL10(
            root=root,
            split=split,
            transform=v2.ToImage(),
            download=download,
        )

        super().__init__(dataset)
