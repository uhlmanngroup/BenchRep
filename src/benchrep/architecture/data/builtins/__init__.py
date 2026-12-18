"""Built-in datasets available through the BenchRep dataset registry."""

from benchrep.architecture.data.builtins.bbbc010 import BBBC010Dataset
from benchrep.architecture.data.builtins.bbbc037 import BBBC037Dataset
from benchrep.architecture.data.builtins.bbbc048 import BBBC048Dataset
from benchrep.architecture.data.builtins.bbbc051 import BBBC051Dataset
from benchrep.architecture.data.builtins.opencell import OpenCellDataset
from benchrep.architecture.data.builtins.torchvision import (
    CIFAR10Dataset,
    MNISTDataset,
    STL10Dataset,
)

__all__ = [
    "BBBC010Dataset",
    "BBBC037Dataset",
    "BBBC048Dataset",
    "BBBC051Dataset",
    "OpenCellDataset",
    "CIFAR10Dataset",
    "MNISTDataset",
    "STL10Dataset",
]
