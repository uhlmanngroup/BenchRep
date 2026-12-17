"""BBBC048, single Jurkat cells imaged by flow cytometry.

Source and labels: https://bbbc.broadinstitute.org/BBBC048
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, TypedDict
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from rich.progress import track

from benchrep.architecture.data.datasets import BaseDataset
from benchrep.architecture.data.downloads import DatasetFile, ensure_dataset_file
from benchrep.architecture.data.subsetting import (
    ColumnFilter,
    RandomSubset,
    filter_metadata,
    random_subset,
    warn_missing_inclusions,
)

# The authors' standalone archive is identical to CellCycle.zip inside BBBC048v1.zip.
_URL = "https://www.dropbox.com/s/tzbhp1skpjsmfsn/CellCycle.zip?dl=1"
_SHA256 = "1421caf43d3957859dd5402d051829994abe69aeb23482a679dc83b819f2f590"
_RECORDS = (
    "https://raw.githubusercontent.com/theislab/deepflow/"
    "bf8477c0b94477c5df394169e45242d1d524348d/records"
)
_SPLIT_SHA256 = {
    "train": "553ea5937a2065a2f3d3ed19a5c7ac4868ce147a8634517b18b8e19b9a42933d",
    "test": "0f0de70a5cf3ceb9b62484f383d59a192bd7618c9871d36ed86e4d6a3ece4a7e",
}
_CHANNELS = {"brightfield": "Ch3", "darkfield": "Ch6", "PI": "Ch4"}
_INTERPHASE = ("G1", "S", "G2")
_MITOSIS = ("Prophase", "Metaphase", "Anaphase", "Telophase")
_CLASSES = {
    "seven_class": _INTERPHASE + _MITOSIS,
    "five_class": ("Interphase",) + _MITOSIS,
    "four_class": _INTERPHASE + ("Mitosis",),
}


class BBBC048Filters(TypedDict, total=False):
    """Filter by the original phase, independently of the chosen label mode."""

    phases: ColumnFilter[
        Literal["G1", "S", "G2", "Prophase", "Metaphase", "Anaphase", "Telophase"]
    ] | None


class BBBC048RandomSubset(RandomSubset, total=False):
    stratify_by: Literal["phase", "class_name"] | None


class BBBC048Dataset(BaseDataset):
    """Load images of individual Jurkat cells with cell-cycle annotations.

    Each sample contains a ``torch.uint8`` image tensor ``x`` of shape
    ``(C, 66, 66)``, a zero-based ``label`` indexing ``classes``, and the
    source cell ID as a string under ``sample_id``. The ``metadata`` dictionary
    preserves the original ``phase`` and the selected label's ``class_name``.
    Class IDs stay fixed across splits and subsets within each label mode.

    Parameters
    ----------
    root:
        Directory for CellCycle.zip, split lists and extracted JPEGs.
    split:
        ``"all"`` (default) uses all 32,266 cell IDs. ``"train"`` and ``"test"``
        select 29,039 and 3,227 distinct IDs from the authors'
        [DeepFlow lists](https://github.com/theislab/deepflow/tree/bf8477c0b94477c5df394169e45242d1d524348d/records).
        Each ID appears once, even if repeated in the training list.
    channels:
        Channel names in tensor order. The default is ``["brightfield", "darkfield"]``
        (Ch3 and Ch6) for label-free prediction. Optional ``"PI"`` (Ch4) shows
        propidium iodide staining. The researchers used this DNA signal and
        MPM2 staining to assign ground truth, so including PI changes the task.
        The archive contains no separate MPM2 images.
    label_mode:
        ``"seven_class"`` (default) uses G1, S, G2, Prophase, Metaphase,
        Anaphase and Telophase in that order. ``"five_class"`` combines the
        first three as Interphase. ``"four_class"`` combines the last four
        as Mitosis.
    filters:
        Use ``include`` or ``exclude`` under ``phases`` with original phase names,
        even when the label mode groups those phases.
    subset:
        After split selection and filtering, use ``mode: random`` and
        ``max_samples`` to sample without replacement. Optionally stratify
        proportionally by ``phase`` or ``class_name``. The default seed is 137.
    download:
        Allow downloading CellCycle.zip (about 172 MiB) and the requested
        split list, if any. Only selected cells and channels are extracted.
    show_progress:
        Show download and extraction progress.

    Notes
    -----
    G1 cells 1336 and 1337 have byte-identical images. Both IDs are retained
    and both belong to the authors' training split. If you reserve a validation
    subset, check that these IDs stay together.

    [BBBC048](https://bbbc.broadinstitute.org/BBBC048) images and ground truth
    are licensed by Andrew Filby under
    [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
    See [Eulenberg et al. (2017)](https://doi.org/10.1038/s41467-017-00623-3).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: Literal["all", "train", "test"] = "all",
        channels: Sequence[Literal["brightfield", "darkfield", "PI"]] | None = None,
        label_mode: Literal["seven_class", "five_class", "four_class"] = "seven_class",
        filters: BBBC048Filters | None = None,
        subset: BBBC048RandomSubset | None = None,
        download: bool = False,
        show_progress: bool = True,
    ) -> None:
        super().__init__()
        if split not in ("all", "train", "test"):
            raise ValueError("split must be 'all', 'train' or 'test'.")
        if label_mode not in _CLASSES:
            raise ValueError(f"Unknown label_mode {label_mode!r}. Choose from {tuple(_CLASSES)}.")
        self.classes = _CLASSES[label_mode]
        self.channels = _resolve_channels(channels)

        root = Path(root).expanduser()
        archive = ensure_dataset_file(
            DatasetFile(_URL, root / "CellCycle.zip", _SHA256),
            download=download,
            show_progress=show_progress,
        )
        with ZipFile(archive) as images:
            cells = _cell_index(images)
            if split != "all":
                filename = f"{split}_fold_1.lst"
                records = ensure_dataset_file(
                    DatasetFile(f"{_RECORDS}/{filename}", root / filename, _SPLIT_SHA256[split]),
                    download=download,
                    show_progress=show_progress,
                )
                cells = _select_split(cells, records)

            cells["class_name"] = cells["phase"]
            if label_mode == "five_class":
                cells.loc[cells["phase"].isin(_INTERPHASE), "class_name"] = "Interphase"
            elif label_mode == "four_class":
                cells.loc[cells["phase"].isin(_MITOSIS), "class_name"] = "Mitosis"

            selected = _select_cells(cells, filters, subset)
            self.paths = _prepare_images(images, root, selected, self.channels, show_progress)

        self.sample_ids = selected["cell_id"].tolist()
        self.labels = [self.classes.index(name) for name in selected["class_name"]]
        self.metadata = selected[["phase", "class_name"]]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        planes = []
        for path in self.paths[index]:
            with Image.open(path) as image:
                if image.mode != "L" or image.size != (66, 66):
                    raise ValueError(f"Expected a grayscale 66 × 66 BBBC048 image at {path}.")
                planes.append(np.asarray(image))

        return self.validate_sample(
            {
                "x": torch.from_numpy(np.stack(planes)),
                "label": self.labels[index],
                "sample_id": self.sample_ids[index],
                "metadata": self.metadata.iloc[index].to_dict(),
            }
        )


def _resolve_channels(channels: Sequence[str] | None) -> tuple[str, ...]:
    if channels is None:
        return ("brightfield", "darkfield")
    if isinstance(channels, str) or not isinstance(channels, Sequence):
        raise TypeError("channels must be a sequence of channel names.")
    if not channels or any(name not in _CHANNELS for name in channels):
        raise ValueError(f"Select one or more channels from {tuple(_CHANNELS)}.")
    if len(set(channels)) != len(channels):
        raise ValueError("Duplicate channels are not allowed.")
    return tuple(channels)


def _cell_index(images: ZipFile) -> pd.DataFrame:
    """Match the three grayscale files per cell, ignoring merged RGB images.

    The phase directory and filename identify the cell across channels. The
    first column of img.lst indexes individual files, not cells.
    """
    pattern = re.compile(r"CellCycle/([^/]+)/([0-9]+)_(Ch[346])\.ome\.jpg")
    phases: dict[str, str] = {}
    channels: dict[str, set[str]] = {}
    for name in images.namelist():
        match = pattern.fullmatch(name)
        if match is None:
            continue
        phase, cell_id, channel = match.groups()
        if phase not in _CLASSES["seven_class"] or phases.get(cell_id, phase) != phase:
            raise ValueError(f"Unknown or inconsistent BBBC048 phase for cell {cell_id}.")
        phases[cell_id] = phase
        channels.setdefault(cell_id, set()).add(channel)

    expected = set(_CHANNELS.values())
    for cell_id, found in channels.items():
        if found != expected:
            raise ValueError(f"Incomplete BBBC048 channel set for cell {cell_id}.")
    # Keep source IDs as strings but sort numerically before seeded sampling.
    rows = [(cell_id, phases[cell_id]) for cell_id in sorted(phases, key=int)]
    return pd.DataFrame(rows, columns=["cell_id", "phase"])


def _select_split(cells: pd.DataFrame, records: Path) -> pd.DataFrame:
    """Use membership only. DeepFlow repeats cells and uses different numeric class IDs."""
    members = set()
    with records.open(encoding="utf-8") as stream:
        for line in stream:
            _, phase, filename = line.strip().rsplit("/", 2)
            members.add((filename.removesuffix("_merged.jpg"), phase))

    if not members or not members.issubset(cells.itertuples(index=False, name=None)):
        raise ValueError(f"BBBC048 cells or phases in {records} do not match CellCycle.zip.")
    ids = {cell_id for cell_id, _ in members}
    return cells.loc[cells["cell_id"].isin(ids)].reset_index(drop=True)


def _select_cells(
    cells: pd.DataFrame, filters: Mapping[str, Any] | None, subset: Mapping[str, Any] | None
) -> pd.DataFrame:
    """Filter by source phase before sampling cells in stable ID order."""
    options = dict(filters or {})
    rules = {"phase": options.pop("phases", None)}
    if options:
        raise ValueError(f"Unknown filters: {sorted(options)}.")
    selected = filter_metadata(cells, rules)
    if subset is not None:
        sampling = dict(subset)
        if sampling.pop("mode", None) != "random":
            raise ValueError("BBBC048 supports subset mode 'random'.")
        if sampling.get("stratify_by") not in (None, "phase", "class_name"):
            raise ValueError("stratify_by must be 'phase' or 'class_name'.")
        selected = random_subset(selected, **sampling)

    warn_missing_inclusions(selected, rules)
    return selected


def _prepare_images(
    images: ZipFile, root: Path, cells: pd.DataFrame, channels: tuple[str, ...], show_progress: bool
) -> list[tuple[Path, ...]]:
    """Extract only missing channels, keeping partial writes out of the cache."""
    paths = []
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "cell.jpg"
        rows = cells.itertuples(index=False)
        for row in track(
            rows, total=len(cells), description="Preparing cells", disable=not show_progress
        ):
            directory = root / "CellCycle" / row.phase
            planes = tuple(directory / f"{row.cell_id}_{_CHANNELS[c]}.ome.jpg" for c in channels)
            for path in planes:
                if not path.is_file():
                    directory.mkdir(parents=True, exist_ok=True)
                    staged.write_bytes(images.read(path.relative_to(root).as_posix()))
                    staged.replace(path)
            paths.append(planes)
    return paths
