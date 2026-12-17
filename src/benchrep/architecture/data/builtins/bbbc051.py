"""BBBC051, human kidney cortex nuclei (Woloshuk et al., 2020, CC BY 3.0).

Source and labels: https://bbbc.broadinstitute.org/BBBC051
"""

from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, TypedDict
from zipfile import ZipFile

import numpy as np
import pandas as pd
import tifffile
import torch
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

_URL = "https://data.broadinstitute.org/bbbc/BBBC051/Images.zip"
_SHA256 = "55d4b3af26759f325c6ef68eddf456f1b48d97a61a7d1476e06f2f8b8fdc4796"

# The same compartments have different folder names across the three tissues.
# Keep the original folder in metadata, including the CD45 subgroups.
_CELL_TYPES = {
    "S1S2": "PT",
    "S2S3": "PT",
    "TAL": "TAL",
    "DCT": "DCT",
    "CD": "CD_CNT",
    "CNT": "CD_CNT",
    "CD_CNT": "CD_CNT",
    "CD45.0": "Leuk",
    "CD45.1": "Leuk",
    "CD45.2": "Leuk",
    "Nestin": "Podo",
    "CD31_glom": "Endo_G",
    "CD31glom": "Endo_G",
    "CD31_inter": "Endo_P",
    "CD31int": "Endo_P",
}


class BBBC051Filters(TypedDict, total=False):
    """Select paired nuclei by tissue and broad cell type."""

    tissues: ColumnFilter[Literal["F33", "F44", "F59"]] | None
    cell_types: ColumnFilter[
        Literal["PT", "TAL", "DCT", "CD_CNT", "Leuk", "Podo", "Endo_G", "Endo_P"]
    ] | None


class BBBC051RandomSubset(RandomSubset, total=False):
    stratify_by: Literal["tissue", "cell_type"] | None


class BBBC051Dataset(BaseDataset):
    """Load single-nucleus DAPI crops from human kidney cortex tissue.

    The study used cell-type markers and tissue location to identify cells.
    BenchRep supplies only the DAPI fluorescence channel, so representations
    can be evaluated for cell-type information in nuclear morphology.

    Each sample is a dictionary containing a ``(1, 32, 32)`` tensor under
    ``"x"``. Each image comes from a seven-plane confocal stack centered on
    one nucleus. ``"sample_id"`` combines the tissue ID and source filename
    stem and stays fixed across views and projections.

    ``"label"`` indexes ``classes`` from 0 to 7 in this order. ``PT`` denotes
    proximal tubule, ``TAL`` thick ascending limb, ``DCT`` distal convoluted
    tubule, ``CD_CNT`` collecting duct and connecting tubule, ``Leuk``
    leukocytes, ``Podo`` podocytes, ``Endo_G`` glomerular endothelium and
    ``Endo_P`` peritubular endothelium.

    ``"metadata"`` contains ``tissue``, ``cell_type`` and ``fine_label``. The last
    preserves the original folder name for evaluation. Its specificity varies
    by tissue. For example, F33 and F44 distinguish ``CD`` and ``CNT``, while
    F59 groups them under ``CD_CNT``. All three use the same broad class IDs.

    Parameters
    ----------
    root:
        Directory for ``Images.zip``, the paired index and extracted TIFFs.
    context:
        BBBC051 supplies two pre-cropped versions of each retained nucleus.
        By default, ``All_3D`` retains nearby nuclei. Set ``context=False``
        to use ``Mask_3D``, where the supplied segmentation zeros the signal
        outside the target nucleus. Both crops have the same dimensions.
        BenchRep reduces either stack to 2D through projection or slice
        selection (see ``projection``).
    projection:
        Reduce each pixel across all seven z-planes with ``"max"`` (default),
        ``"mean"``, ``"median"``, or ``"std"`` (population standard deviation).
        To select a single plane, use its index (0–6) or ``"middle"`` for
        plane 3. The mean and standard deviation return ``torch.float32``
        in the original intensity units. Other modes preserve ``torch.uint8``.
    filters:
        Use ``include`` or ``exclude`` under ``tissues`` and ``cell_types``.
        Before filtering, F33 has 97,122 paired nuclei, F44 has 76,637 and
        F59 has 58,670. F59 has no separate ``DCT`` annotations.
    subset:
        Set ``mode`` to ``"random"`` and specify ``max_samples`` to sample
        without replacement after filtering. Optionally stratify by
        ``tissue`` or ``cell_type``. The default seed is 137.
    download:
        Allow downloading the full 2.9 GiB archive. Only the selected nuclei
        and view are extracted. Changing the projection reuses those stacks.
    show_progress:
        Show download, indexing and extraction progress.

    Notes
    -----
    BenchRep matches filenames within each tissue and source class before
    filtering. Excluding 3,957 crops without a masked counterpart leaves the
    same 232,429 nuclei for either view, before datamodule partitioning.
    Use disjoint tissue filters to hold out a specimen for prediction.
    Set the encoder's ``input_shape`` to the transformed image shape without
    the batch dimension.

    [BBBC051](https://bbbc.broadinstitute.org/BBBC051) images and annotations
    are licensed by Andre Woloshuk under
    [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
    See [Woloshuk et al. (2020)](https://doi.org/10.1002/cyto.a.24274).
    """

    classes = ("PT", "TAL", "DCT", "CD_CNT", "Leuk", "Podo", "Endo_G", "Endo_P")

    def __init__(
        self,
        root: str | Path,
        *,
        context: bool = True,
        projection: Literal["max", "mean", "median", "std", "middle", 0, 1, 2, 3, 4, 5, 6] = "max",
        filters: BBBC051Filters | None = None,
        subset: BBBC051RandomSubset | None = None,
        download: bool = False,
        show_progress: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(context, bool):
            raise TypeError("context must be a boolean.")
        if projection not in ("max", "mean", "median", "std", "middle") and not (
            type(projection) is int and 0 <= projection <= 6
        ):
            raise ValueError(
                "projection must be 'max', 'mean', 'median', 'std', 'middle', "
                "or a slice index from 0 to 6."
            )
        self.context = context
        self.projection = projection

        # Verify or download the full archive, regardless of the requested subset.
        root = Path(root).expanduser()
        archive = ensure_dataset_file(
            DatasetFile(_URL, root / "Images.zip", _SHA256),
            download=download,
            show_progress=show_progress,
        )

        # Index nuclei with both contextual and masked crops available,
        # ensuring the same sample population regardless of context.
        cells = _paired_index(archive, show_progress)

        # Apply filters and subsetting before extracting image stacks.
        selected = _select_nuclei(cells, filters, subset)

        # Extract only the requested view of each selected nucleus.
        view = "All_3D" if context else "Mask_3D"
        self.paths = _prepare_stacks(archive, selected, view, show_progress)

        # Encode broad cell types using a fixed class order across subsets
        # and retain the original fine-grained annotations in metadata.
        self.labels = [self.classes.index(name) for name in selected["cell_type"]]
        self.metadata = selected[["tissue", "cell_type", "fine_label"]]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Load the seven-plane DAPI stack for one nucleus.
        path = self.paths[index]
        stack = tifffile.imread(path)
        if stack.shape != (7, 32, 32):
            raise ValueError(f"Expected a (7, 32, 32) BBBC051 stack at {path}, got {stack.shape}.")

        # Reduce the z-axis to a 2D image through projection or slice selection.
        if self.projection == "max":
            image = stack.max(axis=0)
        elif self.projection == "mean":
            image = stack.mean(axis=0, dtype=np.float32)
        elif self.projection == "median":
            # With seven planes the median is always one of the original intensities.
            image = np.median(stack, axis=0).astype(stack.dtype)
        elif self.projection == "std":
            image = stack.std(axis=0, dtype=np.float32, ddof=0)
        else:
            image = stack[3 if self.projection == "middle" else self.projection]

        # Add the singleton channel dimension and derive a sample ID
        # that remains stable across subsets, views, and projections.
        metadata = self.metadata.iloc[index].to_dict()
        return self.validate_sample(
            {
                "x": torch.from_numpy(image).unsqueeze(0),
                "label": self.labels[index],
                "sample_id": f"{metadata['tissue']}_{path.stem}",
                "metadata": metadata,
            }
        )


def _paired_index(archive: Path, show_progress: bool) -> pd.DataFrame:
    """Load or build the cached index of nuclei available in both views.

    Each inner ZIP holds one tissue and source class. Match TIFF filenames
    between ``All_3D`` and ``Mask_3D`` within that ZIP, then record both the
    source class and its broad cell type. The index is shared across views,
    projections, and subsets.
    """
    index = archive.parent / "paired_nuclei.csv"
    if index.is_file():
        return pd.read_csv(index, dtype=str)

    rows = []
    with ZipFile(archive) as outer:
        groups = sorted(n for n in outer.namelist() if n.startswith("F") and n.endswith(".zip"))
        for group in track(groups, description="Indexing nuclei", disable=not show_progress):
            tissue, label = group.removesuffix(".zip").split("/")
            # Each inner ZIP is compressed. Read it once to make seeking inexpensive.
            with ZipFile(BytesIO(outer.read(group))) as inner:
                names = set(inner.namelist())

            # Intersect before filtering so switching views never changes the population.
            prefix = f"{label}/All_3D/"
            for name in sorted(names):
                if not name.startswith(prefix) or not name.endswith(".tif"):
                    continue
                filename = name.removeprefix(prefix)
                if f"{label}/Mask_3D/{filename}" in names:
                    rows.append((tissue, _CELL_TYPES[label], label, filename))

    cells = pd.DataFrame(rows, columns=["tissue", "cell_type", "fine_label", "filename"])
    with TemporaryDirectory(dir=index.parent) as tmp:
        staged = Path(tmp) / index.name
        cells.to_csv(staged, index=False)
        staged.replace(index)
    return cells


def _select_nuclei(
    cells: pd.DataFrame, filters: Mapping[str, Any] | None, subset: Mapping[str, Any] | None
) -> pd.DataFrame:
    """Filter paired nuclei by tissue and broad cell type before sampling.

    Sampling can preserve the proportions of either tissues or cell types.
    Keep the fine labels for locating the original stacks and for evaluation.
    """
    options = dict(filters or {})
    rules = {"tissue": options.pop("tissues", None), "cell_type": options.pop("cell_types", None)}
    if options:
        raise ValueError(f"Unknown filters: {sorted(options)}.")
    selected = filter_metadata(cells, rules)
    if subset is not None:
        sampling = dict(subset)
        if sampling.pop("mode", None) != "random":
            raise ValueError("BBBC051 supports subset mode 'random'.")
        if sampling.get("stratify_by") not in (None, "tissue", "cell_type"):
            raise ValueError("stratify_by must be 'tissue' or 'cell_type'.")
        selected = random_subset(selected, **sampling)

    warn_missing_inclusions(selected, rules)
    return selected


def _prepare_stacks(
    archive: Path, selected: pd.DataFrame, view: str, show_progress: bool
) -> list[Path]:
    """Return local stack paths in the same order as the selected nuclei.

    Group missing TIFFs by tissue and source class to read each required
    inner ZIP only once. Cache the full seven-plane stack for the requested
    view so changing the projection requires no further extraction.
    """
    directory = archive.parent / view
    # Filenames are unique within a tissue. Preserve the selected row order.
    paths = [directory / row.tissue / Path(row.filename).name for row in selected.itertuples()]
    groups = selected.groupby(["tissue", "fine_label"], sort=False)
    with ZipFile(archive) as outer, TemporaryDirectory(dir=archive.parent) as tmp:
        staged = Path(tmp) / "stack.tif"
        for (tissue, label), group in track(
            groups, description="Preparing nuclear crops", disable=not show_progress
        ):
            missing = [paths[i] for i in group.index if not paths[i].is_file()]
            if not missing:
                continue
            with ZipFile(BytesIO(outer.read(f"{tissue}/{label}.zip"))) as inner:
                (directory / tissue).mkdir(parents=True, exist_ok=True)
                for path in missing:
                    staged.write_bytes(inner.read(f"{label}/{view}/{path.name}"))
                    staged.replace(path)
    return paths
