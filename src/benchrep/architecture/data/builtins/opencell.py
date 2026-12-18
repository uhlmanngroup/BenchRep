"""OpenCell live-cell protein localization in HEK293T cells."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
import pandas as pd
import tifffile
import torch

from benchrep.architecture.data.datasets import BaseDataset
from benchrep.architecture.data.downloads import DatasetFile, ensure_dataset_file, ensure_dataset_files
from benchrep.architecture.data.subsetting import (
    ColumnFilter,
    RandomSubset,
    filter_metadata,
    random_subset,
    warn_missing_inclusions,
)

_IMAGES = "https://czb-opencell.s3.amazonaws.com/microscopy/raw"
_INDEX = "opencell.metadata.formatted.csv"
_INDEX_URL = f"https://czi-subcell-public.s3.amazonaws.com/opencell-processed/{_INDEX}"
_INDEX_SHA256 = "5ce4ccb4ed9a0773d884c618d7a0db36ecea173d956eb12cf46d135fdabac8d7"
_CHANNELS = ("DNA", "protein")


class OpenCellFilters(TypedDict, total=False):
    """Select fields by gene symbol or prominent localization."""

    genes: ColumnFilter[str] | None
    localizations: ColumnFilter[str] | None


class OpenCellRandomSubset(RandomSubset, total=False):
    stratify_by: Literal["gene", "localization"] | None


class OpenCellDataset(BaseDataset):
    """Load 2D maximum intensity projections of live HEK293T cells from OpenCell.

    Each field of view (FOV) shows a cell line expressing one endogenously
    tagged protein. BenchRep uses the original OpenCell TIFFs and the
    [SubCell metadata](https://github.com/czi-ai/subcell-evaluation-data)
    to identify FOVs and their protein-level localization annotations.

    The 4,162 eligible FOVs span 868 genes with exactly one grade 3
    (very prominent) localization. We omit 2,112 fields with multiple
    grade 3 annotations and 27 with none. Weaker localizations may coexist.
    The integer ``label`` indexes the 17 localization names in ``classes``,
    sorted alphabetically before any filtering or sampling.

    Each sample contains a ``torch.uint16`` image ``x`` of shape
    ``(C, 600, 600)``, the field ID as ``sample_id``, ``label`` and
    ``metadata`` with ``gene``, ``ensembl_id``, ``fov_id`` and ``localization``.
    SubCell matched annotations by gene symbol. The Ensembl ID comes from
    the image filename and can differ from the ID in the annotation table.

    Parameters
    ----------
    root:
        Cache directory for the metadata CSV and selected projections.
    channels:
        Distinct channels in tensor order. The default is ``["DNA", "protein"]``
        for Hoechst-stained nuclei and the tagged protein.
    filters:
        Use ``include`` or ``exclude`` under ``genes`` or ``localizations``.
        Use disjoint gene selections to assess generalization to unseen proteins.
    subset:
        Use ``mode: random`` and ``max_samples`` to limit the number of fields.
        Optionally stratify by ``gene`` or ``localization``. The default seed is 137.
    download:
        Fetch the index and only the selected projections if missing.
        Each TIFF contains both channels regardless of channel selection.
    max_workers:
        Number of concurrent file downloads or cache checks.
    show_progress:
        Show download progress.

    Notes
    -----
    [OpenCell](https://opencell.sf.czbiohub.org/download) images and the
    SubCell evaluation data are available under
    [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
    See [Cho et al. (2022)](https://doi.org/10.1126/science.abi6983).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        channels: Sequence[Literal["DNA", "protein"]] | None = None,
        filters: OpenCellFilters | None = None,
        subset: OpenCellRandomSubset | None = None,
        download: bool = False,
        max_workers: int = 8,
        show_progress: bool = True,
    ) -> None:
        super().__init__()
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer.")
        if channels is None:
            channels = _CHANNELS
        if isinstance(channels, str) or not channels or any(c not in _CHANNELS for c in channels):
            raise ValueError("Select one or both OpenCell channels: 'DNA', 'protein'.")
        if len(set(channels)) != len(channels):
            raise ValueError("Duplicate channels are not allowed.")
        self.channels = tuple(channels)
        self._planes = [_CHANNELS.index(c) for c in self.channels]

        root = Path(root).expanduser()
        index = ensure_dataset_file(
            DatasetFile(_INDEX_URL, root / _INDEX, _INDEX_SHA256),
            download=download,
            show_progress=show_progress,
        )
        fields = _field_index(index)
        # Keep IDs fixed even if the prediction set contains fewer classes.
        self.classes = tuple(sorted(fields["localization"].unique()))
        selected = _select_fields(fields, filters, subset)

        images = []
        for row in selected.itertuples():
            target = f"{row.gene}_{row.ensembl_id}"
            filename = f"{row.stem}_proj.tif"
            images.append(DatasetFile(f"{_IMAGES}/{target}/{filename}", root / "images" / filename))
        ensure_dataset_files(
            images, download=download, max_workers=max_workers, show_progress=show_progress
        )

        self.paths = [image.path for image in images]
        self.sample_ids = selected["fov_id"].tolist()
        self.labels = [self.classes.index(name) for name in selected["localization"]]
        self.metadata = selected.drop(columns="stem")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image = tifffile.imread(self.paths[index])
        if image.shape != (2, 600, 600) or image.dtype != np.uint16:
            raise ValueError(f"Expected a (2, 600, 600) uint16 projection at {self.paths[index]}.")
        return self.validate_sample(
            {
                "x": torch.from_numpy(image[self._planes]),
                "label": self.labels[index],
                "sample_id": self.sample_ids[index],
                "metadata": self.metadata.iloc[index].to_dict(),
            }
        )


def _field_index(index: Path) -> pd.DataFrame:
    """Collapse SubCell crop rows to their parent OpenCell fields before selection."""
    columns = {
        "image_id": "fov_id",
        "gene_names": "gene",
        "ensembl_ids": "ensembl_id",
        "locations": "localization",
    }
    fields = pd.read_csv(
        index, usecols=[*columns, "resized_image_name"], dtype=str, keep_default_na=False
    ).rename(columns=columns)
    # A crop filename ends in _crop_<cell ID>_resized.png. Restore the
    # projection stem including the cell line ID, which the FOV ID omits.
    fields["stem"] = fields.pop("resized_image_name").str.split("_crop_", n=1).str[0]
    fields = fields.drop_duplicates()
    if fields["fov_id"].duplicated().any():
        raise ValueError("Conflicting OpenCell metadata for the same FOV.")
    ids = fields["stem"].str.extract(
        r"^OC-FOV_(?P<gene>[A-Za-z0-9-]+)_(?P<ensembl_id>ENSG[0-9]+)_CID[0-9]+_(?P<fov_id>FID[0-9]+)$"
    )
    if ids.isna().any().any() or not ids.eq(fields[ids.columns]).all().all():
        raise ValueError("OpenCell filenames disagree with the gene or FOV identifiers.")

    # 'locations' contains only grade 3 annotations, separated by semicolons.
    loc = fields["localization"]
    single = loc.ne("") & ~loc.str.contains(";", regex=False)
    return fields.loc[single].sort_values("fov_id", ignore_index=True)


def _select_fields(
    fields: pd.DataFrame, filters: OpenCellFilters | None, subset: OpenCellRandomSubset | None
) -> pd.DataFrame:
    options = dict(filters or {})
    rules = {"gene": options.pop("genes", None), "localization": options.pop("localizations", None)}
    if options:
        raise ValueError(f"Unknown filters: {sorted(options)}.")
    selected = filter_metadata(fields, rules)
    if subset is not None:
        sampling = dict(subset)
        if sampling.pop("mode", None) != "random":
            raise ValueError("OpenCell supports subset mode 'random'.")
        if sampling.get("stratify_by") not in (None, "gene", "localization"):
            raise ValueError("stratify_by must be 'gene' or 'localization'.")
        selected = random_subset(selected, **sampling)
    warn_missing_inclusions(selected, rules)
    return selected
