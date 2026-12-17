"""BBBC037 (Cell Painting Gallery cpg0017), U2OS gene overexpression.

Source and labels: https://bbbc.broadinstitute.org/BBBC037
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd
import tifffile
import torch

from benchrep.architecture.data.datasets import BaseDataset
from benchrep.architecture.data.downloads import DatasetFile, ensure_dataset_files
from benchrep.architecture.data.subsetting import (
    ColumnFilter,
    RandomSubset,
    filter_metadata,
    hierarchical_subset,
    random_subset,
    warn_missing_inclusions,
)

_GALLERY = "https://cellpainting-gallery.s3.amazonaws.com"
_WORKSPACE = f"{_GALLERY}/cpg0017-rohban-pathways/broad/workspace"
_BATCH = "2013_10_11_SIGMA2_Pilot"
_CHANNELS = ("DNA", "ER", "RNA", "AGP", "Mito")  # TIFF order w1 through w5

# Five replicate plates. The original analysis excluded plate 41749 as an outlier.
_PLATE_SHA256 = {
    "41744": "27c8ec262a84a7c582cf67c9290fd00074e23f6ea3d42d262c2df69079c9a9d7",
    "41754": "1f47d0f233869104db11b39491e71ab1c0651297e1ad115c07dc08468eae0293",
    "41755": "5aeb2c91ecf078b8989fd6600c10a5da6684561cc208134bbe38e7ce7d9aecf8",
    "41756": "e11f3a3b2a0bbff824a2ab8bd7566c729fb82711f91981bb3033b1e3edc10592",
    "41757": "fdbe8edeeee2bee38c31972d4b697c144af7328e80f6a11c6298a15cf511db8a",
}


class BBBC037Filters(TypedDict, total=False):
    """Select Cell Painting fields by annotation status and well metadata."""

    selection: Literal["annotated", "annotated_and_controls", "all"]
    plates: ColumnFilter[Literal["41744", "41754", "41755", "41756", "41757"]] | None
    pathways: ColumnFilter[str] | None
    genes: ColumnFilter[str] | None
    constructs: ColumnFilter[str] | None


class BBBC037RandomSubset(RandomSubset, total=False):
    stratify_by: Literal["plate", "pathway", "gene", "construct", "well"] | None


class BBBC037HierarchicalSubset(TypedDict):
    """Set exact quotas within each selected parent group."""

    mode: Literal["hierarchical"]
    n_pathways: NotRequired[int | None]
    genes_per_pathway: NotRequired[int | None]
    constructs_per_gene: NotRequired[int | None]
    wells_per_construct: NotRequired[int | None]
    fovs_per_well: NotRequired[int | None]
    seed: NotRequired[int]


class BBBC037Dataset(BaseDataset):
    """Load Cell Painting fields from a human U2OS gene overexpression screen.

    Researchers introduced open reading frame (ORF) constructs into U2OS cells
    to compare the morphological effects of different genes and alleles.
    Each sample covers an entire field of view (FOV). Its annotations describe
    the perturbation in the well. Individual cells have no separate labels.

    Each sample is a dictionary containing a ``torch.uint16`` tensor under
    ``"x"`` with shape ``(C, 1080, 1080)`` and the original TIFF intensities.
    ``"label"`` is the index of the well's pathway in the sorted list of all
    29 annotated pathways (0–28), or -1 if unknown. The label mapping stays
    fixed across subsets. ``"sample_id"`` combines plate, well, and site.

    ``"metadata"`` contains ``plate``, ``well``, ``well_id`` (<plate>:<well>),
    ``site``, ``well_role`` (Treated, CTRL, or Untreated), ``gene``,
    ``construct``, ``broad_sample``, and ``pathway`` (associated
    biological pathway). Missing annotations are empty strings.

    Parameters
    ----------
    root:
        Directory for the plate manifests, plate map, pathway annotations
        and individual channel TIFFs.
    channels:
        Case-sensitive channel names in tensor order. The default order is
        ``DNA`` (nuclei), ``ER`` (endoplasmic reticulum), ``RNA`` (nucleoli
        and cytoplasmic RNA), ``AGP`` (actin, Golgi and plasma membrane)
        and ``Mito`` (mitochondria).
    filters:
        Set ``selection`` to ``"annotated"`` (default) for 9,251 fields from
        1,028 wells covering 205 constructs, 148 genes, and 29 pathways.
        ``"annotated_and_controls"`` adds ``CTRL`` and ``Untreated`` wells
        (11,906 fields in 1,323 wells). ``"all"`` also includes unannotated
        treatments (17,261 fields in 1,918 wells). For supervised training,
        exclude or explicitly handle samples with ``label=-1``.

        Restrict ``plates``, ``pathways``, ``genes``, or ``constructs`` with
        ``include`` or ``exclude``. All filters apply together, so including
        specific pathways removes controls. Use plate IDs as strings and
        construct names from ``pert_name``.
    subset:
        Apply after filtering. In ``random`` mode, set ``max_samples`` and
        optionally stratify by ``plate``, ``pathway``, ``gene``, ``construct``
        or ``well``. In ``hierarchical`` mode, set exact quotas for pathways,
        genes, Broad sample IDs, replicate wells and fields. For example,
        ``{"mode": "hierarchical", "fovs_per_well": 2}`` selects 2,056
        fields with the default filters. Both modes default to seed 137.
    download:
        Allow fetching missing files. BenchRep reads the metadata first,
        then downloads one TIFF per selected field and channel. Allow about
        2.23 MiB per TIFF or 101 GiB for all five channels of the default
        annotated selection.
    max_workers:
        Maximum number of concurrent file preparation workers (default 8).
    show_progress:
        Show file preparation progress, including cache hits.

    Notes
    -----
    Set the encoder's ``input_shape`` to the transformed image shape without
    the batch dimension. For example, selecting ``["DNA", "Mito"]`` and
    cropping to 128 × 128 gives ``(2, 128, 128)``.

    The five replicate plates (41744, 41754, 41755, 41756 and 41757) share
    a well layout. Each well has nine fields except ``41744:a06``, which
    has eight. Counts precede datamodule partitioning. For a holdout, use
    disjoint plate filters to test generalization to another replicate,
    or disjoint gene filters to test generalization to unseen genes.

    [BBBC037v1](https://bbbc.broadinstitute.org/BBBC037) provides the pathway
    annotations. The images and plate metadata come from Cell Painting Gallery
    ``cpg0017-rohban-pathways``. The data are available under
    [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
    See [Rohban et al. (2017)](https://doi.org/10.7554/eLife.24060).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        channels: Sequence[Literal["DNA", "ER", "RNA", "AGP", "Mito"]] | None = None,
        filters: BBBC037Filters | None = None,
        subset: BBBC037RandomSubset | BBBC037HierarchicalSubset | None = None,
        download: bool = False,
        max_workers: int = 8,
        show_progress: bool = True,
    ) -> None:
        super().__init__()
        root = Path(root).expanduser()
        self.channels = _resolve_channels(channels)

        # Specify the source URL, local path, and expected checksum for each metadata file.
        tables = _metadata_files(root / "metadata")

        # Verify cached metadata files and download missing or invalid ones if permitted.
        ensure_dataset_files(
            list(tables.values()),
            download=download,
            max_workers=max_workers,
            show_progress=show_progress,
        )

        # Merge plate manifests, the plate map, and pathway annotations into one row per FOV.
        fields = _build_fov_index(tables)

        # Apply filters and subsetting before requesting any TIFFs.
        selected = _select_fovs(fields, filters, subset)

        # Select TIFF URL columns in the requested channel order.
        columns = [f"URL_Orig{name}" for name in self.channels]
        image_dir = root / "images"
        images = []
        self.paths: list[tuple[Path, ...]] = []

        # Build a flat list of files for downloading and group their local
        # paths by FOV for sample retrieval in __getitem__.
        for row in selected[columns].itertuples(index=False, name=None):
            planes = [_image_file(image_dir, uri) for uri in row]
            images.extend(planes)
            self.paths.append(tuple(plane.path for plane in planes))

        # Verify or download the selected TIFFs. Download order doesn't matter.
        ensure_dataset_files(
            images, download=download, max_workers=max_workers, show_progress=show_progress
        )

        self.labels = selected["label"].tolist()
        # Keep URLs out of batches. PyTorch can collate missing annotations as strings.
        metadata = [
            "plate",
            "well",
            "well_id",
            "site",
            "pathway",
            "gene",
            "construct",
            "broad_sample",
            "well_role",
        ]
        self.metadata = selected[metadata].fillna("")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        metadata = self.metadata.iloc[index].to_dict()

        # Load one 2D TIFF per channel for this FOV, preserving channel order.
        planes = [tifffile.imread(path) for path in self.paths[index]]
        if any(plane.ndim != 2 for plane in planes):
            raise ValueError(f"Expected 2D BBBC037 images at index {index}.")

        # Stack channels into a (C, H, W) tensor and derive a sample ID
        # that remains stable across different subsets of the dataset.
        return self.validate_sample(
            {
                "x": torch.from_numpy(np.stack(planes)),
                "label": self.labels[index],
                "sample_id": f"{metadata['plate']}_{metadata['well']}_s{metadata['site']}",
                "metadata": metadata,
            }
        )


def _resolve_channels(channels: Sequence[str] | None) -> tuple[str, ...]:
    """Use the acquisition order by default and preserve any explicit channel order."""
    if channels is None:
        return _CHANNELS
    if isinstance(channels, str) or not isinstance(channels, Sequence):
        raise TypeError("channels must be a sequence of channel names.")
    if not channels:
        raise ValueError("Select at least one channel.")
    for name in channels:
        if name not in _CHANNELS:
            raise ValueError(f"Unknown channel {name!r}. Choose from {_CHANNELS}.")
    if len(set(channels)) != len(channels):
        raise ValueError("Duplicate channel names are not allowed.")
    return tuple(channels)


def _metadata_files(directory: Path) -> dict[str, DatasetFile]:
    """Describe the seven metadata files without reading or downloading them.

    Each plate ID maps to a manifest of fields and channel URLs. All five
    plates share the well layout and the table of pathway annotations.
    The downloader checks each file against its expected SHA-256 hash.
    """
    files = {
        "labels": DatasetFile(
            "https://data.broadinstitute.org/bbbc/BBBC037/BBBC037_v1_DatasetGroundTruth.csv",
            directory / "BBBC037_v1_DatasetGroundTruth.csv",
            "fcdcb7ecde03b8da21b4a945f290eb62059a0b9d79ee65aaaaa677d6070e0d79",
        ),
        "layout": DatasetFile(
            f"{_WORKSPACE}/metadata/platemaps/{_BATCH}/platemap/TAORF_REFERENCE_SET.txt",
            directory / "TAORF_REFERENCE_SET.txt",
            "d9b296b4046e623e402c48c07c235699ef097981fcd0c647eb43de1dba112597",
        ),
    }
    for plate, checksum in _PLATE_SHA256.items():
        files[plate] = DatasetFile(
            f"{_WORKSPACE}/load_data_csv/{_BATCH}/{plate}/load_data.csv",
            directory / plate / "load_data.csv",
            checksum,
        )
    return files


def _build_fov_index(files: Mapping[str, DatasetFile]) -> pd.DataFrame:
    """Build one row per field of view across the five replicate plates.

    Well position links each field to the shared plate layout. The Broad
    sample ID then links the construct to its pathway. Both joins retain
    every field, including controls and unannotated treatments, which get
    label -1. Selection happens after the pathway IDs have been assigned.
    """
    fields = pd.concat(
        [pd.read_csv(files[plate].path, dtype=str) for plate in _PLATE_SHA256],
        ignore_index=True,
    ).rename(columns={"Metadata_Plate": "plate", "Metadata_Well": "well", "Metadata_Site": "site"})

    key = ["plate", "well", "site"]
    if fields[key].isna().any().any() or fields.duplicated(key).any():
        raise ValueError("BBBC037 requires complete, unique (plate, well, site) keys.")
    fields["well_id"] = fields["plate"] + ":" + fields["well"]

    # The layout is shared, so the well position alone identifies each treatment.
    wells = pd.read_csv(files["layout"].path, sep="\t", dtype=str).rename(
        columns={
            "well_position": "well",
            "gene_name": "gene",
            "pert_name": "construct",
            "ASSAY_WELL_ROLE": "well_role",
        }
    )
    fields = fields.merge(wells, on="well", how="left", validate="many_to_one")
    if fields["well_role"].isna().any():
        raise ValueError("BBBC037 has fields without a mapped well role.")

    labels = pd.read_csv(
        files["labels"].path, dtype=str, usecols=["Metadata_broad_sample", "Metadata_moa"]
    ).rename(columns={"Metadata_broad_sample": "broad_sample", "Metadata_moa": "pathway"})
    fields = fields.merge(labels, on="broad_sample", how="left", validate="many_to_one")

    # Encode before filtering so training and held-out plates agree on class IDs.
    fields["label"] = pd.factorize(fields["pathway"], sort=True)[0]
    return fields.sort_values(key, ignore_index=True)


def _select_fovs(
    fields: pd.DataFrame,
    filters: Mapping[str, Any] | None = None,
    subset: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply the filters, then sample from the remaining fields of view.

    Validate explicit names against the full screen, then intersect the
    matching rows with the requested selection. Warn if a requested value
    disappears from the final subset.
    """
    options = dict(filters or {})
    selection = options.pop("selection", "annotated")
    if selection not in ("annotated", "annotated_and_controls", "all"):
        raise ValueError("selection must be 'annotated', 'annotated_and_controls', or 'all'.")
    rules = {
        "plate": options.pop("plates", None),
        "pathway": options.pop("pathways", None),
        "gene": options.pop("genes", None),
        "construct": options.pop("constructs", None),
    }
    if options:
        raise ValueError(f"Unknown filters: {sorted(options)}.")

    selected = filter_metadata(fields, rules)
    if selection != "all":
        keep = selected["pathway"].notna()
        if selection == "annotated_and_controls":
            keep |= selected["well_role"].isin(["CTRL", "Untreated"])
        selected = selected.loc[keep].reset_index(drop=True)
        if selected.empty:
            raise ValueError(f"No fields satisfy the filters with selection={selection!r}.")
    if subset is not None:
        selected = _sample_fovs(selected, subset)
    warn_missing_inclusions(selected, rules)
    return selected


def _sample_fovs(fields: pd.DataFrame, subset: Mapping[str, Any]) -> pd.DataFrame:
    """Sample a total number of fields or enforce quotas within each group.

    Random sampling can stratify on one column. Hierarchical sampling follows
    pathways, genes, constructs, wells, and sites in order. Controls lack both
    pathway and Broad sample IDs, so only the fields-per-well quota applies
    when the selection contains controls.
    """
    options = dict(subset)
    mode = options.pop("mode", None)
    seed = options.pop("seed", 137)
    if mode == "random":
        column = options.pop("stratify_by", None)
        if column not in (None, "plate", "pathway", "gene", "construct", "well"):
            raise ValueError(f"Unknown stratification field {column!r}.")
        if column == "well":
            column = "well_id"  # Well positions repeat across plates.
        if "max_samples" not in options:
            raise ValueError("Random sampling requires max_samples.")
        max_samples = options.pop("max_samples")
        if options:
            raise ValueError(f"Unknown random sampling options: {sorted(options)}.")
        return random_subset(fields, max_samples=max_samples, stratify_by=column, seed=seed)

    if mode != "hierarchical":
        raise ValueError("Subset mode must be 'random' or 'hierarchical'.")

    # Count constructs by their unique Broad IDs, not their display names.
    levels = {
        "pathway": options.pop("n_pathways", None),
        "gene": options.pop("genes_per_pathway", None),
        "broad_sample": options.pop("constructs_per_gene", None),
        "well_id": options.pop("wells_per_construct", None),
        "site": options.pop("fovs_per_well", None),
    }
    if options:
        raise ValueError(f"Unknown hierarchical options: {sorted(options)}.")

    # Only pathway and broad_sample can be missing in these manifests.
    # Sampling fields within wells requires neither, so it works for controls too.
    needs_pathway = levels["pathway"] is not None or levels["gene"] is not None
    needs_construct = levels["broad_sample"] is not None or levels["well_id"] is not None
    if needs_pathway and fields["pathway"].isna().any():
        raise ValueError(
            "Pathway and gene quotas require known pathways. Use selection='annotated'."
        )
    if needs_construct and fields["broad_sample"].isna().any():
        raise ValueError(
            "Construct and well quotas require a broad_sample ID. Exclude control wells."
        )
    return hierarchical_subset(fields, levels=levels, seed=seed)


def _image_file(directory: Path, uri: str) -> DatasetFile:
    """Map a channel's S3 URI to an HTTPS URL and a local TIFF path.

    Keep the original plate directory and filename. Check both before
    using values from the manifest to construct a path in the image cache.
    """
    prefix = "s3://cellpainting-gallery/"
    if not uri.startswith(prefix):
        raise ValueError(f"Unexpected Cell Painting Gallery URI: {uri!r}")
    _, plate, filename = uri.rsplit("/", 2)
    if (
        plate not in _PLATE_SHA256
        or not filename.endswith(".tif")
        or any(c in filename for c in "\\:?#")
    ):
        raise ValueError(f"Invalid BBBC037 image URI: {uri!r}")
    return DatasetFile(uri.replace(prefix, f"{_GALLERY}/", 1), directory / plate / filename)
