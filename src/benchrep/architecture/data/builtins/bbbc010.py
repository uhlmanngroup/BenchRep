"""BBBC010, C. elegans whole-well images and individual worm masks."""

import re
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, TypedDict
from zipfile import ZipFile

import numpy as np
import pandas as pd
import tifffile
import torch
from PIL import Image
from rich.progress import track
from scipy import ndimage

from benchrep.architecture.data.datasets import BaseDataset
from benchrep.architecture.data.downloads import DatasetFile, ensure_dataset_file
from benchrep.architecture.data.subsetting import (
    ColumnFilter,
    RandomSubset,
    filter_metadata,
    random_subset,
    warn_missing_inclusions,
)

_SOURCE = "https://data.broadinstitute.org/bbbc/BBBC010"
_IMAGES = "BBBC010_v2_images.zip"
_MASKS = "BBBC010_v1_foreground_eachworm.zip"
_SHA256 = {
    _IMAGES: "77a82c74d12c0707e861d9b324b47e6a74e316aefe25a3501f596c7a80a0b4f4",
    _MASKS: "19b7ceef05d4a21bb3eec9988ee0b61dd0eeb940fb690125f14bb5919ae8ae44",
}
# In the v2 TIFFs, w1 is the SYTOX Orange fluorescence exposure and w2 is transmitted light.
_CHANNELS = {"brightfield": "w2", "sytox": "w1"}
_SHAPE = (520, 696)
_CROP_SIZE = 160


class BBBC010Filters(TypedDict, total=False):
    """Filter whole wells before selecting images or worms."""

    wells: ColumnFilter[str] | None
    treatments: ColumnFilter[Literal["ampicillin", "untreated"]] | None


class BBBC010RandomSubset(RandomSubset, total=False):
    stratify_by: Literal["well", "treatment", "well_label"] | None


class BBBC010Dataset(BaseDataset):
    """Load C. elegans images or masked worm crops with well-level labels.

    All wells contain worms exposed to Enterococcus faecalis. Columns 1–12
    received ampicillin and columns 13–24 were untreated. BenchRep encodes
    the predominant phenotype expected for each control condition in
    ``label``, with 0 for ``mostly_dead`` and 1 for ``mostly_live``. A worm
    inherits its well's label even if its own viability differs.

    Each sample contains a ``torch.uint16`` tensor ``x``, the integer ``label``,
    a stable ``sample_id`` and ``metadata`` with ``well``, ``treatment`` and
    ``well_label``. The image ID is the well (e.g. ``C16``). For crops,
    ``sample_id`` and the additional metadata field ``worm_id`` both use the
    original mask ID (e.g. ``C16_08``).

    Parameters
    ----------
    root:
        Cache directory for the source ZIPs and selected TIFFs.
    sample_level:
        ``"image"`` (default) returns one ``(C, 520, 696)`` image per well.
        ``"worm"`` returns one ``(C, 160, 160)`` crop per instance mask.
        Crops preserve pixel size, center the mask's bounding box and set
        all pixels outside the mask to zero, including padding at image edges.
    channels:
        Distinct channels in tensor order. The default is ``["brightfield"]``.
        Add ``"sytox"`` for SYTOX Orange, a fluorescent marker of compromised
        membrane integrity used in the original survival assay.
    filters:
        Use ``include`` or ``exclude`` under ``wells`` or ``treatments``.
        Disjoint well selections keep worms from the same image together.
    subset:
        Select up to ``max_samples`` images or worms after filtering with
        ``mode: random``. Optionally stratify by ``well``, ``treatment`` or
        ``well_label``. The default seed is 137.
    download:
        Allow downloading the image archive and, for worm samples only,
        the individual mask archive.
    show_progress:
        Show download and extraction progress.

    Notes
    -----
    Per-worm supervision is weak. Scores against these labels measure
    agreement with the well condition. Keep wells disjoint across splits
    and cross-validation folds. The source masks can overlap. Two masks
    (``B21_03`` and ``D09_11``) have distant stray pixels, so their crops use
    the largest connected component.

    [BBBC010](https://bbbc.broadinstitute.org/BBBC010) is available under
    [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
    See [Moy et al. (2009)](https://doi.org/10.1021/cb900084v).
    """

    classes = ("mostly_dead", "mostly_live")

    def __init__(
        self,
        root: str | Path,
        *,
        sample_level: Literal["image", "worm"] = "image",
        channels: Sequence[Literal["brightfield", "sytox"]] | None = None,
        filters: BBBC010Filters | None = None,
        subset: BBBC010RandomSubset | None = None,
        download: bool = False,
        show_progress: bool = True,
    ) -> None:
        super().__init__()
        if sample_level not in ("image", "worm"):
            raise ValueError("sample_level must be 'image' or 'worm'.")
        self.sample_level = sample_level
        self.channels = _resolve_channels(channels)
        root = Path(root).expanduser()

        def cached(name: str) -> Path:
            return ensure_dataset_file(
                DatasetFile(f"{_SOURCE}/{name}", root / name, _SHA256[name]),
                download=download,
                show_progress=show_progress,
            )

        with ExitStack() as stack:
            images = stack.enter_context(ZipFile(cached(_IMAGES)))
            members = _image_members(images)
            samples = _well_annotations(sorted(members))
            self._masks: dict[str, bytes] = {}
            if sample_level == "worm":
                masks = stack.enter_context(ZipFile(cached(_MASKS)))
                names = _mask_members(masks, set(members))
                worms = pd.DataFrame({"worm_id": sorted(names)})
                worms["well"] = worms["worm_id"].str.split("_").str[0]
                samples = samples.merge(worms, on="well", validate="one_to_many")

            selected = _select_samples(samples, filters, subset)
            if sample_level == "worm":
                # Keep the small PNGs compressed. No open ZIP handles go to loader workers.
                self._masks = {key: masks.read(names[key]) for key in selected["worm_id"]}
            self.paths = _prepare_images(
                images, root, members, selected, self.channels, show_progress
            )

        self.metadata = selected
        self.sample_ids = selected["worm_id" if sample_level == "worm" else "well"].tolist()
        self.labels = [self.classes.index(name) for name in selected["well_label"]]

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        metadata = self.metadata.iloc[index].to_dict()
        sample_id = self.sample_ids[index]
        planes = [tifffile.imread(path) for path in self.paths[metadata["well"]]]
        if any(p.shape != _SHAPE or p.dtype != np.uint16 for p in planes):
            raise ValueError(f"Expected uint16 BBBC010 planes of shape {_SHAPE} for {sample_id}.")
        if self.sample_level == "worm":
            image = _worm_crop(planes, self._masks[sample_id], sample_id)
        else:
            image = np.stack(planes)

        return self.validate_sample(
            {
                "x": torch.from_numpy(image),
                "label": self.labels[index],
                "sample_id": sample_id,
                "metadata": metadata,
            }
        )


def _resolve_channels(channels: Sequence[str] | None) -> tuple[str, ...]:
    if channels is None:
        return ("brightfield",)
    if isinstance(channels, str) or not isinstance(channels, Sequence):
        raise TypeError("channels must be a sequence of channel names.")
    if not channels or any(name not in _CHANNELS for name in channels):
        raise ValueError(f"Select one or more channels from {tuple(_CHANNELS)}.")
    if len(set(channels)) != len(channels):
        raise ValueError("Duplicate channels are not allowed.")
    return tuple(channels)


def _image_members(images: ZipFile) -> dict[str, dict[str, str]]:
    """Pair channels by well, ignoring the __MACOSX directory and archive order."""
    pattern = re.compile(r"[^/]+_([A-P](?:0[1-9]|1[0-9]|2[0-4]))_(w[12])_[^/]+\.tif")
    members: dict[str, dict[str, str]] = {}
    for name in images.namelist():
        match = pattern.fullmatch(name)
        if match is None:
            continue
        well, channel = match.groups()
        planes = members.setdefault(well, {})
        if channel in planes:
            raise ValueError(f"Duplicate BBBC010 channel {channel} in {well}.")
        planes[channel] = name
    for well, planes in members.items():
        if set(planes) != set(_CHANNELS.values()):
            raise ValueError(f"Incomplete BBBC010 channel pair in {well}.")
    return members


def _mask_members(masks: ZipFile, wells: set[str]) -> dict[str, str]:
    """Match each source worm ID to a single mask in an imaged well."""
    pattern = re.compile(
        r"BBBC010_v1_foreground_eachworm/(([A-P][0-9]{2})_[0-9]{2})_ground_truth\.png"
    )
    names = {}
    found = set()
    for name in masks.namelist():
        match = pattern.fullmatch(name)
        if match is None:
            continue
        worm_id, well = match.groups()
        if worm_id in names:
            raise ValueError(f"Duplicate BBBC010 mask for {worm_id}.")
        names[worm_id] = name
        found.add(well)
    if found != wells:
        raise ValueError(f"BBBC010 images and masks disagree on wells {sorted(found ^ wells)}.")
    return names


def _well_annotations(wells: list[str]) -> pd.DataFrame:
    """Assign expected phenotypes solely from the BBBC control layout."""
    treated = np.array([int(well[1:]) <= 12 for well in wells], dtype=bool)
    return pd.DataFrame(
        {
            "well": wells,
            "treatment": np.where(treated, "ampicillin", "untreated"),
            "well_label": np.where(treated, "mostly_live", "mostly_dead"),
        }
    )


def _select_samples(
    samples: pd.DataFrame, filters: Mapping[str, Any] | None, subset: Mapping[str, Any] | None
) -> pd.DataFrame:
    options = dict(filters or {})
    rules = {"well": options.pop("wells", None), "treatment": options.pop("treatments", None)}
    if options:
        raise ValueError(f"Unknown filters: {sorted(options)}.")
    selected = filter_metadata(samples, rules)
    if subset is not None:
        sampling = dict(subset)
        if sampling.pop("mode", None) != "random":
            raise ValueError("BBBC010 supports subset mode 'random'.")
        if sampling.get("stratify_by") not in (None, "well", "treatment", "well_label"):
            raise ValueError("stratify_by must be 'well', 'treatment' or 'well_label'.")
        selected = random_subset(selected, **sampling)
    warn_missing_inclusions(selected, rules)
    return selected


def _prepare_images(
    images: ZipFile,
    root: Path,
    members: dict[str, dict[str, str]],
    samples: pd.DataFrame,
    channels: tuple[str, ...],
    show_progress: bool,
) -> dict[str, tuple[Path, ...]]:
    """Extract each requested TIFF once, even when several worms share it."""
    paths = {}
    directory = root / Path(_IMAGES).stem
    directory.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "plane.tif"
        for well in track(
            samples["well"].unique(), description="Preparing wells", disable=not show_progress
        ):
            names = [members[well][_CHANNELS[c]] for c in channels]
            paths[well] = tuple(directory / name for name in names)
            for path in paths[well]:
                if not path.is_file():
                    staged.write_bytes(images.read(path.name))
                    staged.replace(path)
    return paths


def _worm_crop(planes: list[np.ndarray], png: bytes, worm_id: str) -> np.ndarray:
    """Place the same foreground pixels from each plane on a zero-filled canvas."""
    with Image.open(BytesIO(png)) as image:
        mask = np.asarray(image) > 0
    if mask.shape != _SHAPE or not mask.any():
        raise ValueError(f"Invalid BBBC010 mask for {worm_id}, expected nonempty shape {_SHAPE}.")

    y, x = np.nonzero(mask)
    if max(np.ptp(y), np.ptp(x)) >= _CROP_SIZE:
        # B21_03 and D09_11 have three and one distant pixels, respectively.
        components, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        largest = np.bincount(components.ravel())[1:].argmax() + 1
        y, x = np.nonzero(components == largest)
        if max(np.ptp(y), np.ptp(x)) >= _CROP_SIZE:
            raise ValueError(f"BBBC010 worm {worm_id} exceeds the crop size.")

    row = y - y.min() + (_CROP_SIZE - int(np.ptp(y)) - 1) // 2
    col = x - x.min() + (_CROP_SIZE - int(np.ptp(x)) - 1) // 2
    crop = np.zeros((len(planes), _CROP_SIZE, _CROP_SIZE), dtype=np.uint16)
    for channel, plane in enumerate(planes):
        crop[channel, row, col] = plane[y, x]
    return crop
