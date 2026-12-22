"""Exercise BBBC037 with a tiny local screen, without network access."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import tifffile
from pydantic import ValidationError
from torch.utils.data import default_collate

from benchrep.architecture.data import BBBC037Dataset
from benchrep.architecture.data.builtins import bbbc037
from benchrep.architecture.models.composite import extract_composite_batch_fields
from benchrep.assembly.builders.data_builder import build_dataset
from benchrep.assembly.resolvers.composite_model_resolver import (
    CompositeModelDeclarationsSpec,
    CompositeModelSpec,
)
from benchrep.assembly.schemas import BBBC037DatasetConfig


@pytest.fixture
def screen(tmp_path, monkeypatch):
    """Use the real cache layout with synthetic manifests in place of the published files."""
    files = bbbc037._metadata_files(tmp_path / "metadata")
    for file in files.values():
        file.path.parent.mkdir(parents=True, exist_ok=True)
    files["layout"].path.write_text(
        "well_position\tgene_name\tpert_name\tbroad_sample\tASSAY_WELL_ROLE\n"
        "A01\tG1\tG1_WT\tid1\tTreated\n"
        "A02\tG2\tG2_WT\tid2\tTreated\n"
        "A03\tEMPTY\tEMPTY_\t\tUntreated\n"
        "A04\teGFP\teGFP_CTRL\t\tCTRL\n"
        "A05\tG3\tG3_WT\tid3\tTreated\n"
    )
    files["labels"].path.write_text("Metadata_broad_sample,Metadata_moa\nid1,WNT\nid2,MAPK\n")
    for plate in bbbc037._PLATE_SHA256:
        rows = []
        for well in ("A01", "A02", "A03", "A04", "A05"):
            base = f"s3://cellpainting-gallery/images/{plate}/{well}"
            rows.append(f"{plate},{well},1,{base}_DNA.tif,{base}_RNA.tif")
        files[plate].path.write_text(
            "Metadata_Plate,Metadata_Well,Metadata_Site,URL_OrigDNA,URL_OrigRNA\n" + "\n".join(rows)
        )

    # The synthetic files have different hashes. Still exercise the real file cache.
    local = {key: replace(file, sha256=None) for key, file in files.items()}
    monkeypatch.setattr(bbbc037, "_metadata_files", lambda directory: local)
    return tmp_path


def test_composite_reads_plate_from_nested_screen_metadata(screen):
    plates = ["41744", "41754"]
    for plate in plates:
        folder = screen / "images" / plate
        folder.mkdir(parents=True)
        tifffile.imwrite(folder / "A01_DNA.tif", np.ones((4, 6), dtype=np.uint16))
    dataset = BBBC037Dataset(
        root=screen, channels=["DNA"], show_progress=False,
        filters={"plates": {"include": plates}, "genes": {"include": ["G1"]}},
    )
    batch = default_collate([dataset[0], dataset[1]])
    declarations = CompositeModelDeclarationsSpec(
        model_input_roles_by_name={"x": "sample_image"},
        batch_metadata_roles_by_name={"sample_id": "index", "plate": "group"},
        model_output_roles_by_name={"z": "embedding_vector"},
    )
    inputs, annotations = extract_composite_batch_fields(
        batch=batch, model_spec=CompositeModelSpec(declarations, {}, {}),
    )
    assert set(inputs) == {"x"}
    assert annotations == {"sample_id": ["41744_A01_s1", "41754_A01_s1"], "plate": plates}


def test_builder_preserves_channels_metadata_and_global_label(screen):
    # Only the requested field and channels exist locally.
    plate = screen / "images" / "41754"
    plate.mkdir(parents=True)
    for name, value in [("RNA", 700), ("DNA", 21)]:
        tifffile.imwrite(plate / f"A01_{name}.tif", np.full((4, 6), value, dtype=np.uint16))

    config = BBBC037DatasetConfig.model_validate(
        {
            "name": "bbbc037",
            "params": {
                "root": str(screen),
                "channels": ["RNA", "DNA"],
                "filters": {"plates": {"include": ["41754"]}, "genes": {"include": ["G1"]}},
                "show_progress": False,
            },
        }
    )
    dataset = build_dataset(dataset_config=config)
    assert isinstance(dataset, BBBC037Dataset)
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["sample_id"] == "41754_A01_s1"
    assert sample["label"] == 1  # MAPK is class 0 even though it was filtered out.
    assert sample["metadata"] == {
        "plate": "41754",
        "well": "A01",
        "well_id": "41754:A01",
        "site": "1",
        "gene": "G1",
        "construct": "G1_WT",
        "broad_sample": "id1",
        "pathway": "WNT",
        "well_role": "Treated",
    }
    x = sample["x"].numpy()
    assert x.shape == (2, 4, 6)
    assert x.dtype == np.uint16
    assert x[:, 0, 0].tolist() == [700, 21]


@pytest.mark.parametrize(
    "selection, wells",
    [
        (None, ["A01", "A02"]),
        ("annotated", ["A01", "A02"]),
        ("annotated_and_controls", ["A01", "A02", "A03", "A04"]),
        ("all", ["A01", "A02", "A03", "A04", "A05"]),
    ],
)
def test_selection_preserves_pathway_labels_and_distinguishes_controls(screen, selection, wells):
    plate = screen / "images" / "41744"
    plate.mkdir(parents=True)
    for well in wells:
        tifffile.imwrite(plate / f"{well}_DNA.tif", np.zeros((4, 6), dtype=np.uint16))
    filters = {"plates": {"include": ["41744"]}}
    if selection is not None:
        filters["selection"] = selection
    config = BBBC037DatasetConfig(
        params={
            "root": str(screen),
            "channels": ["DNA"],
            "filters": filters,
            "show_progress": False,
        }
    )
    dataset = build_dataset(dataset_config=config)
    assert dataset.metadata["well"].tolist() == wells
    assert dataset.labels[:2] == [1, 0]
    for i in range(2, len(dataset)):
        sample = dataset[i]
        assert sample["label"] == -1
        assert sample["metadata"]["pathway"] == ""


def test_controls_respect_explicit_filters(screen):
    fields = bbbc037._build_fov_index(bbbc037._metadata_files(screen / "metadata"))
    filters = {"selection": "annotated_and_controls", "pathways": {"include": ["WNT"]}}
    assert bbbc037._select_fovs(fields, filters)["well"].tolist() == ["A01"] * 5
    with pytest.raises(ValueError, match="annotated_and_controls"):
        bbbc037._select_fovs(
            fields, {"selection": "annotated_and_controls", "genes": {"include": ["G3"]}}
        )


@pytest.mark.parametrize("selection", ["controls", True, None])
def test_invalid_selection_rejected_by_schema_and_dataset(screen, selection):
    filters = {"selection": selection}
    with pytest.raises(ValidationError, match="selection"):
        BBBC037DatasetConfig(params={"root": str(screen), "filters": filters})
    with pytest.raises(ValueError, match="selection"):
        BBBC037Dataset(screen, filters=filters, show_progress=False)


@pytest.mark.parametrize("channels", [[], ["RNA", "RNA"], ["unknown"]])
def test_invalid_channels_fail_before_downloading(tmp_path, channels):
    with pytest.raises(ValueError, match="channel"):
        BBBC037Dataset(tmp_path, channels=channels)


def test_well_stratification_distinguishes_replicates(screen):
    # Only two well positions, but ten distinct annotated wells across plates.
    with pytest.raises(ValueError, match="Cannot represent all 10 groups"):
        BBBC037Dataset(
            screen,
            show_progress=False,
            subset={"mode": "random", "max_samples": 2, "stratify_by": "well"},
        )


def test_controls_can_be_sampled_by_well():
    fields = pd.DataFrame(
        [
            ("WNT", "GSK3B", "id1", "P:A01", "1", "Treated"),
            (None, "EMPTY", None, "P:A02", "1", "Untreated"),
            (None, "EMPTY", None, "P:A02", "2", "Untreated"),
        ],
        columns=["pathway", "gene", "broad_sample", "well_id", "site", "well_role"],
    )
    select = bbbc037._select_fovs
    assert select(fields)["well_id"].tolist() == ["P:A01"]
    filters = {"selection": "annotated_and_controls"}
    result = select(fields, filters=filters, subset={"mode": "hierarchical", "fovs_per_well": 1})
    assert result["well_id"].tolist() == ["P:A01", "P:A02"]
    with pytest.raises(ValueError, match="broad_sample"):
        select(fields, filters=filters, subset={"mode": "hierarchical", "wells_per_construct": 1})
    with pytest.raises(ValueError, match="selection='annotated'"):
        select(fields, filters=filters, subset={"mode": "hierarchical", "n_pathways": 1})
