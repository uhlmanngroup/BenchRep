import numpy as np
import pandas as pd
import pytest

import warnings

from benchrep.architecture.data.subsetting import (
    _stratified_counts,
    filter_metadata,
    hierarchical_subset,
    random_subset,
    warn_missing_inclusions,
)


@pytest.fixture
def uneven_hierarchy() -> pd.DataFrame:
    """Two pathways with two genes each, but A2 has only one site."""
    return pd.DataFrame(
        [
            ("A", "A1", 1),
            ("A", "A1", 2),
            ("A", "A2", 1),
            ("B", "B1", 1),
            ("B", "B1", 2),
            ("B", "B2", 1),
            ("B", "B2", 2),
        ],
        columns=["pathway", "gene", "site"],
    )


def test_hierarchical_subset_skips_ineligible_pathways(
    uneven_hierarchy,
):
    """Only pathway B can satisfy all three sampling requirements."""
    selected = hierarchical_subset(
        uneven_hierarchy,
        levels={"pathway": 1, "gene": 2, "site": 2},
    )

    expected = uneven_hierarchy.loc[
        uneven_hierarchy["pathway"] == "B"
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(selected, expected)


def test_hierarchical_subset_reports_insufficient_representation(
    uneven_hierarchy,
):
    """Requiring both pathways must fail because A2 lacks a second site."""
    with pytest.raises(ValueError, match="gene='A2'"):
        hierarchical_subset(
            uneven_hierarchy,
            levels={"pathway": None, "gene": 2, "site": 2},
        )


def test_hierarchical_subset_skips_ineligible_genes(
    uneven_hierarchy,
):
    """Both pathways qualify when only one eligible gene is required."""
    selected = hierarchical_subset(
        uneven_hierarchy,
        levels={"pathway": None, "gene": 1, "site": 2},
    )

    # Both pathways must be retained.
    assert len(selected) == 4
    assert set(selected["pathway"]) == {"A", "B"}

    # A1 is the only eligible gene in pathway A.
    assert set(selected.loc[selected["pathway"] == "A", "gene"]) == {"A1"}

    # Each pathway must contribute exactly one gene and two sites.
    assert (selected.groupby("pathway")["gene"].nunique() == 1).all()
    assert (selected.groupby("pathway")["site"].nunique() == 2).all()


def test_hierarchical_subset_is_reproducible(uneven_hierarchy):
    """Identical seeds must produce identical selections."""
    levels = {"pathway": 1, "gene": 1, "site": 1}

    first = hierarchical_subset(uneven_hierarchy, levels=levels, seed=137)
    second = hierarchical_subset(uneven_hierarchy, levels=levels, seed=137)

    pd.testing.assert_frame_equal(first, second)


def test_hierarchical_subset_handles_noncontiguous_indices(
    uneven_hierarchy,
):
    """Sampling must use row positions independently of index labels."""
    # Simulate prior filtering by removing A2, leaving a gap in the index.
    filtered = uneven_hierarchy.drop(index=2)

    selected = hierarchical_subset(
        filtered,
        levels={"pathway": None, "gene": None, "site": 1},
    )

    # Retain one site per remaining gene in the original row order.
    assert selected["gene"].tolist() == ["A1", "B1", "B2"]
    assert selected.index.equals(pd.RangeIndex(3))


def test_hierarchical_subset_retains_all_rows(uneven_hierarchy):
    """Unrestricted sampling must preserve the entire population."""
    selected = hierarchical_subset(
        uneven_hierarchy,
        levels={"pathway": None, "gene": None, "site": None},
    )

    pd.testing.assert_frame_equal(selected, uneven_hierarchy)

@pytest.mark.parametrize(
    ("levels", "message"),
    [
        ({}, "at least one level"),
        ({"unknown": 1}, "Unknown hierarchy column"),
        ({"gene": 0}, "positive integer"),
        ({"gene": -1}, "positive integer"),
        ({"gene": 1.5}, "positive integer"),
        ({"gene": True}, "positive integer"),
    ],
)
def test_hierarchical_subset_rejects_invalid_levels(
    uneven_hierarchy, levels, message,
):
    with pytest.raises(ValueError, match=message):
        hierarchical_subset(uneven_hierarchy, levels=levels)


@pytest.mark.parametrize("seed", [-1, 1.5, True, None])
def test_hierarchical_subset_rejects_invalid_seed(
    uneven_hierarchy, seed,
):
    with pytest.raises(ValueError, match="nonnegative integer"):
        hierarchical_subset(
            uneven_hierarchy,
            levels={"pathway": 1},
            seed=seed,
        )


def test_hierarchical_subset_rejects_empty_metadata(uneven_hierarchy):
    with pytest.raises(ValueError, match="requires rows"):
        hierarchical_subset(
            uneven_hierarchy.iloc[:0],
            levels={"pathway": 1},
        )


@pytest.mark.parametrize(
    ("sizes", "n", "expected"),
    [
        # Exact proportional allocation.
        ([60, 30, 10], 20, [12, 6, 2]),

        # Fractional targets: 3.5, 2.1, 1.4.
        # The first group receives the remaining sample.
        ([50, 30, 20], 7, [4, 2, 1]),

        # Minimum representation forces redistribution.
        ([90, 9, 1], 10, [8, 1, 1]),

        # Multiple samples must be redistributed to minority groups.
        ([97, 1, 1, 1], 5, [2, 1, 1, 1]),

        # Budget equals the number of groups.
        ([80, 15, 5], 3, [1, 1, 1]),

        # Sampling the entire population.
        ([80, 15, 5], 100, [80, 15, 5]),
    ],
)
def test_stratified_counts(sizes, n, expected):
    counts = _stratified_counts(np.array(sizes), n)

    np.testing.assert_array_equal(counts, expected)


@pytest.fixture
def imbalanced_metadata() -> pd.DataFrame:
    """Twelve samples distributed across three unequally sized groups."""
    return pd.DataFrame({
        "sample_id": range(12),
        "label": ["A"] * 6 + ["B"] * 4 + ["C"] * 2,
    })


def test_random_subset_preserves_group_proportions(imbalanced_metadata):
    """Halving the population should halve each group's representation."""
    selected = random_subset(
        imbalanced_metadata,
        max_samples=6,
        stratify_by="label",
    )

    assert selected["label"].value_counts().to_dict() == {
        "A": 3,
        "B": 2,
        "C": 1,
    }


def test_random_subset_retains_minimum_representation(imbalanced_metadata):
    """Every group must remain represented when the budget permits."""
    selected = random_subset(
        imbalanced_metadata,
        max_samples=3,
        stratify_by="label",
    )

    assert selected["label"].value_counts().to_dict() == {
        "A": 1,
        "B": 1,
        "C": 1,
    }


@pytest.mark.parametrize("stratify_by", [None, "label"])
def test_random_subset_selection_properties(
    imbalanced_metadata, stratify_by,
):
    """Both sampling modes must be reproducible and sample without replacement."""
    kwargs = {
        "max_samples": 6,
        "stratify_by": stratify_by,
        "seed": 137,
    }

    first = random_subset(imbalanced_metadata, **kwargs)
    second = random_subset(imbalanced_metadata, **kwargs)

    assert len(first) == 6
    assert first["sample_id"].is_unique
    assert first["sample_id"].is_monotonic_increasing
    assert first.index.equals(pd.RangeIndex(6))

    pd.testing.assert_frame_equal(first, second)


# -------------------------------------------------------------------------
# Random subsetting — edge cases and invalid requests
# -------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["object", "category"])
def test_random_subset_treats_missing_labels_as_one_group(dtype):
    """Unannotated samples must remain eligible for stratified sampling."""
    metadata = pd.DataFrame({
        "label": pd.Series(["A", "A", "B", "B", None, None], dtype=dtype)
    })

    selected = random_subset(metadata, max_samples=3, stratify_by="label")

    assert selected["label"].dropna().tolist() == ["A", "B"]
    assert selected["label"].isna().sum() == 1


@pytest.mark.parametrize("budget", [12, 20])
@pytest.mark.parametrize("stratify_by", [None, "label"])
def test_random_subset_retains_all_available_rows(
    imbalanced_metadata, budget, stratify_by,
):
    """Budgets meeting or exceeding the population retain every sample."""
    selected = random_subset(
        imbalanced_metadata,
        max_samples=budget,
        stratify_by=stratify_by,
    )

    pd.testing.assert_frame_equal(selected, imbalanced_metadata)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_samples": 0}, "positive integer"),
        ({"max_samples": -1}, "positive integer"),
        ({"max_samples": 1.5}, "positive integer"),
        ({"max_samples": True}, "positive integer"),
        ({"max_samples": 6, "seed": -1}, "nonnegative integer"),
        ({"max_samples": 6, "seed": True}, "nonnegative integer"),
        ({"max_samples": 6, "seed": None}, "nonnegative integer"),
        ({"max_samples": 6, "stratify_by": "unknown"}, "Unknown stratification"),
        ({"max_samples": 2, "stratify_by": "label"}, "Cannot represent all 3"),
    ],
)
def test_random_subset_rejects_invalid_requests(
    imbalanced_metadata, kwargs, message,
):
    with pytest.raises(ValueError, match=message):
        random_subset(imbalanced_metadata, **kwargs)


# -------------------------------------------------------------------------
# Metadata filtering
# -------------------------------------------------------------------------


def test_filter_metadata_is_order_independent(uneven_hierarchy):
    """Combined filters must produce the same result regardless of order."""
    # A1 exists in the original population but disappears when A is excluded.
    filters = {
        "gene": {"include": ["A1", "B1"]},
        "pathway": {"exclude": ["A"]},
        "site": None,
    }

    original = uneven_hierarchy.copy()
    expected = original.loc[original["gene"] == "B1"].reset_index(drop=True)

    for rules in (filters, dict(reversed(filters.items()))):
        selected = filter_metadata(uneven_hierarchy, rules)
        pd.testing.assert_frame_equal(selected, expected)

    # Filtering must leave the input DataFrame unchanged.
    pd.testing.assert_frame_equal(uneven_hierarchy, original)


@pytest.mark.parametrize(
    ("rule", "expected_ids"),
    [
        ({"include": ["A"], "exclude": None}, [0]),
        ({"exclude": ["B"]}, [0, 2]),
        (None, [0, 1, 2]),
    ],
)
def test_filter_metadata_handles_missing_values(rule, expected_ids):
    """Missing values fail inclusion filters but pass exclusion filters."""
    metadata = pd.DataFrame({
        "id": [0, 1, 2],
        "label": ["A", "B", None],
    })

    selected = filter_metadata(metadata, {"label": rule})

    assert selected["id"].tolist() == expected_ids


@pytest.mark.parametrize(
    ("filters", "message"),
    [
        ({"missing": {"include": ["A"]}}, "Unknown metadata column"),
        ({"label": {"includes": ["A"]}}, "Invalid filter"),
        ({"label": {}}, "exactly one"),
        ({"label": {"include": ["A"], "exclude": ["B"]}}, "exactly one"),
        ({"label": {"include": []}}, "nonempty sequence"),
        ({"label": {"include": "A"}}, "nonempty sequence"),
        ({"label": {"exclude": ["typo"]}}, "Unknown values"),
        ({"label": {"exclude": ["A", "B", "C"]}}, "No samples"),
    ],
)
def test_filter_metadata_rejects_invalid_requests(
    imbalanced_metadata, filters, message,
):
    with pytest.raises(ValueError, match=message):
        filter_metadata(imbalanced_metadata, filters)


# -------------------------------------------------------------------------
# Missing inclusion warnings
# -------------------------------------------------------------------------


def test_warn_missing_inclusions_after_sampling(uneven_hierarchy):
    """Report explicitly included values lost during subsequent sampling."""
    filters = {
        "pathway": {"include": ["A", "B"]},
        "gene": {"include": ["A1", "A2", "B1", "B2"]},
    }

    filtered = filter_metadata(uneven_hierarchy, filters)

    # Only B can provide two genes with two sites each.
    selected = hierarchical_subset(
        filtered,
        levels={"pathway": 1, "gene": 2, "site": 2},
    )

    with pytest.warns(UserWarning) as caught:
        warn_missing_inclusions(selected, filters)

    # All missing values should be consolidated into one warning.
    assert len(caught) == 1

    message = str(caught[0].message)
    assert "pathway: 'A'" in message
    assert "gene: 'A1', 'A2'" in message


def test_warn_missing_inclusions_ignores_exclusions(uneven_hierarchy):
    """Explicitly excluded values should never trigger missing-value warnings."""
    filters = {
        "pathway": {"exclude": ["A"]},
        "gene": {"include": ["B1"]},
    }

    selected = filter_metadata(uneven_hierarchy, filters)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warn_missing_inclusions(selected, filters)


def test_warn_missing_inclusions_limits_preview(imbalanced_metadata):
    """Long warnings should truncate previews and deduplicate requests."""
    filters = {"sample_id": {"include": [*range(12), 11]}}
    selected = imbalanced_metadata.iloc[:1]

    # Eleven distinct IDs are missing, even though 11 was requested twice.
    with pytest.warns(UserWarning, match=r"\(\+1 more\)"):
        warn_missing_inclusions(selected, filters)