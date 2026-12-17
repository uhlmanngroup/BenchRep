"""Select samples from a dataset's metadata table.

Build one row per sample, such as a field of view or a cell crop. Keep a
stable sample identifier in a column because selection resets the row index.
If labels are encoded from the data, assign the class IDs before filtering
so that independently selected subsets use the same IDs.

Translate dataset options to column names, apply all filters together, then
use either ``random_subset`` or ``hierarchical_subset`` if requested. Check
explicit inclusions against the final selection.

Examples
--------
Keep one cell from each requested tissue, excluding controls.

>>> import pandas as pd
>>> cells = pd.DataFrame({
...     "cell_id": [10, 11, 12, 13],
...     "tissue": ["A", "A", "B", "B"],
...     "role": ["control", "sample", "sample", "sample"],
... })
>>> rules = {"tissue": {"include": ["A", "B"]}, "role": {"exclude": ["control"]}}
>>> eligible = filter_metadata(cells, rules)
>>> selected = random_subset(eligible, max_samples=2, stratify_by="tissue")
>>> warn_missing_inclusions(selected, rules)
>>> selected["tissue"].tolist()
['A', 'B']
"""

import warnings
from collections.abc import Mapping, Sequence
from typing import Generic, Literal, NotRequired, TypeVar, TypedDict

import numpy as np
import pandas as pd


_ValueT = TypeVar("_ValueT", bound=str | int | float)


class ColumnFilter(TypedDict, Generic[_ValueT], total=False):
    """Describe a selection rule for one metadata column.

    Supply exactly one nonempty sequence under ``include`` or ``exclude``.
    The other key may be omitted or set to ``None``. Match the column's value
    type, for example ``{"include": ["001", "002"]}`` for string plate IDs.
    ``filter_metadata`` validates the rule when it is applied.
    """

    include: Sequence[_ValueT] | None
    exclude: Sequence[_ValueT] | None


class RandomSubset(TypedDict):
    """Shared sampling options. Each dataset adds its own stratification fields."""

    mode: Literal["random"]
    max_samples: int
    seed: NotRequired[int]


def filter_metadata(
    metadata: pd.DataFrame, filters: Mapping[str, ColumnFilter | None]
) -> pd.DataFrame:
    """Keep rows that satisfy every active column filter.

    Parameters
    ----------
    metadata : pd.DataFrame
        Full sample table. Each requested value is checked against this
        table before the filters are combined, so filter order is irrelevant.
    filters : Mapping[str, ColumnFilter | None]
        Map column names to rules. A rule of ``None`` leaves the column
        unrestricted. An inclusion accepts any listed value. An exclusion
        rejects every listed value. Missing entries pass exclusions only.

    Returns
    -------
    pd.DataFrame
        Matching rows in input order with a fresh zero-based index.

    Raises
    ------
    ValueError
        A rule is malformed, a column or value is unknown, or no rows remain.

    Notes
    -----
    A value can exist in the original table yet disappear when another
    filter is applied. Call ``warn_missing_inclusions`` after sampling to
    report such losses together with any caused by sampling.
    """
    keep = pd.Series(True, index=metadata.index)
    for column, rule in filters.items():
        if rule is None:
            continue
        if column not in metadata.columns:
            raise ValueError(f"Unknown metadata column {column!r}.")
        if not isinstance(rule, Mapping) or set(rule) - {"include", "exclude"}:
            raise ValueError(f"Invalid filter for {column!r}. Use 'include' or 'exclude'.")

        include, exclude = rule.get("include"), rule.get("exclude")
        if (include is None) == (exclude is None):
            raise ValueError(f"Specify exactly one of 'include' or 'exclude' for {column!r}.")
        values = include if include is not None else exclude
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
            raise ValueError(f"Expected a nonempty sequence of values for {column!r}.")

        # Validate against the original population so filter order is irrelevant.
        available = set(metadata[column].dropna())
        unknown = [value for value in values if value not in available]
        if unknown:
            raise ValueError(f"Unknown values for {column!r}: {unknown!r}.")
        matches = metadata[column].isin(values)
        keep &= matches if include is not None else ~matches

    if not keep.any():
        raise ValueError("No samples satisfy the requested metadata filters.")
    return metadata.loc[keep].reset_index(drop=True)


def warn_missing_inclusions(
    selected: pd.DataFrame, filters: Mapping[str, ColumnFilter | None]
) -> None:
    """Warn once if any explicitly requested values have no samples left.

    Parameters
    ----------
    selected : pd.DataFrame
        Final rows after all filters, dataset-specific restrictions and
        sampling. Keep the filtered columns until this check is complete.
    filters : Mapping[str, ColumnFilter | None]
        The same rules passed to ``filter_metadata``. Only inclusions matter.

    Warns
    -----
    UserWarning
        One or more included values are absent. For example, excluding a
        plate may remove every field for a requested gene. The warning
        groups missing values by column and leaves the selection unchanged.
    """
    missing_groups = []
    for column, rule in filters.items():
        requested = rule.get("include") if rule else None
        if not requested:
            continue
        present = set(selected[column].dropna())
        missing = [v for v in dict.fromkeys(requested) if v not in present]
        if missing:
            preview = ", ".join(repr(v) for v in missing[:10])
            if len(missing) > 10:
                preview += f" (+{len(missing) - 10} more)"
            missing_groups.append(f"{column}: {preview}")

    if missing_groups:
        warnings.warn(
            "Some explicitly included values have no samples after filtering "
            "and sampling. Missing values by column:\n" + "\n".join(missing_groups),
            UserWarning,
            stacklevel=2,
        )


def _rng(seed: int) -> np.random.Generator:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    return np.random.default_rng(seed)


def random_subset(
    metadata: pd.DataFrame,
    *,
    max_samples: int,
    stratify_by: str | None = None,
    seed: int = 137,
) -> pd.DataFrame:
    """Sample rows without replacement under a single total budget.

    Parameters
    ----------
    metadata : pd.DataFrame
        Eligible samples after filtering.
    max_samples : int
        Positive limit across the entire table. If the limit covers the
        population, all rows are retained.
    stratify_by : str, optional
        Column used to divide the budget approximately in proportion to
        group sizes. Every observed group gets at least one row. Missing
        values form one additional group. Omit for uniform row sampling.
    seed : int, default 137
        Nonnegative seed for the local random generator. Use a stable input
        order for reproducible selections.

    Returns
    -------
    pd.DataFrame
        The selected rows in input order with a fresh zero-based index.

    Raises
    ------
    ValueError
        The limit or seed is invalid, the grouping column is unknown, or
        the budget cannot represent every group.
    """
    if type(max_samples) is not int or max_samples < 1:
        raise ValueError("max_samples must be a positive integer.")
    rng = _rng(seed)
    if stratify_by is not None and stratify_by not in metadata.columns:
        raise ValueError(f"Unknown stratification column {stratify_by!r}.")
    if max_samples >= len(metadata):
        return metadata.reset_index(drop=True)

    if stratify_by is None:
        positions = rng.choice(len(metadata), size=max_samples, replace=False)
    else:
        # Include missing values as one group, even in categorical columns.
        codes, _ = pd.factorize(metadata[stratify_by], use_na_sentinel=False)
        groups = list(metadata.groupby(codes, sort=False).indices.values())
        if max_samples < len(groups):
            raise ValueError(
                f"Cannot represent all {len(groups)} groups in {stratify_by!r} "
                f"with max_samples={max_samples}."
            )

        rng.shuffle(groups)  # Break allocation ties reproducibly.
        sizes = np.array([len(group) for group in groups])
        counts = _stratified_counts(sizes, max_samples)
        positions = np.concatenate(
            [
                rng.choice(group, size=count, replace=False)
                for group, count in zip(groups, counts, strict=True)
            ]
        )

    return metadata.iloc[np.sort(positions)].reset_index(drop=True)


def _stratified_counts(sizes: np.ndarray, n: int) -> np.ndarray:
    """Round proportional quotas while retaining at least one sample per group."""
    targets = n * sizes / sizes.sum()
    counts = np.maximum(1, np.floor(targets).astype(int))
    difference = n - int(counts.sum())

    if difference > 0:
        # Distribute leftover slots by largest fractional remainder.
        order = np.argsort(counts - targets, kind="stable")
        counts[order[:difference]] += 1
    elif difference < 0:
        # Minimum representation put us over budget. Trim the largest surplus.
        for _ in range(-difference):
            surplus = np.where(counts > 1, counts - targets, -np.inf)
            counts[surplus.argmax()] -= 1
    return counts


def hierarchical_subset(
    metadata: pd.DataFrame, *, levels: Mapping[str, int | None], seed: int = 137
) -> pd.DataFrame:
    """Select nested groups with an exact quota at each requested level.

    A group qualifies only if it can satisfy all quotas below it. When more
    groups qualify than requested, the sampler chooses among them at random.

    Parameters
    ----------
    metadata : pd.DataFrame
        Eligible samples after filtering. Missing identifiers form a group
        within each parent. Check for missing IDs first if that grouping
        would be biologically meaningless for the dataset.
    levels : Mapping[str, int | None]
        Column names in order from outermost to innermost. The first count
        applies to the whole table. Each subsequent count applies separately
        within every selected parent. A positive integer requests that many
        distinct groups. ``None`` requires all groups at that level.
    seed : int, default 137
        Nonnegative seed used to choose among eligible groups without
        replacement. Use a stable input order for reproducible selections.

    Returns
    -------
    pd.DataFrame
        All rows belonging to the selected groups, in input order with a
        fresh zero-based index. To control the number of individual rows,
        use a unique sample ID as the innermost level.

    Raises
    ------
    ValueError
        The table or hierarchy is empty, a column, count or seed is invalid,
        or too few groups can satisfy the nested quotas.

    Examples
    --------
    Choose one plate with two wells, retaining every site in each chosen
    well. Plate A has only one well, so only plate B qualifies.

    >>> import pandas as pd
    >>> fields = pd.DataFrame({
    ...     "plate": ["A", "A", "B", "B", "B"],
    ...     "well": ["01", "01", "01", "01", "02"],
    ...     "site": [1, 2, 1, 2, 1],
    ... })
    >>> chosen = hierarchical_subset(fields, levels={"plate": 1, "well": 2})
    >>> chosen["plate"].tolist()
    ['B', 'B', 'B']

    Setting ``"plate": None`` would require both plates to qualify and raise
    an error. Omitting ``"plate"`` would instead group wells across plates,
    merging the two wells named ``"01"``.
    """
    if metadata.empty or not levels:
        raise ValueError("Hierarchical sampling requires rows and at least one level.")
    rng = _rng(seed)
    for column, count in levels.items():
        if column not in metadata.columns:
            raise ValueError(f"Unknown hierarchy column {column!r}.")
        if count is not None and (type(count) is not int or count < 1):
            raise ValueError(f"Expected a positive integer or None for {column!r}.")

    # Unrestricted trailing levels keep all remaining rows without grouping.
    columns = list(levels)
    while columns and levels[columns[-1]] is None:
        columns.pop()
    if not columns:
        return metadata.reset_index(drop=True)

    shortfalls: list[str] = []

    def select(group: pd.DataFrame, depth: int, parent: str) -> list[int]:
        if depth == len(columns):
            return group.index.tolist()

        column = columns[depth]
        groups = group.groupby(column, sort=False, observed=True, dropna=False)
        eligible = []
        for value, child in groups:
            rows = select(child, depth + 1, f"{parent} / {column}={value!r}")
            if rows:
                eligible.append(rows)

        # A short branch disqualifies its parent only when too few others fit.
        required = levels[column] or groups.ngroups
        if len(eligible) < required:
            shortfalls.append(
                f"{parent} requires {required} groups for {column!r}, "
                f"but only {len(eligible)} qualify."
            )
            return []

        if len(eligible) > required:
            chosen = rng.choice(len(eligible), size=required, replace=False)
            eligible = [eligible[i] for i in chosen]
        return [row for rows in eligible for row in rows]

    # Row positions stay valid even when the input index is sparse or duplicated.
    positions = select(metadata[columns].reset_index(drop=True), 0, "Dataset")
    if not positions:
        raise ValueError("Cannot satisfy hierarchical subset:\n" + "\n".join(shortfalls))
    return metadata.iloc[sorted(positions)].reset_index(drop=True)
