"""Check where enabled evaluation steps read and write AnnData results."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from benchrep.evaluation.utils import RecoverableEvaluationStepError

if TYPE_CHECKING:
    import anndata as ad

    from benchrep.assembly.resolvers.evaluation_config_resolver import EvaluationStepSpec


def hdbscan_probability_key(key_added: str) -> str:
    """Return the HDBSCAN membership-strength column name for a given cluster key."""
    return f"{key_added}_probability"


def oof_keys(target_key: str, probe_name: str) -> tuple[str, str]:
    """Return the OOF prediction and fold column names for a target–probe pair."""
    prefix = f"oof_{target_key}_{probe_name}"
    return f"{prefix}_prediction", f"{prefix}_fold"


def owned_oof_keys(probes: Mapping[str, Any], target_key: str) -> set[str]:
    """Identify OOF columns belonging to previously evaluated probes.

    Compare the prediction and fold column names recorded for each probe
    with the names expected from its target and probe identifiers. Both
    must match before the columns are considered owned by that probe.

    This prevents unrelated observation columns from being replaced or
    deleted when predictability results are overwritten.

    Returns
    -------
    set[str]
        Observation column names owned by the supplied probe records.
    """
    owned = set()
    for name, summary in probes.items():
        keys = oof_keys(target_key, name)
        if (summary.get("oof_prediction_key"), summary.get("oof_fold_key")) == keys:
            owned.update(keys)
    return owned


def _scanpy_keys(key_added: str, neighbors_key: str | None) -> Iterator[tuple[str, str]]:
    """Scanpy writes method metadata in addition to coordinates or labels."""
    if "benchrep" in (key_added, neighbors_key):
        raise ValueError("adata.uns['benchrep'] is reserved for BenchRep.")
    if key_added == neighbors_key:
        raise ValueError(
            f"key_added and neighbors_key both write adata.uns[{key_added!r}]. "
            "Choose distinct keys."
        )
    yield "uns", key_added
    if neighbors_key is not None:
        yield "uns", neighbors_key
        prefix = "" if neighbors_key == "neighbors" else f"{neighbors_key}_"
        yield "obsp", f"{prefix}distances"
        yield "obsp", f"{prefix}connectivities"


def check_scanpy_keys_available(
    adata: ad.AnnData,
    *,
    key_added: str,
    neighbors_key: str | None = None,
    overwrite: bool,
) -> None:
    """Check whether Scanpy may write its metadata and neighbor graph.

    Scanpy stores method metadata in ``adata.uns[key_added]``. Methods
    that construct a neighbor graph additionally write graph metadata to
    ``adata.uns`` and distance and connectivity matrices to ``adata.obsp``.

    Check these destinations before invoking Scanpy. Primary outputs in
    ``obs`` or ``obsm`` are checked separately by the calling analysis.

    Raises
    ------
    ValueError
        If a key is reserved for BenchRep or the method and neighbor graph
        share the same metadata key.
    RecoverableEvaluationStepError
        If an output already exists and ``overwrite`` is false.
    """
    for slot, key in _scanpy_keys(key_added, neighbors_key):
        if not overwrite and key in getattr(adata, slot):
            raise RecoverableEvaluationStepError(
                f"adata.{slot} already contains {key!r}. " "Pass overwrite=True to replace it."
            )


def _claim(owners: dict[str, str], slot: str, key: str, owner: str) -> None:
    if key in owners:
        raise ValueError(
            f"{owner} and {owners[key]} conflict at adata.{slot}[{key!r}]. "
            "Choose distinct output keys."
        )
    owners[key] = owner


def _obs_outputs(spec: EvaluationStepSpec) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for method, enabled, params in (
        ("kmeans", spec.kmeans_enabled, spec.kmeans_params),
        ("leiden", spec.leiden_enabled, spec.leiden_params),
        ("hdbscan", spec.hdbscan_enabled, spec.hdbscan_params),
    ):
        if enabled:
            key = params.get("key_added", method)
            _claim(outputs, "obs", key, method)
            if method == "hdbscan":
                _claim(outputs, "obs", hdbscan_probability_key(key), method)

    if spec.predictability_enabled:
        for target in spec.predictability_targets:
            for probe in target.probes:
                for key in oof_keys(target.target_key, probe):
                    _claim(outputs, "obs", key, f"probe {probe!r} for {target.target_key!r}")
    return outputs


def _protect_input(outputs: dict[str, str], key: str, role: str) -> None:
    if key in outputs:
        raise ValueError(
            f"{outputs[key]} would replace adata.obs[{key!r}], used as {role}. "
            "Choose a different output key."
        )


def validate_anndata_key_collisions(spec: EvaluationStepSpec) -> None:
    """Validate AnnData key assignments during evaluation configuration resolution.

    Check that enabled analyses write to distinct keys within each AnnData
    storage location (``obs``, ``obsm``, ``uns``, and ``obsp``). Account for
    default keys, generated output names, and additional entries created by
    Scanpy.

    Protect explicitly enabled external clustering reference labels and
    prevent reductions from overwriting their explicitly selected input
    representations. Leiden may replace UMAP's neighbor graph when explicitly
    configured to do so.

    Checks requiring access to the input AnnData are deferred to
    ``validate_anndata_input_keys()``.

    Raises
    ------
    ValueError
        If the resolved configuration contains incompatible key assignments.
    """
    outputs = _obs_outputs(spec)
    if spec.external_clustering_metrics_enabled:
        _protect_input(outputs, spec.external_clustering_label_key, "external label_key")

    coordinates: dict[str, str] = {}
    for method, enabled, params in (
        ("pca", spec.pca_enabled, spec.pca_params),
        ("umap", spec.umap_enabled, spec.umap_params),
        ("tsne", spec.tsne_enabled, spec.tsne_params),
    ):
        if enabled:
            key = params.get("key_added", f"X_{method}")
            _claim(coordinates, "obsm", key, method)
            if method != "pca" and key != "X" and key == params.get("use_rep"):
                raise ValueError(
                    f"{method} would overwrite its own use_rep input adata.obsm[{key!r}]. "
                    "Choose a different key_added."
                )

    _validate_scanpy_keys(spec)


def _validate_scanpy_keys(spec: EvaluationStepSpec) -> None:
    owners: dict[str, dict[str, str]] = {"uns": {}, "obsp": {}}
    umap_graph = spec.umap_params.get("neighbors_key", "neighbors")
    for method, default_key, enabled, params in (
        ("umap", "X_umap", spec.umap_enabled, spec.umap_params),
        ("tsne", "X_tsne", spec.tsne_enabled, spec.tsne_params),
        ("leiden", "leiden", spec.leiden_enabled, spec.leiden_params),
    ):
        if not enabled:
            continue
        key = params.get("key_added", default_key)
        graph = None if method == "tsne" else params.get("neighbors_key", "neighbors")
        if method == "leiden" and spec.umap_enabled and graph == umap_graph:
            if not params.get("overwrite", False):
                raise ValueError(
                    f"UMAP and Leiden resolve to the same neighbors_key: {graph!r}. "
                    "Use distinct neighbors_key values, or explicitly set "
                    "clustering.leiden.params.overwrite=True to replace the graph."
                )
            graph = None  # Only the graph may be replaced, never method metadata.
        for slot, name in _scanpy_keys(key, graph):
            _claim(owners[slot], slot, name, method)


def validate_anndata_input_keys(spec: EvaluationStepSpec, adata: ad.AnnData) -> None:
    """Validate planned observation-column changes against the loaded AnnData.

    Protect existing reference labels, predictability targets, and grouped
    cross-validation annotations from replacement by enabled analyses.
    This includes reference labels that automatically enable external
    clustering metrics.

    When replacing previous predictability results, also account for OOF
    columns that would be removed because their probes are no longer selected.

    Individual analyses remain responsible for enforcing their overwrite
    policies on existing results.

    Raises
    ------
    ValueError
        If a planned write or removal conflicts with a protected input
        annotation or another planned output.
    """
    outputs = _obs_outputs(spec)
    if not outputs:
        return

    protected: dict[str, str] = {}
    label = spec.external_clustering_label_key
    if spec.external_clustering_metrics_enabled is not False and label in adata.obs:
        protected[label] = "external label_key"

    if spec.predictability_enabled:
        previous = adata.uns.get("benchrep", {}).get("metrics", {}).get("predictability", {})
        for target in spec.predictability_targets:
            name = target.target_key
            if name in adata.obs:
                protected[name] = "a predictability target"
            if target.cv_params["method"] in {"group_kfold", "stratified_group_kfold"}:
                group = target.cv_params["group_key"]
                if group in adata.obs:
                    protected[group] = f"cv.group_key for {name!r}"

            if target.overwrite and name in previous:
                dropped = {
                    probe: summary
                    for probe, summary in previous[name].get("probes", {}).items()
                    if probe not in target.probes
                }
                for key in sorted(owned_oof_keys(dropped, name)):
                    _claim(outputs, "obs", key, f"OOF cleanup for {name!r}")

    for key, role in protected.items():
        _protect_input(outputs, key, role)
