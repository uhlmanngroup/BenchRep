from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import warnings

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

import anndata as ad

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    matthews_corrcoef,
    mean_absolute_error,
    median_absolute_error,
    precision_recall_fscore_support,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV

from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from benchrep.evaluation.utils import (
    PredictabilityTask,
    RecoverableEvaluationStepError,
    validate_adata_x,
    validate_embedding_matrix,
    validate_obs_key,
)
from benchrep.evaluation.embeddings.predictability_probes import PredictabilityProbeSpec
from benchrep.assembly.registries.core import EVAL_PREDICTABILITY_PROBES


@dataclass(frozen=True)
class PredictabilityCVSpec:
    outer_cv: Any
    inner_cv: Any | None
    use_groups: bool


@dataclass(frozen=True)
class PredictabilityInputSpec:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray | None


_Split = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class _PredictabilitySplits:
    """Shared indices for one target. Inner indices are local to each training fold."""

    outer: list[_Split]
    inner: list[list[_Split]] | None = None
    tuning_error: str | None = None


@dataclass(frozen=True)
class PredictabilityScore:
    """One score across outer folds, preserving undefined fold positions."""

    fold_scores: list[float]
    mean: float
    std: float
    n_valid_folds: int


@dataclass(frozen=True)
class PredictabilityProbeResult:
    scores: dict[str, PredictabilityScore]
    best_params_by_fold: dict[str, dict[str, Any]] | None
    tuned: bool
    oof_predictions: np.ndarray
    oof_folds: np.ndarray


def build_predictability_cv(
    *,
    task: PredictabilityTask,
    cv_params: Mapping[str, Any],
    tuning_enabled: bool,
    tuning_params: Mapping[str, Any],
) -> PredictabilityCVSpec:
    """Build cross-validation splitters for predictability evaluation.

    The outer CV splitter is always created and is used to estimate final probe
    performance. If hyperparameter tuning is enabled, an inner CV splitter is
    also created to split each outer training fold for ``GridSearchCV``.

    The inner splitter follows the same CV family as the outer splitter:
    non-grouped methods use KFold/StratifiedKFold, while grouped methods use
    GroupKFold/StratifiedGroupKFold. Grouped inner splits use only the group
    labels of the corresponding outer training observations.

    Splits share method, shuffle, and random_state.

    Parameters
    ----------
    task
        Predictability task, either ``"classification"`` or ``"regression"``.
    cv_params
        Resolved outer CV parameters, including method, split count, optional
        group key, shuffle behavior and random state.
    tuning_enabled
        Whether to construct an inner CV splitter for hyperparameter tuning.
    tuning_params
        Resolved tuning parameters, including inner CV split count when tuning
        is enabled.

    Returns
    -------
    PredictabilityCVSpec
        Resolved outer CV splitter, optional inner CV splitter, and whether the
        selected CV strategy requires group labels.
    """
    if task not in ("classification", "regression"):
        raise ValueError(
            "task must be either 'classification' or 'regression', "
            f"got {task!r}."
        )

    method = cv_params.get("method", "stratified_kfold")
    outer_n_splits = int(cv_params.get("n_splits", 5))
    shuffle = bool(cv_params.get("shuffle", True))
    random_state = cv_params.get("random_state", None)

    if tuning_enabled:
        inner_cv_params = tuning_params.get("inner_cv", {})
        inner_n_splits = int(inner_cv_params.get("n_splits", 3))
    else:
        inner_n_splits = None


    if method == "kfold":
        return PredictabilityCVSpec(
            outer_cv = KFold(
                n_splits=outer_n_splits,
                shuffle=shuffle,
                random_state=random_state if shuffle else None,
            ),
            inner_cv = KFold(
                n_splits=inner_n_splits,
                shuffle=shuffle,
                random_state=random_state if shuffle else None,
            ) if tuning_enabled else None,
            use_groups = False,
        )

    if method == "stratified_kfold":
        if task != "classification":
            raise ValueError(
                "cv.method='stratified_kfold' is only valid for classification."
            )
        return PredictabilityCVSpec(
            outer_cv=StratifiedKFold(
                n_splits=outer_n_splits,
                shuffle=shuffle,
                random_state=random_state if shuffle else None,
            ),
            inner_cv=StratifiedKFold(
                n_splits=inner_n_splits,
                shuffle=shuffle,
                random_state=random_state if shuffle else None,
            ) if tuning_enabled else None,
            use_groups=False,
        )

    if method == "group_kfold":
        return PredictabilityCVSpec(
            outer_cv=GroupKFold(
                n_splits=outer_n_splits,
                shuffle=shuffle,
                random_state=random_state if shuffle else None,
            ),
            inner_cv=GroupKFold(
                n_splits=inner_n_splits,
                shuffle=shuffle,
                random_state=random_state if shuffle else None,
            ) if tuning_enabled else None,
            use_groups=True,
        )

    if method == "stratified_group_kfold":
        if task != "classification":
            raise ValueError(
                "cv.method='stratified_group_kfold' is only valid for classification."
            )
        return PredictabilityCVSpec(
            outer_cv=StratifiedGroupKFold(
                n_splits=outer_n_splits,
                shuffle=shuffle,
                random_state=random_state if shuffle else None,
            ),
            inner_cv=StratifiedGroupKFold(
                n_splits=inner_n_splits,
                shuffle=shuffle,
                random_state=random_state if shuffle else None,
            )  if tuning_enabled else None,
            use_groups=True,
        )

    raise ValueError(
        "cv.method must be one of 'kfold', 'stratified_kfold', "
        "'group_kfold', or 'stratified_group_kfold'. "
        f"Got {method!r}."
    )


def resolve_predictability_inputs(
    adata: ad.AnnData,
    *,
    target_key: str,
    group_key: str | None,
    use_groups: bool,
) -> PredictabilityInputSpec:
    """Resolve AnnData arrays used by predictability evaluation."""
    validate_adata_x(adata)
    validate_obs_key(adata, target_key)

    X = validate_embedding_matrix(adata.X)

    if X.shape[0] != adata.n_obs:
        raise ValueError(
            "Predictability embedding matrix row count does not match adata.n_obs. "
            f"Got X.shape[0]={X.shape[0]} and adata.n_obs={adata.n_obs}."
        )

    y = adata.obs[target_key].to_numpy()

    if use_groups:
        if group_key is None:
            raise ValueError(
                "Predictability CV uses groups, but cv.group_key is None."
            )

        validate_obs_key(adata, group_key)
        groups = adata.obs[group_key].to_numpy()
    else:
        groups = None

    return PredictabilityInputSpec(
        X=X,
        y=y,
        groups=groups,
    )


def _score_outer_fold(
    task: PredictabilityTask,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute all task scores from the same held-out predictions."""
    if task == "classification":
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0,
        )
        # Balanced accuracy averages recall over classes present in y_true.
        # Macro precision and F1 include classes present only in predictions.
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(recall[support > 0].mean()),
            "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
            "precision_macro": float(precision.mean()),
            "f1_macro": float(f1.mean()),
            "f1_weighted": float(np.average(f1, weights=support)),
        }

    if task == "regression":
        # A singleton or constant test target has no variance to explain.
        return {
            "r2": float(r2_score(y_true, y_pred)) if np.any(y_true != y_true[0]) else np.nan,
            "neg_mean_absolute_error": -float(mean_absolute_error(y_true, y_pred)),
            "neg_median_absolute_error": -float(median_absolute_error(y_true, y_pred)),
            "neg_root_mean_squared_error": -float(root_mean_squared_error(y_true, y_pred)),
        }

    raise ValueError(f"Unknown predictability task {task!r}.")


def _summarize_fold_scores(values: list[float]) -> PredictabilityScore:
    """Keep undefined scores aligned with OOF fold IDs and omit them from aggregates."""
    scores = np.asarray(values, dtype=float)
    scores[~np.isfinite(scores)] = np.nan
    valid = scores[~np.isnan(scores)]
    return PredictabilityScore(
        fold_scores=scores.tolist(),
        mean=float(valid.mean()) if valid.size else np.nan,
        std=float(valid.std(ddof=1)) if valid.size > 1 else np.nan,
        n_valid_folds=int(valid.size),
    )


def _prepare_predictability_splits(
    input_spec: PredictabilityInputSpec,
    cv_spec: PredictabilityCVSpec,
    tuning_scoring: str | None,
) -> _PredictabilitySplits:
    """Draw folds once per target, including when the splitter has no fixed seed."""
    X, y = input_spec.X, input_spec.y
    groups = input_spec.groups if cv_spec.use_groups else None
    if cv_spec.use_groups and groups is None:
        raise ValueError(
            "Grouped predictability CV requires group labels, but groups=None."
        )

    try:
        outer = list(cv_spec.outer_cv.split(X, y, groups))
    except ValueError as error:
        raise RecoverableEvaluationStepError(
            "Predictability cross-validation could not split the available "
            f"data. Original error: {error}"
        ) from error

    if not outer:
        raise RecoverableEvaluationStepError(
            "Predictability cross-validation produced no outer folds."
        )
    if cv_spec.inner_cv is None:
        return _PredictabilitySplits(outer)

    # A bad inner split only affects probes with a parameter grid.
    inner = []
    for fold_idx, (train_idx, _) in enumerate(outer):
        train_y = y[train_idx]
        train_groups = groups[train_idx] if groups is not None else None
        try:
            # These splitters need only the row count, labels and optional groups.
            # Use row IDs to avoid copying the embedding matrix.
            splits = list(cv_spec.inner_cv.split(train_idx, train_y, train_groups))
        except ValueError as error:
            return _PredictabilitySplits(
                outer, tuning_error=f"Cannot split outer fold {fold_idx} for tuning: {error}"
            )

        if tuning_scoring == "r2":
            for inner_idx, (_, validation_idx) in enumerate(splits):
                values = train_y[validation_idx]
                if values.size < 2 or np.all(values == values[0]):
                    return _PredictabilitySplits(
                        outer,
                        tuning_error=(
                            "R² tuning requires at least two distinct target values in "
                            f"each validation fold. Check outer fold {fold_idx}, inner "
                            f"fold {inner_idx}. Change the splits or use an error metric "
                            "such as 'neg_mean_absolute_error'."
                        ),
                    )
        inner.append(splits)
    return _PredictabilitySplits(outer, inner)


def evaluate_predictability_probe(
    *,
    input_spec: PredictabilityInputSpec,
    cv_spec: PredictabilityCVSpec | _PredictabilitySplits,
    probe_spec: PredictabilityProbeSpec,
    task: PredictabilityTask,
    tuning_scoring: str | None = None,
) -> PredictabilityProbeResult:
    """Score one probe and return its predictions in input order.

    The target coordinator supplies shared indices. A standalone call can
    instead supply the splitters returned by ``build_predictability_cv``.
    """
    X, y = input_spec.X, input_spec.y
    splits = (
        _prepare_predictability_splits(input_spec, cv_spec, tuning_scoring)
        if isinstance(cv_spec, PredictabilityCVSpec)
        else cv_spec
    )
    if probe_spec.param_grid and splits.tuning_error is not None:
        raise RecoverableEvaluationStepError(splits.tuning_error)

    inner_splits = splits.inner if probe_spec.param_grid else None
    if inner_splits is not None and tuning_scoring is None:
        raise ValueError("Predictability tuning requires a resolved tuning.scoring.")

    fold_scores: dict[str, list[float]] = {}
    best_params_by_fold: dict[str, dict[str, Any]] = {}
    oof_folds = np.full(len(y), -1, dtype=np.int32)
    oof_predictions = None

    for fold_idx, (train_idx, test_idx) in enumerate(splits.outer):
        estimator = clone(probe_spec.estimator)

        if inner_splits is not None:
            search = GridSearchCV(
                estimator=estimator,
                param_grid=probe_spec.param_grid,
                scoring=tuning_scoring,
                cv=inner_splits[fold_idx],
            )

            try:
                search.fit(X[train_idx], y[train_idx])
            except (ValueError, np.linalg.LinAlgError) as error:
                raise RecoverableEvaluationStepError(
                    "Predictability probe tuning failed in outer fold "
                    f"{fold_idx}. Original error: {error}"
                ) from error

            if not np.isfinite(search.best_score_):
                raise RecoverableEvaluationStepError(
                    f"Non-finite best inner CV score for {tuning_scoring!r} in "
                    f"outer fold {fold_idx}. Check the parameter grid and splits."
                )
            fitted_estimator = search.best_estimator_
            best_params_by_fold[f"fold_{fold_idx}"] = {
                str(key): _to_h5ad_safe_scalar(value)
                for key, value in search.best_params_.items()
            }

        else:
            try:
                fitted_estimator = estimator.fit(
                    X[train_idx],
                    y[train_idx],
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                raise RecoverableEvaluationStepError(
                    "Predictability probe fitting failed in outer fold "
                    f"{fold_idx}. Original error: {error}"
                ) from error

        # k-NN accepts an oversized neighborhood at fit time but cannot predict.
        model = (
            fitted_estimator[-1] if isinstance(fitted_estimator, Pipeline)
            else fitted_estimator
        )
        if isinstance(model, (KNeighborsClassifier, KNeighborsRegressor)):
            if model.n_neighbors > model.n_samples_fit_:
                raise RecoverableEvaluationStepError(
                    f"n_neighbors={model.n_neighbors} exceeds the {model.n_samples_fit_} "
                    f"training observations in outer fold {fold_idx}."
                )

        # Predict once, even for stochastic probes. The score calculation and
        # the OOF export must use the very same draws.
        predictions = np.asarray(fitted_estimator.predict(X[test_idx]))
        if predictions.shape == (len(test_idx), 1):
            predictions = predictions[:, 0]
        if predictions.shape != (len(test_idx),):
            raise RecoverableEvaluationStepError(
                f"Expected one prediction per observation in outer fold {fold_idx}, "
                f"got shape {predictions.shape}."
            )
        if pd.isna(predictions).any() or (
            np.issubdtype(predictions.dtype, np.number) and not np.isfinite(predictions).all()
        ):
            raise RecoverableEvaluationStepError(
                f"Non-finite predictability predictions in outer fold {fold_idx}."
            )
        if oof_predictions is None:
            dtype = float if task == "regression" else y.dtype
            oof_predictions = np.empty(len(y), dtype=dtype)
        oof_predictions[test_idx] = predictions
        oof_folds[test_idx] = fold_idx
        for name, value in _score_outer_fold(task, y[test_idx], predictions).items():
            fold_scores.setdefault(name, []).append(value)

    if np.any(oof_folds < 0) or sum(len(test) for _, test in splits.outer) != len(y):
        raise RecoverableEvaluationStepError(
            "Outer CV must hold out every observation exactly once."
        )

    return PredictabilityProbeResult(
        scores={
            name: _summarize_fold_scores(values)
            for name, values in fold_scores.items()
        },
        best_params_by_fold=best_params_by_fold or None,
        tuned=inner_splits is not None,
        oof_predictions=oof_predictions,
        oof_folds=oof_folds,
    )


def _validate_predictability_data_preconditions(
    *,
    adata: ad.AnnData,
    target_key: str,
    task: PredictabilityTask,
    cv_params: Mapping[str, Any],
) -> None:
    """Validate data-dependent predictability requirements."""

    if target_key not in adata.obs.columns:
        raise RecoverableEvaluationStepError(
            "Predictability metrics require "
            f"adata.obs[{target_key!r}], but that column is unavailable."
        )

    target = adata.obs[target_key]

    if target.isna().any():
        raise RecoverableEvaluationStepError(
            f"Predictability target adata.obs[{target_key!r}] "
            "contains missing values."
        )

    class_counts = None

    if task == "classification":
        class_counts = target.value_counts(dropna=False)
        class_counts = class_counts[class_counts > 0]

        if class_counts.shape[0] < 2:
            raise RecoverableEvaluationStepError(
                "Classification predictability requires at least two "
                f"observed target classes, got {class_counts.shape[0]}."
            )

    else:
        if not pd.api.types.is_numeric_dtype(target):
            raise RecoverableEvaluationStepError(
                "Regression predictability requires a numeric target column. "
                f"adata.obs[{target_key!r}] has dtype {target.dtype}."
            )

        if not np.isfinite(target.to_numpy(dtype=float)).all():
            raise RecoverableEvaluationStepError(
                f"Regression target adata.obs[{target_key!r}] contains "
                "non-finite values."
            )

    method = cv_params.get("method", "stratified_kfold")
    n_splits = int(cv_params.get("n_splits", 5))

    if n_splits > adata.n_obs:
        raise RecoverableEvaluationStepError(
            "Predictability cv.n_splits cannot exceed adata.n_obs, got "
            f"n_splits={n_splits} and n_obs={adata.n_obs}."
        )

    if method in {"group_kfold", "stratified_group_kfold"}:
        group_key = cv_params.get("group_key")

        if group_key is None:
            raise ValueError(
                "Grouped predictability CV requires cv.group_key."
            )

        if group_key not in adata.obs.columns:
            raise RecoverableEvaluationStepError(
                "Grouped predictability CV requires "
                f"adata.obs[{group_key!r}], but that column is unavailable."
            )

        groups = adata.obs[group_key]

        if groups.isna().any():
            raise RecoverableEvaluationStepError(
                f"Predictability group column adata.obs[{group_key!r}] "
                "contains missing values."
            )

        n_groups = int(groups.nunique(dropna=False))

        if n_splits > n_groups:
            raise RecoverableEvaluationStepError(
                "Predictability grouped CV n_splits cannot exceed the number "
                f"of groups, got n_splits={n_splits} and n_groups={n_groups}."
            )

    if method in {"stratified_kfold", "stratified_group_kfold"}:
        min_class_count = int(class_counts.min())

        if n_splits > min_class_count:
            raise RecoverableEvaluationStepError(
                "Stratified predictability CV n_splits cannot exceed the "
                "smallest observed class count, got "
                f"n_splits={n_splits} and min_class_count={min_class_count}."
            )


def compute_predictability_metrics(
        adata: ad.AnnData,
        *,
        target_key: str,
        task: PredictabilityTask,
        selected: Sequence[str],
        probe_params: Mapping[str, Mapping[str, Any]],
        cv_params: Mapping[str, Any],
        tuning_params: Mapping[str, Any],
        overwrite: bool = False,
) -> ad.AnnData:
    """Compute and store cross-validated predictability metrics.

    All task scores and pooled per-class classification metrics are stored under
    `adata.uns["benchrep"]["metrics"]["predictability"][target_key]`.
    Each probe records the `adata.obs` keys for its out-of-fold predictions
    (original labels for classification) and zero-based outer fold indices.
    Existing results for the same target cause a recoverable error unless
    `overwrite=True`.
    """

    if len(selected) == 0:
        raise ValueError("selected must contain at least one predictability probe.")

    previous_columns = _check_predictability_metric_result_available(
        adata,
        target_key=target_key,
        selected=selected,
        overwrite=overwrite,
    )

    cv_params = dict(cv_params)
    tuning_params = dict(tuning_params)
    probe_params = {
        probe_name: dict(params)
        for probe_name, params in probe_params.items()
    }

    tuning_enabled = bool(tuning_params.get("enabled", False))

    cv_spec = build_predictability_cv(
        task=task,
        cv_params=cv_params,
        tuning_enabled=tuning_enabled,
        tuning_params=tuning_params,
    )

    _validate_predictability_data_preconditions(
        adata=adata,
        target_key=target_key,
        task=task,
        cv_params=cv_params,
    )

    input_spec = resolve_predictability_inputs(
        adata,
        target_key=target_key,
        group_key=cv_params.get("group_key"),
        use_groups=cv_spec.use_groups,
    )

    class_labels: list[Any] | None = None

    if task == "classification":
        label_encoder = LabelEncoder()
        input_spec = PredictabilityInputSpec(
            X=input_spec.X,
            y=label_encoder.fit_transform(input_spec.y),
            groups=input_spec.groups,
        )
        class_labels = label_encoder.classes_.tolist()

    tuning_scoring = tuning_params.get("scoring")
    splits = _prepare_predictability_splits(input_spec, cv_spec, tuning_scoring)

    probe_results: dict[str, PredictabilityProbeResult] = {}
    probe_failures: dict[str, str] = {}

    for probe_name in selected:
        probe_builder = EVAL_PREDICTABILITY_PROBES.get(probe_name)

        try:
            probe_spec = probe_builder(
                task=task,
                params=probe_params[probe_name],
            )
        except Exception as error:
            raise RuntimeError(
                f"Failed to build predictability probe {probe_name!r}. "
                f"Original error ({type(error).__name__}): {error}"
            ) from error

        try:
            probe_results[probe_name] = evaluate_predictability_probe(
                input_spec=input_spec,
                cv_spec=splits,
                probe_spec=probe_spec,
                task=task,
                tuning_scoring=tuning_scoring,
            )
        except RecoverableEvaluationStepError as error:
            probe_failures[probe_name] = str(error)
        except Exception as error:
            raise RuntimeError(
                f"Failed to evaluate predictability probe {probe_name!r}. "
                f"Original error ({type(error).__name__}): {error}"
            ) from error

    _finalize_recoverable_predictability_probe_failures(
        probe_results=probe_results,
        probe_failures=probe_failures,
    )

    summaries = {}
    columns = {}
    for name, probe in probe_results.items():
        prediction_key, fold_key = _oof_keys(target_key, name)
        summary = {
            "scores": {metric: asdict(score) for metric, score in probe.scores.items()},
            "best_params_by_fold": probe.best_params_by_fold,
            "tuned": probe.tuned,
            "oof_prediction_key": prediction_key,
            "oof_fold_key": fold_key,
        }
        predictions = probe.oof_predictions
        if class_labels is not None:
            # Align metric arrays with class_labels. Labels such as PI3K/AKT
            # cannot safely be used as HDF5 group names.
            precision, recall, f1, support = precision_recall_fscore_support(
                input_spec.y, predictions, labels=np.arange(len(class_labels)),
                average=None, zero_division=0,
            )
            summary["per_class"] = {
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "f1": f1.tolist(),
                "support": support.tolist(),
            }
            predictions = label_encoder.inverse_transform(predictions)

        summaries[name] = summary
        columns[prediction_key] = predictions
        columns[fold_key] = probe.oof_folds

    result = {
        "target_key": target_key,
        "task": task,
        "cv": dict(cv_params),
        "tuning": dict(tuning_params),
        "probes": summaries,
    }

    if class_labels is not None:
        # Encoded class i corresponds to class_labels[i].
        result["class_labels"] = class_labels

    # Replace a target only after its successful probes are ready. Remove
    # stale columns for probes dropped or skipped during an overwrite.
    for key in previous_columns.difference(columns):
        if key in adata.obs:
            del adata.obs[key]
    for key, values in columns.items():
        adata.obs[key] = values

    _store_predictability_metric_result(
        adata,
        target_key=target_key,
        result=result,
    )

    return adata


def _finalize_recoverable_predictability_probe_failures(
    *,
    probe_results: Mapping[str, PredictabilityProbeResult],
    probe_failures: Mapping[str, str],
) -> None:
    """Warn for partial probe failures or fail when no probe succeeded."""

    if not probe_failures:
        return

    failure_details = "; ".join(
        f"{probe_name}: {reason}"
        for probe_name, reason in probe_failures.items()
    )

    if not probe_results:
        raise RecoverableEvaluationStepError(
            "All selected predictability probes failed recoverably. "
            f"{failure_details}"
        )

    for probe_name, reason in probe_failures.items():
        warnings.warn(
            f"Skipped predictability probe {probe_name!r}: {reason}",
            RuntimeWarning,
            stacklevel=2,
        )


def _oof_keys(target_key: str, probe_name: str) -> tuple[str, str]:
    prefix = f"oof_{target_key}_{probe_name}"
    return f"{prefix}_prediction", f"{prefix}_fold"


def _check_predictability_metric_result_available(
    adata: ad.AnnData,
    *,
    target_key: str,
    selected: Sequence[str],
    overwrite: bool,
) -> set[str]:
    """Return columns owned by this target and protect unrelated annotations."""

    predictability_results = (
        adata.uns
        .get("benchrep", {})
        .get("metrics", {})
        .get("predictability", {})
    )

    if target_key in predictability_results and not overwrite:
        raise RecoverableEvaluationStepError(
            "BenchRep predictability metrics already contain results for "
            f"{target_key!r}. Pass overwrite=True to replace them."
        )

    previous = predictability_results.get(target_key, {}).get("probes", {})
    owned = set()
    for name, summary in previous.items():
        keys = _oof_keys(target_key, name)
        if (summary.get("oof_prediction_key"), summary.get("oof_fold_key")) == keys:
            owned.update(keys)

    for name in selected:
        for key in _oof_keys(target_key, name):
            if key in adata.obs and key not in owned:
                raise RecoverableEvaluationStepError(
                    f"Cannot store out-of-fold results in existing adata.obs[{key!r}]."
                )
    return owned


def _store_predictability_metric_result(
    adata: ad.AnnData,
    *,
    target_key: str,
    result: Mapping[str, Any],
) -> None:
    """Store predictability metric results under the BenchRep namespace.

    Results are written to:

        adata.uns["benchrep"]["metrics"]["predictability"][target_key]

    The resulting structure is:

        adata.uns["benchrep"] = {
            "metrics": {
                "predictability": {
                    target_key: {
                        "target_key": target_key,
                        "task": ...,
                        "cv": ...,
                        "tuning": ...,
                        "probes": {
                            probe_name: {
                                "scores": {metric_name: {...}},
                                "oof_prediction_key": ...,
                                "oof_fold_key": ...,
                                ...
                            },
                        },
                    },
                },
            },
        }
    """

    benchrep_uns = adata.uns.setdefault("benchrep", {})
    metrics_uns = benchrep_uns.setdefault("metrics", {})
    predictability_uns = metrics_uns.setdefault("predictability", {})

    predictability_uns[target_key] = dict(result)


def _to_h5ad_safe_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, tuple):
        return list(value)

    return value