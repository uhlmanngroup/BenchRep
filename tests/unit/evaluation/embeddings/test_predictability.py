"""Tiny real estimators and CV grids; no large fitting workloads."""

import json
from copy import deepcopy

import anndata as ad
import numpy as np
import pytest
from sklearn.base import is_classifier, is_regressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV

from benchrep.evaluation.embeddings import predictability as metrics
from benchrep.evaluation.embeddings import predictability_probes as probes
from benchrep.evaluation.utils import RecoverableEvaluationStepError
from benchrep.records.evaluation_exports import save_evaluation_metrics_json


def _assert_scores(scores, task, y, predictions, folds):
    """Independently recompute all reported scores from the exported OOF rows."""
    expected = {
        "accuracy": accuracy_score,
        "balanced_accuracy": balanced_accuracy_score,
        "matthews_corrcoef": matthews_corrcoef,
        "precision_macro": lambda a, b: precision_score(a, b, average="macro", zero_division=0),
        "f1_macro": lambda a, b: f1_score(a, b, average="macro"),
        "f1_weighted": lambda a, b: f1_score(a, b, average="weighted"),
    } if task == "classification" else {
        "r2": r2_score,
        "neg_mean_absolute_error": lambda a, b: -mean_absolute_error(a, b),
        "neg_median_absolute_error": lambda a, b: -median_absolute_error(a, b),
        "neg_root_mean_squared_error": lambda a, b: -root_mean_squared_error(a, b),
    }
    assert scores.keys() == expected.keys()
    for name, fn in expected.items():
        values = [fn(y[folds == i], predictions[folds == i]) for i in np.unique(folds)]
        score = scores[name]
        assert score["fold_scores"] == pytest.approx(values)
        assert score["mean"] == pytest.approx(np.mean(values))
        assert score["std"] == pytest.approx(np.std(values, ddof=1))
        assert score["n_valid_folds"] == len(values)


@pytest.mark.parametrize("method,task", [
    ("kfold", "regression"), ("stratified_kfold", "classification"),
    ("group_kfold", "regression"), ("stratified_group_kfold", "classification"),
])
def test_nested_tuning_uses_only_outer_training_rows_and_groups(monkeypatch, method, task):
    # Unique row IDs let the spy detect contamination by held-out observations.
    x = np.column_stack([np.arange(24), np.tile([0., 1.], 12)])
    y = x[:, 1] if task == "classification" else x[:, 0] * 0.5
    groups = np.repeat(np.arange(6), 4)
    cv = metrics.build_predictability_cv(
        task=task, cv_params=dict(method=method, n_splits=3, shuffle=False),
        tuning_enabled=True, tuning_params={"inner_cv": {"n_splits": 2}},
    )
    assert cv.use_groups == ("group" in method)
    outer = list(cv.outer_cv.split(x, y, groups if cv.use_groups else None))
    calls = []
    criterion = {
        "kfold": "neg_mean_absolute_error",
        "stratified_kfold": "precision_macro",
        "group_kfold": "neg_median_absolute_error",
        "stratified_group_kfold": "matthews_corrcoef",
    }[method]

    class CheckedSearch(GridSearchCV):
        def fit(self, X, y, **kwargs):
            assert self.scoring == criterion
            train, test = outer[len(calls)]
            np.testing.assert_array_equal(X, x[train])
            np.testing.assert_array_equal(y, input_spec.y[train])
            # GridSearchCV gets the exact local splits already checked by BenchRep.
            assert "groups" not in kwargs
            local_groups = groups[train] if cv.use_groups else None
            if cv.use_groups:
                assert set(groups[train]).isdisjoint(groups[test])
            expected = cv.inner_cv.split(X, y, local_groups)
            for (inner_train, inner_test), (a, b) in zip(self.cv, expected, strict=True):
                np.testing.assert_array_equal(inner_train, a)
                np.testing.assert_array_equal(inner_test, b)
                assert set(X[inner_train, 0]).isdisjoint(X[inner_test, 0])
                if cv.use_groups:
                    assert set(local_groups[inner_train]).isdisjoint(local_groups[inner_test])
            calls.append(train)
            return super().fit(X, y, **kwargs)

    monkeypatch.setattr(metrics, "GridSearchCV", CheckedSearch)
    classification = task == "classification"
    parameter = "C" if classification else "alpha"
    probe = probes.build_linear_predictability_probe(
        task=task, params={"model": "logistic_regression" if classification else "ridge",
                           "standardize": True, parameter: [0.5, 1.0]},
    )
    input_spec = metrics.PredictabilityInputSpec(x, y, groups if cv.use_groups else None)
    result = metrics.evaluate_predictability_probe(
        input_spec=input_spec, cv_spec=cv, probe_spec=probe,
        task=task, tuning_scoring=criterion,
    )
    assert len(calls) == 3
    assert result.tuned is True
    for fold, (_, test) in enumerate(outer):
        np.testing.assert_array_equal(np.flatnonzero(result.oof_folds == fold), test)
    _assert_scores(
        {name: vars(score) for name, score in result.scores.items()},
        task, y, result.oof_predictions, result.oof_folds,
    )
    assert set(result.best_params_by_fold) == {"fold_0", "fold_1", "fold_2"}
    assert all(p[f"estimator__{parameter}"] in [0.5, 1.0]
               for p in result.best_params_by_fold.values())


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("name,params,grid_key", [
    ("knn", {"n_neighbors": [1, 3], "standardize": True}, "estimator__n_neighbors"),
    ("knn", {"n_neighbors": [1, 3], "standardize": False}, "n_neighbors"),
    ("random_forest", {"n_estimators": 3, "max_depth": [1, 2], "random_state": 137,
                       "n_jobs": 1}, "max_depth"),
    ("svm_rbf", {"C": [0.5, 1.0], "standardize": True}, "estimator__C"),
    ("svm_rbf", {"C": [0.5, 1.0], "standardize": False}, "C"),
])
def test_probe_builders_fit_correct_task_and_route_grid(task, name, params, grid_key):
    original = deepcopy(params)
    spec = getattr(probes, f"build_{name}_predictability_probe")(task=task, params=params)
    assert params == original
    assert (is_classifier if task == "classification" else is_regressor)(spec.estimator)
    assert spec.param_grid == {grid_key: params[grid_key.removeprefix("estimator__")]}
    # Apply a candidate as GridSearchCV would, including the Pipeline prefix.
    spec.estimator.set_params(**{grid_key: spec.param_grid[grid_key][0]})
    x = np.arange(12, dtype=float).reshape(6, 2)
    fitted = spec.estimator.fit(x, np.array([0, 0, 0, 1, 1, 1]))
    prediction = fitted.predict(x)
    assert prediction.shape == (6,) and np.isfinite(prediction).all()
    if task == "classification":
        assert set(prediction) <= {0, 1}


@pytest.mark.parametrize("name", ["random_forest", "svm_rbf"])
@pytest.mark.parametrize("value", ["balanced", ["balanced", None]])
def test_regression_rejects_class_weight_even_in_tuning_grid(name, value):
    with pytest.raises(ValueError, match="class_weight"):
        getattr(probes, f"build_{name}_predictability_probe")(
            task="regression", params={"class_weight": value})


@pytest.mark.parametrize("target,groups,method,task,message", [
    ([0, 0, 0, 0], None, "stratified_kfold", "classification", "at least two"),
    ([0, 0, 0, 1], None, "stratified_kfold", "classification", "smallest.*class count"),
    ([0, 1, 0, 1], [0, 0, 0, 0], "group_kfold", "classification", "number of groups"),
    ([0, 1, 0, 1], [0, 0, None, 1], "group_kfold", "classification", "missing values"),
    ([0, 1, 0, 1], None, "group_kfold", "classification", "column is unavailable"),
    ([1., 2., np.inf, 4.], None, "kfold", "regression", "non-finite"),
    (["a", "b", "c", "d"], None, "kfold", "regression", "numeric target"),
])
def test_unusable_targets_or_groups_fail_before_fitting(target, groups, method, task, message):
    data = ad.AnnData(np.ones((4, 2)))
    data.obs["target"] = target
    if groups is not None:
        data.obs["group"] = groups
    with pytest.raises(RecoverableEvaluationStepError, match=message):
        metrics.compute_predictability_metrics(
            data, target_key="target", task=task, selected=["dummy"],
            probe_params={"dummy": {"strategy": "most_frequent"}},
            cv_params=dict(method=method, n_splits=2, group_key="group"),
            tuning_params={"enabled": False},
        )
    assert "benchrep" not in data.uns


def _classify(data, *, selected=("dummy",), overwrite=False):
    metrics.compute_predictability_metrics(
        data, target_key="phase", task="classification", selected=selected,
        probe_params={"dummy": {"strategy": "most_frequent"}, "knn": {"n_neighbors": 1}},
        cv_params=dict(method="stratified_kfold", n_splits=2,
                       shuffle=True, random_state=137),
        tuning_params={}, overwrite=overwrite,
    )
    return data.uns["benchrep"]["metrics"]["predictability"]["phase"]


def test_per_class_report_and_decoded_predictions_round_trip(tmp_path):
    data = ad.AnnData(np.arange(12.).reshape(6, 2))
    data.obs_names = ["f", "a", "e", "b", "d", "c"]
    data.obs["phase"] = ["G1/S", "M", "G1/S", "G1/S", "M", "G1/S"]
    _classify(data, selected=("dummy", "knn"))
    path = save_evaluation_metrics_json(adata=data, output_dir=tmp_path)
    target = json.loads(path.read_text())["predictability"]["phase"]
    assert target["class_labels"] == ["G1/S", "M"]
    probe = target["probes"]["dummy"]
    assert probe["per_class"]["support"] == [4, 2]
    assert probe["per_class"]["precision"] == pytest.approx([2 / 3, 0])
    assert probe["per_class"]["recall"] == [1, 0]
    assert probe["per_class"]["f1"] == pytest.approx([0.8, 0])

    data.write_h5ad(tmp_path / "probes.h5ad")
    restored = ad.read_h5ad(tmp_path / "probes.h5ad")
    saved = restored.uns["benchrep"]["metrics"]["predictability"]["phase"]
    np.testing.assert_array_equal(saved["probes"]["dummy"]["per_class"]["support"], [4, 2])
    assert restored.obs_names.equals(data.obs_names)
    assert restored.obs[probe["oof_prediction_key"]].tolist() == ["G1/S"] * 6
    assert "scoring" not in target and "scoring" not in target["cv"]
    for name, entry in target["probes"].items():
        assert {"fold_scores", "mean_score", "std_score"}.isdisjoint(entry)
        obs = restored.obs
        folds = obs[entry["oof_fold_key"]].to_numpy()
        assert np.bincount(folds).tolist() == [3, 3]
        for scores in (entry["scores"], saved["probes"][name]["scores"]):
            _assert_scores(
                scores, "classification", obs["phase"].to_numpy(),
                obs[entry["oof_prediction_key"]].to_numpy(), folds,
            )


def test_fold_scores_with_a_class_missing_from_the_test_fold():
    # Class 2 is predicted but absent from the ground truth on this fold.
    scores = metrics._score_outer_fold(
        "classification", np.array([0, 0, 0, 1]), np.array([0, 0, 2, 1]),
    )
    assert scores == pytest.approx({
        "accuracy": 3 / 4,
        "balanced_accuracy": (2 / 3 + 1) / 2,
        "matthews_corrcoef": 5 / np.sqrt(60),
        "precision_macro": 2 / 3,
        "f1_macro": (0.8 + 1 + 0) / 3,
        "f1_weighted": (0.8 * 3 + 1) / 4,
    })


def test_median_absolute_error_uses_the_fold_median_and_is_negated():
    scores = metrics._score_outer_fold(
        "regression", np.array([1, 2, 90]), np.array([0, 4, 0]),
    )
    assert scores["neg_median_absolute_error"] == -2
    assert scores["neg_mean_absolute_error"] == -31


def test_regression_keeps_fractional_predictions_for_integer_targets():
    data = ad.AnnData(np.ones((8, 2)))
    data.obs["value"] = np.arange(8)
    metrics.compute_predictability_metrics(
        data, target_key="value", task="regression", selected=["dummy"],
        probe_params={"dummy": {"strategy": "mean"}},
        cv_params=dict(method="kfold", n_splits=2, shuffle=False),
        tuning_params={},
    )
    result = data.uns["benchrep"]["metrics"]["predictability"]["value"]
    probe = result["probes"]["dummy"]
    assert "per_class" not in probe
    assert data.obs[probe["oof_prediction_key"]].tolist() == [5.5] * 4 + [1.5] * 4
    _assert_scores(
        probe["scores"], "regression", data.obs["value"].to_numpy(),
        data.obs[probe["oof_prediction_key"]].to_numpy(),
        data.obs[probe["oof_fold_key"]].to_numpy(),
    )


@pytest.mark.parametrize(("values", "valid"), [
    ([0, 1, 2, 4, 5], 2),  # a singleton test fold
    ([0, 0, 2, 3, 4, 4], 1),  # two constant test folds
    ([0, 0, 2, 2, 4, 4], 0),
])
def test_undefined_r2_preserves_other_metrics_and_fold_positions(tmp_path, values, valid):
    data = ad.AnnData(np.ones((len(values), 2)))
    data.obs["value"] = values
    metrics.compute_predictability_metrics(
        data, target_key="value", task="regression", selected=["dummy"],
        probe_params={"dummy": {"strategy": "mean"}},
        cv_params=dict(method="kfold", n_splits=3, shuffle=False), tuning_params={},
    )
    path = save_evaluation_metrics_json(adata=data, output_dir=tmp_path)
    probe = json.loads(path.read_text())["predictability"]["value"]["probes"]["dummy"]
    scores = probe["scores"]
    assert scores["neg_mean_absolute_error"]["n_valid_folds"] == 3
    assert scores["neg_median_absolute_error"]["n_valid_folds"] == 3
    assert scores["neg_root_mean_squared_error"]["n_valid_folds"] == 3
    r2 = scores["r2"]
    assert r2["n_valid_folds"] == valid
    assert (r2["mean"] is None) == (valid == 0)
    assert (r2["std"] is None) == (valid < 2)
    data.write_h5ad(tmp_path / "regression.h5ad")
    saved = ad.read_h5ad(tmp_path / "regression.h5ad")
    saved_r2 = saved.uns["benchrep"]["metrics"]["predictability"]["value"][
        "probes"]["dummy"]["scores"]["r2"]
    for fold, value in enumerate(r2["fold_scores"]):
        rows = saved.obs[probe["oof_fold_key"]] == fold
        undefined = saved.obs.loc[rows, "value"].nunique() == 1
        assert (value is None) == undefined
        assert np.isnan(saved_r2["fold_scores"][fold]) == undefined
    assert np.isfinite(saved.obs[probe["oof_prediction_key"]]).all()


def test_each_outer_fold_calls_predict_once(monkeypatch):
    draws = []
    original = probes.DummyClassifier.predict

    def record_draw(self, X):
        prediction = original(self, X)
        draws.append(prediction.copy())
        return prediction

    monkeypatch.setattr(probes.DummyClassifier, "predict", record_draw)
    data = ad.AnnData(np.ones((12, 2)))
    data.obs["phase"] = [10, 20] * 6
    metrics.compute_predictability_metrics(
        data, target_key="phase", task="classification", selected=["dummy"],
        probe_params={"dummy": {"strategy": "uniform", "random_state": 137}},
        cv_params=dict(method="kfold", n_splits=2, shuffle=False),
        tuning_params={},
    )
    assert len(draws) == 2
    probe = data.uns["benchrep"]["metrics"]["predictability"]["phase"]["probes"]["dummy"]
    _assert_scores(
        probe["scores"], "classification", data.obs["phase"].to_numpy(),
        data.obs[probe["oof_prediction_key"]].to_numpy(),
        data.obs[probe["oof_fold_key"]].to_numpy(),
    )
    np.testing.assert_array_equal(data.obs["oof_phase_dummy_prediction"],
                                  np.array([10, 20])[np.concatenate(draws)])


def test_overwrite_only_replaces_columns_owned_by_this_target():
    data = ad.AnnData(np.ones((12, 2)))
    data.obs["phase"] = [10, 20] * 6
    data.obs["oof_phase_dummy_prediction"] = 42
    with pytest.raises(RecoverableEvaluationStepError, match="oof_phase_dummy_prediction"):
        _classify(data, overwrite=True)
    assert (data.obs["oof_phase_dummy_prediction"] == 42).all()
    assert "benchrep" not in data.uns
    del data.obs["oof_phase_dummy_prediction"]

    _classify(data, selected=("knn", "dummy"))
    with pytest.raises(RecoverableEvaluationStepError, match="overwrite"):
        _classify(data)
    _classify(data, overwrite=True)
    assert set(data.obs) == {"phase", "oof_phase_dummy_fold", "oof_phase_dummy_prediction"}


def test_unseeded_probes_share_both_levels_and_only_grids_are_tuned(monkeypatch, tmp_path):
    data = ad.AnnData(np.arange(48.).reshape(24, 2))
    data.obs["y"] = [0, 1] * 12
    data.obs["group"] = np.repeat(np.arange(6), 4)
    calls = []

    class CheckedSearch(GridSearchCV):
        def fit(self, X, y, **kwargs):
            assert self.param_grid
            calls.append((X[:, 0].tolist(), [(a.tolist(), b.tolist()) for a, b in self.cv]))
            return super().fit(X, y, **kwargs)

    monkeypatch.setattr(metrics, "GridSearchCV", CheckedSearch)
    metrics.compute_predictability_metrics(
        data, target_key="y", task="classification", selected=["dummy", "linear", "knn"],
        probe_params={
            "dummy": {"strategy": "most_frequent"},
            "linear": {"model": "logistic_regression", "C": [0.5, 1.0]},
            "knn": {"n_neighbors": [1, 3]},
        },
        cv_params=dict(method="group_kfold", group_key="group", n_splits=3,
                       shuffle=True, random_state=None),
        tuning_params={"enabled": True, "scoring": "accuracy", "inner_cv": {"n_splits": 2}},
    )
    assert len(calls) == 6
    assert calls[:3] == calls[3:]
    folds = data.obs["oof_y_dummy_fold"]
    assert set(folds) == {0, 1, 2}
    assert (folds.groupby(data.obs["group"]).nunique() == 1).all()
    for name in ("linear", "knn"):
        np.testing.assert_array_equal(folds, data.obs[f"oof_y_{name}_fold"])

    path = save_evaluation_metrics_json(adata=data, output_dir=tmp_path)
    data.write_h5ad(tmp_path / "tuning.h5ad")
    saved = ad.read_h5ad(tmp_path / "tuning.h5ad")
    for results in (json.loads(path.read_text()), saved.uns["benchrep"]["metrics"]):
        target = results["predictability"]["y"]
        assert target["tuning"]["enabled"]
        assert not target["probes"]["dummy"]["tuned"]
        assert target["probes"]["dummy"].get("best_params_by_fold") is None
        for name in ("linear", "knn"):
            probe = target["probes"][name]
            assert probe["tuned"] and len(probe["best_params_by_fold"]) == 3


def _tune_ridge(data, scoring, n_splits):
    metrics.compute_predictability_metrics(
        data, target_key="y", task="regression", selected=["linear", "dummy"],
        probe_params={
            "linear": {"model": "ridge", "alpha": [1000.0, 0.01]},
            "dummy": {"strategy": "mean"},
        },
        cv_params=dict(method="kfold", n_splits=2, shuffle=False),
        tuning_params={"enabled": True, "scoring": scoring, "inner_cv": {"n_splits": n_splits}},
    )
    return data.uns["benchrep"]["metrics"]["predictability"]["y"]["probes"]


@pytest.mark.parametrize("values,inner", [
    ([0, 1, 2, 3, 4, 5], 3),             # singleton validation folds
    ([1, 1, 2, 2, 3, 3, 4, 4], 2),       # constant validation folds
    ([1, 1, 2, 3, 4, 5, 6, 7], 2),       # one invalid fold in the second outer split
])
def test_undefined_inner_r2_skips_only_the_tuned_probe(values, inner):
    data = ad.AnnData(np.arange(len(values) * 2.).reshape(-1, 2))
    data.obs["y"] = values
    other = data.copy()
    with pytest.warns(RuntimeWarning, match="Skipped.*linear.*R².*inner fold"):
        results = _tune_ridge(data, "r2", inner)
    assert set(results) == {"dummy"}
    assert set(data.obs) == {"y", "oof_y_dummy_prediction", "oof_y_dummy_fold"}
    # The same validation targets are usable for absolute error.
    results = _tune_ridge(other, "neg_mean_absolute_error", inner)
    assert results["linear"]["tuned"] and not results["dummy"]["tuned"]


def test_valid_inner_r2_selects_the_less_regularized_ridge_on_linear_data():
    data = ad.AnnData(np.arange(12., dtype=float)[:, None])
    data.obs["y"] = 2 * data.X[:, 0] + 1
    result = _tune_ridge(data, "r2", 3)["linear"]
    assert result["best_params_by_fold"] == {
        "fold_0": {"estimator__alpha": 0.01},
        "fold_1": {"estimator__alpha": 0.01},
    }


def test_impossible_inner_split_leaves_fixed_probe_available():
    data = ad.AnnData(np.arange(16.).reshape(8, 2))
    data.obs["y"] = np.arange(8)
    with pytest.warns(RuntimeWarning, match="Skipped.*linear.*Cannot split outer fold"):
        results = _tune_ridge(data, "r2", 9)
    assert set(results) == {"dummy"}


@pytest.mark.filterwarnings("ignore:Scoring failed")
@pytest.mark.filterwarnings("ignore:One or more of the test scores are non-finite")
def test_all_invalid_candidate_scores_cannot_select_a_winner():
    data = ad.AnnData(np.arange(16.).reshape(8, 2))
    data.obs["y"] = np.arange(8)
    # Both candidates fit the outer training set, but neither fits an inner training set.
    with pytest.raises(RecoverableEvaluationStepError, match="Non-finite best inner CV score"):
        metrics.compute_predictability_metrics(
            data, target_key="y", task="regression", selected=["knn"],
            probe_params={"knn": {"n_neighbors": [3, 4]}},
            cv_params=dict(method="kfold", n_splits=2, shuffle=False),
            tuning_params={"enabled": True, "scoring": "neg_mean_absolute_error",
                           "inner_cv": {"n_splits": 2}},
        )
    assert set(data.obs) == {"y"} and "benchrep" not in data.uns


@pytest.mark.parametrize("task,standardize", [("classification", True), ("regression", False)])
def test_infeasible_knn_leaves_successful_probes_intact(task, standardize):
    data = ad.AnnData(np.arange(16.).reshape(8, 2))
    data.obs["y"] = [0, 1] * 4
    settings = dict(
        target_key="y", task=task,
        probe_params={
            "knn": {"n_neighbors": 5, "standardize": standardize},
            "dummy": {"strategy": "mean" if task == "regression" else "most_frequent"},
        },
        cv_params=dict(method="kfold", n_splits=2, shuffle=False), tuning_params={},
    )
    with pytest.raises(RecoverableEvaluationStepError, match="All selected.*n_neighbors=5"):
        metrics.compute_predictability_metrics(data, selected=["knn"], **settings)
    assert set(data.obs) == {"y"} and "benchrep" not in data.uns
    with pytest.warns(RuntimeWarning, match="Skipped.*knn.*n_neighbors=5"):
        metrics.compute_predictability_metrics(data, selected=["dummy", "knn"], **settings)
    assert set(data.uns["benchrep"]["metrics"]["predictability"]["y"]["probes"]) == {"dummy"}
    assert set(data.obs) == {"y", "oof_y_dummy_prediction", "oof_y_dummy_fold"}


def test_nonfinite_predictions_skip_only_the_affected_probe(monkeypatch):
    data = ad.AnnData(np.arange(16.).reshape(8, 2))
    data.obs["phase"] = [0, 1] * 4
    monkeypatch.setattr(probes.DummyClassifier, "predict", lambda self, X: np.full(len(X), np.nan))
    with pytest.warns(RuntimeWarning, match="Skipped.*dummy.*Non-finite"):
        result = _classify(data, selected=("dummy", "knn"))
    assert set(result["probes"]) == {"knn"}
    assert set(data.obs) == {"phase", "oof_phase_knn_prediction", "oof_phase_knn_fold"}
