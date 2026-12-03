"""Tiny real estimators and CV grids; no large fitting workloads."""

from copy import deepcopy

import anndata as ad
import numpy as np
import pytest
from sklearn.base import is_classifier, is_regressor
from sklearn.model_selection import GridSearchCV

from benchrep.evaluation.embeddings import predictability as metrics
from benchrep.evaluation.embeddings import predictability_probes as probes
from benchrep.evaluation.utils import RecoverableEvaluationStepError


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

    class CheckedSearch(GridSearchCV):
        def fit(self, X, y, **kwargs):
            train, test = outer[len(calls)]
            np.testing.assert_array_equal(X, x[train])
            np.testing.assert_array_equal(y, input_spec.y[train])
            if cv.use_groups:
                np.testing.assert_array_equal(kwargs["groups"], groups[train])
                assert set(groups[train]).isdisjoint(groups[test])
            else:
                assert "groups" not in kwargs
            for inner_train, inner_test in self.cv.split(X, y, kwargs.get("groups")):
                assert set(X[inner_train, 0]).isdisjoint(X[inner_test, 0])
                if cv.use_groups:
                    local_groups = kwargs["groups"]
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
        scoring="accuracy" if classification else "neg_mean_squared_error",
        tuning_enabled=True,
    )
    assert len(calls) == len(result.fold_scores) == 3
    assert np.isfinite(result.fold_scores).all()
    assert result.mean_score == pytest.approx(np.mean(result.fold_scores))
    assert result.std_score == pytest.approx(np.std(result.fold_scores, ddof=1))
    assert result.tuned is True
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
            cv_params=dict(method=method, n_splits=2, group_key="group",
                           scoring="accuracy" if task == "classification" else "r2"),
            tuning_params={"enabled": False},
        )
    assert "benchrep" not in data.uns
