import sys

import pytest

from benchrep.evaluation.embeddings import predictability_probes as probes


@pytest.mark.parametrize(
    "task, model, required",
    [
        ("classification", "ridge", "logistic_regression"),
        ("regression", "logistic_regression", "ridge"),
    ],
)
def test_linear_probe_requires_the_model_for_the_requested_task(task, model, required):
    with pytest.raises(ValueError, match=required):
        probes.build_linear_predictability_probe(task=task, params={"model": model})


def test_empty_tuning_grid_and_unknown_dummy_parameters_fail_explicitly():
    with pytest.raises(ValueError, match="n_neighbors.*empty"):
        probes.build_knn_predictability_probe(task="regression", params={"n_neighbors": []})
    with pytest.raises(ValueError, match="max_depth"):
        probes.build_dummy_predictability_probe(
            task="classification", params={"strategy": "prior", "max_depth": 3},
        )


def test_missing_xgboost_reports_the_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "xgboost", None)
    with pytest.raises(ImportError, match="optional xgboost") as caught:
        probes.build_xgboost_predictability_probe(task="classification", params={})
    assert isinstance(caught.value.__cause__, ImportError)


@pytest.mark.parametrize("task, name", [("classification", "XGBClassifier"), ("regression", "XGBRegressor")])
def test_xgboost_probe_separates_fixed_and_tuned_parameters(task, name):
    xgboost = pytest.importorskip("xgboost")
    spec = probes.build_xgboost_predictability_probe(
        task=task, params={"n_estimators": 3, "max_depth": [1, 2]},
    )
    assert isinstance(spec.estimator, getattr(xgboost, name))
    assert spec.estimator.get_params()["n_estimators"] == 3
    assert spec.param_grid == {"max_depth": [1, 2]}
    spec.estimator.set_params(max_depth=2)
    assert spec.estimator.get_params()["max_depth"] == 2
