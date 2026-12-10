# Predictability probes

A predictability probe is a supervised estimator trained to predict an observation annotation from a saved representation, assessing how readily that information can be recovered. Built-ins include linear and nonlinear probes, plus a dummy baseline that measures performance without using the embedding.

## Define the target and probes

Probes can be configured under `metrics`. Features come from `adata.X`; each key in `metrics.predictability.targets` names a column of `adata.obs`. Targets are evaluated independently and can use different tasks and settings:

```yaml
metrics:
  predictability:
    enabled: true
    targets:
      label:
        task: classification
        selected: [dummy, linear]
      measured_value:
        task: regression
        selected: [dummy, linear]
```

This config fragment requires both `label` and `measured_value` columns to be in the AnnData input. `task` defaults to `classification`; set it to `regression` for regression targets. BenchRep does not infer the task from the target column's dtype.

All built-in probes use scikit-learn estimators except `xgboost`, which uses XGBoost.

| Probe | Classification | Regression |
| --- | --- | --- |
| `dummy` | Dummy classifier; most-frequent class by default | Dummy regressor; target mean by default |
| `linear` | Logistic regression | Ridge regression |
| `knn` | Nearest-neighbor classifier | Nearest-neighbor regressor |
| `random_forest` | Random forest classifier | Random forest regressor |
| `svm_rbf` | RBF support-vector classifier | RBF support-vector regressor |
| `xgboost` | XGBoost classifier | XGBoost regressor |

Omitting `selected` uses all listed probes except optional XGBoost. `selected: all` uses every registered probe. Predictability itself remains disabled until explicitly enabled, avoiding an unexpectedly expensive set of fits.

As with [metric groups](metrics.md#select-metrics-and-parameters), probe settings are supplied by name under `params`, here within each target's configuration. When configuring `params.linear`, identify which estimator's parameters you are supplying: `model: logistic_regression` for classification or `model: ridge` for regression. Full parameters and dependency requirements appear in the [evaluation schema reference](../../reference/schemas/evaluation.md) and [component catalogue](../../reference/components.md).

## Estimate performance on held-out observations

Probes are scored on held-out cross-validation folds. Defaults are 5 outer folds, stratified for classification and ordinary K-fold for regression, with seeded shuffling. The default scores are balanced accuracy and R², respectively.

Probes for a target share its configured splitting strategy. Linear, k-NN, and RBF-SVM probes standardize features by default within each training fold, using a scikit-learn pipeline to keep test observations out of preprocessing fits.

For related observations that should stay together, choose a grouped strategy and provide an observation column identifying the groups:

```yaml
metrics:
  predictability:
    enabled: true
    targets:
      label:
        task: classification
        selected: [dummy, linear]
        cv:
          method: stratified_group_kfold
          group_key: subject_id
          n_splits: 5
```

[`stratified_group_kfold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) keeps each group within one fold while approximating target-class proportions; a fold may contain multiple groups. Ordinary [`stratified_kfold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html) preserves class proportions without enforcing group separation. The available observations, classes, and groups must support the requested number of folds.

!!! note "Scope of probe cross-validation"
    Probe cross-validation separates probe fitting from scoring. Its scores can still be biased if the held-out observations were used earlier to fit preprocessing or select the representation.

## Tune inside the training folds

BenchRep supports hyperparameter tuning through **nested cross-validation**, separating parameter selection from performance estimation. Tuning is disabled by default; enable it and provide lists of candidate values for the estimator parameters you want to tune:

```yaml
metrics:
  predictability:
    enabled: true
    targets:
      label:
        task: classification
        selected: [linear]
        tuning:
          enabled: true
          inner_cv:
            n_splits: 3
        params:
          linear:
            model: logistic_regression
            C: [0.1, 1.0, 10.0]
```

For each outer fold, an inner grid search selects parameters using only that outer fold's training observations. The chosen estimator then scores the untouched outer test observations. The inner splitter follows the outer strategy, including group boundaries when applicable, and uses the same scoring rule.

Scalar parameters stay fixed; list-valued parameters define tuning candidates and require tuning to be enabled. Enabling tuning requires a candidate list for at least one selected probe. Note that the number of fits grows with the number of parameter combinations multiplied by the inner and outer fold counts.

## Results and implementation

For the target `label`, `evaluation_result.get_metric("predictability", "label")` returns its results. The target's `probes` mapping records each probe's fold scores, mean, sample standard deviation across folds, and selected parameters per fold when tuned. See [Read the results](metrics.md#read-the-results) for AnnData storage and JSON export.

Negated error scorers follow scikit-learn's higher-is-better convention. The workflow does not export a final fitted probe.

During configuration resolution, each target becomes a `PredictabilityTargetSpec` containing its task, selected probes, and resolved probe, CV, and tuning settings. These objects are collected in the shared `EvaluationStepSpec`'s `predictability_targets` field.

`compute_predictability_metrics()` runs as a separate AnnData pipeline step for each target. It validates the target data and calls `resolve_predictability_inputs()`, which returns a `PredictabilityInputSpec` containing feature, target, and optional group arrays. The coordinator then encodes classification labels. `build_predictability_cv()` returns a `PredictabilityCVSpec` containing the outer splitter, optional inner splitter, and whether grouping is required.

Registered probe builders return a `PredictabilityProbeSpec` containing an estimator and its parameter grid. When standardization is enabled, the builder wraps the estimator in a scikit-learn pipeline and adjusts tuning parameter names to address the wrapped estimator. See the [probe builders](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/embeddings/predictability_probes.py).

`evaluate_predictability_probe()` clones the estimator for each outer fold. Without tuning, it fits on that fold's training observations and scores its test observations. With tuning, `GridSearchCV` selects parameters through inner CV and refits the best configuration on the full outer training fold before scoring the outer test fold. Grouped tuning receives only the corresponding training-fold group labels. The function returns a `PredictabilityProbeResult`, which the coordinator stores under the probe's name. See the [predictability runner](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/embeddings/predictability.py).

Recoverable split or fitting failures and non-finite scores invalidate the affected probe's entire result, rather than retaining an incomplete set of fold scores. Successful probes are retained when another fails recoverably; if all selected probes fail, the target's step fails. Unexpected exceptions propagate. Other analyses continue after recoverable failures according to the [pipeline's failure rules](inputs.md#implementation).
