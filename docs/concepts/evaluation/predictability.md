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

BenchRep uses five outer folds with seeded shuffling by default. It stratifies the folds for classification and uses ordinary K-fold for regression. Each probe predicts the held-out observations once per outer fold. BenchRep uses those predictions to compute **all scores for the task**, even when tuning is disabled.

| Task | Scores reported per outer fold |
| --- | --- |
| Classification | `accuracy`, `balanced_accuracy`, `matthews_corrcoef`, `precision_macro`, `f1_macro`, `f1_weighted` |
| Regression | `r2`, `neg_mean_absolute_error`, `neg_median_absolute_error`, `neg_root_mean_squared_error` |

Balanced accuracy averages recall across classes present in the test fold. Macro precision and macro F1 give equal weight to each class present in the true or predicted labels. A class with no predictions receives zero precision. Weighted F1 weights each class by its number of true observations in that fold.

The Matthews correlation coefficient (MCC) measures the association between true and predicted labels for binary and multiclass targets. A score of 1 indicates perfect classification. If the probe predicts a single class throughout a fold, scikit-learn returns 0.

Regression errors follow scikit-learn's higher-is-better convention. For example, a score of −0.3 for `neg_mean_absolute_error` means an MAE of 0.3. Median absolute error is less sensitive to unusually large errors than mean absolute error.

All probes for a target use the same outer folds. With `cv.random_state: null` and shuffling enabled, these folds can change between runs but are shared within a run. Linear, k-NN, and RBF-SVM probes standardize features by default within each training fold, using a scikit-learn pipeline to keep test observations out of preprocessing fits.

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
          scoring: f1_macro
          inner_cv:
            n_splits: 3
        params:
          linear:
            model: logistic_regression
            C: [0.1, 1.0, 10.0]
```

For each outer fold, an inner grid search selects parameters using only that fold's training observations. The inner splitter follows the outer strategy, including any group boundaries. In this example, the search chooses the value of `C` with the highest mean macro F1 across the three inner folds. BenchRep then refits the probe on the entire outer training fold and reports all classification scores on the outer test fold.

`tuning.scoring` selects a single criterion for the inner search from the scores listed above. It defaults to `balanced_accuracy` for classification and `r2` for regression. If supplied, it must match the task even when tuning is disabled.

List-valued parameters define tuning candidates and require `tuning.enabled: true`. At least one selected probe must have a candidate list when tuning is enabled. Tuned probes share the same inner folds for each outer training set. BenchRep fits probes with only fixed parameters once per outer fold and records `tuned: false` for them.

For each tuned probe, the number of inner fits is the number of candidate combinations multiplied by the inner and outer fold counts. Refitting the selected configuration adds one fit per outer fold.

!!! note "Choosing R² for tuning"
    When tuning on R², **each inner validation fold** must contain at least two distinct target values. Otherwise, BenchRep skips the probes that require tuning and still evaluates fixed probes. Adjust the splits or choose an error metric such as `neg_mean_absolute_error`.

## Results and implementation

In both `metrics.json` and `adata.uns["benchrep"]["metrics"]`, each target has a `probes` mapping. For example, the linear probe's macro F1 for the target `label` is available at `predictability.label.probes.linear.scores.f1_macro`. You can also read it from the workflow result.

```python
score = evaluation_result.get_metric(
    "predictability", "label", "probes", "linear", "scores", "f1_macro"
)
print(score["fold_scores"], score["mean"], score["std"])
```

Each score records the values in outer fold order (`fold_scores`), the number of valid folds (`n_valid_folds`), the unweighted mean of valid folds (`mean`), and their sample standard deviation (`std`). If a test fold has a single observation or a constant target, R² is undefined. Its place in the list is preserved as `null` in JSON and `NaN` in AnnData. The other scores remain available. A mean requires at least one valid fold and a sample standard deviation requires at least two.

For tuned probes, `best_params_by_fold` records the selected hyperparameters for each outer fold. The workflow does not export a final fitted probe. See [Read the results](metrics.md#read-the-results) for AnnData storage and JSON export.

### Per-class metrics and out-of-fold predictions

Each **out-of-fold (OOF) prediction** comes from the probe fitted while that observation was held out. For classification and regression, BenchRep writes two columns per successful probe to the evaluated `adata.obs`, in the original observation order.

| Example column | Contents |
| --- | --- |
| `oof_label_linear_prediction` | Predicted class in the original label encoding, or the numeric prediction for regression |
| `oof_label_linear_fold` | Zero-based index of the outer test fold, corresponding to an entry in `fold_scores` |

For classification, `metrics.json` and `adata.uns["benchrep"]["metrics"]` also report **precision, recall, F1, and support** for each class in `class_labels` order. BenchRep pools the OOF predictions across all outer folds before computing these metrics. Support counts observations with that true label. A class the probe never predicts receives zero precision and F1. Metrics computed from pooled predictions can differ from the mean of the corresponding fold scores, particularly when folds differ in size or class composition.

For example, to inspect the linear probe's per-class results and find misclassified observations:

```python
import pandas as pd

target = evaluation_result.get_metric("predictability", "label")
probe = target["probes"]["linear"]
report = pd.DataFrame(probe["per_class"], index=target["class_labels"])

obs = evaluation_result.adata.obs
prediction, fold = probe["oof_prediction_key"], probe["oof_fold_key"]
errors = obs.loc[obs["label"].to_numpy() != obs[prediction].to_numpy(), ["label", prediction, fold]]
```

The two keys in `metrics.json` point to the observation columns. Setting `overwrite: true` replaces the target's previous results and removes OOF columns for probes no longer included. If an unrelated column already has the name of an OOF output, the predictability step for that target fails recoverably.

BenchRep rejects [conflicts between enabled analyses](reductions-clustering.md#choose-output-keys) before the pipeline runs. For example, replacing a probe result cannot delete a fold column used to group another target’s CV splits.

### Implementation

During configuration resolution, each target becomes a `PredictabilityTargetSpec` containing its task, selected probes, and resolved probe, CV, and tuning settings. These objects are collected in the shared `EvaluationStepSpec`'s `predictability_targets` field.

`compute_predictability_metrics()` runs as a separate AnnData pipeline step for each target. It validates the target data and calls `resolve_predictability_inputs()`, which returns a `PredictabilityInputSpec` containing feature, target, and optional group arrays. The coordinator then encodes classification labels. `build_predictability_cv()` returns a `PredictabilityCVSpec` containing the outer splitter, optional inner splitter, and whether grouping is required.

Registered probe builders return a `PredictabilityProbeSpec` containing an estimator and its parameter grid. When standardization is enabled, the builder wraps the estimator in a scikit-learn pipeline and adjusts tuning parameter names to address the wrapped estimator. See the [probe builders](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/embeddings/predictability_probes.py).

`evaluate_predictability_probe()` clones the estimator for each outer fold. Without tuning, it fits on that fold's training observations and scores its test observations. With tuning, `GridSearchCV` selects parameters through inner CV and refits the best configuration on the full outer training fold before scoring the outer test fold. For grouped CV, BenchRep uses only the outer training groups to generate each set of inner splits, then passes those indices to `GridSearchCV`. The function returns a `PredictabilityProbeResult` containing the score summaries, tuning results, OOF predictions, and fold indices. See the [predictability runner](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/embeddings/predictability.py).

For k-NN, choose `n_neighbors` no larger than the smallest training set used for prediction, including inner training sets when tuning. If an outer training set contains too few observations for the fitted k-NN probe, BenchRep skips that probe.

A recoverable split or fitting failure, a non-finite best inner score, or non-finite predictions invalidate the affected probe's entire result. BenchRep retains successful probes. If all selected probes fail, the target's step fails. Unexpected exceptions propagate. Other analyses continue after recoverable failures according to the [pipeline's failure rules](inputs.md#implementation).
