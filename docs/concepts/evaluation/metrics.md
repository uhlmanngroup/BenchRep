# Metrics and their contracts

Evaluation metrics measure properties of saved representations or reconstruction pairs, returning scalars, vectors, or named collections of either.

## What each metric group measures

| Group | Inputs passed to the metric | Question | Workflow defaults |
| --- | --- | --- | --- |
| Internal clustering | `adata.X`, cluster assignments | How compact and separated are the clusters? | Silhouette, Calinski–Harabasz, Davies–Bouldin |
| External clustering | Reference labels, cluster assignments | How well do clusters match reference labels? | Adjusted mutual information, adjusted Rand index, homogeneity |
| Embedding | `adata.X` | How are values distributed per dimension? | Mean, median, standard deviation, minimum, maximum, quantiles |
| Reconstruction | Input and reconstructed image arrays | How closely do reconstructions match the inputs? | MAE, MSE, RMSE, maximum absolute error |

External clustering metrics use `metrics.clustering.external.label_key`, which defaults to `label` in `adata.obs`. Internal metrics need suitable cluster assignments and can be undefined, for example when only one cluster remains. HDBSCAN noise handling is described under [Reductions and clustering](reductions-clustering.md#interpret-and-retain-the-outputs).

The registered [Calinski–Harabasz implementation](../../reference/components.md#clustering-metric-implementation) promotes its input to float64 to avoid overflow on low-precision embeddings. Stored representations and other metrics are unchanged.

Embedding statistics describe the representation's scale and distribution, rather than its task performance. For a supervised question such as whether an embedding preserves a particular annotation, use [Predictability probes](predictability.md).

## Select metrics and parameters

Within a metric group, `selected` accepts registered names or aliases:

```yaml
metrics:
  embedding:
    selected: [mean, standard_deviation, quantiles]
    params:
      standard_deviation:
        ddof: 1
      quantiles:
        q: [0.05, 0.5, 0.95]

  clustering:
    external:
      label_key: label
      selected: [adjusted_mutual_info, adjusted_rand_index]

  reconstruction:
    selected: [mse, mae]
    reduction: both
```

Each [enabled metric group](inputs.md#select-the-work-to-perform) uses its workflow defaults when `selected` is omitted or `null`. An explicit list selects only the named metrics. `selected: all` includes every metric registered in that group, including external registrations.

The group's `params` mapping supplies keyword arguments by metric name or alias. These are used when the metric runs, whether selected explicitly, by default, or through `selected: all`. Use [`inspect_registry()`][benchrep.inspect_registry] to inspect the accepted arguments, for example `inspect_registry("embedding_metric", "quantiles")`. The [component catalogue](../../reference/components.md) lists metric registries and built-ins.

## Result contracts

As previously discussed, architecture and loss registries use [`ArchitectureComponent`](../models/component-contracts.md) and [`LossComponent`](../models/losses.md) entries, respectively. Evaluation metric registries use another entry type, [`EvaluationMetric`][benchrep.evaluation.metrics.contracts.EvaluationMetric], a dataclass pairing a callable with its expected result type:

| `result_kind` | Meaning |
| --- | --- |
| `scalar` | One finite real number |
| `scalar_mapping` | A nonempty mapping of names to finite real numbers |
| `vector` | A one-dimensional vector of finite real values on a declared axis |
| `vector_mapping` | A nonempty mapping of names to such vectors on that axis |

The following examples use `metric_fn` as the metric callable.

**`scalar`**

```python
EvaluationMetric(metric_fn, result_kind="scalar")
# Returns: 0.8
# Stored: {"kind": "scalar", "value": 0.8}
```

**`scalar_mapping`**

```python
EvaluationMetric(metric_fn, result_kind="scalar_mapping")
# Returns: {"precision": 0.8, "recall": 0.6}
# Stored: {"kind": "scalar_mapping",
#          "keys": ["precision", "recall"], "values": [0.8, 0.6]}
```

**`vector`**

```python
EvaluationMetric(
    metric_fn, result_kind="vector", vector_axis="embedding_dimension",
)
# Returns: [0.2, 0.8]
# Stored: {"kind": "vector", "values": [0.2, 0.8],
#          "axis": {"name": "embedding_dimension", "labels": ["a", "b"]}}
```

Here, `embedding_dimension` means one value per feature. The evaluator obtains `["a", "b"]` from `adata.var_names` and checks that the returned vector has exactly two entries.

**`vector_mapping`**

```python
EvaluationMetric(
    metric_fn, result_kind="vector_mapping", vector_axis="embedding_dimension",
)
# Returns: {"min": [0.1, 0.3], "max": [0.7, 0.9]}
# Stored: {"kind": "vector_mapping", "keys": ["min", "max"],
#          "values": [[0.1, 0.3], [0.7, 0.9]],
#          "axis": {"name": "embedding_dimension", "labels": ["a", "b"]}}
```

Every vector in the mapping must match the same feature labels. Reconstruction evaluation instead supports `vector_axis="reconstruction_channel"`, with one value per supplied channel label. These evaluators do not support other vector axes.

See [Registering components](../extensibility/registration.md) and the [metric interface](../../reference/interfaces.md#evaluation-metrics) for registration details.

## Read the results

AnnData metrics are stored under `adata.uns["benchrep"]["metrics"]`. **Reconstruction metrics remain in the reconstruction pipeline's output mapping.** The exporter combines both into `metrics.json`, and [`get_metric()`][benchrep.workflows.evaluate.EvaluationWorkflowResult.get_metric] exposes that same structure from the returned result:

```python
ami = evaluation_result.get_metric(
    "clustering", "external", "kmeans",
    "metrics", "adjusted_mutual_info", "value",
)
```

Use `evaluation_result.get_metric()` without arguments to inspect the complete mapping. Requesting a missing metric raises an error.

For a fresh comparison, start from the original prediction export. If you reuse an evaluated AnnData file, `metrics.json` and `get_metric()` can include scores already stored in that file, even for a step that was disabled or failed in the current run. Check the [evaluation outcomes](../results/statuses.md#evaluation) to see which steps succeeded.

## Implementation

`execute_metric_group()` runs the selected metrics through `execute_metric()`, which retrieves each `EvaluationMetric`, checks its keyword arguments, and calls it with the group's inputs. `normalize_metric_result()` then checks the promised result kind, vector length, and finite real values before producing the common storage format. See [metric execution](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/metrics/execution.py) and [result normalization](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/metrics/normalization.py).

A `RecoverableEvaluationStepError`, including one raised by result validation, marks that metric as failed while retaining successful metrics. If all selected metrics fail recoverably, the group fails. Invalid registrations, incompatible calling conventions, and unexpected exceptions propagate rather than becoming partial results.
