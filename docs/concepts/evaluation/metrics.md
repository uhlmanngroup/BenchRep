# Metrics and their contracts

Evaluation metrics turn saved representations or reconstruction pairs into measurements. They are separate from training losses: they do not contribute gradients, and their results may be scalars, vectors, or named collections of either.

## What each metric group measures

| Group | Inputs passed to the metric | Question | Workflow defaults |
| --- | --- | --- | --- |
| Internal clustering | `adata.X`, cluster assignments | How separated and compact are the groups in the embedding space? | Silhouette, Calinski–Harabasz, Davies–Bouldin |
| External clustering | Reference labels, cluster assignments | How well do groups agree with known labels? | Adjusted mutual information, adjusted Rand index, homogeneity |
| Embedding | `adata.X` | How are values distributed across embedding dimensions? | Mean, median, standard deviation, minimum, maximum, quantiles |
| Reconstruction | Input and reconstructed image arrays | How closely do the saved images match? | MAE, MSE, RMSE, maximum absolute error |

External clustering metrics use `metrics.clustering.external.label_key`, which defaults to `label` in `adata.obs`. Those labels score the resulting clusters; they are not supplied to the clustering algorithm. Internal metrics need suitable cluster assignments and can be undefined, for example when only one cluster remains. HDBSCAN noise handling is described under [Reductions and clustering](reductions-clustering.md#interpret-and-retain-the-outputs).

The registered [Calinski–Harabasz implementation](../../reference/components.md#clustering-metric-implementation) promotes its input to float64 to avoid overflow on low-precision embeddings. Stored representations and other metrics are unchanged.

Embedding statistics describe the representation's scale and distribution, rather than its task performance. For a supervised question such as whether an embedding preserves a particular annotation, use [Predictability probes](predictability.md).

## Select metrics and parameters

Within a metric group, `selected` accepts registered names or aliases:

```yaml
metrics:
  embedding:
    selected: [mean, standard_deviation]
  clustering:
    external:
      label_key: label
      selected: [adjusted_mutual_info, adjusted_rand_index]
  reconstruction:
    selected: [mse, mae]
    reduction: both
```

This is a config fragment; its groups still follow their [activation rules](inputs.md#select-the-work-to-perform). Omitting `selected`, or setting it to `null`, uses the curated workflow defaults. An explicit list selects exactly those metrics. `selected: all` includes every currently registered metric in the group, including external registrations, so its contents can change when the process registers more components.

Group `params` maps metric names to keyword arguments for their functions. Use [`inspect_registry()`][benchrep.inspect_registry] to inspect the accepted arguments, for example `inspect_registry("internal_clustering_metric", "silhouette")`. The [component catalogue](../../reference/components.md) lists metric registries and built-ins.

## Result contracts

An evaluation registry entry is an [`EvaluationMetric`][benchrep.evaluation.metrics.contracts.EvaluationMetric] wrapper. It associates a callable with the kind of result it promises:

| `result_kind` | Meaning |
| --- | --- |
| `scalar` | One finite real number |
| `scalar_mapping` | A nonempty mapping of names to finite real numbers |
| `vector` | A one-dimensional vector of finite real values on a declared axis |
| `vector_mapping` | A nonempty mapping of names to such vectors on that axis |

Vector metrics declare `vector_axis`. The evaluator supplies the actual axis labels and checks the vector length against them. Embedding evaluation supports `embedding_dimension`; reconstruction evaluation supports `reconstruction_channel`. A metric cannot invent an axis that its consuming evaluator does not provide.

Results are normalized to a common storage format: scalars have `kind` and `value`, while vectors retain their values and labeled axis. Mapping results contain named entries in these formats. This lets downstream export and inspection handle built-in and external metrics consistently. See [Registering components](../extensibility/registration.md) and the [metric interface](../../reference/interfaces.md#evaluation-metrics).

## Read the results

AnnData metrics are stored under `adata.uns["benchrep"]["metrics"]`. Reconstruction metrics remain in the reconstruction pipeline's output mapping. The exporter combines both into `metrics.json`, and [`get_metric()`][benchrep.workflows.evaluate.EvaluationWorkflowResult.get_metric] exposes that same structure from the returned result:

```python
ami = evaluation_result.get_metric(
    "clustering", "external", "kmeans",
    "metrics", "adjusted_mutual_info", "value",
)
```

Use `evaluation_result.get_metric()` without arguments to inspect the complete mapping. A missing path raises an error; it does not imply a score of zero. Check the [status report](../results/statuses.md) when a requested measurement is absent.

## Implementation

`execute_metric_group()` runs the selected metrics through `execute_metric()`, which retrieves each `EvaluationMetric`, checks its keyword arguments, and calls it with the group's inputs. `normalize_metric_result()` then checks the promised result kind, vector length, and finite real values before producing the common storage format. See [metric execution](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/metrics/execution.py) and [result normalization](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/metrics/normalization.py).

A `RecoverableEvaluationStepError`, including one raised by result validation, marks that metric as failed while retaining successful metrics. If all selected metrics fail recoverably, the group fails. Invalid registrations, incompatible calling conventions, and unexpected exceptions propagate rather than becoming partial results.
