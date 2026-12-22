# Inputs and evaluation pipelines

Evaluation starts from artifacts, rather than a dataset or model. This makes it possible to revisit a prediction run with different analyses, or evaluate outputs generated outside BenchRep. AnnData and reconstruction evaluation use separate pipelines, configured and enabled completely independently.

## Choose the source

Supply a prediction manifest to discover its exported artifacts, or give artifact paths directly:

```yaml
stage: evaluation
source:
  anndata_path: outputs/external/embeddings.h5ad
```

For a linked workflow, you can also pass `overrides=EvaluationOverrides(prediction_manifest_path=prediction_result.manifest_path)` to [`evaluate()`][benchrep.evaluate]. This override takes precedence over the config's manifest path. Explicit `source.anndata_path` and `source.reconstructions_path` values take precedence over the corresponding manifest entries; see [Overrides](../workflows/overrides.md#connect-runs-without-rewriting-paths).

| Source field | Supplies |
| --- | --- |
| `prediction_manifest_path` | Paths to prediction exports and upstream provenance |
| `anndata_path` | One `.h5ad` file for representation analysis |
| `reconstructions_path` | One directory containing a reconstruction bundle |
| `reconstruction_pair_id` | A particular reconstruction pair from a prediction manifest |

When a manifest contains one usable reconstruction pair, BenchRep selects it automatically. With several pairs, select one using `reconstruction_pair_id`; a single evaluation run does not iterate over every pair. A direct `reconstructions_path` already identifies the bundle and cannot be combined with a pair ID.

??? note "Partially available prediction outputs"
    Evaluation accepts a prediction manifest with status `completed`, `completed_with_warnings`, or `partially_completed`. The latter produces a warning and still requires usable artifacts. Incomplete recorded bundles are excluded from selection; BenchRep warns if none are usable. Explicitly selecting an incomplete bundle by path or `reconstruction_pair_id` raises an error. Explicitly enabling an analysis whose input is unavailable also raises an error.

## AnnData as the representation interface

<strong class="highlight">`adata.X` is the primary matrix being evaluated.</strong> Rows represent observations and columns represent embedding dimensions or other features. `adata.obs` holds aligned annotations such as class labels, regression targets, grouping identifiers, and plot colors. The matrix must be two-dimensional, nonempty, real-valued, and finite. See [Prediction exports](../prediction/exports.md) for the expected structure.

!!! note "Sparse embeddings"
    Embedding statistics and predictability probes each convert sparse `adata.X` to a dense array. Allow enough memory for this conversion, especially since embedding statistics run by default.

    PCA uses ARPACK by default for sparse input. BenchRep [limits the number of components](reductions-clustering.md#configure-reductions-and-clusters) automatically. If you set `reductions.pca.params.n_components` explicitly with ARPACK, choose a value smaller than both the number of observations and the number of features.

    Of the three built-in internal clustering metrics, only silhouette accepts sparse input. Select it with `metrics.clustering.internal.selected: [silhouette]`.

Most analyses use `adata.X`; some can instead use a representation from `adata.obsm`. PCA, KMeans, HDBSCAN, embedding metrics, internal clustering metrics, and predictability probes use `X`. UMAP, t-SNE, and Leiden can select a different representation through `use_rep`; that choice affects only their own computation.

To compare two representations consistently across analyses, provide separate AnnData inputs with each representation in `X`. [`package_matrix_as_anndata()`][benchrep.records.anndata_io.package_matrix_as_anndata] and [`write_h5ad()`][benchrep.records.anndata_io.write_h5ad] help prepare external matrices and annotations. Neither normalizes the values for you.

Reconstruction evaluation reads images and observation annotations from its [reconstruction bundle](reconstructions.md#supply-aligned-images), not from the AnnData file.

## Select the work to perform

Most analysis groups have an `enabled` field. `true` requests the analysis and requires its inputs; `false` disables it. An omitted or `null` value follows the group's automatic behavior:

| Group | Automatic behavior |
| --- | --- |
| PCA and embedding metrics | Enabled when AnnData is available |
| UMAP, t-SNE, clustering, and predictability | Disabled until explicitly enabled |
| Internal clustering metrics | Enabled when a clustering method is enabled |
| External clustering metrics | Enabled when clustering is enabled and the reference-label column is available |
| Reconstruction metrics | Enabled when a reconstruction bundle is available |
| Plots | Enabled for applicable available outputs |
| Reconstruction TIFFs | Disabled; controlled separately by `reconstruction.export_tiffs` |

Automatic activation uses the available inputs and enabled analyses; it does not enable additional analyses to satisfy dependencies. For example, explicitly requesting clustering metrics without an enabled clustering method is rejected.

The resolver checks [output keys](reductions-clustering.md#choose-output-keys) across enabled analyses. The evaluation wizard runs the same check during review. Conflicts that depend on the contents of the AnnData file are checked when evaluation loads the input.

## Implementation

`resolve_evaluation_config()` creates an `EvaluationRunSpec` containing artifact paths, upstream provenance, and resolved evaluation settings. Its `step_spec` field holds an `EvaluationStepSpec` describing analysis activation, parameters, and metric selections. `prepare_evaluate_source_inputs()` then loads and validates the artifacts and checks required dependencies. Once the AnnData columns are known, `finalize_evaluation_step_spec()` resolves unspecified external clustering-metric activation from the available annotations. See the [evaluation resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/evaluation_config_resolver.py) and [source-input validation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/evaluate_run_validation.py).

<figure style="width: 100%; margin-inline: auto;">
  <a class="br-image-light" href="../../assets/concepts/evaluation/evaluation-pipelines-light.svg">
    <img src="../../assets/concepts/evaluation/evaluation-pipelines-light.svg"
         alt="AnnData and reconstruction evaluation pipelines, their shared step structure, and exported results.">
  </a>
  <a class="br-image-dark" href="../../assets/concepts/evaluation/evaluation-pipelines-dark.svg">
    <img src="../../assets/concepts/evaluation/evaluation-pipelines-dark.svg"
         alt="AnnData and reconstruction evaluation pipelines, their shared step structure, and exported results.">
  </a>
  <figcaption>
  AnnData steps pass updated data forward; reconstruction steps share an input
  bundle and produce separate results. Both step types inherit the
  <code>EvaluationStep</code> structure shown centrally. Step colors illustrate
  possible execution outcomes.
</figcaption>
</figure>

### Construct the pipelines

Each pipeline owns an ordered list of step objects. `AnnDataEvaluationStep` and `ReconstructionEvaluationStep` inherit the shared `EvaluationStep` dataclass, which combines the execution settings of an analysis with its runtime state. A step carries its identity and category, the callable and arguments to execute, whether it is enabled, and references to prerequisite steps. During execution, it records its status and diagnostic messages.

For each available input, the workflow constructs the corresponding pipeline from the resolved settings:

1. `create_anndata_evaluation_pipeline()` creates an `AnnDataEvaluationPipeline` containing reductions, clustering, clustering metrics, embedding metrics, and a predictability step for each configured target.
2. `create_reconstruction_evaluation_pipeline()` creates a `ReconstructionEvaluationPipeline` containing reconstruction metrics and, when TIFF export is enabled, error-map computation.

Reduction and clustering steps obtain their callables from registries. Metric and predictability steps call group runners, so one step can evaluate several selected metrics or probes. The construction helpers establish execution order and connect dependencies; for example, each clustering-metric step depends on the clustering step that produces its labels.

### Execute steps and track outcomes

`AnnDataEvaluationPipeline.run()` passes the current AnnData through its steps in order. Each `AnnDataEvaluationStep.run()` calls its analysis on a copy and requires an AnnData return value. Only a successful result becomes the input to the next step, so a recoverable failure leaves the previous AnnData intact.

`ReconstructionEvaluationPipeline.run()` instead passes the same `ReconstructionEvaluationInput` object to every step. This object holds the aligned images, observations, and optional bundle metadata. Each `ReconstructionEvaluationStep.run()` requires a mapping result; the pipeline collects nonempty results in a dictionary keyed by step name.

Both step types use `EvaluationStep._run_with_status()` for enablement checks, dependency checks, warning capture, and status tracking. Disabled steps are recorded without executing. If a prerequisite failed, was skipped, or was disabled, its dependent steps are skipped while unrelated steps continue.

**Recovery is explicit:** `RecoverableEvaluationStepError` marks a step as failed and allows the pipeline to continue; unexpected exceptions propagate. Within a metric or probe group, the callable can retain successful members and report recoverable member failures as warnings. The containing step then completes with warnings.

Each pipeline exposes its step records as `EvaluationOutcome` objects through its `outcomes` property. See [evaluation/pipelines.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/pipelines.py) for pipeline construction, step execution, and outcome handling.

### Export results and finalize the run

After computation, `export_evaluation_outputs()` packages the results. It writes `evaluated_anndata.h5ad` when at least one AnnData step succeeds; failure to write this central artifact stops export. Metrics JSON, figures, and reconstruction TIFFs are attempted as separate optional export groups, each with its own outcome. See the [evaluation exporter](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/evaluation_exports.py) and [Figures and visualization](figures.md).

The workflow combines analysis and export outcomes into its status report and records them in the evaluation manifest. Inspect [`evaluation_result.status_report`](../../reference/results.md) alongside its [export paths](../../reference/results.md#evaluation-export-paths); [Statuses and failures](../results/statuses.md) explains how incomplete results are reported.

The original input files are not rewritten. Step-level `overwrite` settings apply to the in-memory AnnData. Exported files belong to the new evaluation run.