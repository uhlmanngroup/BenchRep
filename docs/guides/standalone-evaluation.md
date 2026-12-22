# Evaluate external outputs

<strong class="highlight">How can I evaluate embeddings and reconstructions produced outside BenchRep?</strong> Pass an AnnData file, a reconstruction bundle, or both directly to evaluation.

One runnable example uses embeddings and reconstructions from a VAE trained on an enriched version of [MNIST](../concepts/data/datasets.md#toy-datasets). The snippets show how the script supplies these artifacts, how the YAML configures the analyses, and how to prepare your own inputs.


[:material-script-text-outline: View script](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/examples/usage/09_standalone_evaluation_workflow.py){ .md-button }
[:material-file-cog-outline: View config](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/examples/configs/09_standalone_evaluation_workflow/evaluation.yaml){ .md-button }
{: .br-tutorial-resources }

The [artifact generation scripts](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/examples/artifact_generation/09_standalone_evaluation_workflow) use a separate `EnrichedMNISTDataset` implementation with the same enrichment procedure as the one in [Build a composite model](multitask-composite.md). Here, the VAE receives the digit image and its skeleton as two channels of a single input tensor (`x`).

## Run the example

The evaluation YAML uses `scverse` for UMAP and t-SNE, `xgboost` for one regression probe, and the `benchrep-leiden` plugin for Leiden clustering.

!!! warning "XGBoost on macOS"
    Use `benchrep[scverse]` in the first command and install the plugin as shown. In a copy of the evaluation YAML, remove `xgboost` from `metrics.predictability.targets.mean_stroke_width.selected`. Skip the last command below and pass your edited YAML as `config` in the [Python example](#supply-artifacts-directly). See [XGBoost on macOS](../known-issues.md#xgboost-on-macos).

```bash
python -m pip install "benchrep[scverse,xgboost] @ git+https://github.com/uhlmanngroup/BenchRep.git"
python -m pip install "benchrep-leiden @ git+https://github.com/uhlmanngroup/benchrep-leiden.git@main"
python -m benchrep.examples.usage.09_standalone_evaluation_workflow
```

The example reads packaged inputs without training a model or downloading MNIST. It prints the input shapes and annotations then the usual output information.

???+ warning "Runtime and resource requirements"
    The YAML runs multiple probes with five-fold cross-validation, with a nested search for the acquisition-batch logistic regression. Several estimators use `n_jobs: -1`. To shorten the run, trim the `selected` lists for the probes in the config. For a quicker check of the other analyses, set `metrics.predictability.enabled: false` and pass the edited config as shown in [Configure workflows](configure-workflows/index.md).

## Supply artifacts directly

The example leaves the source paths open in YAML. The script locates the packaged artifacts with [`example_asset_path()`][benchrep.examples.example_asset_path] and passes them to [`evaluate()`][benchrep.evaluate] through [`EvaluationOverrides`][benchrep.EvaluationOverrides].

```python
from benchrep import EvaluationOverrides, evaluate
from benchrep.assembly.schemas import EvaluationSourceConfig
from benchrep.examples import example_asset_path, example_config_path

example = "09_standalone_evaluation_workflow"
assets = example_asset_path(example)

evaluation_result = evaluate(
    config=example_config_path(example, stage="evaluation"),
    overrides=EvaluationOverrides(
        config_components={
            "source": EvaluationSourceConfig(
                anndata_path=assets / "anndata.h5ad",
                reconstructions_path=assets / "reconstruction_bundle",
            ),
        },
    ),
)
```

### Use your own artifacts

Start with a minimal `evaluation.yaml` and set either path or both under `source`. Call `evaluate(config="evaluation.yaml")` from your working directory. Relative artifact paths are resolved from that directory.

```yaml
stage: evaluation
source:
  anndata_path: outputs/external/embeddings.h5ad
  reconstructions_path: outputs/external/reconstruction_bundle
```

The embedding and reconstruction pipelines run independently, so you can supply either input on its own or both together. BenchRep selects default analyses for the inputs you supply. If you omit an input when adapting the example YAML, disable any analyses or exports that were explicitly enabled and that require that input. See [Inputs and evaluation pipelines](../concepts/evaluation/inputs.md).

#### Prepare an AnnData file

Place the sample-by-feature matrix in `adata.X` and row-aligned annotations in `adata.obs`. If you have a matrix, sample IDs, and labels, use [`package_matrix_as_anndata()`][benchrep.records.anndata_io.package_matrix_as_anndata] and [`write_h5ad()`][benchrep.records.anndata_io.write_h5ad].

```python
from benchrep.records import package_matrix_as_anndata, write_h5ad

adata = package_matrix_as_anndata(
    embeddings,
    sample_ids=sample_ids,
    labels=labels,
    label_key="label",
    metadata=None,
)
write_h5ad(adata, "outputs/external/embeddings.h5ad")
```

This puts the sample IDs in `adata.obs.index` and the labels in `adata.obs["label"]`. Pass additional row-aligned columns through `metadata`. When adapting the example YAML, update target names, `cv.group_key`, the external clustering metric's `label_key`, and `plots.params.color_by` to match your annotations.

#### Prepare a reconstruction bundle

!!! warning "Only load reconstruction bundles from trusted sources"
    BenchRep reads the bundle’s `.pt` files with [`torch.load`](https://docs.pytorch.org/docs/stable/generated/torch.load.html) using `weights_only=False`. Loading a malicious file can execute arbitrary code. If you supply a prediction manifest, check where it points before running evaluation.

Put the following files in one directory and write each with `torch.save`, including when the images are NumPy arrays.

| File | Required | Contents |
| --- | --- | --- |
| `input.pt` | Yes | Original images as a PyTorch tensor or NumPy array. |
| `reconstruction.pt` | Yes | Reconstructed images in the same sample and channel order as `input.pt`. |
| `obs.pt` | Yes | A dictionary mapping annotation names, such as `label` or `sample_id`, to lists with one value per image pair. |
| `reconstruction_export_metadata.pt` | No | BenchRep’s prediction workflow writes this file. To name channels in your own bundle, supply one unique name per channel in order. Use a list even for a single channel, e.g. `{"channel_names": ["PI"]}`. |

Both image arrays must have the same shape, either `(B, H, W)` or `(B, C, H, W)`. In `obs.pt`, the value at index `i` in each field describes the pair `inputs[i]` and `reconstructions[i]`. If you have no annotations, use `{"sample_id": list(range(len(inputs)))}`.

```python
from pathlib import Path

import torch

bundle = Path("outputs/external/reconstruction_bundle")
bundle.mkdir(parents=True, exist_ok=True)
torch.save(inputs, bundle / "input.pt")
torch.save(reconstructions, bundle / "reconstruction.pt")
torch.save({"label": labels}, bundle / "obs.pt")
```

To stratify the reconstruction grid by label, set `plots.params.reconstruction_grid.stratify_by` to `label`, the field name used in `obs.pt`. If your bundle has no labels, remove `stratify_by` when adapting the example YAML. See [Reconstruction evaluation](../concepts/evaluation/reconstructions.md#supply-aligned-images) for the full bundle format.

## Analyze the embeddings

The example's AnnData has digit labels, estimated mean stroke widths, and simulated acquisition-batch labels. The YAML projects the embeddings with PCA, UMAP, and t-SNE, and colors the plots by those annotations. It computes per-feature statistics and scores the K-means, Leiden, and HDBSCAN assignments for cluster quality and agreement with digit labels.

Most analyses use `adata.X`. In this YAML, UMAP and Leiden explicitly use `X`, while t-SNE reads the PCA coordinates from `adata.obsm["X_pca"]` through `use_rep: X_pca`. UMAP and Leiden each build a neighborhood graph, and distinct `neighbors_key` values give each graph its own storage key. To compare two representations across the same analyses, run evaluation once with each representation in `X`, keeping the observations and settings fixed. See [Reductions and clustering](../concepts/evaluation/reductions-clustering.md).

### Probe digit identity, stroke width, and acquisition batch

Configure predictability one target at a time under `metrics.predictability.targets`. Each key names a column in `adata.obs` that the probes try to predict from the saved embeddings. All three targets include a dummy baseline that predicts without using the embeddings.

| Target | Task | Five-fold split | Probes                                                                  |
| --- | --- | --- |-------------------------------------------------------------------------|
| `digit_label` | Classification | `stratified_group_kfold` holds out entire acquisition batches while aiming for similar digit proportions across folds. | Dummy, logistic regression, k-nearest neighbors, random forest, and RBF-SVM |
| `mean_stroke_width` | Regression | `group_kfold` holds out entire acquisition batches. | Dummy, regression counterparts of the digit probes, plus XGBoost        |
| `acquisition_batch` | Classification | `stratified_kfold` distributes examples from each batch across folds. | Dummy and logistic regression                                           |

For digit identity and stroke width, `cv.group_key: acquisition_batch` holds out whole batches **when fitting each probe**. The VAE trained on different images from the same ten simulated acquisition conditions. These scores measure how well the probes generalize across batches. Generalization of the VAE to new acquisition conditions remains untested.

The third target asks whether batch identity itself is predictable. Its configuration pairs a dummy baseline with a tuned linear probe on the same outer folds.

```yaml
metrics:
  predictability:
    enabled: true
    targets:
      acquisition_batch:
        selected: [dummy, linear]
        task: classification
        cv:
          method: stratified_kfold
          n_splits: 5
        tuning:
          enabled: true
          scoring: balanced_accuracy
          inner_cv:
            n_splits: 3
        params:
          dummy:
            strategy: most_frequent
          linear:
            model: logistic_regression
            C: [0.1, 1.0, 10.0]
            class_weight: balanced
        overwrite: false
```

At the target level, `selected` names the probes to run, `task` sets classification or regression, and `cv` defines the outer folds. Every probe reports all scores for its task. `overwrite: false` protects existing results for this target in `adata.uns["benchrep"]["metrics"]["predictability"]`.

The dummy baseline predicts the most frequent batch in each outer training fold and skips the inner search. For logistic regression, `class_weight: balanced` gives observations from less frequent batches more weight during fitting.

With `tuning.enabled: true`, BenchRep uses lists under tunable probe settings as search candidates and keeps scalar settings fixed. For each outer fold, a three-fold search within its training data picks the `C` with the highest mean balanced accuracy (`tuning.scoring`). Both probes then report all [classification scores](../concepts/evaluation/predictability.md#estimate-performance-on-held-out-observations) on the held-out observations. To use a fixed `C`, disable tuning and set `params.linear.C` to a scalar such as `1.0`.

Use `inspect_registry("predictability_probe")` to list probe names. For the settings each probe accepts, see the [evaluation schema reference](../reference/schemas/evaluation.md). For split strategies and tuning options, see [Predictability probes](../concepts/evaluation/predictability.md).

## Measure and visualize reconstruction error

The bundle contains paired inputs and reconstructions with two channels, morphology and skeleton. The evaluation config uses three sections to score the pairs, export individual images, and build comparison grids.

!!! note "Image exports require a reconstruction bundle" 
    Evaluation requires a complete reconstruction bundle (`input.pt`, `reconstruction.pt`, and `obs.pt`) to export images. For models that produce embeddings without reconstructions, embedding evaluation still works independently. Evaluation does not currently export input images on their own.

Under `metrics.reconstruction`, the example computes MAE, MSE, RMSE, and maximum absolute error over **all pairs in the bundle**. With `reduction: both`, BenchRep reports each metric across both channels together and for each channel separately.

The top-level `reconstruction` section controls TIFF exports and error map generation. With `export_tiffs: true` and `n_examples: 12`, BenchRep exports the inputs, reconstructions, and error maps for the first 12 pairs as separate images. The `error_maps.kinds` setting selects the types of error maps used by both the TIFFs and the comparison grids.

Under `plots.params.reconstruction_grid`, the example samples one saved pair per digit and plots each channel separately, alongside its error maps.

```yaml
plots:
  params:
    reconstruction_grid:
      include_error_maps: true
      random_state: 137
      stratify_by: digit_label
      channel_selection: all
```

The example saves the reconstruction grids and embedding figures in PNG, PDF, and SVG. See [Figures and visualization](../concepts/evaluation/figures.md) for selection and coloring options.

## Inspect the outputs

Open the output directory printed by the script. The tree shows the layout of this run with representative filenames. The figures shown as PNGs below were also saved as PDF and SVG.

```text
./
├── artifacts/
│   ├── anndata/
│   │   └── evaluated_anndata.h5ad
│   └── reconstructions/
│       ├── inputs/
│       │   └── input_example_0000_test_01933.tif
│       ├── predictions/
│       │   └── prediction_example_0000_test_01933.tif
│       └── error_maps/
│           └── absolute/
│               └── error_map_absolute_example_0000_test_01933.tif
├── figures/
│   ├── anndata/
│   │   ├── reductions/
│   │   │   ├── colored_by/digit_label/X_umap.png
│   │   │   └── uncolored/X_umap.png
│   │   └── diagnostics/
│   │       ├── pca/X_pca_cumulative_variance.png
│   │       └── clustering/kmeans/cluster_sizes.png
│   └── reconstructions/
│       └── reconstruction_grid_channel_0000_page_001.png
└── records/
    ├── configs/
    │   ├── original_config.yaml
    │   └── resolved_config.yaml
    ├── logs/
    │   ├── benchrep.run.log
    │   └── stderr.log
    ├── metadata/
    │   ├── evaluation_manifest.yaml
    │   └── evaluation_runtime_environment.yaml
    └── metrics/
        └── metrics.json
```

Use `evaluated_anndata.h5ad` to work with the added reductions, cluster assignments, and embedding analysis results in Python. For individual images, match the input, reconstruction, and error-map TIFFs by their shared suffix, such as `example_0000_test_01933`. Reconstruction grids are named by channel and page.

If an expected output is missing, check `evaluation_result.status_report.status` and look for issues in `evaluation_manifest.yaml`. The manifest records the input and output paths and lists the AnnData keys where evaluation results are stored. Independent analyses can still produce results after a recoverable failure.

### Find a metric

`records/metrics/metrics.json` groups results by analysis. These paths show where to find representative results from this run. Each dot separates one JSON key from the next.

| Result | Key path in `metrics.json` |
| --- | --- |
| K-means silhouette score | `clustering.internal.kmeans.metrics.silhouette.value` |
| K-means adjusted Rand index against digit labels | `clustering.external.kmeans.metrics.adjusted_rand_index.value` |
| Mean of each embedding dimension | `embedding.metrics.mean.values` |
| Digit-label linear probe, mean balanced accuracy | `predictability.digit_label.probes.linear.scores.balanced_accuracy.mean` |
| Global reconstruction MAE | `reconstruction.metrics.global.mae.value` |
| Reconstruction MAE for the morphology channel | `reconstruction.metrics.per_channel.morphology.mae.value` |

Each entry under `scores` contains `fold_scores`, `mean`, `std`, and `n_valid_folds`. A tuned probe also records the selected parameters in `best_params_by_fold`.

To retrieve the digit-label linear probe’s mean balanced accuracy from Python, pass the same keys in order to [`get_metric()`][benchrep.workflows.evaluate.EvaluationWorkflowResult.get_metric]:

```python
score = evaluation_result.get_metric(
    "predictability", "digit_label", "probes", "linear",
    "scores", "balanced_accuracy", "mean",
)
print(f"Linear-probe balanced accuracy: {score:.1%}")
```

This run prints `Linear-probe balanced accuracy: 93.6%`.

For more on reading the run records, see [Trace an evaluation result](trace-an-evaluation-result.md).