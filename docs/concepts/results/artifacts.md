# Artifact formats

BenchRep saves checkpoints, numerical outputs, annotations, figures, and run records. The paths below are relative to the [run directory](runs.md#run-identity-and-layout); the manifest records artifact locations.

## Training checkpoints

Lightning `.ckpt` files under `checkpoints/` contain model state, including any trainable loss modules, alongside Lightning's checkpoint information. The manifest records the best and last checkpoint paths.

See [Callbacks and checkpoints](../training/callbacks.md) for saving policies and [Loading models for prediction](../prediction/loading-models.md) for restoring weights and supplying external implementations.

## AnnData representations

Prediction writes `anndata/anndata.h5ad`, containing the primary representation in `X`, other selected vectors in `obsm`, and aligned annotations and scalar outputs in `obs`. Export metadata is stored under `uns["benchrep"]["prediction_export"]`. See [Selecting prediction exports](../prediction/exports.md) for the field layout, observation identifiers, and family-specific selection rules.

Evaluation writes a separate `artifacts/anndata/evaluated_anndata.h5ad`, retaining the input data and adding computed reductions, cluster assignments, metrics, and analysis metadata. See [Reductions and clustering](../evaluation/reductions-clustering.md#interpret-and-retain-the-outputs) and [Metric results](../evaluation/metrics.md#read-the-results) for their storage locations.

For external representations, [`package_matrix_as_anndata()`][benchrep.records.anndata_io.package_matrix_as_anndata] packages a feature matrix and annotations. [`read_h5ad()`][benchrep.records.anndata_io.read_h5ad] and [`write_h5ad()`][benchrep.records.anndata_io.write_h5ad] provide standalone file access.

## Reconstruction bundles

Prediction writes each selected image pair to its own directory under `reconstructions/`. Its files are serialized with `torch.save()`:

| File | Contents |
| --- | --- |
| `input.pt` | Selected input images, if requested |
| `reconstruction.pt` | Corresponding reconstructed images, if requested |
| `obs.pt` | Dictionary of aligned observation values and `source_index` |
| `reconstruction_export_metadata.pt` | Pair identifiers, selection settings, and sample counts |

The `source_index` field records positions in the concatenated prediction outputs before selection, rather than persistent dataset identifiers.

See [Prediction export selection](../prediction/exports.md#choose-which-examples-to-retain) for sampling and optional tensor files. [Reconstruction evaluation](../evaluation/reconstructions.md#supply-aligned-images) describes the required bundle structure, including the requirement for both image tensors.

## Metrics and figures

Evaluation exports the following:

| Location | Contents                                                            |
| --- |---------------------------------------------------------------------|
| `records/metrics/metrics.json` | Consolidated computed metrics and their metadata                    |
| `figures/anndata/` | Representation projections, PCA diagnostics, and cluster-size plots |
| `figures/reconstructions/` | Reconstruction comparison grids                                     |
| `artifacts/reconstructions/` | Input, reconstruction, and error-map TIFFs                          |

See [Metric results](../evaluation/metrics.md#read-the-results) for the JSON structure, [Figures and visualization](../evaluation/figures.md) for plotting, and [Reconstruction evaluation](../evaluation/reconstructions.md#locate-errors-within-images) for error maps and TIFF export.

In Python, `prediction_result.export_result` and `evaluation_result.export_paths` expose artifact paths. Consult the corresponding [status report](statuses.md) when an expected output is unavailable.

## Configuration and log records

Under `records/configs/`, `original_config.yaml` preserves the supplied base YAML or serialized config object, when present. `resolved_config.yaml` records the interpreted settings. See [Original, resolved, and embedded configuration](provenance.md#original-resolved-and-embedded-configuration) for their relationship to the manifest.

Under `records/logs/`, `benchrep.run.log` records workflow messages and `stderr.log` captures standard error during execution. Passing `capture_stdout=True` additionally creates `stdout.log`; see [Console capture](../workflows/workflow-anatomy.md#vi-execute-the-prepared-workflow), including its warning about large logs.