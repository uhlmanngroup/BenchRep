# Reconstruction evaluation

Reconstruction evaluation loads existing tensors, measures errors between image pairs, and visualizes their spatial differences.

## Supply aligned images

A reconstruction bundle contains:

| File | Contents |
| --- | --- |
| `input.pt` | Input images as a tensor or NumPy array |
| `reconstruction.pt` | Corresponding reconstructed images |
| `obs.pt` | Annotations with one entry per image |
| `reconstruction_export_metadata.pt` | Optional metadata, including channel names |

Input and reconstruction arrays must be aligned by sample, channel, and pixel, with identical nonempty shapes of `(N, H, W)` or `(N, C, H, W)` and finite real values.

Prediction produces a bundle for each selected input–reconstruction pair. Evaluation selects **one** pair from a prediction manifest or loads a compatible bundle through `source.reconstructions_path`, including bundles created outside BenchRep; see [Choose the source](inputs.md#choose-the-source). Naturally, only the images in the selected bundle are evaluated.

Observation mappings or table-like annotations provide identifiers for filenames, grid labels, and stratified grid selection.

BenchRep uses channel names as keys for per-channel scores. By default it generates names such as `channel_0`. To supply your own, set `channel_names` in the bundle metadata to a list of names in channel order, e.g. `["DAPI", "PI"]`. Each channel needs a unique name after conversion to strings, so `[1, "1"]` is invalid.

## Measure reconstruction error

Reconstruction metrics are enabled automatically when a bundle is available. The default metrics are MAE, MSE, RMSE, and maximum absolute error. BenchRep converts both arrays to `float32` for evaluation, including tensors saved as `bfloat16`. It preserves the original intensity scale.

```yaml
metrics:
  reconstruction:
    selected: [mae, mse]
    reduction: both
```

`global` passes the complete arrays to each metric. `per_channel` evaluates each channel separately across all examples and pixels; `both` retains both views. For built-in MAE and MSE, global results aggregate all elements. An external metric follows its own computation and [result contract](metrics.md#result-contracts).

**Metrics use every image pair in the bundle.** Export limits affect only what is written or plotted:

| Operation | Examples used |
| --- | --- |
| Reconstruction metrics | All saved pairs |
| TIFF export | First pairs, up to `reconstruction.n_examples` |
| Comparison grids | An independently sampled subset, optionally stratified by an annotation |

Metric magnitudes depend on image scaling and preprocessing; keep these comparable across runs.

## Locate errors within images

Error maps preserve the spatial layout of the comparison. Configure their kinds under `reconstruction.error_maps`:

| Kind | Pixel value |
| --- | --- |
| `signed` | Reconstruction minus input |
| `absolute` | Absolute difference |
| `squared` | Squared difference |
| `relative` | Absolute difference divided by the absolute input value at that same pixel and channel |
| `normalized_absolute_global` | Absolute difference divided by one input intensity range across all included samples, channels, and pixels |
| `normalized_absolute_per_channel` | Absolute difference divided by a separate input intensity range for each channel, across all included samples and pixels |

An intensity range is simply `max(input) - min(input)`. Under `reconstruction.error_maps`, `data_range` can override the global range; per-channel ranges are always inferred.

Comparison grids are intended for qualitative inspection and reporting.

!!! warning "Error-map normalization across exports"
    For normalized error maps, TIFFs infer ranges from the first images up to `reconstruction.n_examples`; comparison grids use their independently sampled images. The same image can therefore receive different normalized error values in the two exports. Set `reconstruction.error_maps.data_range` explicitly to keep `normalized_absolute_global` normalization consistent. Per-channel ranges remain inferred from each selection.
`denominator_floor` sets the minimum denominator for relative errors and inferred ranges. An explicit `data_range` is used as the denominator without applying `denominator_floor`. Relative errors can still be large near zero-valued inputs.

Error-map settings are shared by TIFF and grid output; setting them alone does not enable an export:

```yaml
reconstruction:
  export_tiffs: true
  n_examples: 12
  error_maps:
    kinds: [absolute, signed]
```

Grid sampling and channel selection are described under [Figures and visualization](figures.md#reconstruction-grids).

## Implementation

During resolution, `EvaluationReconstructionInputSpec` records the selected bundle's paths and TIFF example limit. `prepare_evaluate_source_inputs()` passes these to `load_reconstruction_evaluation_input()`, which loads artifacts on CPU and packages the validated image arrays, observations, metadata, and example limit in a `ReconstructionEvaluationInput` dataclass. The full image arrays remain available; the TIFF limit does not truncate metric inputs. See the [reconstruction loader](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/reconstructions/data.py).

Using the shared `EvaluationStepSpec`, `create_reconstruction_evaluation_pipeline()` constructs a `ReconstructionEvaluationPipeline` containing metric and error-map steps. Each `ReconstructionEvaluationStep` receives the same input object and returns a mapping. Successful outputs are collected under the step names `reconstruction_metrics` and `error_maps`; see the [shared pipeline implementation](inputs.md#implementation).

`compute_reconstruction_metrics()` uses `execute_metric_group()` to call selected `EvaluationMetric` entries on the full arrays, individual channels, or both. Results follow the [metric contracts and normalization rules](metrics.md#result-contracts). The returned dictionary groups results by global or per-channel computation and records the parameters, reduction mode, input shape, and image count. See the [metric runner](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/reconstructions/reconstruction_metrics.py).

`compute_error_maps()` returns map arrays and their metadata, grouped by map kind. The pipeline runs this step when TIFF export is enabled, using its example limit. Comparison-grid export calls the same function separately on its sampled images. See the [error-map implementation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/reconstructions/error_maps.py).

Both computation functions retain successful results after recoverable failures: individual metric/channel results for metrics, or individual kinds for error maps. If none succeed, the corresponding step fails recoverably. Unexpected computation exceptions propagate.

`export_evaluation_outputs()` attempts metric JSON, TIFFs, and comparison grids as separate export groups, recording each outcome. A failed figure export does not discard computed metrics. The returned `evaluation_result.reconstruction_outputs` holds pipeline results, `export_paths` records exported artifacts, and `status_report` reports computation and export outcomes. See the [evaluation exporter](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/evaluation_exports.py) and [Statuses and failures](../results/statuses.md).