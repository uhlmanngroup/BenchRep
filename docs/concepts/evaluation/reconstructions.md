# Reconstruction evaluation

Reconstruction evaluation measures errors between saved image pairs and visualizes their spatial differences. It uses the exported tensors directly, without reloading the model or regenerating predictions.

## Supply aligned images

A reconstruction bundle contains:

| File | Contents |
| --- | --- |
| `input.pt` | Input images as a tensor or NumPy array |
| `reconstruction.pt` | Corresponding reconstructed images |
| `obs.pt` | Annotations with one entry per image |
| `reconstruction_export_metadata.pt` | Optional metadata, including channel names |

Image arrays must have identical, nonempty shapes: `(B, H, W)` or `(B, C, H, W)`. Values must be finite and real. Each input must correspond to the reconstruction at the same position, with matching channel order and pixel coordinates. <strong class="highlight">BenchRep checks shape compatibility, but does not infer or repair image correspondence.</strong>

Prediction produces this bundle for each selected input–reconstruction pair. Evaluation selects one pair from its manifest, or accepts an external bundle through `source.reconstructions_path`; see [Choose the source](inputs.md#choose-the-source). Only saved examples are available for analysis. If prediction exported a subset, evaluation cannot score the omitted examples.

Observation mappings or table-like annotations provide identifiers for filenames, grid labels, and stratified grid selection. They do not realign the image arrays. Channel names from the optional metadata label per-channel metric results; otherwise BenchRep generates names such as `channel_0`.

## Measure reconstruction error

Reconstruction metrics are enabled automatically when a bundle is available. The default metrics are MAE, MSE, RMSE, and maximum absolute error. They operate on the saved numerical values, with no automatic intensity normalization.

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
| `relative` | Absolute difference divided by absolute input intensity |
| `normalized_absolute_global` | Absolute difference divided by one input intensity range |
| `normalized_absolute_per_channel` | Absolute difference divided by the corresponding channel's input intensity range |

Relative errors and inferred ranges use `denominator_floor` to avoid division by zero or very small denominators. A global range can be supplied with `data_range`; otherwise it is inferred from the images used for that map computation. Per-channel ranges are inferred separately. Relative error can therefore be large near zero-valued inputs even when the absolute difference is small.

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

`load_reconstruction_evaluation_input()` loads tensors on CPU, validates the image arrays, and packages them with observations, metadata, and the TIFF example limit in `ReconstructionEvaluationInput`. See the [reconstruction loader](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/reconstructions/data.py).

`compute_reconstruction_metrics()` dispatches registered metrics over the full arrays or individual channels. `compute_error_maps()` produces spatial error arrays separately from file writing. Both retain successful results when another requested metric or map fails recoverably. See the [metric runner](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/reconstructions/reconstruction_metrics.py) and [error-map implementation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/reconstructions/error_maps.py).

The records layer then writes metric JSON, TIFFs, and comparison grids. Keeping computation separate from export means a figure-writing failure need not invalidate an already computed score. The returned reconstruction outputs and export paths show what was computed and what reached disk; the [status report](../results/statuses.md) records the distinction.
