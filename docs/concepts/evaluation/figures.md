# Figures and visualization

Evaluation uses Matplotlib to produce representation projections, PCA diagnostics, cluster-size plots, and reconstruction comparison grids.

## Plot available results

Figure export is enabled by default, using PNG at 300 DPI. Configure shared file settings under `plots`:

```yaml
plots:
  enabled: true
  params:
    formats: [png, svg, pdf]
    dpi: 300
```

Set `plots.enabled: false` to disable figure export. TIFF images have separate [reconstruction export settings](reconstructions.md#locate-errors-within-images).

The figures produced depend on the enabled analyses and available results:

- **PCA, UMAP, and t-SNE projections:** enabled reductions are plotted from their coordinate matrices in `adata.obsm`, using the first 2 dimensions. At least 2 coordinates per observation are required.
- **PCA diagnostics:** scree and cumulative explained-variance plots use the stored PCA metadata and show up to the first 20 computed components.
- **Cluster-size plots:** when at least one clustering method is enabled, BenchRep plots the clustering results recorded in the AnnData.
- **Reconstruction grids:** a reconstruction bundle supplies the images and annotations, independently of AnnData.

Missing coordinate matrices or diagnostic metadata are skipped. Analysis activation is configured separately under `reductions` and `clustering`; see [Reductions and clustering](reductions-clustering.md). The [evaluation schema reference](../../reference/schemas/evaluation.md) lists plotting settings and defaults.

## Color by observation annotations

`plots.params.color_by` selects columns of `adata.obs`. Each column produces a separate colored projection, alongside an uncolored version. Listing only a column name lets BenchRep infer whether its values should receive categorical or continuous coloring. To control this explicitly, use a mapping with `key` for the column name, `kind` for the coloring type (`categorical` or `continuous`), and optional `cmap` for the Matplotlib colormap:

```yaml
plots:
  params:
    color_by:
      - label
      - key: measured_value
        kind: continuous
        cmap: viridis
```

With `kind: auto`, string, categorical, and boolean columns receive categorical coloring. Numeric columns are categorical when they contain at most one distinct non-missing value, or at most 30 distinct integer-like values; other numeric columns receive continuous coloring. Set `kind: categorical` or `kind: continuous` to override this inference.

Categorical plots show a legend when there are at most 20 categories. Continuous plots show a colorbar.

BenchRep adds categorical coloring requests for enabled clustering outputs. It also adds the column named by `metrics.clustering.external.label_key`, unless external clustering metrics are disabled. Explicit `color_by` entries take precedence over these additions. Duplicate column names retain the first entry, and columns absent from `adata.obs` are skipped.

## Reconstruction grids

Each grid displays one channel, with image pairs arranged in rows and input, reconstruction, and optional error maps in columns. Configure grids under `plots.params.reconstruction_grid`:

```yaml
plots:
  params:
    reconstruction_grid:
      stratify_by: label
      channel_selection: all
      include_error_maps: true
      random_state: 137
```

Here, `stratify_by: label` refers to the `label` annotation in the reconstruction bundle's `obs.pt`. BenchRep randomly selects one example per distinct value, then divides the selection into pages of at most 12 examples. Missing annotation values form one additional group. Without `stratify_by`, it randomly selects at most 12 examples without replacement. `random_state` controls selection and ordering.

`channel_selection` accepts a zero-based channel index, a list of indices, or `all`. Omission or `null` selects channel 0 and warns when other channels are available. Each selected channel is exported separately, using the same sampled examples.

Within each row, the input and reconstruction share grayscale limits derived from that pair. Each error-map kind uses a common color scale across the rows of that page and channel; signed maps use limits symmetric around zero. Images larger than 512 pixels on either side are subsampled for display.

Error maps are included by default, with their kinds and numerical normalization configured under `reconstruction.error_maps`. This normalization is separate from the display color scales; see [Locate errors within images](reconstructions.md#locate-errors-within-images).

Grid selection is independent of the TIFF limit, `reconstruction.n_examples`. Reconstruction metrics still use every image pair in the bundle.

## Implementation and export outcomes

The evaluation resolver stores plotting activation and parameters in `EvaluationStepSpec`. Its `_resolve_plot_params()` helper adds clustering and reference-label coloring requests, expands string entries, and removes duplicate column names. See the [evaluation resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/evaluation_config_resolver.py).

`export_evaluation_outputs()` uses that specification and the available data to select export groups. `export_reduction_plots()` reads reduction coordinates and PCA metadata; `export_cluster_size_plots()` reads cluster assignments identified by BenchRep's clustering metadata. They construct output paths and call the Matplotlib drawing functions in [embeddings/plotting.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/embeddings/plotting.py).

`export_reconstruction_grids()` selects sample indices, divides them into pages, and resolves the requested channels. When error maps are included, the grid exporter calls `compute_error_maps()` on its complete sampled selection. TIFF error maps are not reused, so maps for images selected by both exports are computed twice. It then passes each page and channel to `plot_reconstruction_grid_page()`, which applies display limits and writes the figure. See [reconstructions/plotting.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/reconstructions/plotting.py).

The export helpers return dictionaries of file paths. `_run_recoverable_export()` wraps each export group and records an `EvaluationOutcome`, including warnings or failures. An exception stops the affected group, while later groups are still attempted. A failed group may have written some files before the error.

The exporter collects reported paths in `EvaluationExportPaths` and returns them with the outcomes in an `EvaluationExportResult`. The workflow exposes the paths through `evaluation_result.export_paths` and incorporates the outcomes into `evaluation_result.status_report`. See the [evaluation exporter](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/evaluation_exports.py) and [Statuses and failures](../results/statuses.md).