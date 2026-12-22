# Reductions and clustering

BenchRep adds reduced coordinates and cluster assignments to the input AnnData while preserving its original feature matrix. The methods can use different representations, so a reduction does not automatically become the input to later clustering or metrics.

## Choose a representation deliberately

The methods differ in which representation they analyze:

| Method | Implementation | Input data | Default output |
| --- | --- | --- | --- |
| PCA | scikit-learn | `adata.X` | `adata.obsm["X_pca"]` |
| UMAP | Scanpy | `adata.X` or a matrix in `adata.obsm` | `adata.obsm["X_umap"]` |
| t-SNE | Scanpy | `adata.X` or a matrix in `adata.obsm` | `adata.obsm["X_tsne"]` |
| KMeans | scikit-learn | `adata.X` | `adata.obs["kmeans"]` |
| Leiden | Scanpy via the [`benchrep-leiden` plugin](../../guides/installation.md#optional-dependencies) | Neighbor graph built from `adata.X` or a matrix in `adata.obsm` | `adata.obs["leiden"]` |
| HDBSCAN | scikit-learn | `adata.X` | `adata.obs["hdbscan"]` |

For UMAP, t-SNE, and Leiden, `use_rep: X` explicitly selects the original matrix; a named `obsm` entry selects that representation. When `use_rep` is omitted, BenchRep passes `None` and delegates to Scanpy's default, potentially using or computing PCA. `n_pcs` controls how many principal components are used where applicable.

<strong class="highlight">Computing PCA or UMAP does not redirect every subsequent analysis to that reduction.</strong> KMeans and HDBSCAN still cluster `X`, and internal clustering metrics still measure geometry in `X`, even if Leiden used another representation. To change the common representation for all analyses, supply it in `X`; see [AnnData as the representation interface](inputs.md#anndata-as-the-representation-interface).

## Configure reductions and clusters

For example, this config computes a UMAP directly from the saved embedding and fits ten KMeans clusters to the same embedding:

```yaml
stage: evaluation
source:
  anndata_path: outputs/embeddings.h5ad
reductions:
  umap:
    enabled: true
    params:
      use_rep: X
clustering:
  kmeans:
    enabled: true
    params:
      n_clusters: 10
```

BenchRep enables PCA automatically when AnnData is available. By default, it computes up to 30 components, capped at `min(n_obs, n_vars)`. ARPACK, the default solver for sparse input, lowers that cap to `min(n_obs, n_vars) - 1`. For example, a sparse matrix with 120 observations and 16 features yields 15 components by default.

If you request more components than the solver allows, or if ARPACK cannot compute even one component, BenchRep reports a recoverable PCA failure. Independent analyses can still run.

UMAP, t-SNE, and every clustering method require explicit activation. KMeans additionally requires `n_clusters`.

[KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) uses a fixed cluster count; [Leiden](https://scanpy.scverse.org/en/stable/api/generated/scanpy.tl.leiden.html) finds graph communities at a chosen resolution; [HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html) identifies density-based groups and can leave observations unassigned as noise.

Configuration exposes method parameters, output keys, seeds, and overwrite behavior. Full accepted settings are in the [evaluation schema reference](../../reference/schemas/evaluation.md). Preprocessing such as scaling features should be chosen before evaluation; BenchRep does not automatically standardize the matrix for these methods.

PCA, t-SNE, KMeans, and HDBSCAN forward additional non-null fields in their `params` mapping as backend keyword arguments. UMAP and Leiden instead accept separate mappings: 

- `params.neighbors_kwargs`: passed to `scanpy.pp.neighbors()` by both methods.
- UMAP's `params.umap_kwargs`: passed to `scanpy.tl.umap()`.
- Leiden's `params.leiden_kwargs`: passed to `scanpy.tl.leiden()`.

To preserve `adata.X` for later analyses and export, BenchRep rejects settings that let an enabled method modify the matrix in place.

- **PCA** can center the input in place. Leave `reductions.pca.params.copy` at its default of `true`.
  - **KMeans** can introduce rounding errors when it restores the original values after centering. Leave `clustering.kmeans.params.copy_x` at its default of `true`.
- **HDBSCAN** modifies its distance matrix during fitting. With `metric: precomputed`, leave `clustering.hdbscan.params.copy` at its default of `true`. When HDBSCAN computes distances from features, `copy` defaults to `false` and either setting is allowed.

???+ warning "UMAP and Leiden own separate neighbor graphs"
    Both methods construct a graph and default to the neighbor key `neighbors`. If both are enabled, give them distinct `params.neighbors_key` values, such as `umap_neighbors` and `leiden_neighbors`, to preserve both graphs. Otherwise, the resolver rejects their shared key unless Leiden explicitly permits overwriting it. Matching graph parameters do not make the two steps share a computed graph.

## Interpret and retain the outputs

Reductions add coordinates to `obsm`; clustering adds categorical labels to `obs`. Method parameters and diagnostic metadata are recorded under `adata.uns["benchrep"]`. PCA includes explained-variance information, KMeans includes inertia, and HDBSCAN also writes membership strengths to `<key_added>_probability`.

HDBSCAN's label `-1` means noise. BenchRep's clustering metrics exclude these observations when the cluster metadata identifies the result as HDBSCAN. A good score on assigned observations should therefore be considered together with how many observations were excluded.

## Choose output keys

Suppose `adata.obs["cell_type"]` holds your reference labels. Set `clustering.kmeans.params.key_added` to a distinct name such as `kmeans`. Otherwise, writing the cluster assignments to `cell_type` would overwrite the reference labels, causing the clustering metrics to compare the assignments with themselves.

BenchRep checks for conflicts between all output keys of enabled analyses, including default and automatically generated keys. For example, setting `key_added: density` for HDBSCAN stores cluster assignments in `adata.obs["density"]` and automatically stores membership strengths in `adata.obs["density_probability"]`.

For UMAP, t-SNE, and Leiden, `key_added` also determines where Scanpy stores method-specific metadata in `adata.uns`. Consequently, UMAP and Leiden cannot share the same `key_added`, even though their primary outputs are stored in different locations (`obsm` and `obs`, respectively). The key `adata.uns["benchrep"]` is reserved for BenchRep.

- **Within a run**, conflicting destinations stop evaluation before the pipeline starts, even with `overwrite: true`. The exception for UMAP and Leiden applies only to their neighbor graph. UMAP and t-SNE can read an earlier result through `use_rep` as long as they write to a different key. For example, UMAP can read `X_pca` and write `X_umap`.
- **When reusing an input file**, an existing result normally causes a recoverable failure of the affected step. Set that step's `params.overwrite: true` to replace it. BenchRep still protects input columns used as reference labels, [probe targets](predictability.md), or CV groups.

## Implementation

The `run_pca()`, `run_umap()`, and `run_tsne()` functions adapt their estimators to AnnData. For clustering, `run_kmeans()` and `run_hdbscan()` do the same. They validate inputs and output keys, run the estimator, and attach results and method metadata. See [embeddings/reductions.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/embeddings/reductions.py) and [embeddings/clustering.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/embeddings/clustering.py).

When Leiden clustering is enabled, BenchRep loads the `benchrep-leiden` plugin during input validation. It finds the plugin through the `leiden` entry point in the `benchrep.clustering` group. During evaluation, `run_leiden()` delegates graph construction and clustering to the plugin.

The [pipeline](inputs.md#implementation) runs reductions before clustering and adopts each returned AnnData only on success. A recoverable clustering failure skips its dependent metrics without blocking unrelated analyses.