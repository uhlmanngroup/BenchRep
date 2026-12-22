# Selecting prediction exports

Exports collect selected prediction outputs into reusable artifacts: AnnData for representations and annotations, and reconstruction bundles for image pairs and their observations. The two export pipelines have separate configurations and implementations and can be enabled independently.

<figure style="width: 100%; margin-inline: auto;">
  <a class="br-image-light" href="../../assets/concepts/prediction/prediction-exports-light.svg">
    <img src="../../assets/concepts/prediction/prediction-exports-light.svg"
         alt="Mapping of prediction outputs to AnnData fields and reconstruction bundle files.">
  </a>
  <a class="br-image-dark" href="../../assets/concepts/prediction/prediction-exports-dark.svg">
    <img src="../../assets/concepts/prediction/prediction-exports-dark.svg"
         alt="Mapping of prediction outputs to AnnData fields and reconstruction bundle files.">
  </a>
  <figcaption>
  AnnData keeps selected representations aligned with their sample annotations;
  reconstruction bundles keep selected image pairs and their observations together.
  Each reconstruction pair has its own bundle. Feature names in <code>var_names</code>
  are stringified column indices (<code>"0"</code>, <code>"1"</code>, …).
  Faded AnnData fields are not populated by prediction export.
</figcaption>
</figure>

## Select representations for AnnData

AnnData export is enabled by default and collects selected vector and scalar model outputs. BenchRep converts `bfloat16` tensors to `float32` for AnnData export. This preserves their values exactly.

Under `exports.anndata`, `primary_key` defaults to `embedding` for canonical models; Composite and YOYO require it explicitly. It must identify a selected vector output, included in `keys` when using `mode: custom`. That output is stored in `X` without being duplicated in `obsm`.

### Available keys depend on the model

| Family | Supported `keys` | Default `primary_key` |
| --- | --- | --- |
| Autoencoder | `embedding` | `embedding` |
| VAE | `embedding`, `z_mu`, `z_logvar`, `z_sample` | `embedding` |
| Composite | Non-image outputs declared under `produces` | Must be supplied explicitly |
| YOYO | Explicitly selected tensor fields, checked at runtime | Must be supplied explicitly |

For canonical and Composite families, `mode: all` is the default and selects supported non-image outputs; `keys` must be omitted or `null`. Use `mode: custom` to select fields explicitly through `keys`. For VAE, `all` omits `z_mu` because `embedding` already contains the same posterior mean.

For example, this canonical VAE configuration selects the posterior mean (`embedding`) as the primary representation `X` and retains sampled latents (`z_sample`) in `obsm`:

```yaml
exports:
  anndata:
    enabled: true
    mode: custom
    keys: [embedding, z_sample]
    primary_key: embedding
```

Composite keys must be bare declaration names, such as `z_mu`, not `produces.z_mu`, and a Composite `primary_key` must name a declared vector-valued output. See [Declared roles](../models/composite.md#declared-roles) for how roles determine tensor structures and export behavior.

### YOYO output selection

YOYO has no declared output roles, so enabled AnnData export requires `mode: custom`, an explicit `keys` list, and a `primary_key`:

```yaml
exports:
  anndata:
    enabled: true
    mode: custom
    keys:
      - features
      - logits
    primary_key: features
```

The model's `predict_step()` returns these fields as mapping keys or attributes. Selected values must be tensors: `(B, D)` is treated as a vector output and `(B,)` as a scalar output, where `B` is the batch size and `D` the feature count. This makes `(B, 1)` a one-feature vector for YOYO; Composite instead uses the declared role to distinguish scalar and vector outputs. The primary output must be two-dimensional.

Selected fields must agree on each batch's sample count and concatenate consistently across batches. These values are checked during export, since YOYO has no declared output contract to validate them beforehand.

### Observation annotations

AnnData stores sample identifiers in `obs_names` and other per-sample annotations in `obs`. BenchRep reads these values from the results of `predict_step()`. Which fields reach the exporter depends on the model family.

- **Canonical and YOYO.** The optional `sample_id` supplies the index, `label` becomes `obs["label"]`, and each entry in `metadata` becomes a separate column. The built-in AE and VAE forward these fields automatically when present in the batch. If you supply your own model, return the fields you want to retain from `predict_step()`.
- **Composite.** Under [`composite_model_declarations.batch_metadata`](../models/composite.md#batch-metadata), declare at most one `index` field for `obs_names`. Each `group` field, each scalar input declared under `expects`, and each selected scalar model output becomes an `obs` column. Column names must be unique across these sources.

For example, if `batch["metadata"]` contains `patient` and `plate`, the built-in AE and VAE forward both. In Composite, [declare `patient: group`](../data/datasets.md#declaring-sample-fields-in-composite) under `batch_metadata` and leave `plate` undeclared to export only the patient ID to `adata.obs`.

Each Composite `batch_metadata` field must supply one value per sample. For a batch of `B` samples, use a list of length `B` or a tensor of shape `(B,)` or `(B, 1)`.

**Without supplied identifiers, BenchRep generates `sample_0`, `sample_1`, … in export order.** This happens when canonical or YOYO predictions omit the output field `sample_id` or return `None` throughout, or when Composite declares no metadata field with role `index`. Supplied identifiers are converted to strings and must be unique across the export.

Provided annotations must cover every sample across all batches, with consistent keys in any canonical or YOYO `metadata` output mapping.

!!! note "YOYO: annotation fields versus selected tensor outputs"
    YOYO allows arbitrary prediction output names, including `sample_id`, `label`, and `metadata`. If one of these fields is selected through the export config field `exports.anndata.keys`, BenchRep treats it as a tensor output rather than an annotation source.

    For example, selecting a `(B,)` output tensor named `sample_id` stores it as an `obs` column and uses generated identifiers for `obs_names`. To use that field as the observation index, return it from `predict_step()` without listing it in `exports.anndata.keys`. Selecting a field for tensor export through a reconstruction pair also removes its annotation interpretation, even when it is absent from the AnnData selection.

## Select reconstruction pairs

Reconstruction export is disabled by default. Enable it under `exports.reconstructions`, then choose how pairs are selected through its `mode` field.

For canonical and Composite models, `mode: all` is the default; in this mode, `pairs` must be omitted or `null`:

- **Canonical models** use the fixed prediction output fields `input` and `reconstruction`. Explicit pairs must reference these same fields, so automatic selection is normally sufficient.
- **Composite models** infer pairs from the wiring of losses configured under `losses.reconstruction`. Each loss must reference exactly one distinct image-valued model input and one output with role `reconstruction_image`. Multiple losses can identify multiple pairs; repeated pairs are exported only once.

Use `mode: custom` to specify pairs yourself. Composite requires this when no ordinary reconstruction loss is configured or its wiring cannot identify an unambiguous pair. Explicit selection also lets you export only particular pairs or choose a different valid pairing:

```yaml
exports:
  reconstructions:
    enabled: true
    mode: custom
    pairs:
      clean_reconstruction:  # Pair ID
        input: clean_image
        reconstruction: reconstructed_image
    n_examples: 32
    selection: random
    seed: 137
```

In this Composite example, the pair's `input` setting names an image-valued declaration under `composite_model_declarations.expects`. Its `reconstruction` setting names an output declared with role `reconstruction_image` under `composite_model_declarations.produces`. Both use bare declaration names, without namespace prefixes.

The key under `exports.reconstructions.pairs`, here `clean_reconstruction`, is the pair ID and names the exported bundle's directory.

**YOYO always requires `mode: custom` and explicit pairs.** Both pair settings name prediction output fields returned by the model's `predict_step()`, so return the input image too if it is to be exported. The exporter does not retrieve it from the datamodule batch.

## Choose which examples to retain

`exports.reconstructions.n_examples` applies separately to each reconstruction pair, not to AnnData or inference. An integer selects at most that many predicted samples per pair; `all` retains every predicted sample in order.

For a subset, `selection: first` takes the first examples and `random` samples without replacement. The optional `stratify_by` config field names an annotation used to make random selection approximately balanced across its distinct values, rather than proportional to their original frequencies. For Composite, this can be a declared scalar input or batch metadata field, but not a model output. If the requested subset is smaller than the number of groups, some groups cannot be represented and BenchRep records a warning.

The selection seed uses a local generator and defaults to the resolved inference seed for random selection. It does not alter the global prediction seed. With `n_examples: all`, selection settings have no effect, though a missing requested stratification field still raises an error.

Each pair has a separate bundle containing `input.pt`, `reconstruction.pt`, `obs.pt`, and `reconstruction_export_metadata.pt`. `include_input` and `include_reconstruction` can omit one tensor artifact, but at least one must remain enabled. <strong class="highlight">Reconstruction evaluation requires both input and reconstruction tensors.</strong> See [Artifact formats](../results/artifacts.md) for their contents.

!!! tip "Custom exports in Python"
    For other outputs or file formats, use `prediction_result.predictions`, the returned workflow result's list of per-batch outputs from the model's `predict_step()` method. These retain all predicted samples and returned fields, regardless of export selection.

    You can disable either or both built-in export branches through `exports.anndata.enabled` and `exports.reconstructions.enabled`, then process and save the returned predictions yourself. The model family's prediction contract still applies.

## Implementation: from prediction batches to artifacts

Before execution, `resolve_prediction_exports()` combines the family's contracts or declarations with export settings into a `PredictionExportSpec`. It records selected keys, tensor structures, observation sources, and reconstruction pairs. For YOYO, it records the selections but leaves tensor structures to runtime checks. See the [prediction resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/prediction_config_resolver.py).

After prediction, `validate_prediction_outputs()` checks canonical and Composite outputs against their family contracts. YOYO relies on the enabled export branches to validate its selected fields. `export_prediction_outputs()` dispatches to `_export_anndata()` and `_export_reconstruction_pair()`, which detach selected tensors, move them to CPU, and concatenate batches.

AnnData packaging uses the resolved primary key and observation sources. Reconstruction packaging selects sample indices, applies them to tensors and annotations together, and records the indices and selection settings in the bundle. `_get_prediction_field()` handles both mapping keys and object attributes. See the [prediction exporter](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/prediction_exports.py).

The AnnData branch and each reconstruction pair are exported independently. An error in one branch does not stop the remaining branches; their outcomes are recorded separately. However, a partial or failed prediction run writes its manifest and then raises, rather than returning a successful result object. Canonical or Composite output-contract failures prevent export altogether; YOYO field errors are recorded by the affected export branch. See [Statuses and failures](../results/statuses.md) for how to interpret these outcomes.

All selection fields are documented in the [prediction schema](../../reference/schemas/prediction.md). The workflow result's `export_result` field contains a [`PredictionExportResult`][benchrep.records.prediction_exports.PredictionExportResult] exposing successful artifact paths and recorded export outcomes.
