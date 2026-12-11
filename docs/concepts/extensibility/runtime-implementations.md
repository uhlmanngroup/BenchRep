# External models and datamodules

Runtime overrides let you supply a model or datamodule directly, without registration. Your implementation owns the replaced part; BenchRep retains the surrounding workflow services.

See [Overrides](../workflows/overrides.md#supply-an-implementation) for the supported arguments and bypassed configuration sections. This page covers implementation contracts and how BenchRep checks them.

## Supply a model

Whole-model overrides are optional for [canonical](../models/canonical.md) autoencoder and VAE workflows and required for [YOYO](../models/yoyo.md). Composite models do not accept them.

A supplied model owns its architecture, objectives, training and validation behavior, optimizer setup, and prediction. It must also log any metrics selected by the workflow's checkpointing or early-stopping settings.

### Canonical models

Canonical overrides must inherit [`BenchRepAutoencoderModel`][benchrep.interfaces.models.BenchRepAutoencoderModel] or [`BenchRepVAEModel`][benchrep.interfaces.models.BenchRepVAEModel], respectively. Subclass the concrete [`Autoencoder`][benchrep.architecture.models.autoencoder.Autoencoder] or [`VAE`][benchrep.architecture.models.vae.VAE] to reuse built-in computation, or implement the required Lightning hooks through the corresponding base interface.

The model's `predict_step()` must return an [`AutoencoderPredictionOutput`][benchrep.interfaces.contracts.AutoencoderPredictionOutput] or [`VAEPredictionOutput`][benchrep.interfaces.contracts.VAEPredictionOutput], respectively, or a structurally compatible dataclass. These prediction objects differ from the dictionaries returned by the built-in models' `forward()` methods. See the [batch and output contracts](../../reference/interfaces.md#batch-and-output-contracts) for their fields.

BenchRep checks the declared `predict_step()` return annotation during both training and prediction. Actual returned objects are checked after prediction.

### YOYO models

Supply a `LightningModule` class or instance to [`train_yoyo()`][benchrep.train_yoyo] or [`predict_yoyo()`][benchrep.predict_yoyo]. No BenchRep model base or canonical prediction annotation is required. Implement the Lightning hooks needed for training, optimizer setup, or prediction.

With config-built data, the model receives collated sample dictionaries. With a supplied datamodule, both implementations can use their own batch format.

For exports, `predict_step()` returns a mapping or an object with named attributes. Export configuration selects its tensor fields; optional output fields `sample_id`, `label`, and `metadata` provide annotations. See [YOYO AnnData output selection](../prediction/exports.md#yoyo-output-selection), [observation annotations](../prediction/exports.md#observation-annotations), and [reconstruction pairs](../prediction/exports.md#select-reconstruction-pairs) for the required structures.

## Supply a datamodule

All four families accept a `LightningDataModule` subclass or instance. It need not inherit [`BenchRepDataModule`][benchrep.architecture.data.datamodule.BenchRepDataModule]. It owns dataset preparation, splitting, transforms, sampling, collation, and dataloader construction.

Implement `train_dataloader()` for training, `val_dataloader()` when validation is used, and `predict_dataloader()` for prediction, together with any required `prepare_data()` or `setup()` behavior. Lightning invokes these hooks during execution.

Config-built canonical models require batches containing `x`; Composite models require their declared inputs and metadata. When both the model and datamodule are supplied, they can use a private batch format, but canonical prediction outputs must still satisfy the family's contract.

See [Datasets and sample structure](../data/datasets.md) and [Splits and dataloaders](../data/datamodules.md) for the built-in data interfaces.

## Classes and instances

A supplied **class** is constructed using `overrides.model.params` or `overrides.datamodule.params` from the config. An **instance** is used directly: omit its corresponding config entry or leave its `params` empty.

For example, suppose `MyAutoencoder` accepts `latent_dim`, and `my_datamodule` is an existing datamodule instance. Include the model's constructor arguments in `training.yaml`:

```yaml
overrides:
  model:
    params:
      latent_dim: 32
```

Then supply the implementations in Python:

```python
from benchrep import TrainingOverrides, train_ae

training_result = train_ae(
    config="training.yaml",
    overrides=TrainingOverrides(
        model=MyAutoencoder,
        datamodule=my_datamodule,
    ),
)
```

BenchRep constructs `MyAutoencoder(latent_dim=32)` and uses `my_datamodule` unchanged. Prediction uses [`PredictionOverrides`][benchrep.PredictionOverrides] in the same way. See [Bring your own model or datamodule](../../guides/bring-your-own-model-or-datamodule.md) for complete examples.

## Compatibility checks and runtime checks

The applicable checks depend on which implementations you supply:

| Situation | Checks |
| --- | --- |
| Any external canonical model | Required family base class and compatible `predict_step()` return annotation |
| External canonical model with config-built data | Additionally checks batch annotations on `training_step()` and `predict_step()` for training, or only `predict_step()` for prediction |
| External canonical model and datamodule together | Does not check their private batch format against canonical batch annotations |
| External datamodule with a config-built canonical model | Batches are consumed during execution; execution failures include the expected batch contract |
| YOYO model | Requires a `LightningModule`; enabled exports validate selected output fields at runtime |
| External datamodule with a Composite model | Model execution checks batches against declared inputs, metadata, and tensor structures |

Canonical annotation checks compare declared fields and types without fetching a test batch. Prediction subsequently checks actual output objects, and exporters validate the values they consume.

Canonical entrypoints default to `compatibility_policy="error"`. Setting it to `"warn"` records supported annotation-check failures as warnings. It does not relax model inheritance requirements, configuration validation, or validation of actual prediction outputs.

## Reconstruct the implementation for prediction

When predicting from training that used an external model, supply a compatible model class or instance again. The manifest records its identity and settings, not executable Python code. Constructor parameters for a supplied model class can inherit from training when omitted from prediction.

Canonical prediction requires a training manifest and checkpoint; loading the checkpoint also replaces an existing instance's weights. YOYO additionally supports standalone prediction and retaining current weights. See [Checkpoint selection](../prediction/loading-models.md#select-a-checkpoint) for these rules.

An external training datamodule must likewise be supplied again or replaced with explicit prediction dataset and preprocessing settings. See [Supply runtime implementations](../prediction/loading-models.md#supply-runtime-implementations) for prediction configuration and [Manifests and provenance](../results/provenance.md) for what the records preserve.

## Implementation boundary

Composition and resolution identify each component's source, remove bypassed construction settings, and resolve constructor parameters. `build_runtime_component()` constructs a supplied class or returns an instance unchanged; ordinary builders handle components constructed from configuration. See the [runtime override builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/runtime_component_override_builder.py).

Before Lightning executes, `validate_train_contract_compatibility()` or `validate_predict_contract_compatibility()` performs the applicable interface checks. The returned `PreconditionResult` carries compatibility warnings and information used to report failures involving an external datamodule. After prediction, `validate_prediction_outputs()` checks returned objects before export-specific validation.

See [training validation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/train_run_validation.py), [prediction validation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/predict_run_validation.py), and [Workflow implementation](../workflows/workflow-anatomy.md) for their place in execution.