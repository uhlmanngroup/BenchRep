# External models and datamodules

Runtime overrides let you supply a model or datamodule directly, for example to use custom training logic, sampling, or batch formats. Your implementation owns the replaced part; BenchRep retains the surrounding workflow services.

The override arguments, class/instance distinction, and bypassed configuration sections are summarized in [Overrides](../workflows/overrides.md#supply-an-implementation). This page explains the interfaces and execution behavior behind them.

## Supply a model

Whole-model overrides are optional for the canonical autoencoder and VAE families and required for [YOYO](../models/yoyo.md). Composite models are assembled from configuration and do not accept whole-model overrides.

### Canonical models

Canonical overrides must inherit [`BenchRepAutoencoderModel`][benchrep.interfaces.models.BenchRepAutoencoderModel] or [`BenchRepVAEModel`][benchrep.interfaces.models.BenchRepVAEModel], respectively. These Lightning module bases establish the family's integration contract; the concrete [`Autoencoder`][benchrep.architecture.models.autoencoder.Autoencoder] and [`VAE`][benchrep.architecture.models.vae.VAE] supply its built-in computation.

Subclass a concrete model to reuse its behavior, or implement the required Lightning hooks yourself. An external model owns training and validation behavior, optimizer setup, and prediction; BenchRep does not attach the configured architecture or objectives to it.

The model's `predict_step()` must return the family's prediction output: [`AutoencoderPredictionOutput`][benchrep.interfaces.contracts.AutoencoderPredictionOutput] or [`VAEPredictionOutput`][benchrep.interfaces.contracts.VAEPredictionOutput], or a structurally compatible dataclass. These carry the representation, input and reconstruction tensors, family-specific latent values, and optional annotations. They are distinct from the dictionary returned by a built-in model's `forward()`.

Because workflow exports depend on that output interface, even training with an external model checks the declared return annotation of `predict_step()`. Matching a family base class alone does not guarantee that the actual outputs are compatible.

### YOYO models

Supply a `LightningModule` class or instance to [`train_yoyo()`][benchrep.train_yoyo] or [`predict_yoyo()`][benchrep.predict_yoyo]. No BenchRep model base, canonical return annotation, or composite declarations are required. Implement the Lightning hooks needed by the requested workflow: training and optimizer setup for fitting, and `predict_step()` for prediction.

The model must consume the batches its datamodule actually returns. With config-built data, these are collated sample dictionaries; with an external datamodule, the pair can use its own batch format. YOYO skips canonical annotation checks, not the need for compatible data and model code.

For exports, `predict_step()` can return a mapping or an object with named attributes. Selected fields must contain tensors with the shapes and sample alignment required by the export. Optional `sample_id`, `label`, and `metadata` fields provide annotations. See [YOYO output selection](../prediction/exports.md#yoyo-output-selection) for these runtime requirements.

## Supply a datamodule

All four families accept a `LightningDataModule` subclass or instance. It need not inherit [`BenchRepDataModule`][benchrep.architecture.data.datamodule.BenchRepDataModule]. It owns dataset preparation, splitting, transforms, sampling, collation, and dataloader construction.

Implement the loaders required by the requested workflow and any `prepare_data()` or `setup()` behavior they need. Training needs a training loader; validation is needed when your training setup uses it. Prediction needs a prediction loader. Lightning calls the datamodule hooks during workflow execution.

If BenchRep constructs the model, the datamodule must supply compatible batches: canonical models expect the `x` field, while composite models require their declared inputs and metadata. If you supply both a canonical model and datamodule, their internal batch format can be private to your implementation; the prediction output must still satisfy the family's contract.

See [Datasets and sample structure](../data/datasets.md) and [Splits and dataloaders](../data/datamodules.md) for the config-built data path and its interfaces.

## Classes and instances

An override instance has already been constructed. BenchRep uses that object directly, so leave its constructor `params` empty. A class is instantiated using the matching config section:

```yaml
overrides:
  model:
    params:
      latent_dim: 32
```

This fragment assumes the supplied model class accepts `latent_dim`. The class itself is passed through [`TrainingOverrides(model=MyModel)`][benchrep.TrainingOverrides] or [`PredictionOverrides(model=MyModel)`][benchrep.PredictionOverrides]; the YAML only supplies constructor arguments. Datamodule classes use `overrides.datamodule.params` in the same way.

For an already constructed pair, the call has this form:

```python
from benchrep import TrainingOverrides, train_ae

training_result = train_ae(
    config=training_config,
    overrides=TrainingOverrides(
        model=model,
        datamodule=datamodule,
    ),
)
```

Here, `model`, `datamodule`, and `training_config` are prepared by your code. The workflow still uses the applicable trainer, logging, checkpoint, callback, and record settings. An external model must log whichever metrics its checkpointing and early-stopping settings monitor.

## Compatibility checks and runtime checks

Some requirements are checked before execution; others can only be checked against real batches or predictions:

| Situation | Required interface and where it is checked |
| --- | --- |
| External canonical model | Correct family base class; compatible `predict_step()` return annotation |
| External canonical model with config-built data | Additionally checks its batch annotations: `training_step()` and `predict_step()` for training, or `predict_step()` for prediction |
| External canonical model and datamodule together | Their private batch format is not checked against the canonical batch annotation |
| External datamodule with an internal canonical model | Model execution must accept the supplied batches; failures are reported with the expected batch contract |
| YOYO model, with either data path | Must be a LightningModule; no canonical annotation checks; enabled exports validate selected fields at runtime |
| External datamodule with a Composite model | Batches must satisfy the model's declared inputs and metadata |

The canonical entrypoints accept `compatibility_policy="error"` by default. Setting it to `"warn"` lets supported **annotation sanity-check failures** become recorded warnings. It does not waive the required model base class, configuration validation, or checks on actual prediction results.

Composite models check their declared batch fields and tensor structures during model execution rather than using these canonical annotation checks.

Canonical annotation checks compare the declared fields and types; they do not execute a representative batch. After canonical prediction, BenchRep checks the returned objects structurally, then export code checks the values it needs. Subclassing the provided prediction dataclasses is convenient, but a separate dataclass with the required compatible fields is also accepted. See the [batch and output reference](../../reference/interfaces.md#batch-and-output-contracts).

## Reconstruct the implementation for prediction

An external model is not serialized as executable Python code in a training manifest. Supply a compatible model class or instance again when predicting from that run. For a class, constructor parameters can be inherited from the recorded training override settings when prediction does not supply its own.

Canonical prediction requires a training manifest and loads the selected checkpoint into the supplied model, including an instance. Its parameter names and shapes must be compatible. YOYO can also do this, but permits standalone prediction and explicit `source.checkpoint: null` to retain current weights. See [checkpoint selection](../prediction/loading-models.md#select-a-checkpoint); a linked manifest must match the prediction family.

An external training datamodule is likewise not recreated from its recorded class name. Prediction can use a new datamodule override, or explicit dataset and transform settings that provide compatible data. The same training split is not automatically recovered. See [Loading models for prediction](../prediction/loading-models.md) and [Manifests and provenance](../results/provenance.md).

## Implementation boundary

Composition and resolution record whether each component comes from configuration, a class, or an instance, remove bypassed construction settings, and resolve constructor parameters. `build_runtime_component()` then instantiates the supplied class or returns the instance unchanged. Ordinary model and data builders run only for components constructed from configuration. See the [runtime override builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/runtime_component_override_builder.py).

Before calling Lightning, the workflow runs `validate_train_contract_compatibility()` or `validate_predict_contract_compatibility()`. These check applicable annotations without fetching a test batch. After prediction, `validate_prediction_outputs()` checks returned objects before export validates selected values. See [training validation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/train_run_validation.py), [prediction validation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/predict_run_validation.py), and [Workflow implementation](../workflows/workflow-anatomy.md) for their place in the run.
