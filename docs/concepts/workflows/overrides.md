# Overrides

In BenchRep, the term **override** is used to describe an explicit change to a workflow’s configuration settings, component implementations, or configuration requirements. Depending on the context, this can mean replacing settings in a base configuration, supplying a component directly so that the sections normally required to construct it can be omitted, or modifying selected settings inherited from a previous run.

For overrides supplied through a workflow entrypoint, use [`TrainingOverrides`][benchrep.TrainingOverrides], [`PredictionOverrides`][benchrep.PredictionOverrides], or [`EvaluationOverrides`][benchrep.EvaluationOverrides] to match the workflow, and pass that object through its `overrides` argument. Each workflow’s overrides object is a dataclass instance that can hold multiple overrides. Composite assembly input overrides, on the other hand, are configured under `inference` in the prediction config.

## What an override changes

| What you supply | Purpose | What BenchRep does                                                                |
| --- | --- |-----------------------------------------------------------------------------------|
| `config_components` | Change selected sections of a base config | Replace **whole** top-level sections before validating the combined configuration |
| `training_manifest_path` or `prediction_manifest_path` | Connect runs from Python | Use the supplied manifest path instead of the one in the config                   |
| `model` or `datamodule` | Use your own implementation | Use the supplied instance, or construct an instance of the supplied class         |
| `inference.composite_model_assembly_input_overrides` | Adjust inherited Composite wiring for prediction | Replace selected input connections within the supported rewiring rules            |

Section overrides are available in all three workflows. Only prediction and evaluation accept an upstream workflow's manifest path. Only training and prediction accept model and datamodule overrides, with the family-specific requirements described below. Assembly input overrides apply only to Composite prediction and can be set in the prediction config or through a config-section override.

Training and prediction configs have their own `overrides` section which supports externally supplied models and datamodules: it declares which implementations must be supplied through Python and holds constructor arguments when they are supplied as classes. The Python entrypoint argument supplies the actual class or instance.

## Replace a config section

`config_components` maps a top-level section name to its replacement. The base can be a YAML path or a Python config object. For example, this call uses the packaged training config with a different optimizer section:

```python
from benchrep import TrainingOverrides, train_vae
from benchrep.assembly.schemas import TrainingOptimizerConfig
from benchrep.examples import example_config_path

training_result = train_vae(
    config=example_config_path("01_yaml_pipeline", stage="training"),
    overrides=TrainingOverrides(
        config_components={
            "optimizer": TrainingOptimizerConfig(
                name="adam",
                params={"lr": 3e-4},
            ),
        },
    ),
)
```

The supplied optimizer section **replaces the whole original section**, including its parameters. Other sections continue to come from the base config. BenchRep applies the replacement before validating the combined configuration; the YAML file itself is unchanged.

Suppose the original optimizer parameters contain both `lr` and `weight_decay`. Starting from that same base, changing one field and replacing the section have different effects:

| Operation                                                                               | Resulting optimizer parameters |
|-----------------------------------------------------------------------------------------| --- |
| Use base config unchanged                                                               | `lr: 0.001`, `weight_decay: 0.01` |
| [`update_config()`][benchrep.update_config] changes `optimizer.params.lr`               | `lr: 0.0003`, `weight_decay: 0.01` |
| Section override supplies `TrainingOptimizerConfig(name="adam", params={"lr": 0.0003})` | `lr: 0.0003`; the previous `weight_decay` is not carried over |

Fields omitted from a replacement use the section’s schema defaults or the component’s constructor defaults where applicable. Required fields still need values. Use [`update_config()`][benchrep.update_config] when you want to keep the section and change individual existing fields.

Each replacement must use the type expected by its section, such as `TrainingOptimizerConfig` for `optimizer`. Some sections contain lists or mappings of config objects. See [Accepted input types](../../reference/configuration.md#accepted-input-types) for the supported types and [Configure workflows](../../guides/configure-workflows/index.md#python-overrides) for a complete example.

!!! tip "A base config is optional"
    You can omit `config` when `config_components`, together with schema defaults, supplies enough information to construct a valid workflow config.

???+ note "What counts as the original configuration"
    `original_config.yaml` preserves the base configuration as you supplied it, **before** overrides. An input YAML file is copied unchanged; a full config object is serialized while preserving which fields you explicitly supplied. The configuration after overrides and resolution is saved separately as `resolved_config.yaml`.

    If you supply only `overrides.config_components`, with neither a YAML path nor a full config object passed through `config`, there is no base configuration to preserve, so BenchRep saves only `resolved_config.yaml`.

## Connect runs without rewriting paths

Each workflow result includes the path to its manifest. Passing that path to the next workflow through an override lets you reuse the same prediction or evaluation config across runs, without having to include a manifest path in the config itself. Continuing from the training example above:

```python
from benchrep import (
    EvaluationOverrides,
    PredictionOverrides,
    evaluate,
    predict_vae,
)

prediction_result = predict_vae(
    config=example_config_path("01_yaml_pipeline", stage="prediction"),
    overrides=PredictionOverrides(
        training_manifest_path=training_result.manifest_path,
    ),
)

evaluation_result = evaluate(
    config=example_config_path("01_yaml_pipeline", stage="evaluation"),
    overrides=EvaluationOverrides(
        prediction_manifest_path=prediction_result.manifest_path,
    ),
)
```

As an override, the supplied manifest path takes precedence over the corresponding path in the config’s `source` section, if present, including one supplied through `config_components`. If the manifest-path override is omitted or `None`, BenchRep uses the configured source. See [Run your first workflow chain](../../guides/first-workflow-chain.md#how-the-workflows-connect) for the complete sequence.

## Supply an implementation

You can pass a model or datamodule directly to the workflow without registering it. For example, you might have a model with its own training logic or a datamodule that implements custom sampling and preprocessing.

| What you supply | Where supported                                           | Required base class |
| --- |-----------------------------------------------------------| --- |
| Autoencoder model | Optional in canonical autoencoder training and prediction | [`BenchRepAutoencoderModel`][benchrep.interfaces.models.BenchRepAutoencoderModel] |
| VAE model | Optional in canonical VAE training and prediction         | [`BenchRepVAEModel`][benchrep.interfaces.models.BenchRepVAEModel] |
| YOYO model | Required in YOYO training and prediction                  | `LightningModule` |
| Datamodule | Optional in training and prediction for all 4 families    | `LightningDataModule` |

Composite models are assembled from configuration. They support a datamodule override, but no whole-model override.

A supplied model owns its architecture, losses, and optimizer behavior. During training, the usual `model`, `encoder`, `decoder`, `losses`, and `optimizer` sections can therefore be omitted; BenchRep bypasses them if present. During prediction, it uses the supplied model without rebuilding it from the recorded training sections.

A supplied datamodule owns dataset preparation, transforms, splits, and dataloaders. During training, the `dataset`, `transform_pipelines`, and `datamodule` sections can therefore be omitted; BenchRep bypasses their construction settings if present. During prediction, it replaces `dataset`, `transform_pipelines`, `data.batch_size`, and `data.num_workers`.

The surrounding workflow still uses the applicable trainer, logging, checkpoint, and export settings. In prediction, `data.max_batches` still limits execution even when you supply a datamodule. A selected checkpoint is loaded into the supplied model, including an existing instance. YOYO also supports [prediction from current weights](../prediction/loading-models.md#standalone-yoyo-prediction).

??? note "Using runtime implementations in another run"
    Supplying a model or datamodule makes `construction.config.run_reconstructable_from_resolved_config` false in the manifest, because the resolved config cannot recreate those Python implementations on its own.

    For prediction using that training manifest:

    - **External model:** supply a compatible model class or instance again. BenchRep raises an error if the model override is missing. If you pass a class and leave prediction’s `overrides.model` unset, BenchRep can reuse its constructor arguments from the training manifest.
    - **External datamodule:** supply a datamodule again, or provide an explicit dataset config and any transforms needed for prediction. Constructor arguments for a supplied datamodule class belong in the prediction config’s `overrides.datamodule.params`.

### Classes, instances, and constructor arguments

For runtime models and datamodules, the name `overrides` appears in two places, with different roles:

| Where you set it | What it does |
| --- | --- |
| The workflow call’s `overrides` argument | Supplies Python classes or instances, config-section replacements, or manifest paths |
| The config’s `overrides` section | Declares required Python implementations and provides constructor arguments for classes |

You can pass a model or datamodule through the workflow’s `overrides` argument without adding a matching config entry. The usual construction sections can be omitted or left in place; BenchRep uses your supplied implementation either way. Sections left in place still undergo the applicable schema validation.

**Pass a class** when you want BenchRep to construct the object. For example, suppose you have defined `MyAutoencoder`, which inherits `BenchRepAutoencoderModel` and accepts a `latent_dim` constructor argument. Its training YAML can include:

```yaml
overrides:
  model:
    params:
      latent_dim: 32
```

Then pass the class in Python:

```python
from benchrep import TrainingOverrides, train_ae

training_result = train_ae(
    config="training.yaml",
    overrides=TrainingOverrides(model=MyAutoencoder),
)
```

BenchRep constructs `MyAutoencoder(latent_dim=32)`. Datamodule classes work the same way, using `overrides.datamodule.params` for their constructor arguments.

**Pass an instance** when you have already constructed the object. BenchRep uses it directly. You can omit the corresponding config entry; if you include one, its constructor `params` must be empty.

**Adding a non-null `overrides.model` or `overrides.datamodule` entry makes the corresponding Python implementation required.** This applies to both classes and instances. BenchRep raises an error if the declared implementation is not supplied.

This declaration also supports validating a training config in a standalone fashion, before calling a workflow: even though an entry such as `overrides.model: {}` contains no constructor arguments, it can allow config validation to succeed when the usual, otherwise required, model-construction sections are omitted. When you pass a YAML directly to the workflow, the entrypoint already knows which Python implementations you supplied, so no separate declaration is needed.

See [Bring your own model or datamodule](../../guides/bring-your-own-model-or-datamodule.md) for complete examples, [External models and datamodules](../extensibility/runtime-implementations.md) for their runtime responsibilities, and [Extension interfaces](../../reference/interfaces.md) for the contracts they must satisfy.

## Adjust Composite wiring for prediction

Composite prediction has another kind of override: adjusting the assembly inherited from training. It normally rebuilds the model using the assembly recorded in the training manifest. To change which output an assembly step consumes during prediction, set `inference.composite_model_assembly_input_overrides` in the prediction config.

For example, suppose training has a `reconstruct` step whose `z` input receives the sampled latent `produces.z` in a Composite VAE architecture. If the same variational-head step also produces `produces.z_mu`, prediction can use that posterior mean instead:

```yaml
inference:
  composite_model_assembly_input_overrides:
    reconstruct:
      inputs:
        z: produces.z_mu
```

Here, `reconstruct` identifies the existing assembly step, `z` names its component’s input argument, and `produces.z_mu` selects the output to feed into it.

These overrides follow a few restrictions:

- The assembly step and input must already exist, and the input must already refer to a `produces.*` output.
- The original and replacement outputs must come from the same producer assembly step.
- Components and output bindings remain unchanged. The modified assembly must still satisfy the component contracts and semantic-role requirements.

??? note "The same choice exists for canonical VAEs"
    Canonical VAEs built from configuration also let you choose between the posterior mean and a sampled latent for reconstruction. Set `inference.canonical_vae_reconstruction_latent_source` to `"mean"` (the default) or `"sample"`. See [Inference behavior](../prediction/loading-models.md#choose-inference-data-and-behavior) for details.

The changes apply to the current prediction run; the assembly recorded in the training manifest is unchanged. See [Composite models](../models/composite.md#prediction-behavior) for how the assembly is executed, and the [prediction inference schema](../../reference/schemas/prediction.md#inference-and-composite-rewiring) for the configuration fields.

## Runtime callbacks are separate

Training accepts callback instances through the entrypoint’s `runtime_callbacks` argument, separately from its `overrides` object. These are added alongside the Lightning callbacks constructed from the config’s `checkpointing`, `early_stopping`, and `additional_callbacks` sections.

Runtime callbacks can hold live Python objects, such as an Optuna trial. See [Tune with Optuna](../../guides/optuna.md) for an example, and [Callbacks and checkpoints](../training/callbacks.md) for more about configured and runtime callbacks.

??? note "Runtime callbacks in saved records"
    Runtime callbacks also make `construction.config.run_reconstructable_from_resolved_config` false, because the resolved config cannot recreate those callback instances. This does not make them mandatory in later runs: you can reuse the config for training without supplying them, but their behavior will be absent. They are not required for prediction either.