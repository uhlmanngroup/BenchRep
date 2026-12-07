# YOYO family

**YOYO** (You're On Your Own) accepts a complete `LightningModule` class or instance. Use it when you want to keep your model's Python implementation and training behavior while using BenchRep's workflows, exports, and evaluation tools. For example, YOYO lets you reuse an existing research model without adapting it to canonical contracts or describing it through Composite assembly, or export features from a pretrained model without a BenchRep training run.

YOYO gives you more freedom by relaxing BenchRep’s model contracts and configuration constraints, while retaining its workflow services. That freedom comes with fewer checks before execution: some incompatibilities only surface at runtime, and more responsibility falls on you to ensure the model, data, and selected outputs behave as intended. It requires neither a BenchRep model base nor the canonical prediction dataclasses or Composite declarations. Your implementation supplies the hooks needed by the requested workflow; standalone prediction does not require training hooks.

## What belongs to the model?

| Responsibility | Where it is defined |
| --- | --- |
| Architecture and forward computation | Your model implementation |
| Training and validation losses | Your model's Lightning hooks |
| Optimizer and learning-rate scheduler | Your model's `configure_optimizers()` |
| Dataset, transforms, and loaders | BenchRep configuration or a datamodule override |
| Epochs, devices, experiment logging, callbacks, and checkpoint policy | Workflow configuration |
| Prediction fields | Your model's `predict_step()` |
| Export selection and run records | BenchRep prediction configuration and workflow |

[`train_yoyo()`][benchrep.train_yoyo] and [`predict_yoyo()`][benchrep.predict_yoyo] require a model through `overrides.model`, supplied in [`TrainingOverrides`][benchrep.TrainingOverrides] or [`PredictionOverrides`][benchrep.PredictionOverrides]. Pass a class to construct it using the config's `overrides.model.params`, or an instance to use an already initialized model. Instance overrides must have empty constructor parameters. See [Classes and instances](../extensibility/runtime-implementations.md#classes-and-instances).

The ordinary model, component, loss, and optimizer construction sections are bypassed. Configuring `losses` or `optimizer` therefore does not alter your model's training behavior. Its hooks must also log any metric selected for checkpointing or early stopping. With the default checkpoint settings, omitting the monitor saves only the last checkpoint; see [Callbacks and checkpoints](../training/callbacks.md).

BenchRep does not translate a YOYO model into Composite assembly or generate a model specification graph for it. Torchview can still visualize its `forward()` computation; see [Model inspection](../training/inspection.md#inspect-model-structure) for export settings and input requirements.

## Choose the data interface

You can select a registered dataset and configure transform pipelines and dataloader settings. This path supplies dictionary batches through [`BenchRepDataModule`][benchrep.architecture.data.datamodule.BenchRepDataModule]. Each YOYO transform pipeline requires an explicit `input` field because there are no declarations from which to infer it. See [Routing for YOYO models](../data/transforms.md#routing-for-yoyo-models).

Alternatively, supply a `LightningDataModule` class or instance through `overrides.datamodule`. It owns preprocessing and loading, and your model and datamodule can agree on their own batch format. YOYO does not require canonical batch annotations for either data path, but the model must consume the batches it receives. See the [contract comparison](../extensibility/runtime-implementations.md#compatibility-checks-and-runtime-checks) for how this differs from canonical overrides.

## Select prediction outputs and weights

For export, `predict_step()` returns a mapping or an object with named attributes. Field names are yours to choose; the selected fields must contain tensors compatible with the enabled exports:

- **AnnData:** use `mode: custom`, explicit `keys`, and a `primary_key` included in those keys. The primary field must contain a `(B, D)` tensor, with one feature vector per sample.
- **Reconstructions:** use `mode: custom` and explicit `pairs`. Both fields refer to returned prediction outputs, so return the input image too if it is needed for export.

Optional `sample_id`, `label`, and `metadata` fields in the returned predictions supply observation annotations. These are not automatically copied from the batch. See [YOYO output selection](../prediction/exports.md#yoyo-output-selection) for shapes, alignment checks, and annotation handling.

Prediction can load a checkpoint from a linked YOYO training run or run without a training manifest. **Both routes require a model override:** the manifest records settings, but cannot recreate your Python implementation.

Without a manifest, omitting `source.checkpoint` uses the model's current weights. Explicit `source.checkpoint: null` retains them even with a linked manifest. Selecting a checkpoint loads its state into the supplied model, including an already initialized instance. See [Loading models for prediction](../prediction/loading-models.md#select-a-checkpoint) for checkpoint selection and inherited settings.

The [runtime-override tutorial](../../guides/bring-your-own-model-or-datamodule.md) demonstrates YOYO training with config-built data and standalone prediction with a pretrained model and external datamodule.

## Implementation

There is no built-in `YOYOModel` class. `train_yoyo()` and `predict_yoyo()` select [`YOYO_FAMILY`](../../reference/interfaces.md#model-families), validate the required `LightningModule` override, and delegate to the shared `_train()` and `_predict()` workflows. YOYO skips the canonical batch and prediction return-annotation checks. See [train.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/workflows/train.py) and [predict.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/workflows/predict.py) for the entrypoints and shared execution paths.

`build_runtime_component()` instantiates a supplied class with its resolved constructor parameters or returns the supplied instance directly. The workflow passes that model to Lightning, which invokes its hooks during fitting or prediction. See the [runtime-component builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/runtime_component_override_builder.py).

During prediction, a selected checkpoint's `state_dict` is loaded through `model.load_state_dict()` before `Trainer.predict()` runs. Afterwards, `validate_prediction_outputs()` requires at least one returned batch but imposes no family-specific output structure on YOYO. Instead, `export_prediction_outputs()` reads the selected mapping keys or attributes and checks their tensor shapes and sample alignment within each enabled export. Configuration validation checks the export selections; the actual returned values can only be checked after execution. See [prediction validation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/predict_run_validation.py) and the [prediction exporter](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/prediction_exports.py).

The shared workflows still record configuration, outcomes, and artifacts. These records describe the run without serializing the supplied Python implementation. See [Workflow implementation](../workflows/workflow-anatomy.md) and [Manifests and provenance](../results/provenance.md).