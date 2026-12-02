# Extension interfaces

These contracts define what an external component must accept or return. The [registry reference](registries.md) identifies which entry type each registry accepts; the [component catalogue](components.md) lists built-ins and configuration locations.

| Extension | Registration or runtime interface |
| --- | --- |
| Dataset | Constructor or factory returning [`BaseDataset`][benchrep.architecture.data.datasets.BaseDataset] |
| Transform | Constructor or factory returning a tensor-transform callable |
| Encoder, decoder, or head | [`ArchitectureComponent`][benchrep.architecture.composite_model_component_contracts.ArchitectureComponent]; canonical encoders and decoders also implement their base interfaces |
| Loss | [`LossComponent`][benchrep.architecture.losses.composite_model_contracts.LossComponent]; custom objectives additionally inherit [`BaseCustomObjectiveLoss`][benchrep.architecture.losses.custom_objective.BaseCustomObjectiveLoss] |
| Loss-weight schedule | Constructor returning an object satisfying [`LossWeightSchedule`][benchrep.architecture.losses.weight_schedules.LossWeightSchedule] |
| Evaluation metric | [`EvaluationMetric`][benchrep.evaluation.metrics.contracts.EvaluationMetric] |
| Whole canonical model | Runtime class or instance inheriting the matching model base |
| YOYO model | Runtime `LightningModule` class or instance; selected exports checked at runtime |
| Datamodule | Runtime `LightningDataModule` class or instance; [`BenchRepDataModule`][benchrep.architecture.data.datamodule.BenchRepDataModule] is the supplied implementation |

Optimizers, learning-rate schedulers, loggers, and callbacks follow the corresponding PyTorch or Lightning interfaces. Their registry-specific calling conventions appear in the [catalogue](components.md).

## Datasets and transforms

Registered dataset factories must return a [`BaseDataset`][benchrep.architecture.data.datasets.BaseDataset]. Samples are dictionaries; required fields depend on the consuming model. A transform registration supplies a constructor or factory, whose result operates on a routed sample tensor. [`TransformStep`][benchrep.architecture.data.transforms.TransformStep] and [`TransformPipeline`][benchrep.architecture.data.transforms.TransformPipeline] are useful when assembling datamodules directly in Python.

::: benchrep.architecture.data.datasets.BaseDataset
    options:
      heading_level: 3
      members:
        - __len__
        - __getitem__
        - validate_sample

::: benchrep.architecture.data.transforms.TransformStep
    options:
      heading_level: 3
      members:
        - run

::: benchrep.architecture.data.transforms.TransformPipeline
    options:
      heading_level: 3
      members:
        - run

::: benchrep.architecture.data.datasets.TransformedDataset
    options:
      heading_level: 3

## Datamodules

A datamodule override supplies the data-loading implementation for training or prediction. It need not inherit [`BenchRepDataModule`][benchrep.architecture.data.datamodule.BenchRepDataModule], but it must inherit `LightningDataModule` and provide the loaders required by that workflow. Constructor parameters for a class override belong in the config; an instance has already been constructed. See [Overrides and config helpers](configuration.md).

::: benchrep.architecture.data.datamodule.BenchRepDataModule
    options:
      heading_level: 3
      members:
        - setup
        - train_dataloader
        - val_dataloader
        - test_dataloader
        - predict_dataloader

## Architecture components

[`ArchitectureComponent`][benchrep.architecture.composite_model_component_contracts.ArchitectureComponent] separates constructor parameters from the tensors passed to `forward()`. Input ports name forward arguments; result contracts describe either one tensor or a mapping of named tensors. The declared structures describe each sample, excluding the batch dimension.

::: benchrep.architecture.composite_model_component_contracts.ArchitectureComponent
    options:
      heading_level: 3

::: benchrep.architecture.composite_model_component_contracts.ComponentPort
    options:
      heading_level: 3

::: benchrep.architecture.composite_model_component_contracts.ComponentTensorResult
    options:
      heading_level: 3

::: benchrep.architecture.composite_model_component_contracts.ComponentMappingResult
    options:
      heading_level: 3

### Canonical encoders and decoders

Components used by canonical models also expose the dimensions needed to connect the encoder, variational head, and decoder. Composite components can instead be ordinary `torch.nn.Module` classes with declared runtime contracts.

::: benchrep.architecture.encoders.base.BaseEncoder
    options:
      heading_level: 4
      members:
        - input_shape
        - output_dim
        - feature_shape
        - forward

::: benchrep.architecture.decoders.base.BaseDecoder
    options:
      heading_level: 4
      members:
        - input_dim
        - output_shape
        - forward

## Losses and weight schedules

Ordinary composite losses declare semantic roles for each tensor argument. Canonical reconstruction and regularization losses can use their registry's fixed calling convention without declaring composite ports. Custom objectives use a separate fixed interface that receives complete batch and model-output mappings.

::: benchrep.architecture.losses.composite_model_contracts.LossComponent
    options:
      heading_level: 3

::: benchrep.architecture.losses.composite_model_contracts.LossTensorPort
    options:
      heading_level: 3

::: benchrep.architecture.losses.custom_objective.BaseCustomObjectiveLoss
    options:
      heading_level: 3
      members:
        - forward

Register a custom objective as [`LossComponent(MyObjective)`][benchrep.architecture.losses.composite_model_contracts.LossComponent] in [`CUSTOM_OBJECTIVE_LOSSES`](components.md#catalogue-custom_objective_loss), with no `runtime_inputs`. The complete context consists of the batch and output mappings; it is not the model instance.

::: benchrep.architecture.losses.weight_schedules.LossWeightSchedule
    options:
      heading_level: 3
      members:
        - factor

## Runtime loss terms

[`LossComponent`][benchrep.architecture.losses.composite_model_contracts.LossComponent] describes a registry entry. [`LossTerm`][benchrep.architecture.losses.base.LossTerm] wraps an instantiated loss with its weight and optional schedule when constructing a [built-in model](components/models.md) directly. Config-driven workflows create these containers for you; an independent whole-model override does not have to use them.

::: benchrep.architecture.losses.base.LossTerm
    options:
      heading_level: 3
      members:
        - effective_weight

## Evaluation metrics

Register the wrapper, not its bare `fn`. The selected registry determines the metric's input arguments; the wrapper declares its output shape. A vector axis must be supported by the consuming evaluator, not merely be an arbitrary label.

::: benchrep.evaluation.metrics.contracts.EvaluationMetric
    options:
      heading_level: 3

## Whole-model overrides

Whole-model overrides are optional for canonical autoencoder and VAE entrypoints, required for YOYO, and currently unsupported for Composite. YOYO accepts a `LightningModule` without a BenchRep model base. See the [contract comparison](../concepts/extensibility/runtime-implementations.md#compatibility-checks-and-runtime-checks) for how model-only, datamodule-only, and paired overrides differ. The base classes below establish the prediction contract; your model must also implement the Lightning behavior needed by the requested workflow.

::: benchrep.interfaces.models.BenchRepAutoencoderModel
    options:
      heading_level: 3
      members:
        - predict_step

::: benchrep.interfaces.models.BenchRepVAEModel
    options:
      heading_level: 3
      members:
        - predict_step

## Batch and output contracts

The canonical batch and forward contracts are dictionaries. Prediction contracts are dataclasses, with tensors and observation annotations aligned by sample. [`PredictionObsValue`][benchrep.interfaces.contracts.PredictionObsValue] accepts a tensor, a list of integers, or a list of strings; [`PredictionMetadata`][benchrep.interfaces.contracts.PredictionMetadata] maps annotation names to those values.

::: benchrep.interfaces.contracts.AutoencoderBatch
    options:
      heading_level: 3

::: benchrep.interfaces.contracts.AutoencoderForwardOutput
    options:
      heading_level: 3

::: benchrep.interfaces.contracts.VAEForwardOutput
    options:
      heading_level: 3

::: benchrep.interfaces.contracts.AutoencoderPredictionOutput
    options:
      heading_level: 3

::: benchrep.interfaces.contracts.VAEPredictionOutput
    options:
      heading_level: 3

::: benchrep.interfaces.contracts.CompositePredictionOutput
    options:
      heading_level: 3

### YOYO prediction outputs

No fixed prediction dataclass or return annotation is required. Enabled exports read named tensor fields from mapping keys or object attributes. AnnData requires explicit `keys`, a vector-valued `primary_key`, and `mode: custom`; reconstruction export requires explicit pairs in custom mode. Optional `sample_id`, `label`, and `metadata` fields supply annotations. See [YOYO output selection](../concepts/prediction/exports.md#yoyo-output-selection) for tensor shapes and name precedence.

## Model families

Import these constants from `benchrep.interfaces.model_families`, for example when launching a wizard. They select existing family contracts; constructing a family spec does not register a new model family.

| Constant | Name | Whole-model override base |
| --- | --- | --- |
| `AUTOENCODER_FAMILY` | `autoencoder` | [`BenchRepAutoencoderModel`][benchrep.interfaces.models.BenchRepAutoencoderModel] |
| `VAE_FAMILY` | `vae` | [`BenchRepVAEModel`][benchrep.interfaces.models.BenchRepVAEModel] |
| `COMPOSITE_FAMILY` | `composite` | Not supported |
| `YOYO_FAMILY` | `yoyo` | `LightningModule` (required) |

::: benchrep.interfaces.model_families.ModelFamilySpec
    options:
      heading_level: 3

::: benchrep.interfaces.model_families.CanonicalModelFamilySpec
    options:
      heading_level: 3

## Supporting contract types

The architecture contracts above use [`TensorStructure`][benchrep.architecture.composite_model_roles.TensorStructure] for per-sample shape categories and [`ComponentResult`][benchrep.architecture.composite_model_component_contracts.ComponentResult] for their output declarations. Loss ports use [`CompositeModelTensorRole`][benchrep.architecture.composite_model_roles.CompositeModelTensorRole]; its constituent roles are documented under [Shared and composite schemas](schemas/shared.md#field-types).

::: benchrep.architecture.composite_model_roles.TensorStructure
    options:
      heading_level: 3

::: benchrep.architecture.composite_model_roles.CompositeModelTensorRole
    options:
      heading_level: 3

::: benchrep.architecture.composite_model_component_contracts.ComponentResult
    options:
      heading_level: 3

::: benchrep.evaluation.metrics.contracts.MetricResultKind
    options:
      heading_level: 3

::: benchrep.interfaces.contracts.PredictionObsValue
    options:
      heading_level: 3

::: benchrep.interfaces.contracts.PredictionMetadata
    options:
      heading_level: 3

The following `SupportedModel` and `SupportedModelBaseClass` aliases describe the canonical/Composite types used internally; they do not enumerate arbitrary YOYO LightningModules.

::: benchrep.interfaces.model_families.SupportedModel
    options:
      heading_level: 3

::: benchrep.interfaces.model_families.SupportedModelBaseClass
    options:
      heading_level: 3

::: benchrep.architecture.utils.IntPair
    options:
      heading_level: 3

