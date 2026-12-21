# Workflow implementation

A workflow entrypoint coordinates configuration, component construction, execution, and recording. It delegates work to schemas, resolvers, builders, runtime checks, and record writers, passing their results from one operation to the next.

Training, prediction, and evaluation follow the same broad anatomy, although their preparation and execution differ. This page follows that sequence through the implementation. [Configuration semantics](configuration.md) and [Overrides](overrides.md) explain the corresponding rules for configuring a workflow.

<figure>
  <a class="br-image-light" href="../../assets/concepts/configuration/workflow-anatomy-light.svg">
    <img src="../../assets/concepts/configuration/workflow-anatomy-light.svg"
         alt="Shared workflow anatomy, from entrypoint inputs through configuration, execution, and final records.">
  </a>
  <a class="br-image-dark" href="../../assets/concepts/configuration/workflow-anatomy-dark.svg">
    <img src="../../assets/concepts/configuration/workflow-anatomy-dark.svg"
         alt="Shared workflow anatomy, from entrypoint inputs through configuration, execution, and final records.">
  </a>
  <figcaption>
    The winding route follows the major operations performed or invoked by a
    workflow entrypoint. Training, prediction, and evaluation share this structure,
    though applicable inputs and runtime details vary by workflow. Inputs and
    outputs appear beside the relevant stages; repeated object labels indicate
    reuse. Workflow-specific types use descriptive names, while shared types
    retain their Python names. Yellow boxes can represent individual objects or
    collections of objects; unboxed labels describe simple values or grouped
    arguments. “On disk” labels identify saved files.
  </figcaption>
</figure>

## I. Enter the workflow

The public entrypoint selects the workflow and, for training or prediction, the model family. For example, `train_vae()` delegates to `_train()` with `VAE_FAMILY`. Family specifications use `ModelFamilySpec`; canonical families extend it with the expected model base class and batch/output contracts. The other training entrypoints use the same runner; prediction has an equivalent `_predict()` runner. Evaluation is orchestrated by a single `evaluate()` independent of model family.

The runner registers the built-in components and identifies whether each supplied model or datamodule comes from configuration, an external class, or an external instance. It then creates the context needed to validate the configuration. For training, this is a `TrainingConfigContext` dataclass whose `external_model` and `external_datamodule` flags tell schema validators which construction requirements can be lifted. The actual classes and instances remain in the overrides object.

The entrypoints and runners live in [`workflows`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/workflows). Validation contexts and parsers are defined together in [`assembly/schemas/parsing.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/schemas/parsing.py).

## II. Compose and validate the configuration

`compose_effective_config()` reads the base YAML or accepts a typed config object, applies any top-level section replacements supplied in the overrides object that was passed to the entrypoint, and passes the resulting mapping to the workflow's parser. A complete typed config with no section replacements passes through directly. When composition involves typed sections, it also preserves which fields were explicitly supplied, so later inheritance and authored-record handling can still distinguish an omitted value from an explicit choice.

The schemas are nested Pydantic models. `TrainingConfig`, for example, contains section models such as `TrainingCheckpointConfig`, while other sections contain further models, lists, or mappings of models. Type annotations and `Field` declarations define accepted values, constraints, and defaults. `@field_validator` methods normalize or check individual fields; `@model_validator` methods enforce relationships within a section or across the complete config. For example, `TrainingCheckpointConfig` checks that its settings allow a checkpoint to be saved, while `TrainingConfig` checks which model and data sections are required together.

The parser invokes that validation rather than reimplementing it. `parse_training_config()` calls `TrainingConfig.model_validate()`, translating `TrainingConfigContext` into the context mapping that Pydantic exposes to validators through `ValidationInfo.context`. The same validation call therefore applies the nested schemas' rules and the enclosing schema's rules with knowledge of the runtime inputs supplied to the entrypoint.

Composition returns a `ConfigCompositionResult` containing the effective config, source information, and composition messages. For YAML input, it also retains the original path and mapping. This is a generic dataclass: `ConfigCompositionResult[TrainingConfig]`, for example, identifies the type of its `effective_config` field. The `@overload` signatures on `compose_effective_config()` describe the matching schema, context, component, and return types for each workflow to type checkers and editors; one shared implementation performs the composition at runtime.

See [`assembly/config.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/config.py) for composition and [`assembly/schemas`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly/schemas) for the nested configuration models.

## III. Resolve the execution specification

The workflow passes the effective config to its resolver. Resolution interprets the settings in the selected family and upstream-run context, checks compatibility, and prepares instructions for construction and execution. It uses specialized helpers where needed: `resolve_training_config()`, for example, delegates composite wiring to `resolve_composite_model_config()`, canonical loss configuration to `resolve_canonical_loss_configs()`, and gradient norm inspection configuration to `resolve_gradient_norm_configs()`, to name a few.

The result is a workflow-specific run specification, such as `TrainingRunSpec`, defined as a frozen dataclass. It contains the resolved config alongside execution information that is useful to downstream code. In training, this includes component sources, `LossSpec` objects, and a `CompositeModelSpec` when applicable. The config holds settings; these additional specifications describe how to assemble and use them. Builders later turn them into live components.

Prediction and evaluation also resolve upstream records into their run specifications. Prediction derives model-building instructions, checkpoint selection, and export specifications; evaluation derives artifact inputs and an `EvaluationStepSpec` describing the analyses to perform. Reading a manifest belongs here, while loading checkpoint tensors or evaluation data happens during runtime preparation.

Schema validation already checks relationships between fields and sections. Resolution adds checks that require the selected family, registered implementations, upstream records, or derived specifications. These responsibilities are implemented in [`assembly/resolvers`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly/resolvers).

## IV. Initialize the run

The run specification supplies the identity settings used by `RunContext.create()`. This creates the run directory and its stage-specific subdirectories, then returns a `RunContext` dataclass holding the run name and output paths. Logging, callbacks, exporters, and manifest writers share those paths throughout the run. This context concerns the run's identity and filesystem layout; the earlier configuration context supplies information for schema validation.

`setup_run_logger()` initializes BenchRep's local run log, and `save_config_records()` saves the supplied original config when present and the resolved config. Recording therefore begins before execution. Training and prediction also apply their resolved reproducibility settings before constructing components, including the seed and any configured float32 matrix-multiplication precision.

See [`runtime/run_context.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/runtime/run_context.py), [`records/logs.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/logs.py), and [`records/configs.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/configs.py).

## V. Prepare runtime objects and inputs

### Component construction

Builders such as `build_dataset()`, `build_datamodule()`, and `build_model()` turn resolved settings and specifications into live objects. Where configuration selects an implementation by name, a registry supplies the corresponding class or callable. Builders then provide its constructor arguments and dependencies. For example, `build_model()` dispatches to model-specific builders that assemble the architecture, loss terms, and optimizer setup.

Some construction must be deferred. `build_optimizer_factory()` returns a callable that captures the selected optimizer class and arguments; the model later calls it with its parameters from `configure_optimizers()`. The scheduler factory follows the same pattern, waiting for the optimizer to exist. These factories let model construction carry the necessary configuration forward until the required objects are available.

For supplied implementations, `build_runtime_component()` is called: it instantiates the supplied class using the resolved arguments provided in the overrides config section, or returns an instance directly. `build_trainer()` assembles the Lightning trainer with the applicable experiment logger and callbacks, including `runtime_callbacks` if supplied to the training entrypoint. It uses `RunContext` for managed output locations.

These functions live in [`assembly/builders`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly/builders); name lookup and component registration are implemented in [`assembly/registries`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/assembly/registries).

### Runtime checks and source inputs

Once the model is available, training calls `validate_train_contract_compatibility()` and prediction calls `validate_predict_contract_compatibility()`. These functions handle compatibility checks for canonical workflows using a model or datamodule override. They return without performing checks for Composite or YOYO workflows, or when both components come from configuration.

For a model override, they perform a **nominal check**: the model must inherit from the expected family base class. They also perform a **structural check** on the `predict_step()` return annotation: the declared output must be a dataclass with the required fields and matching field annotations, but need not inherit from BenchRep’s output dataclass. If the datamodule comes from configuration, equivalent structural checks apply to the relevant hooks’ batch annotations. When only the datamodule is overridden, they instead record the batch structure expected by the model, so later execution errors can include that information.

The returned `PreconditionResult` carries any compatibility warnings and the information needed for those error messages. These functions inspect types and annotations without fetching a test batch. Checks on actual batches and predictions happen later, when those values are consumed or produced.

Source preparation checks the inputs that must be loaded. Prediction uses `prepare_predict_source_inputs()` to load the selected checkpoint and validate its state-dictionary structure before calling `model.load_state_dict()`. Evaluation uses `prepare_evaluate_source_inputs()` to load and validate its AnnData and reconstruction inputs.

The evaluation resolver checks [AnnData output keys](../evaluation/reductions-clustering.md#choose-output-keys) using the resolved settings. Once the file is loaded, source validation checks whether an analysis could replace an annotation needed for scoring or grouped cross-validation. `finalize_evaluation_step_spec()` determines automatic external-clustering-metric enablement from the available AnnData observation columns. The workflow uses `dataclasses.replace()` to put the completed step specification into a new run specification before constructing the evaluation pipeline.

Runtime checks live in the stage-specific validation modules under [`runtime`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/runtime). Before execution, `write_runtime_environment()` also records the software and hardware environment together with workflow context, including trainer settings where applicable.

## VI. Execute the prepared workflow

Training calls `trainer.fit()` and prediction calls `trainer.predict()`. Lightning manages the loops and invokes the model and datamodule hooks, including `training_step()`, `predict_step()`, and `configure_optimizers()` on the model as appropriate. The model implements the forward computation, objective, and optimizer configuration; the workflow coordinates the call and collects its outcome. The boundaries between those implementations are described in [Extension interfaces](../../reference/interfaces.md).

Evaluation uses `AnnDataEvaluationPipeline` and `ReconstructionEvaluationPipeline`. An `EvaluationStep` wraps an ordinary function with its parameters, dependencies, enablement, and status. The AnnData pipeline passes the updated object from one step to the next. The reconstruction pipeline gives each step the same reconstruction input and collects outputs by step name.

Step wrappers also enforce the output contracts and manage recoverable failures. `AnnDataEvaluationStep`, for example, operates on a copy and adopts the returned AnnData only when the step succeeds. `RecoverableEvaluationStepError` lets the pipeline retain earlier results and skip dependent work; other exceptions propagate. The algorithms remain ordinary functions called by these wrappers. See [`evaluation/pipelines.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/evaluation/pipelines.py).

The execution calls run inside the `capture_console_streams()` context manager, which copies stderr into the run's log files, along with stdout when `capture_stdout=True`, while preserving terminal output. It restores the original streams when the block exits, including when execution raises an exception.

<a id="stdout-capture-large-logs"></a>

!!! warning "Stdout capture can produce very large logs"
    Use `capture_stdout=True` mainly for diagnosing short runs. The saved `stdout.log` retains repeated progress-bar updates that would normally overwrite the same line in the terminal, so it can grow rapidly during training. Stdout capture is disabled by default.

## VII. Check results and export artifacts

Training checkpoints are written by callbacks during execution. Afterwards, `validate_training_checkpoint_outputs()` checks the produced files against the checkpoint settings. Prediction applies its family-specific output checks through `validate_prediction_outputs()` before attempting exports.

`export_prediction_outputs()` and `export_evaluation_outputs()` handle artifact serialization. Their result dataclasses, `PredictionExportResult` and `EvaluationExportResult`, carry artifact paths and operation outcomes, allowing the workflow to distinguish successful computation from successful export. Evaluation also collects the outcomes already tracked by its pipeline steps.

The exporters live in [`records/prediction_exports.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/prediction_exports.py) and [`records/evaluation_exports.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/evaluation_exports.py). See [Artifacts](../results/artifacts.md) for the saved formats.

## VIII. Finalize records and return

Status builders combine the collected outcomes and issues into a workflow-specific report. For example, `build_evaluation_status_report()` summarizes analysis and export outcomes into an `EvaluationStatusReport`. The manifest writer then combines that report with the run specification, run context, composition information, and artifact paths to produce the saved record. See [`runtime/status`](https://github.com/uhlmanngroup/BenchRep/tree/main/src/benchrep/runtime/status) and [`records/manifests.py`](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/manifests.py).

The entrypoint returns a result dataclass containing the resolved config, run specification, run context, status report, and manifest path, together with stage-specific objects and outputs. `TrainingWorkflowResult`, for example, exposes the model, datamodule, trainer, and checkpoint callback. These live Python objects remain available to the caller; the manifest supplies serializable provenance for later processes. See [Results and statuses](../../reference/results.md) for the returned fields and [Manifests and provenance](../results/provenance.md) for the saved records.

Finalization is reached only when earlier operations complete or their failures are explicitly handled. Configuration errors can occur before a run directory exists, and construction or execution errors can propagate before a manifest is written. Training can also write a failure manifest and then raise when checkpoint validation fails. The handling of recoverable outcomes, interruptions, and failures is explained in [Statuses and failures](../results/statuses.md).
