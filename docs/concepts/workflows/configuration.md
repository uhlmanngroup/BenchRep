# Configuration semantics

A workflow begins with an **authored configuration** for a training, prediction, or evaluation run. BenchRep combines the supplied settings with any section replacements, then uses the workflow’s Pydantic schema to apply defaults and validate the result. This produces the **effective configuration**. **Workflow-specific resolvers** then check broader compatibility and determine run-dependent values. The resulting **run specification** guides component construction and workflow execution.

<figure style="width: 720px; max-width: 100%; margin-inline: auto;">
  <a class="br-image-light" href="../../assets/concepts/configuration/config-progression-light.svg">
    <img src="../../assets/concepts/configuration/config-progression-light.svg"
         style="width: 100%; height: auto;"
         alt="Authored YAML or Python configuration passes through composition, Pydantic validation, and resolution to produce a run specification and saved resolved configuration.">
  </a>
  <a class="br-image-dark" href="../../assets/concepts/configuration/config-progression-dark.svg">
    <img src="../../assets/concepts/configuration/config-progression-dark.svg"
         style="width: 100%; height: auto;"
         alt="Authored YAML or Python configuration passes through composition, Pydantic validation, and resolution to produce a run specification and saved resolved configuration.">
  </a>
  <figcaption style="width: 100%; max-width: none; margin-inline: auto; box-sizing: border-box;">
  Authored settings and optional section replacements become a validated effective configuration. Resolution returns a run specification whose resolved configuration the workflow serializes as YAML.
  </figcaption>
</figure>

## YAML, Python, or a little help from the wizard

Whether you have a base or are starting from scratch, you can generate or edit a configuration in YAML, in Python, or in an interactive wizard. The workflow entrypoint accepts either a YAML path or a Python config object through `config`.

A training config follows [`TrainingConfig`][benchrep.assembly.schemas.training_config_schema.TrainingConfig] whether you write it in YAML or build it in Python. Prediction and evaluation use their own schemas, [`PredictionConfig`][benchrep.assembly.schemas.prediction_config_schema.PredictionConfig] and [`EvaluationConfig`][benchrep.assembly.schemas.evaluation_config_schema.EvaluationConfig]. See [Configure workflows](../../guides/configure-workflows/index.md) for examples of each way to get started.

## Inside a workflow configuration

Each workflow’s configuration is organized into top-level sections corresponding to fields on its config object. Training covers the model, data, and fitting process. Prediction covers inference and exports. Evaluation covers its inputs and analyses. Across those workflows, sections serve a few broad purposes.

| Purpose | Examples |
| --- | --- |
| Select components for BenchRep to build | Training `encoder`, `dataset`, and `optimizer`; individual loss terms |
| Identify inputs and the run’s output location | Prediction and evaluation `source`; training and evaluation `run` |
| Control execution | Training `trainer`, `datamodule`, and `reproducibility`; prediction `data` and `inference` |
| Describe structure and data flow | `transform_pipelines`, Composite model declarations and assembly, loss wiring |
| Choose analyses and outputs | Prediction `exports`; evaluation `reductions`, `clustering`, `metrics`, and `plots` |
| Configure a model or datamodule supplied through Python | Training and prediction `overrides` |

The sections also affect one another. The model family and any supplied model or datamodule affect which training sections are required and which ones BenchRep uses. Some sections refer to names declared elsewhere, as Composite assembly steps do when connecting components and outputs. Evaluation groups use fields such as `enabled` and `selected` to determine which analyses run. The requirements and defaults for these choices are specific to each section.

Component sections often use a registered `name` and constructor arguments under `params`. For example, a training config can select an MLP encoder like this:

```yaml
encoder:
  name: fully_connected
  params:
    input_shape: [1, 28, 28]
    output_dim: 32
    hidden_dims: [256, 128]
```

BenchRep looks up `fully_connected` in the encoder registry, identifies it as an alias of `mlp`, and passes `params` to its constructor. Another encoder may require different arguments. Registered custom components use the same selection mechanism where supported.

How `params` is validated also depends on the section. Some schemas define permitted fields, some allow additional fields, and some provide a named `*_kwargs` field to pass arguments through. The [schema reference](../../reference/schemas/index.md) documents each section’s fields and rules for additional keys, while the [component catalogue](../../reference/components.md) lists built-in components and their arguments. See [Composite models](../models/composite.md) for connections between components and [Python overrides](overrides.md) for supplied implementations.

## From authored settings to execution

A configuration takes several forms as BenchRep prepares a run:

| Form | What it represents |
| --- | --- |
| Authored configuration | The choices you supply, including which fields you leave unspecified |
| Effective configuration | The typed configuration after composition and schema validation, including schema defaults |
| Resolved configuration | Settings interpreted for the run, including applicable inheritance and derived values |

The **composer** brings your settings together, applying any section replacements before schema validation. The schema checks individual fields and their relationships and supplies defaults. This establishes the effective configuration that the workflow will use.

Some valid settings still need interpretation before they can be acted on. A **resolver** uses the configuration, runtime overrides, and any relevant upstream records to check compatibility and determine concrete execution choices. For example, schema validation can accept `checkpoint: best`, but prediction needs the training manifest to identify that checkpoint and check that its file exists.

The resolver returns a **run specification** containing the resolved configuration and the decisions BenchRep uses to build components and execute the workflow. Some decisions must wait until input data is loaded; a **finalizer** can then refine the execution plan using information that was unavailable during resolution.

BenchRep also creates a [`RunContext`][benchrep.runtime.run_context.RunContext], giving the run its identity and a centralized place to store and access its output paths.

[Workflow implementation](workflow-anatomy.md) follows these steps through a run and links to the underlying code.

## Omitted, null, and empty are different inputs

Leaving out a field, setting it to `null`, and supplying an empty collection can express different intentions. Omission lets BenchRep follow the field’s default or inheritance rule. An explicit `null` may request inheritance, disable something, or be rejected, depending on the field. An empty collection supplies no entries, which can differ from letting BenchRep choose them.

For example, prediction’s `transform_pipelines` distinguishes between inheriting transforms and explicitly choosing none when using a config-built datamodule:

| Supplied value | Interpretation |
| --- | --- |
| Field omitted | Inherit applicable validation-targeted transforms from training, if available |
| `null` | Same behavior as omission for this field |
| `[]` | Apply no configured transform pipelines |
| A nonempty list | Use the supplied pipelines instead of inherited ones |

Omission and `null` happen to mean the same thing here, but that equivalence does not apply everywhere. E.g. for an evaluation random-forest probe, omitting `random_state` uses seed `137`, while `null` means BenchRep does not pass `random_state` to scikit-learn, which then uses its own default (`None`). The [schema reference](../../reference/schemas/index.md) documents **If omitted** and **If null** separately for each field.

## Defaults and inherited settings

Some defaults are defined directly in the schema; others depend on the run. These **dynamic defaults** are determined during resolution using other settings or runtime information. Resolution can also inherit settings from an upstream run.

Prediction, for example, can reuse selected training settings through the training manifest. This happens field by field, according to supported inheritance rules. It does not merge the training and prediction configurations wholesale. See [Loading models for prediction](../prediction/loading-models.md) for which settings carry over.

The saved `resolved_config.yaml` shows the configuration after resolution. Prediction and evaluation manifests also identify inherited fields under `config_inheritance`, so you can see which settings came from an upstream run.

## Editing a config in Python

[`update_config()`][benchrep.update_config] lets you change individual fields in a typed config while keeping the original reusable. It returns a validated copy, so the edited values must still satisfy the workflow’s schema.

For example, you can change a model’s latent dimension without rebuilding the rest of its configuration:

```python
from benchrep import TrainingConfigContext, update_config
from benchrep.examples import load_example_config

base_config = load_example_config("01_yaml_pipeline", stage="training")
context = TrainingConfigContext(external_model=False, external_datamodule=False)
training_config = update_config(
    base_config,
    {"model.params.latent_dim": 64},
    context=context,
)
```

The validation context supplies relevant runtime information, such as whether a model or datamodule will be provided through Python. You can reuse the same context when parsing and updating a config; see [Validation context](../../reference/configuration.md#validation-context) for each workflow’s requirements.

Updates preserve the distinction between explicitly supplied fields and schema defaults, which matters when BenchRep records the authored configuration. To replace a complete section instead of editing fields within it, use [section overrides](overrides.md#replace-a-config-section).

??? note "A valid config does not guarantee a successful run"
    Configs returned by [`load_example_config()`][benchrep.examples.load_example_config] or [`update_config()`][benchrep.update_config] have passed schema validation, but have not yet been used to run a workflow. Resolution performs further compatibility checks, while some problems—such as incompatible tensor shapes or unavailable runtime dependencies—may only become apparent when loading data or executing components.

## How paths are resolved and recorded

Ordinary relative paths in configuration are interpreted from the process’s **working directory**. Moving the YAML file does not change where those paths point. For example, `root: data/mnist` refers to `data/mnist` beneath the working directory, even when the YAML comes from a packaged example. Path fields also expand `~` to your home directory.

Even when you supply relative paths in configuration, BenchRep records the resulting run and artifact locations as absolute paths in the manifest. If you later edit those entries **inside the manifest file** to use relative paths, BenchRep interprets them relative to that manifest’s directory. Paths within embedded configurations retain their usual configuration rules. See [Manifests and provenance](../results/provenance.md) for details, and [Prediction source fields](../../reference/schemas/prediction.md) for checkpoint selection rules.