# Configuration wizards

The wizard provides a graphical, interactive way to configure a workflow, with integrated documentation and sections tailored to the chosen model family. You can explore fields, inspect registered components, and check how choices fit together before running. It edits the same configuration accepted by the Python entrypoints, which you can also write directly in YAML or Python.

The wizard **authors and reviews** a configuration; it does not train, predict, or evaluate. For a runnable walkthrough, see [Configure workflows](../../guides/configure-workflows/index.md#browser-wizard).

## Start from a draft or a blank configuration

[`configure_workflow()`][benchrep.configure_workflow] accepts a workflow stage, an optional base config, and an optional overrides object. Pass a YAML path or a matching Python config object through `config`, or omit it to start a new draft. With no arguments, the launcher opens a Composite training wizard.

As the wizard is also meant to facilitate reviewing and editing configurations, incomplete or invalid sections and fields are flagged for correction or removal rather than preventing the wizard from opening. The YAML itself must still parse correctly.

For training and prediction, the launcher's `model_family` selects one of the 4 families: [`AUTOENCODER_FAMILY`](../../reference/interfaces.md#model-families), [`VAE_FAMILY`](../../reference/interfaces.md#model-families), [`COMPOSITE_FAMILY`](../../reference/interfaces.md#model-families) (the default), or [`YOYO_FAMILY`](../../reference/interfaces.md#model-families). This choice determines which configuration sections the wizard presents and remains fixed throughout the session. An incompatible model name or section in the base YAML is flagged for correction or removal. Evaluation has no model family.

YOYO additionally requires a model override when launching the wizard. The wizard configures the applicable data, execution, and export settings, while your supplied model owns its architecture and training behavior. Export field names are checked against actual outputs only when prediction runs.

The launcher starts a local server and normally opens the browser at <http://127.0.0.1:8050>, with a configurable `port` and an `open_browser` flag.

## Edit with the schema beside you

The editor organizes fields by section. Its **Documentation** panel follows the selected section or field and shows schema descriptions, registered components, aliases, and constructor signatures. **Preview YAML draft** shows the current authored settings as YAML.

<figure>
  <a class="br-image-light" href="../../assets/configuration-wizard-light.png">
    <img src="../../assets/configuration-wizard-light.png" alt="Training wizard with the model editor, section status indicators, YAML preview, and discovery panel.">
  </a>
  <a class="br-image-dark" href="../../assets/configuration-wizard-dark.png">
    <img src="../../assets/configuration-wizard-dark.png" alt="Training wizard with the model editor, section status indicators, YAML preview, and discovery panel.">
  </a>
  <figcaption>The editor and discovery panel expose the configuration and its documentation together.</figcaption>
</figure>

Field menus distinguish **Omit**, **Null**, **Empty**, and **Value** where supported. These preserve different authored choices; their effects are defined by the field, as explained in [Configuration semantics](configuration.md#omitted-null-and-empty-are-different-inputs).

The sidebar marks sections that pass **local** checks in green and issues in red. A neutral dash marks omitted or null sections whose use will be checked during final validation. Unexpected fields or sections remain visible so you can remove them. A green section does not guarantee that it is compatible with the rest of the configuration.

## Review the complete configuration

**Review & finish → Check configuration** evaluates the draft as a whole, using the workflow's schema and resolver:

| Check | Purpose |
| --- | --- |
| Complete config | Validates the sections together against the workflow schema |
| Workflow compatibility | Resolves component choices, inherited settings, and runtime override requirements |
| Required packages | Checks known dependencies for enabled features and reports missing packages or tools |
| Export destination | Checks that both YAML files can be saved without overwriting existing files |
| Model graph | Renders a specification preview for Composite models, when available |

The **Workflow compatibility** check calls the same resolver that the workflow’s entrypoint normally invokes before constructing components. This performs the broader compatibility checks described in [Configuration semantics](configuration.md#from-authored-settings-to-execution) and produces the resolved preview. To execute the workflow, you still pass the saved authored YAML or returned `config` to an entrypoint, where resolution runs again as usual.

A collection of locally valid sections can still fail here. Failed checks block saving; warnings, such as an unavailable graph preview, do not. Changes to the draft or export settings require another check before saving.

<figure>
  <a class="br-image-light" href="../../assets/guides/configuration-wizard/review-and-finish-light.png">
    <img src="../../assets/guides/configuration-wizard/review-and-finish-light.png" alt="Review and finish after checking a training configuration.">
  </a>
  <a class="br-image-dark" href="../../assets/guides/configuration-wizard/review-and-finish-dark.png">
    <img src="../../assets/guides/configuration-wizard/review-and-finish-dark.png" alt="Review and finish after checking a training configuration.">
  </a>
<figcaption>Review separates the validation results from the authored and resolved YAML previews.</figcaption>
</figure>

The **Authored YAML** preserves the choices in the draft, including omissions and explicit nulls. The **Resolved YAML** shows the configuration after resolution, including derived and inherited settings. These are the two versions saved when you finish.

For Composite models, review can also preview the specification graph so you can inspect the declared wiring without constructing or training the model. This preview requires Graphviz.

<figure>
  <a class="br-image-light" href="../../assets/configuration-wizard-composite-spec-graph-light.png">
    <img src="../../assets/configuration-wizard-composite-spec-graph-light.png" alt="Preview specification graph of composite models.">
  </a>
  <a class="br-image-dark" href="../../assets/configuration-wizard-composite-spec-graph-dark.png">
    <img src="../../assets/configuration-wizard-composite-spec-graph-dark.png" alt="Preview specification graph of composite models">
  </a>

<figcaption>
  Model specification preview for the
  <a href="https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/examples/usage/08B_dual_input_multitask_composite_vae_wizard.py"><span class="twemoji"><svg aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="M15 20a1 1 0 0 0 1-1V4H8a1 1 0 0 0-1 1v11H5V5a3 3 0 0 1 3-3h11a3 3 0 0 1 3 3v1h-2V5a1 1 0 0 0-1-1 1 1 0 0 0-1 1v14a3 3 0 0 1-3 3H5a3 3 0 0 1-3-3v-1h11a2 2 0 0 0 2 2M9 6h5v2H9zm0 4h5v2H9zm0 4h5v2H9z"/></svg></span> composite wizard example</a>,
  available before training.
</figcaption>
</figure>

??? note "What a successful review does not guarantee"
    Review does not build the model or run data through it. Missing custom dependencies, incompatible tensor shapes, or insufficient memory may only become apparent when the workflow runs. Execution still performs its own checks.

## Save and continue in Python

**Save & finish** writes both YAML files to the chosen export directory and returns a [`ConfiguredWorkflow`][benchrep.gui.shared.results.ConfiguredWorkflow] dataclass instance with the fields listed below. **Cancel** returns `None`.

| Field | What it contains                                                                       |
| --- |----------------------------------------------------------------------------------------|
| `config` | The validated Pydantic config object before resolution, ready to pass to the workflow  |
| `overrides` | Runtime implementations and manifest-path overrides still needed for execution         |
| `config_path` | The saved authored YAML path, for later runs                                           |
| `authored_config` | The authored settings as a mapping, preserving omitted keys and explicit nulls         |
| `resolved_config` and `resolved_config_path` | The config produced during review and its saved YAML, for inspecting resolved settings |

After a training wizard launched for the VAE family, the same script can continue with:

```python
from benchrep import train_vae

if wizard_result is not None:
    training_result = train_vae(
        config=wizard_result.config,
        overrides=wizard_result.overrides,
    )
```

???+ tip "Which config should you use?"
    Use `wizard_result.config` or the saved authored YAML for subsequent runs, so the workflow resolves your choices again. For example, resolution replaces `checkpoint: best` with an absolute checkpoint path. Reusing the resolved YAML would no longer select the best checkpoint for the next run; it would reuse the previously selected checkpoint instead.

## Overrides enter and leave the wizard

The wizard accepts the same workflow-specific overrides objects described in [Overrides](overrides.md), using them as context to tailor the editor and its validation checks. Supplying a model or datamodule at launch tells it which construction settings your implementation replaces. For example, `TrainingOverrides(model=my_model)` removes the training draft’s `model`, `encoder`, `decoder`, `losses`, and `optimizer` sections. A datamodule override similarly removes the data-construction settings it replaces.

For prediction and evaluation, an upstream manifest is taken into account during review whether its path comes from an override, the base config, or the wizard’s `source` section. A manifest-path override takes precedence over the configured path.

Sections supplied through `config_components` replace the matching draft sections and appear as read-only. Their values are saved in the authored config, so the returned overrides object has `config_components=None`: those replacements have already been applied. The original overrides object is unchanged; reusing it instead of the returned `overrides` would simply apply the same section replacements again.

Model and datamodule classes or instances remain in `wizard_result.overrides`, alongside any manifest-path overrides. Forward this object together with `wizard_result.config` when calling the workflow, as in the example above.

When reusing the saved authored YAML, supply those remaining overrides again: the YAML cannot recreate Python implementations, and a manifest path supplied through an override is not automatically written into it.

For how the editor preserves draft state and manages review internally, see [Wizard implementation](wizard-architecture.md).