# Workflows and model families

BenchRep separates fitting a model, exporting its predictions, and evaluating those outputs into **3 independently configured workflows**. This lets you reuse a checkpoint for different prediction runs, evaluate the same embeddings with different methods, or evaluate outputs produced outside BenchRep.

## What a workflow owns

| Workflow | Main inputs                                                            | Main responsibility | Typical outputs |
| --- |------------------------------------------------------------------------| --- | --- |
| Training | Model, data, and training settings; supported runtime overrides        | Fit a model | Checkpoints and training records |
| Prediction | Prediction settings and optional runtime overrides. A training manifest is required except for standalone YOYO with a supplied model. | Run inference and export selected outputs | AnnData embeddings and reconstruction bundles |
| Evaluation | Prediction manifest or external artifact paths, plus analysis settings | Analyze the exported data | Metrics, figures, and evaluated data |

Each workflow manages its own run directory and returns a Python result containing its config, run context, status report, and manifest path. Workflow-specific fields expose objects such as the trained model or evaluated AnnData. See [Results and statuses](../../reference/results.md).

Some failures are recorded while other work continues. Status reports identify warnings and failures; which failures are recoverable depends on the workflow and step. See [Statuses and failures](../results/statuses.md).

<figure>
  <a class="br-image-light" href="../../assets/workflow-chain-light.svg">
    <img src="../../assets/workflow-chain-light.svg" alt="Training, prediction, and evaluation, with their configurations, manifests, and exported artifacts.">
  </a>
  <a class="br-image-dark" href="../../assets/workflow-chain-dark.svg">
    <img src="../../assets/workflow-chain-dark.svg" alt="Training, prediction, and evaluation, with their configurations, manifests, and exported artifacts.">
  </a>
  <figcaption>Each stage is a separate call. Dash-dot arrows mark optional connections. Wands mark configuration wizards. Prediction can skip the training manifest for YOYO models.
</figcaption>
</figure>

## How runs connect

A manifest records a run's settings, artifact locations, and provenance. When passed to a downstream workflow, that workflow can find the inputs it needs and record their source. Prediction uses the training manifest to identify the model and checkpoint, for example, while evaluation uses the prediction manifest to locate the exported data. The upstream record also saves you from specifying some settings again: when unset, some settings can be inherited from an upstream workflow before BenchRep falls back to a default. 

Since the connection is a **manifest path**, you can pass it along in one script or pick up from an earlier separate Python process. Though any external registrations and runtime implementations need to be available in the current process.

Where you start depends on what you already have. Canonical and Composite prediction require a training manifest, while YOYO can also start from a supplied model. If you already have embeddings or reconstructions, even if produced outside BenchRep, you can pass their paths directly to evaluation.

See [Loading models for prediction](../prediction/loading-models.md), [Evaluation inputs](../evaluation/inputs.md), and [Manifests and provenance](../results/provenance.md).

## Model families

Training and prediction support 4 model families. Autoencoder and VAE are the **canonical families**; Composite and YOYO (You're On Your Own) are the **non-canonical families**. Each family defines how a model is constructed, [how it interprets a batch](../data/datasets.md#fields-have-different-roles), and which interfaces its components and runtime overrides must satisfy.

<figure>
  <a class="br-image-light" href="../../assets/model-families-concise-light.svg">
    <img src="../../assets/model-families-concise-light.svg" alt="Comparison of BenchRep’s autoencoder, VAE, Composite, and YOYO families, including their architectures, customization, use cases, and entrypoints.">
  </a>
  <a class="br-image-dark" href="../../assets/model-families-concise-dark.svg">
    <img src="../../assets/model-families-concise-dark.svg" alt="Comparison of BenchRep’s autoencoder, VAE, Composite, and YOYO families, including their architectures, customization, use cases, and entrypoints.">
  </a>
</figure>

For a config-built model, the selected family must agree with the model named in configuration. Changing `vae` to `composite`, for example, changes the architecture description and contracts BenchRep expects.

Canonical models allow your choice of compatible encoder and decoder within their predefined topology; they also support passing compatible whole-model implementations. Composite models let you declare connections and loss inputs but do not accept whole-model implementations. YOYO requires a complete model implementation. All four families accept a datamodule override. See [Models & objectives](../models/index.md) for the comparison and links to each family’s implementation and contracts.

[Register a component](../extensibility/registration.md) when you want BenchRep to build it from configuration. Use [Overrides](overrides.md) to supply a model or datamodule directly.

[`evaluate()`][benchrep.evaluate] has no model-family argument: it consumes artifacts rather than executing the model that produced them.

### Why separate model families?

<figure style="width: 480px; max-width: 100%; margin-inline: auto;">
  <a class="br-image-light" href="../../assets/model-family-flexibility-light.svg">
    <img src="../../assets/model-family-flexibility-light.svg"
         style="width: 100%; height: auto;"
         alt="Modeling flexibility across the Composite, AE, VAE, and YOYO families">
  </a>
  <a class="br-image-dark" href="../../assets/model-family-flexibility-dark.svg">
    <img src="../../assets/model-family-flexibility-dark.svg"
         style="width: 100%; height: auto;"
         alt="Modeling flexibility across the Composite, AE, VAE, and YOYO families">
  </a>
  <figcaption style="width: 100%; max-width: none; margin-inline: auto; box-sizing: border-box;">
    Model families fall on a continuum of modeling flexibility, Composite models can only be assembled from config, and YOYO requires a supplied model implementation. AE and VAE support both routes within their family contracts.
</figcaption>
</figure>

<strong class="highlight">Canonical models prioritize ease of use:</strong> the family establishes how components interact, how losses receive their inputs, and other behavior that would otherwise require explicit configuration. They are implemented as conventional, subclassable AE/VAE classes, keeping their behavior directly readable and customizable without depending on the composite graph machinery.

<strong class="highlight">Non-canonical models prioritize flexibility.</strong> Composite uses a general model implementation to execute the architectures and objectives you declare. That generality requires more explicit contracts and wiring. Keeping its implementation separate from canonical models lets them remain straightforward and _canonical_ while Composite accommodates a wider range of architectures.

Assembly is what defines Composite. BenchRep uses a structured recipe to connect components, wire losses, and check their contracts. You can reuse that recipe or vary it across experiments. To apply the same checks to a complete model supplied in Python, BenchRep would still need that recipe. A whole-model override would therefore only shift the recipe from configuration to a separate runtime specification. YOYO gives you a path for supplying the complete model in Python while BenchRep manages the surrounding workflow.