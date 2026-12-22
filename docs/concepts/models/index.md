# Models & objectives

BenchRep’s [model families](../workflows/workflows.md) define how models are built, how they read a batch, and how you specify the training objective. You can start with a predefined architecture, assemble one from components, or supply your own model.

## Choose a model family

Choose a **[canonical family](canonical.md)** when you want BenchRep to connect the encoder and decoder, supply the tensors each loss needs, and produce standard prediction outputs. This is a good fit for comparing encoders, loss functions, or varying the balance between reconstruction and regularization in a VAE.

Choose the **[Composite family](composite.md)** when the architecture is part of your experiment in a way that the canonical families cannot accommodate. For example, you can pass two views of an image through the same encoder, send one representation to a classification head, and train both views with a contrastive loss.

Choose the **[YOYO family](yoyo.md)** (You're On Your Own) when you want to supply a complete LightningModule, including its training and prediction behavior. This supports existing research models, custom training logic, and standalone prediction with pretrained models.

Consider a [sample dictionary](../data/datasets.md#a-sample-becomes-a-batch) where the top-level field `label` identifies the cell type. The built-in AE and VAE retain `label` as a prediction annotation. In Composite, you can also declare it as a classification target and [wire it to a loss](losses.md#wire-composite-losses). In YOYO, [your implementation](yoyo.md#choose-the-data-interface) decides how to use it.

Autoencoder and VAE support construction from configuration or whole-model overrides that satisfy their family contracts; Composite is assembled from configuration only, while YOYO requires a supplied implementation.

<figure>
  <a class="br-image-light" href="../../assets/concepts/models/model-families-verbose-light.svg">
    <img src="../../assets/concepts/models/model-families-verbose-light.svg"
         alt="Detailed comparison of BenchRep’s Autoencoder, VAE, Composite, and YOYO families.">
  </a>
  <a class="br-image-dark" href="../../assets/concepts/models/model-families-verbose-dark.svg">
    <img src="../../assets/concepts/models/model-families-verbose-dark.svg"
         alt="Detailed comparison of BenchRep’s Autoencoder, VAE, Composite, and YOYO families.">
  </a>
  <figcaption>
  Canonical families provide predefined topology and loss wiring, Composite makes
  both explicit in configuration, and YOYO leaves them to your implementation.
  Canonical models also accept whole-model overrides that preserve their family
  contracts; the architecture and loss details shown here describe config-built models.
</figcaption>
</figure>

**Supplying a model, a datamodule, or both changes which contracts apply:** see [runtime compatibility checks](../extensibility/runtime-implementations.md#compatibility-checks-and-runtime-checks) before implementing an override. The [tutorial](../../guides/bring-your-own-model-or-datamodule.md) demonstrates each approach.

## Components, contracts, and objectives

Within a family’s rules, component selection and objective configuration provide further scope for experimentation. Component contracts describe the tensor inputs and outputs that can be connected; loss contracts describe the values an objective needs. These interfaces let you substitute or extend implementations while keeping their connections explicit and checkable.

For config-built models, an objective can combine several weighted loss terms, with separate parameters and optional weight schedules. Ordinary losses receive specific tensors, while custom objectives can use the full batch and model-output mappings. This supports objectives that involve additional annotations or several model outputs together.

These training objectives are separate from [evaluation pipelines](../evaluation/inputs.md), which analyze exported or external artifacts after inference.

## From configuration to computation

The family pages explain how each model implements its forward computation, calculates its training objective, and prepares prediction outputs. They connect the configuration and interface requirements to the code responsible for that behavior, so you can understand both how to configure a model and where to inspect or customize its implementation. The [implementation reference](../../reference/components/models.md) provides constructors, methods, and links to the source.

??? note "Extending an implementation and adding a family are different"
    You can extend the available components and objectives, or supply a compatible model implementation, within an existing family. These changes retain the family’s rules for construction and workflow integration. See [Extensibility](../extensibility/index.md) for the registration and runtime-override mechanisms.

    Adding a model family changes those rules themselves. [`ModelFamilySpec`][benchrep.interfaces.model_families.ModelFamilySpec] identifies a family; [`CanonicalModelFamilySpec`][benchrep.interfaces.model_families.CanonicalModelFamilySpec] additionally describes its model base and batch/prediction contracts. Creating a specification does not register a new family: support also requires coordinated changes to schemas, resolvers, builders, workflows, and prediction/export contracts.

Explore each part in more detail:

- **[Canonical families](canonical.md):** AE/VAE computation, dimensions, customization, and the concrete model implementations.
- **[Composite family](composite.md):** declarations, semantic roles, and how a configured graph becomes an executable model.
- **[YOYO family](yoyo.md):** supplied model implementations, data and output interfaces, and the boundary between model code and workflow services.
- **[Architecture component contracts](component-contracts.md):** how component interfaces make connections checkable.
- **[Losses and objectives](losses.md):** loss roles, tensor wiring, custom objectives, and the lifecycle from registry entry to weighted loss.
- **[Loss-weight schedules](loss-weight-schedules.md):** how objective contributions change with training position and how schedules are evaluated.