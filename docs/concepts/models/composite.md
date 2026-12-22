# Composite family

A composite model lets you describe the model's computation in configuration: which components to construct, which values they consume, and where their outputs go. Unlike a canonical AE/VAE, it does not assume an encoder–decoder chain or automatically connect outputs to losses.

Use it for multiple image inputs or augmented views, shared encoders, several prediction heads, or combined reconstruction, classification, regression, and contrastive objectives. A composite model need not reconstruct its input or contain a variational head. Its batch contract requires at least one image input declared with the `sample_image` role.

## Describe values, components, and connections

The configuration separates 3 questions:

| Section | Question it answers |
| --- | --- |
| `composite_model_declarations` | Which input fields and annotations does the batch supply, and which tensors will the model produce? |
| `composite_model_components` | Which registered modules should BenchRep instantiate, with which constructor parameters? |
| `composite_model_assembly` | How are those modules called, and how do their inputs and outputs connect? |

This training-config fragment builds a simple composite autoencoder. Dataset, optimization, and loss settings are configured separately:

```yaml
model:
  name: composite

composite_model_declarations:
  expects:
    x: sample_image
  batch_metadata:
    sample_id: index
    label: group
  produces:
    z: embedding_vector
    x_hat: reconstruction_image

composite_model_components:
  image_encoder:
    kind: encoder
    name: mlp
    params:
      input_shape: [1, 28, 28]
      output_dim: 32
      hidden_dims: [128]
  image_decoder:
    kind: decoder
    name: mlp
    params:
      input_dim: 32
      output_shape: [1, 28, 28]
      hidden_dims: [128]
      output_activation: sigmoid

composite_model_assembly:
  encode:
    component: image_encoder
    inputs:
      x: expects.x
    outputs: produces.z
  reconstruct:
    component: image_decoder
    inputs:
      z: produces.z
    outputs: produces.x_hat
```

In `expects`, `x` is the batch field's name and `sample_image` describes its role. Under `composite_model_components`, `image_encoder` is an identifier you choose; `kind` selects the registry and `name` selects a registered implementation or alias. Under `composite_model_assembly`, `encode` identifies a call to that component. A component defines an instance to construct; an assembly step defines an invocation of that instance.

`kind` must be one of 3 values:

| Kind | Typical purpose |
| --- | --- |
| `encoder` | Extract features from an input, such as an image. |
| `decoder` | Generate an image from a representation, for example a reconstruction. |
| `head` | Perform an additional computation, such as projection, classification, regression, or producing variational latent parameters. |

`kind` selects the registry for `name`, not the component's position in the graph. A model need not use all 3 kinds. Connections depend on the registered [input and output contract](component-contracts.md#the-architecture-registry-entry).

In assembly steps and composite loss wiring, each input mapping connects an argument name on the left to a declared value on the right: `expects.*` refers to a batch field, while `produces.*` refers to a model output.

For example, `x: expects.x` passes the batch field `x` to a component's `forward(x=...)` argument. `z: produces.z` passes the output named `z`, computed by an upstream assembly step (in dependency order, not configuration order; see below), to the decoder's `z` argument. Constructor settings remain in `params`; they are not runtime input connections.

`produces` includes intermediate values as well as final outputs. For example, a composite VAE declares encoder features, Gaussian parameters, a sample, and a reconstruction. Components returning several tensors bind them by key; see [Architecture component contracts](component-contracts.md#composite-models-configurable-connections).

### Execution order and shared weights

BenchRep orders assembly steps by their dependencies, not their configuration order. The [implementation](#implementation) below explains how those dependencies become an executable plan.

<strong class="highlight">A component identifier refers to one instantiated module.</strong> Multiple assembly steps can call the same component on different inputs, sharing its weights. For example, 2 augmented images can pass through the same encoder. To use independently trained encoders instead, declare 2 component identifiers, even if they select the same registered implementation.

Unlike canonical construction, **Composite does not infer feature widths or decoder starting shapes** from upstream components. Supply the required constructor dimensions; the example explicitly sets both the encoder's `output_dim` and decoder's `input_dim` to `32`. Structure checks distinguish images from vectors but do not verify numerical dimension compatibility.

## Declared roles

Names such as `x`, `z`, or `class_logits` are yours to choose, but assembly and loss wiring must refer to them by those exact names. Their **roles** must come from BenchRep's predefined set: they describe what the values represent and let BenchRep check or guide their use. A role also determines the expected [tensor structure](component-contracts.md#supported-tensor-structures).

### How Composite reads a batch

The optional `metadata` field in the [sample dictionary](../data/datasets.md#a-sample-becomes-a-batch) and the `batch_metadata` section of the training config serve different purposes. The former determines where fields are stored, while the latter determines which fields to retain as prediction annotations.

Composite lets you use fields from either the top level of the sample dictionary or its `metadata` mapping for different purposes:

- Declare a field under `expects` to make it available to components and ordinary losses. After batching, its value must be a tensor.
- Declare a field under `batch_metadata` to retain it as an identifier or annotation for [prediction export](../prediction/exports.md#observation-annotations).

For example, a cell type label stored in `metadata` can serve as a classification target or simply accompany the exported embeddings.

**Declare each field by name.** Use `label` whether the value is in `batch["label"]` or `batch["metadata"]["label"]`. The name `metadata` itself is reserved for the optional flat mapping and cannot appear under `expects` or `batch_metadata`. Its keys must be strings distinct from every top-level key, even for fields you leave undeclared.

**Image inputs must be top-level fields.** [Transform pipelines](../data/transforms.md#route-fields-through-pipelines) can create these fields before batching. All declared inputs and annotations must be present in the resulting batch during training, validation, and prediction.

### Inputs: images, targets, and conditions

Choose a role for each field under `expects` according to how the model or loss will use it.

| Role | Description                                                                                                                                                                 |
| --- |-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `sample_image` | A primary image input. At least one is required; the first establishes the runtime batch size. If there is exactly one, it is also the default input for routed transforms. |
| `positive_image`, `negative_image` | Related and contrasting image inputs, for example in a triplet objective. The dataset or transforms must supply them; these roles do not select pairs or negatives.         |
| `condition_image` | An additional image used to condition a computation. It must be connected to a component that accepts it.                                                                   |
| `categorical_prediction_target_scalar` | One categorical target per sample, represented by a scalar in the encoding required by the selected loss (e.g. integer class label).                                        |
| `categorical_prediction_target_vector` | A vector-valued categorical target, such as a class-distribution encoding. The selected loss must support this role and encoding.                                           |
| `continuous_prediction_target_scalar`, `continuous_prediction_target_vector` | One continuous target or a vector of continuous targets per sample.                                                                                                         |
| `categorical_condition_scalar`, `categorical_condition_vector` | Categorical information supplied as a conditioning input, represented by a scalar or vector.                                                                                |
| `continuous_condition_scalar`, `continuous_condition_vector` | Continuous conditioning information, represented by a scalar or vector.                                                                                                     |

!!! note "In-batch negatives"
    Contrastive losses that use other samples in the batch as negatives do not require a `negative_image` field. That role is for explicitly supplied negative images.

A target is a value an objective asks the model to predict; a condition is information supplied to guide the model's computation, such as a class label specifying what kind of image to generate. Declaring either does not create a loss or connect it automatically. Categorical roles do not perform one-hot encoding, choose a dtype, or apply softmax: those requirements belong to the selected component or loss.

### Outputs: representations, predictions, and auxiliary values

| Role | Description |
| --- | --- |
| `embedding_vector` | A learned representation intended for downstream use. |
| `projection_vector` | A projected or intermediate representation, for example features passed to another head or a contrastive objective. |
| `reconstruction_image` | An image reconstruction, eligible for reconstruction loss wiring and reconstruction export. |
| `categorical_prediction_scalar`, `categorical_prediction_vector` | A categorical prediction represented by one value or a vector, such as a class index or class logits. The component determines its actual encoding. |
| `continuous_prediction_scalar`, `continuous_prediction_vector` | A scalar or vector of predicted continuous values. |
| `auxiliary_image` | An intermediate or supporting image-valued result. |
| `categorical_auxiliary_scalar`, `categorical_auxiliary_vector` | Supporting categorical values that are not designated prediction outputs. |
| `continuous_auxiliary_scalar`, `continuous_auxiliary_vector` | Supporting continuous values, such as a VAE's posterior log-variance vector. |

Auxiliary roles describe supporting values rather than the model's main representations or predictions. They can still be essential to the computation: a VAE's posterior log-variance, for example, supplies the KL loss. Auxiliary values can feed later components or losses and, where supported, be selected for export.

The distinction between roles can be descriptive for one operation and functional for another. For example, both `embedding_vector` and `projection_vector` can connect to a vector-valued component input, enter the built-in triplet loss, or serve as an AnnData `primary_key`. But the built-in Gaussian KL loss accepts `embedding_vector` or `continuous_auxiliary_vector` for its mean input, not `projection_vector`.

Architecture ports check **structure**, ordinary loss ports check **supported roles**, and prediction exports use both roles and structures. Vector outputs can be selected for AnnData; declared scalar inputs and selected scalar outputs become observation columns. Reconstruction exports specifically select `reconstruction_image` outputs. See [Loss wiring](losses.md#wire-composite-losses) and [Selecting prediction exports](../prediction/exports.md).

### Batch metadata

`batch_metadata` is optional. When present, it declares annotations to retain for prediction:

| Role | Description |
| --- | --- |
| `index` | Sample identifiers used as the AnnData observation index. At most one field can have this role. |
| `group` | Observation annotations, such as labels or experimental groups. It does not cause grouped splitting or sampling. |

For example, use `label: group` if you only want to annotate predictions with cell types. If you train a classifier, declare `label: categorical_prediction_target_scalar` under `expects` and [wire it to the loss](losses.md#wire-composite-losses). Scalar inputs already become AnnData observation columns, so omit `label` from `batch_metadata` in this case.

### Making sense of declarations

Between declarations, roles, component contracts, and assembly wiring, there is a lot to keep track of. The following rules bring together what must be declared, supplied, and connected; and what can be left unused.

1. **Every assembly input and output, and every ordinary-loss input, must be declared:** batch fields must appear in `expects`, and model outputs in `produces`.
    - `batch_metadata` supplies prediction annotations; it cannot be used in assembly or ordinary loss wiring.

2. **The batch must contain every declared input and metadata field:** all entries under `expects` and `batch_metadata` must exist in the post-transformation batch provided to the model.
    - A batch can contain undeclared fields, and they remain accessible to custom objectives.

3. **Every component output must be bound in assembly:** all outputs specified by the component's registered result contract must be mapped to names under `produces`.
    - The contract must match what the component actually returns. To expose fewer outputs, modify or wrap the component and register a matching contract.
    - Tensors kept entirely inside a component do not need declarations.

4. **Every declared model output must be produced exactly once:** each entry under `produces` must be assigned by exactly one assembly step.

5. **Every configured component must be called:** each entry under `composite_model_components` must be referenced by at least one assembly step.

6. **Produced outputs do not have to be used:** an output can remain unused by subsequent components, losses, and prediction exports.
    - This applies to all output roles, not only auxiliary roles.
    - An unused output is still computed and returned by the composite model.

See [Composite connections](component-contracts.md#composite-models-configurable-connections) for the output-binding rules.

## Attach the objective

Unlike canonical models, which use fixed loss calling conventions and reject explicit wiring, composite models require explicit input wiring for ordinary losses. For the autoencoder above:

```yaml
losses:
  reconstruction:
    - name: mse
      composite_wiring:
        reconstruction: produces.x_hat
        target: expects.x
```

This compares the decoder output with the input image. Other arrangements are also possible, e.g. a different declared image target could support reconstructing clean images from corrupted inputs. Custom objectives automatically receive the complete batch and model-output mappings; configuring `composite_wiring` for them raises a configuration validation error.

Composite training requires at least one configured loss, but no particular role is mandatory. See [Losses and objectives](losses.md) for the supported roles, calling conventions, and combination of terms.

<figure style="width: 80%; margin-inline: auto;">
  <a class="br-image-light" href="../../assets/concepts/models/composite-configuration-light.svg">
    <img src="../../assets/concepts/models/composite-configuration-light.svg"
         alt="Composite autoencoder configuration showing declarations, component selection, assembly calls, and reconstruction loss wiring.">
  </a>
  <a class="br-image-dark" href="../../assets/concepts/models/composite-configuration-dark.svg">
    <img src="../../assets/concepts/models/composite-configuration-dark.svg"
         alt="Composite autoencoder configuration showing declarations, component selection, assembly calls, and reconstruction loss wiring.">
  </a>
  <figcaption>
    The configuration above expressed as a composite autoencoder: the encoder’s
    output feeds the decoder, and MSE compares the reconstruction with the input
    image. Named references connect batch fields and computed tensors to the
    arguments of each component and loss. Faded components are inactive in the
    illustrated assembly step.
  </figcaption>
</figure>

## Implementation

Resolution produces a plan of component calls and tensor bindings; construction supplies the modules. [`CompositeModel`][benchrep.architecture.models.composite.CompositeModel], a Lightning module, executes this plan on batches through `forward()`, allowing one executor to support different architectures.

### Resolve the configuration into a plan

`resolve_composite_model_config()` produces a `CompositeModelSpec` describing the declarations, selected components, and assembly. Its dataclasses contain no instantiated neural-network modules or batch tensors.

| Config information | Resolved representation |
| --- | --- |
| `expects`, `produces`, and `batch_metadata` | Names mapped to their roles |
| Each component ID, kind, name, and `params` | A component specification with its canonical registry name and constructor arguments |
| Each assembly step | A step specification naming its component, its input sources, and its output destinations |
| Dependencies between steps | Assembly steps grouped into execution levels |

`_resolve_assembly_step()` checks each invocation against its registered [component contract](component-contracts.md) and converts the `str` references into explicit bindings. For example, the decoder's `z: produces.z` connection becomes `inputs_from_model_outputs={"z": "z"}`: the key is the component's argument name, and the value identifies a computed tensor. Its `outputs: produces.x_hat` becomes `results_to_model_outputs="x_hat"`. References to `expects.*` are stored in `inputs_from_model_inputs`.

The executor uses these mappings to retrieve arguments and store results without reparsing the configuration for each batch.

`_validate_and_order_assembly_steps()` records the producer of each declared output, then groups calls into dependency levels. A step can enter the next level once all steps producing its inputs are in earlier levels. If unresolved steps remain but none is ready, their dependencies contain a cycle. Missing references, unused components, and outputs without exactly one producer are rejected. Steps within one level retain their configuration order. See the [composite resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/composite_model_resolver.py) for the binding and ordering logic.

`resolve_composite_loss_configs()` separately resolves loss wiring against the same declarations, producing `LossSpec` objects. The run specification therefore carries both an **architecture plan** and a **loss plan**. Unlike canonical models, which use fixed loss calling conventions, `CompositeModel` receives the resolved loss specifications alongside the loss modules so it can follow each term's configured wiring. See [Loss implementation](losses.md#implementation) for this distinction.

The **model specification graph** visualizes how BenchRep has interpreted your configuration: the resolved component calls, their connections, and the loss wiring. It describes the planned computation without tracing tensor operations inside components.

[`build_composite_model_spec_graph()`][benchrep.records.architecture.build_composite_model_spec_graph] creates nodes for declared values, assembly calls, and losses, then connects them using the resolved bindings. Assembly calls are grouped by dependency level, and calls sharing a component are marked accordingly. Because this requires neither instantiated modules nor a forward pass, the [wizard](../workflows/wizards.md) can preview the graph before model construction.

For a view of tensor operations during execution, BenchRep can also export a Torchview graph during post-training finalization. See [Model inspection](../training/inspection.md#inspect-model-structure) for configuration and [architecture.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/records/architecture.py) for both graph implementations.

### Construct the model and its modules

`build_model()` dispatches to `build_composite()`, which calls the appropriate registry's `create()` once per component ID with its configured constructor parameters. It bypasses the canonical `build_encoder()` and `build_decoder()` helpers and their dimension inference.

The builder also calls `build_loss_terms()` and prepares the optimizer and optional scheduler factories. It passes these objects, the component instances, and both resolved plans to [`CompositeModel`][benchrep.architecture.models.composite.CompositeModel]. See the [model builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/model_builder.py) for this construction path.

Components are registered in the `ModuleDict` `self.components_by_id`; losses in nested `ModuleDict`s under `self.losses_by_role`, keyed by role and loss ID. These child modules participate in device movement and checkpointing. [`configure_optimizers()`][benchrep.architecture.models.composite.CompositeModel.configure_optimizers] passes `self.parameters()` to the optimizer factory, including trainable parameters inside custom objectives.

Assembly steps reference component IDs, so repeated calls share one module's weights; separate IDs create separate instances.

### Execute one batch

During training, validation, and prediction, `extract_composite_batch_fields()` validates `metadata` and looks up the declared names across both levels of the batch. It collects the `expects` tensors in a flat `model_inputs` dictionary and the `batch_metadata` fields in a separate dictionary for prediction. Only `model_inputs` goes to `forward()`. The original batch retains its structure for [custom objectives](losses.md#custom-objectives). Field extraction neither copies nor detaches tensors, preserving the autograd graph.

For [Torchview](../training/inspection.md#inspect-model-structure), `prepare_composite_torchview_input_data()` uses the same lookup with `inputs_only=True`. It takes the first sample from each input tensor and skips the annotation declarations.

[`CompositeModel.forward()`][benchrep.architecture.models.composite.CompositeModel.forward] validates input tensor structures and batch sizes, initializes an empty `model_output`, and executes steps in dependency order. Each step gathers keyword arguments from `model_inputs` and existing `model_output` entries, then calls the module identified in `self.components_by_id`.

For the autoencoder above, the effective calls are:

```python
model_output["z"] = self.components_by_id["image_encoder"](
    x=model_inputs["x"],
)
model_output["x_hat"] = self.components_by_id["image_decoder"](
    z=model_output["z"],
)
```

After each call, `_validate_and_bind_assembly_step_result()` checks tensor structure, batch size, and exact keys for mapping results, then binds the tensors to their declared output names. The executor adds them to `model_output` for later steps. Steps within a dependency level execute sequentially.

Branches arise when several steps read the same value; joins arise when one component receives arguments from different branches. The returned dictionary contains every declared output, including intermediate values. These extraction, execution, and result-binding helpers are implemented in [composite.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/models/composite.py).

### Compute losses and propagate gradients

[`training_step()`][benchrep.architecture.models.composite.CompositeModel.training_step] and [`validation_step()`][benchrep.architecture.models.composite.CompositeModel.validation_step] call `_compute_loss_step()`, which runs the forward computation, gathers loss arguments according to each `LossSpec`, and returns the weighted scalar objective. The reconstruction term above receives `model_output["x_hat"]` and `model_inputs["x"]`; custom objectives receive the original batch and complete output dictionary. See [Loss implementation](losses.md#implementation) for construction, weighting, and logging.

**BenchRep’s execution plan specifies calls and routing, not PyTorch’s autograd graph.** Routing neither copies nor detaches tensors. Lightning backpropagates the summed loss through connected branches using autograd, accumulating gradients across calls to shared components. Outputs receive a training signal only if they contribute to a loss.

## Prediction behavior

Prediction reconstructs the composite model from the training run's recorded configuration and checkpoint. The batch must still supply every declared input and annotation, including targets used only by training losses. The model executes every assembly step regardless of which results you choose to export.

Prediction configuration can override selected assembly input connections. For example, a composite VAE can reroute its decoder from the sampled latent to the posterior mean:

```yaml
inference:
  composite_model_assembly_input_overrides:
    reconstruct:
      inputs:
        z: produces.z_mu
```

This fragment assumes a `reconstruct` step whose `z` input originally uses a sample produced by the same variational-head step as `z_mu`. These overrides only replace existing `produces.*` input connections with outputs from the same producer; they cannot replace components or output bindings. See [Composite assembly input overrides](../workflows/overrides.md#adjust-composite-wiring-for-prediction) for the rules and the [prediction inference schema](../../reference/schemas/prediction.md#inference-and-composite-rewiring) for the fields.

BenchRep resolves the modified assembly again before constructing the prediction model, checking the new connections against the component contracts. The prediction-specific preparation is implemented in the [prediction resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/prediction_config_resolver.py), which reuses the same composite model and loss resolvers called in training.

[`predict_step()`][benchrep.architecture.models.composite.CompositeModel.predict_step] runs the same forward executor without computing losses and returns [`CompositePredictionOutput`][benchrep.interfaces.contracts.CompositePredictionOutput] with declared inputs, outputs, and batch metadata for export selection.

Whole-model runtime overrides are <strong class="highlight">not supported by the Composite family</strong>. Use [YOYO](yoyo.md) to supply a complete model implementation, or a canonical family when its contract fits. For composite models, extend registered architecture components and losses, then assemble them through configuration. Datamodule overrides remain available. The [:material-script-text-outline: multitask composite example](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/examples/usage/08A_dual_input_multitask_composite_vae_yaml.py) demonstrates several of these mechanisms together.