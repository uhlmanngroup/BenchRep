# Losses and objectives

BenchRep combines registered loss terms into one scalar training objective. Each term has its own parameters and weight, allowing you to compare reconstruction measures, combine tasks, or add supervision without rewriting the model's training loop.

This system serves config-built Autoencoder, VAE, and Composite models. Whole-model runtime overrides and, by extension, [YOYO models](yoyo.md), are required to supply their own loss computation. 

## Loss roles select registries

In configuration, the parent key under `losses` identifies a **loss role** and corresponds to the prefix of its registry (e.g. `reconstruction` -> `RECONSTRUCTION_LOSSES`). Loss terms are specified as a list under each configured role, with the `name` selecting an implementation within that registry and `params` supplying its constructor arguments.

| Role                                                     | Purpose | Built-in choices |
|----------------------------------------------------------| --- | --- |
| <code style="white-space: nowrap;">reconstruction</code> | Compare reconstructed and target images | [`mse`][benchrep.architecture.losses.reconstruction.MSEReconstructionLoss], [`mae`][benchrep.architecture.losses.reconstruction.MAEReconstructionLoss] |
| `regularization`                                         | Penalize properties of latent representations or distributions | [`gaussian_kl`][benchrep.architecture.losses.regularization.GaussianKLDivergenceLoss] |
| `contrastive`                                            | Bring related representations closer than contrasting ones | [`triplet_margin`][benchrep.architecture.losses.contrastive.TripletMarginContrastiveLoss], [`nt_xent`][benchrep.architecture.losses.contrastive.NTXentContrastiveLoss] |
| `classification`                                         | Learn categorical predictions | [`cross_entropy`][benchrep.architecture.losses.classification.CrossEntropyClassificationLoss] |
| `regression`                                             | Learn continuous predictions | [`mse`][benchrep.architecture.losses.regression.MSERegressionLoss] |
| `custom_objective`                                       | Compute an objective from the full batch and model outputs | No built-ins; register your own |

These 6 roles are predefined, but their registries are extensible. The same name can select different implementations in different roles: e.g. reconstruction `mse` and regression `mse`.

Registered aliases work too. [`inspect_registry("reconstruction_loss", "mse")`][benchrep.inspect_registry] shows the constructor and supported Composite inputs; the [catalogue](../../reference/components.md) lists all loss registries.

### Which losses can a family use?

| Family | Supported roles | Minimum objective for config-built models |
| --- |------------| --- |
| Autoencoder | `reconstruction`, `custom_objective` | At least one term in either role |
| VAE | `reconstruction`, `regularization`, `custom_objective` | Reconstruction **and** regularization, or at least one custom objective |
| Composite | All 6 roles| At least one configured term |

A custom objective can accompany other terms or replace them. BenchRep does not add reconstruction or KL losses automatically to canonical models. If needed, configure them separately or include them in your custom objective.

## Configure and combine terms

This canonical VAE configuration combines two reconstruction losses with KL regularization:

```yaml
losses:
  reconstruction:
    - name: mse
    - name: mae
      weight: 0.2
  regularization:
    - name: gaussian_kl
      weight: 0.001
```

The objective is `1.0 * mse + 0.2 * mae + 0.001 * gaussian_kl`. Weights default to `1.0` and are not normalized within or across roles. An optional [weight schedule](loss-weight-schedules.md) multiplies a term's base weight.

Each loss must return a scalar tensor. Built-in losses perform reduction internally; all except `nt_xent` expose a `reduction` parameter supporting `mean` or `sum`. BenchRep applies weights directly, without automatically balancing loss or gradient scales.

A zero weight removes a term's contribution to the total, but does **not** skip its computation or logging.

## How losses receive their inputs

As discussed in [Architecture component contracts](component-contracts.md), encoders, decoders, and heads use [`ArchitectureComponent`][benchrep.architecture.composite_model_component_contracts.ArchitectureComponent] registry entries. Loss registries use another entry type, [`LossComponent`][benchrep.architecture.losses.composite_model_contracts.LossComponent], containing a `torch.nn.Module` class and an optional `runtime_inputs` contract.

In `forward()`, an **ordinary loss**, meaning any role except `custom_objective`, receives individual tensor arguments. A **custom objective** receives the complete batch and model-output mappings. Externally registered losses can use either interface: writing your own implementation does not require placing it under `custom_objective`.

### Canonical models supply loss inputs

Canonical models use fixed calling conventions:

| Role | Arguments supplied to the loss |
| --- | --- |
| `reconstruction` | `reconstruction` from the model and `target=batch["x"]` |
| `regularization` | VAE posterior `z_mu` and `z_logvar` |
| `custom_objective` | Complete `batch` and `model_output` mappings |

A loss intended only for canonical use can be registered as `LossComponent(MyLoss)`, without `runtime_inputs`. Its `forward()` method must accept the arguments supplied for that role.

Canonical loss configurations do not accept explicit `composite_wiring`; the model determines which values to pass. See [Register external components](../../guides/register-components.md) for an example extending reconstruction losses.

### Wire composite losses

Composite models require explicit connections for ordinary losses. The registered `LossComponent.runtime_inputs` declares each argument through a [`LossTensorPort`][benchrep.architecture.losses.composite_model_contracts.LossTensorPort], whose `name` identifies the forward argument and whose `supported_roles` lists the semantic tensor roles it accepts.

The term's `composite_wiring` then connects every declared argument to an `expects.*` or `produces.*` reference. Missing or additional argument names are rejected.

For example, suppose a model declares `label: categorical_prediction_target_scalar` under `expects`, and `class_logits: categorical_prediction_vector` under `produces`. A classification term connects them as follows:

```yaml
losses:
  classification:
    - name: cross_entropy
      composite_wiring:
        prediction: produces.class_logits
        target: expects.label
```

Here, `prediction` and `target` come from the loss's interface; `class_logits` and `label` come from the model declarations. Resolution checks their roles against the registered ports. An `embedding_vector`, for example, cannot supply this loss's `prediction` argument, even though it has the same vector structure as `categorical_prediction_vector`.

To use `expects.label` in loss wiring, declare `label` under `expects`. [Composite resolves the field name](composite.md#how-composite-reads-a-batch) before calling the loss, regardless of whether the class indices are stored in `batch["label"]` or `batch["metadata"]["label"]`. However, declaring `label` only under `batch_metadata` makes it inaccessible to ordinary losses.

Role compatibility does not guarantee correct tensor values or encodings. For this wiring, the built-in cross-entropy loss expects unnormalized class logits and integer class indices; the output component should not apply softmax beforehand. Shapes, dtypes, and other numerical requirements remain the responsibility of the selected implementation and its inputs.

See [Declared roles](composite.md#declared-roles), [Loss registration](../extensibility/registration.md#loss-contracts), and the [loss implementation reference](../../reference/components/losses.md).

### Custom objectives

Custom objectives use the same interface in Autoencoder, VAE, and Composite models. They must subclass [`BaseCustomObjectiveLoss`][benchrep.architecture.losses.custom_objective.BaseCustomObjectiveLoss] and implement `forward(*, batch, model_output)`, returning a scalar tensor.

The two mappings provide:

- **`batch`:** the complete dataloader batch in its original structure, including fields left undeclared in Composite. If the dataset stores `label` inside `metadata`, read it as `batch["metadata"]["label"]`.
- **`model_output`:** the canonical forward outputs or, for Composite, all declared `produces` values. This is an output mapping, not the model instance.

For example, a custom objective can contain a classifier that takes `model_output["embedding"]` and compares its logits with `batch["label"]`. This adds label supervision to a canonical model without changing its predefined forward graph. The [custom-loss example](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/examples/usage/05_custom_loss_pipeline.py) demonstrates this alongside an external reconstruction loss.

Register the class as `LossComponent(MyObjective)` in `CUSTOM_OBJECTIVE_LOSSES`, then select it under `losses.custom_objective`. **Custom objectives must omit `runtime_inputs` from their registry contract and explicit `composite_wiring` from their config:** BenchRep supplies both mappings automatically.

Loss modules are attached to the model, so their trainable parameters participate in optimization and checkpointing. A classifier inside a loss nevertheless remains part of the objective; its predictions are not automatically exposed by the model's prediction interface. If those predictions need to be exported, expose them through the model, for example with a head in [Composite assembly](composite.md).

## Identify and inspect contributions

BenchRep constructs an identity for each loss term, used in module keys and metric names: `<id>_<canonical_name>` when `id` is configured, or just `<canonical_name>` otherwise. Identities must be unique within each loss role, so provide an `id` when needed to distinguish terms that would otherwise collide.

For example, for a loss term configured as such:

```yaml
losses:
  reconstruction:
    - name: l2
      id: view_a
```

BenchRep resolves its canonical name to `mse` and uses the identity `view_a_mse` to refer to it. The validation logs then become:

| Metric | Meaning |
| --- | --- |
| `losses/val/reconstruction/view_a_mse` | Raw scalar loss |
| `losses/val/reconstruction/view_a_mse_weighted` | Loss multiplied by its effective weight |
| `loss_weights/val/reconstruction/view_a_mse` | Effective weight |
| `losses/val/total_weighted_loss` | Sum of all weighted terms |

Training records corresponding `train` metrics. With [scheduled weights](loss-weight-schedules.md), a weighted loss can change because of the schedule even when the raw loss remains unchanged. Keep this distinction in mind when selecting a [checkpoint or early-stopping monitor](../training/callbacks.md).

## Implementation

The implementation separates a registered loss class, its configured uses, and the values computed during execution:

| Object | What it represents |
| --- | --- |
| [`LossComponent`][benchrep.architecture.losses.composite_model_contracts.LossComponent] | A registered loss class and its optional Composite input contract |
| [`TrainingLossTermConfig`][benchrep.assembly.schemas.training_config_schema.TrainingLossTermConfig] | One configured term: implementation, constructor parameters, ID, weight, schedule, and any Composite wiring |
| `LossSpec` | Resolved construction settings and, for Composite, input bindings |
| [`LossTerm`][benchrep.architecture.losses.base.LossTerm] | An instantiated loss module with its base weight and optional schedule |
| Scalar loss tensor | The result of evaluating that module for a batch |

One registered implementation can therefore produce several independent loss instances with different settings, weights, and input connections.

<figure style="width: 100%; margin-inline: auto;">
  <a class="br-image-light" href="../../assets/concepts/models/loss-system-light.svg">
    <img src="../../assets/concepts/models/loss-system-light.svg"
         alt="Loss configuration resolved into LossSpec objects, built into LossTerm modules, and passed to canonical or Composite models.">
  </a>
  <a class="br-image-dark" href="../../assets/concepts/models/loss-system-dark.svg">
    <img src="../../assets/concepts/models/loss-system-dark.svg"
         alt="Loss configuration resolved into LossSpec objects, built into LossTerm modules, and passed to canonical or Composite models.">
  </a>
  <figcaption>
    Canonical and Composite models share the loss builder. Composite additionally
    retains the resolved loss specifications to route inputs during execution,
    while canonical models use fixed calling conventions.
  </figcaption>
</figure>

### Resolve names, identities, and inputs

`resolve_loss_configs()` is called by a workflow resolver to resolve aliases, validate constructor arguments, derive term identities, and resolve weight schedules. It rejects duplicate term identities and collisions between their generated raw and weighted metric names, then returns a flat tuple of `LossSpec` objects across the configured roles.

!!! note "Metric-name collisions"
    If you register two external loss functions under the canonical names `my_loss` and `my_loss_weighted` under the same role without configuring an `id` for either, BenchRep would generate the same metric name for the weighted form of the first loss and the raw form of the second: `my_loss_weighted`. Give one term a distinguishing `id` as BenchRep rejects this collision at the resolver level.

`resolve_canonical_loss_configs()` additionally checks each implementation against its role's fixed calling convention. These specifications need no tensor routes because the canonical model supplies the arguments directly.

`resolve_composite_loss_configs()` instead checks the wiring against the registered ports and model declarations, then converts the references into explicit bindings. For the classification example above:

| Specification field | Resolved value |
| --- | --- |
| `inputs_from_model_outputs` | `{"prediction": "class_logits"}` |
| `inputs_from_model_inputs` | `{"target": "label"}` |

A Composite custom objective records `context_inputs={"batch": "batch", "model_output": "model_output"}` instead. This selects the complete mappings rather than individual tensors. See the [loss resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/loss_resolver.py) for these resolution paths.

### Instantiate and retain each loss

`build_loss_terms()` then receives a sequence of `LossSpec` objects and instantiates each loss from its resolved constructor parameters, creates any weight schedule, and wraps them in a `LossTerm`. It returns terms as a nested dictionary grouped by role and identity. See the [loss builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/loss_builder.py).

The [model builder](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/builders/model_builder.py) passes canonical models separate dictionaries for each role, such as `reconstruction_losses`. `CompositeModel` receives both `losses_by_role` and the resolved `loss_specs`, because it must retain each term's input bindings for execution.

Both store their losses in PyTorch `ModuleDict` containers. `LossTerm` inherits `nn.Module` and owns the instantiated loss through its `loss` attribute. This includes any trainable submodules inside a custom objective in the model's parameter discovery, device movement, and checkpoint state. The built-in optimizer setup includes them through `self.parameters()`.

`LossTerm` does not implement `forward()`: `loss_term.loss(...)` computes the raw value, while [`effective_weight()`][benchrep.architecture.losses.base.LossTerm.effective_weight] obtains its coefficient for the current training position. See [Loss-weight schedules](loss-weight-schedules.md) for how that coefficient is calculated.

### Evaluate the objective during a model step

Each model's `_compute_loss_step()` runs the forward computation and prepares the loss arguments. Canonical models supply a fixed argument mapping for each role.

Composite retrieves each `LossTerm` by role and identity. For ordinary losses, `LossSpec.inputs_from_model_inputs` selects tensors from the [flat `model_inputs` dictionary](composite.md#execute-one-batch), and `LossSpec.inputs_from_model_outputs` selects tensors from `model_output`. The classification example above passes `target=model_inputs["label"]` and `prediction=model_output["class_logits"]`. For custom objectives, `context_inputs` supplies the original `batch` and the complete `model_output` mapping.

The weighting and aggregation then follow the same pattern:

```python
raw_loss = loss_term.loss(**loss_inputs)
effective_weight = loss_term.effective_weight(
    epoch=self.current_epoch,
    step=self.global_step,
)
weighted_loss = effective_weight * raw_loss
```

After checking that `raw_loss` is a scalar tensor, each model adds its weighted value to the total and logs the raw loss, weighted loss, and effective weight. `training_step()` returns that total to Lightning for backpropagation and optimization. Validation uses the same calculation with validation logging; prediction does not evaluate the objective.

BenchRep does not detach loss inputs or results. Gradients from the weighted terms combine in shared parameters wherever their computations provide a differentiable connection.

See [autoencoder.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/models/autoencoder.py), [vae.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/models/vae.py), and [composite.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/models/composite.py) for the argument preparation and loss loops. All three use the same `LossTerm` and [weight-schedule mechanism](loss-weight-schedules.md#implementation).