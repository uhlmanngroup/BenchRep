# Architecture component contracts

BenchRep uses several [registry entry types](../extensibility/registration.md#four-entry-types) for different kinds of components. Encoders, decoders, and heads use [`ArchitectureComponent`][benchrep.architecture.composite_model_component_contracts.ArchitectureComponent], which pairs a module class with a **runtime contract** describing its `forward()` inputs and outputs.

Canonical and Composite models share these registrations, but use them differently:

- **Canonical models require components to fit predefined interfaces.** An external encoder or decoder must already satisfy those interfaces or be wrapped to do so.
- **Composite lets the assembly fit the component's interface.** You can connect its existing arguments and outputs through configuration, or wrap it to expose an interface you prefer.

[YOYO models](yoyo.md) cannot be built from config, so this section is irrelevant for them.

## The architecture registry entry

[`ArchitectureComponent`][benchrep.architecture.composite_model_component_contracts.ArchitectureComponent] is a dataclass with three fields:

| Field | Purpose                                                                                                                                                                                                                                                         |
| --- |-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `component` | The `torch.nn.Module` class to instantiate                                                                                                                                                                                                                      |
| `runtime_inputs` | A tuple of [`ComponentPort`][benchrep.architecture.composite_model_component_contracts.ComponentPort] objects describing the tensor arguments accepted by `forward()`                                                                                           |
| `runtime_result` | A [`ComponentTensorResult`][benchrep.architecture.composite_model_component_contracts.ComponentTensorResult] or [`ComponentMappingResult`][benchrep.architecture.composite_model_component_contracts.ComponentMappingResult] describing what `forward()` returns |

The entry describes the component's interface independently of any particular model. Constructor arguments remain separate: they come from the configuration's `params` when BenchRep instantiates the component.

### Input ports

Each [`ComponentPort`][benchrep.architecture.composite_model_component_contracts.ComponentPort] describes one named tensor:

- **`name`** identifies the corresponding `forward()` argument.
- **`supported_structures`** lists the permitted tensor structures, such as `("image",)` or `("vector",)`.

For example, the MLP encoder's input port is named `x` and accepts images. This describes how to call the encoder; the consuming model determines which tensor to pass.

### The result contract

A component can return either one tensor or a mapping of named tensors:

| Contract | Fields | Return form |
| --- | --- | --- |
| [`ComponentTensorResult`][benchrep.architecture.composite_model_component_contracts.ComponentTensorResult] | `supported_structures` | One unnamed tensor |
| [`ComponentMappingResult`][benchrep.architecture.composite_model_component_contracts.ComponentMappingResult] | `outputs`, a tuple of `ComponentPort` objects | A mapping whose keys match the output-port names exactly |

[`ComponentPort`][benchrep.architecture.composite_model_component_contracts.ComponentPort] therefore serves two purposes: in `runtime_inputs`, its `name` identifies a forward argument; in a mapping result's `outputs`, it identifies a returned key. In both cases, `supported_structures` describes the corresponding tensor.

For instance, the MLP encoder uses [`ComponentTensorResult`][benchrep.architecture.composite_model_component_contracts.ComponentTensorResult] because it returns one vector tensor. The [`GaussianVariationalHead`][benchrep.architecture.heads.variational.GaussianVariationalHead] uses [`ComponentMappingResult`][benchrep.architecture.composite_model_component_contracts.ComponentMappingResult] with three vector ports named `z_sample`, `z_mu`, and `z_logvar`.

Components must return a tensor or a mapping of named tensors. To use an implementation that returns a tuple or list, wrap it to expose one of these supported forms.

### Supported tensor structures

Both [`ComponentPort`][benchrep.architecture.composite_model_component_contracts.ComponentPort] and [`ComponentTensorResult`][benchrep.architecture.composite_model_component_contracts.ComponentTensorResult] use a `supported_structures` tuple. Its entries use the [`TensorStructure`][benchrep.architecture.composite_model_roles.TensorStructure] type, which permits three values:

| Structure | Batched shape | Example |
| --- | --- | --- |
| `scalar` | `(B,)` or `(B, 1)` | One regression value per sample |
| `vector` | `(B, D)` | An embedding or class-logit vector |
| `image` | `(B, C, H, W)` | A batch of 2D multichannel images |

Here, `B` is the batch size, `D` the number of features per sample, and `C`, `H`, and `W` the image's channels, height, and width.

The tuple lists alternatives for **one tensor**. Input ports can support multiple structures, although no built-in input port currently does. There is a built-in example on the output side: [`MLPHead`][benchrep.architecture.heads.mlp.MLPHead] declares `("scalar", "vector")` in its result contract, supporting use cases such as scalar regression and multiclass classification. With `output_dim=1`, it returns `(B, 1)`, representing a scalar or a one-element vector per sample, depending on the declared role. With `output_dim>1`, it returns a vector of that width per sample, such as one logit per class.

These categories support structural compatibility checks during Composite configuration resolution and runtime execution. They do not specify exact feature widths, channel counts, dtypes, or numerical ranges. A 32-dimensional vector remains incompatible with a layer expecting 64 features. Some mismatches fail during module execution; others, such as inappropriate scaling, can produce misleading results without raising an error.

## Example: the built-in MLP encoder

BenchRep's MLP encoder registration puts these pieces together:

```python
ENCODERS._register_builtin(
    "mlp",
    ArchitectureComponent(
        component=MLPEncoder,
        runtime_inputs=(
            ComponentPort(
                name="x",
                supported_structures=("image",),
            ),
        ),
        runtime_result=ComponentTensorResult(
            supported_structures=("vector",),
        ),
    ),
    "dense",
    "fully_connected",
    "fc",
)
```

This registers `MLPEncoder` under `mlp`, with three aliases, and declares an image input named `x` and an unnamed vector result. It does not construct the encoder: settings such as `input_shape`, `hidden_dims`, and `output_dim` are supplied later through `params`. See [builtins.py](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/registries/builtins.py) for the built-in registrations.

!!! warning "Use the public registration method"
    **Register external components with `register()` under a new name, not `_register_builtin()`.** The internal method skips built-in initialization and external-registration policy checks. Using it externally can defer name-collision failures until built-ins are initialized later.

Use [`inspect_registry()`][benchrep.inspect_registry] to inspect a registered constructor and its runtime contract:

```python
from benchrep import inspect_registry

inspect_registry("encoder", "mlp")
inspect_registry("head", "gaussian_variational")
```

## How model families use the contract

### Canonical models: predefined interfaces and dimensions

Canonical models determine how encoders and decoders are called and how their results are used. Encoders and decoders selected through configuration must implement the corresponding [`BaseEncoder`][benchrep.architecture.encoders.base.BaseEncoder] or [`BaseDecoder`][benchrep.architecture.decoders.base.BaseDecoder] interface. These expose dimension information in addition to the registered runtime contract:

| Interface | Required dimension | Optional shape information |
| --- | --- | --- |
| Encoder | Vector `output_dim` | `input_shape` and intermediate `feature_shape` |
| Decoder | Latent `input_dim` | Image `output_shape` |

Optional shape properties may return `None`. Canonical construction uses the exposed dimensions to configure compatible decoders and VAE heads, and checks image input/output agreement when both shapes are available. Where supported, an encoder's spatial feature shape can also supply an upsampling decoder's initial shape. See [Canonical construction](canonical.md#construction-and-module-ownership) for the implementation.

### Composite models: configurable connections

Composite components can be ordinary `torch.nn.Module` classes with the registered contract; they need not inherit the canonical encoder or decoder bases. There is no additional mandatory head base class. Composite construction does not infer dimensions between connected components, so those dimensions must be configured consistently.

A component's `kind` selects the encoder, decoder, or head registry; its `name` selects the entry, and `params` supplies constructor arguments. Assembly then connects tensors to that instance. For the MLP encoder:

```yaml
inputs:
  x: expects.image
outputs: produces.embedding
```

This passes the declared batch field `image` to `forward(x=...)` and stores the returned tensor as `embedding`. **`x` comes from the component's interface; `image` and `embedding` come from your model declarations.** Each step must supply exactly the input names declared in the contract.

For a mapping result, assembly binds each returned key separately. The Gaussian variational head, for example, could use:

```yaml
outputs:
  z_sample: produces.latent_sample
  z_mu: produces.latent_mean
  z_logvar: produces.latent_logvar
```

**The return form determines the binding syntax:** even a mapping containing only one tensor requires the mapping form. All contracted outputs must be bound to declared outputs, even if some remain unused by later steps or exports. See [Composite declarations](composite.md#declared-roles).

Composite derives each declared tensor's structure from its semantic [role](composite.md#declared-roles): `embedding_vector` and `projection_vector`, for example, both imply a vector. Architecture connections are checked at this structural level, while ordinary Composite loss connections additionally require a semantic role supported by the corresponding loss argument. For example, the built-in [`NTXentContrastiveLoss`][benchrep.architecture.losses.contrastive.NTXentContrastiveLoss] loss accepts `embedding_vector` or `projection_vector` for either input, but rejects `categorical_prediction_vector`, even though all three roles describe vectors.

## Checks happen at different stages

| Stage | What is checked |
| --- | --- |
| Contract creation and registration | A module class, valid ports and result contract, and declared inputs compatible with the forward signature |
| Composite configuration resolution | Constructor arguments match the selected signature; references, port connections, structures, and graph dependencies are valid |
| Construction | Constructor-specific checks run; canonical construction also checks exposed dimension compatibility |
| Composite execution | Actual tensor structures, batch sizes, and result keys match the resolved declarations and bindings |

`ArchitectureComponent.__post_init__()` checks the declared forward arguments using `inspect.signature(...).bind(...)`. This verifies that they can be passed as keyword arguments without instantiating the module or executing its forward method. See the [contract definitions](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/composite_model_component_contracts.py).

During Composite resolution, `_resolve_component()` checks constructor arguments and `_resolve_assembly_step()` checks input connections and output bindings. During execution, `_validate_batched_tensor_structure()` checks tensor shapes and batch sizes, while `_validate_and_bind_assembly_step_result()` checks returned values and assigns them to declared output names. See the [composite resolver](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/resolvers/composite_model_resolver.py) and [composite executor](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/architecture/models/composite.py).

Contracts describe and check interfaces; they do not reshape tensors, insert adapters, or establish whether a component is scientifically appropriate for a task. When extending BenchRep, the registered contract and implementation must agree. See [Registering components](../extensibility/registration.md), the [architecture interface reference](../../reference/interfaces.md#architecture-components), and the [built-in implementations](../../reference/components/architectures.md).