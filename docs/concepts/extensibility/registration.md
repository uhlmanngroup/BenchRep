# Registering components

Register a component to select it by name through BenchRep's existing configurations. The target registry determines the required entry type and interface; registration stores the implementation for later construction or execution.

Import registry objects from `benchrep.assembly.registries` and call their public [`register()`][benchrep.assembly.registries.core.Registry.register] method with a canonical name, an entry, and optional aliases. [Registry inspection](discovery.md#inspect-components-and-configuration-separately) shows each registry's requirements and extension policy.

!!! warning "Use the public registration method"
    Use `register()`, not `_register_builtin()`. The public method enforces external-registration policies and initializes built-ins before checking for name collisions.

## Four entry types

| Registered entry | Used for | What it describes |
| --- | --- | --- |
| Constructor or factory | Datasets, transforms, optimizers, LR schedulers, loggers, callbacks, loss-weight schedules | How to create the required object |
| [`ArchitectureComponent`][benchrep.architecture.composite_model_component_contracts.ArchitectureComponent] | Encoders, decoders, heads | A module class and its forward-input and result contracts |
| [`LossComponent`][benchrep.architecture.losses.composite_model_contracts.LossComponent] | All loss roles | A loss module class and, where required, its input contract |
| [`EvaluationMetric`][benchrep.evaluation.metrics.contracts.EvaluationMetric] | Evaluation metrics | A metric function and its result contract |

### Constructors and factories

Register the callable that constructs the component. For example, this class creates a transform that multiplies a sample tensor:

```python
from benchrep.assembly.registries import TRANSFORMS


class MultiplyIntensity:
    def __init__(self, factor=1.0):
        self.factor = factor

    def __call__(self, image):
        return image * self.factor


TRANSFORMS.register("multiply_intensity", MultiplyIntensity, "intensity_factor")
```

A canonical training configuration can select it as a transform step:

```yaml
transform_pipelines:
  - steps:
      - name: multiply_intensity
        params:
          factor: 0.5
        apply_to: [training, validation]
```

BenchRep constructs `MultiplyIntensity(factor=0.5)` and later calls that instance on the routed tensor. A function that directly transforms an image needs a factory wrapper, because the registered callable receives constructor parameters. See [Transform pipelines](../data/transforms.md) for routing and execution.

### Architecture contracts

For a `torch.nn.Module` class `MyProjectionHead` whose `forward(x)` accepts and returns vectors:

```python
from benchrep.architecture.composite_model_component_contracts import (
    ArchitectureComponent,
    ComponentPort,
    ComponentTensorResult,
)
from benchrep.assembly.registries import HEADS

HEADS.register(
    "my_projection",
    ArchitectureComponent(
        component=MyProjectionHead,
        runtime_inputs=(ComponentPort("x", ("vector",)),),
        runtime_result=ComponentTensorResult(("vector",)),
    ),
)
```

Composite assembly uses the declared contract to validate connections. Canonical encoders and decoders additionally require their corresponding BenchRep base interfaces. See [Architecture component contracts](../models/component-contracts.md) for these requirements and the available input and result declarations.

### Loss contracts

Canonical reconstruction and VAE regularization losses use fixed, role-specific interfaces. For example, a reconstruction loss class `MyLoss` must subclass `torch.nn.Module`, accept `reconstruction` and `target` as `forward()` keyword arguments, and return a scalar tensor:

```python
from benchrep.architecture.losses.composite_model_contracts import LossComponent
from benchrep.assembly.registries import RECONSTRUCTION_LOSSES

RECONSTRUCTION_LOSSES.register("my_loss", LossComponent(MyLoss))
```

Ordinary Composite losses additionally require explicit `runtime_inputs` containing [`LossTensorPort`][benchrep.architecture.losses.composite_model_contracts.LossTensorPort] declarations. See [How losses receive their inputs](../models/losses.md#how-losses-receive-their-inputs) for the canonical calling conventions and Composite wiring.

Custom objectives use `CUSTOM_OBJECTIVE_LOSSES` and require a [`BaseCustomObjectiveLoss`][benchrep.architecture.losses.custom_objective.BaseCustomObjectiveLoss] subclass, registered without `runtime_inputs`. Their complete batch/output interface is described under [Custom objectives](../models/losses.md#custom-objectives).

[Register external components](../../guides/register-components.md#add-custom-losses) demonstrates both loss interfaces.

### Evaluation functions

Evaluation metrics register the computation function inside an `EvaluationMetric` wrapper:

```python
from benchrep.assembly.registries import EVAL_EMBEDDING_METRICS
from benchrep.evaluation.metrics import EvaluationMetric


def mean_feature_variance(embedding, ddof=0):
    return float(embedding.var(axis=0, ddof=ddof).mean())


EVAL_EMBEDDING_METRICS.register(
    "mean_feature_variance",
    EvaluationMetric(mean_feature_variance, result_kind="scalar"),
)
```

Select it and supply its parameters under the corresponding metric group:

```yaml
metrics:
  embedding:
    selected: [mean_feature_variance]
    params:
      mean_feature_variance:
        ddof: 0
```

The embedding evaluator supplies the matrix from `adata.X`, passes the configured keyword arguments, and validates the result. Other metric groups supply different inputs. See [Metric inputs](../evaluation/metrics.md#what-each-metric-group-measures) and [Result contracts](../evaluation/metrics.md#result-contracts) for the supported interfaces.

## Where registered names are consumed

Registration adds choices to existing configuration fields; it does not create new workflow sections or loss roles.

| Extension | Selected through | Detailed guidance |
| --- | --- | --- |
| Dataset | `dataset.name` and `dataset.params` | [Datasets](../data/datasets.md#select-a-dataset) |
| Transform | `name` and `params` in each `transform_pipelines` step | [Transform pipelines](../data/transforms.md) |
| Encoder or decoder | Canonical `encoder`/`decoder`, or a Composite component's `kind`, `name`, and `params` | [Architecture contracts](../models/component-contracts.md) |
| Head | A Composite component with `kind: head` | [Composite components](../models/composite.md) |
| Loss | Named terms under `losses.<role>` | [Loss roles and registries](../models/losses.md#loss-roles-select-registries) |
| Loss-weight schedule | A loss term's `weight_schedule` | [Custom schedules](../models/loss-weight-schedules.md#custom-schedules) |
| Optimizer | `optimizer` | [Training and optimization](../training/optimization.md#configure-the-optimizer) |
| LR scheduler | `optimizer.lr_scheduler` | [Learning-rate scheduling](../training/optimization.md#schedule-the-learning-rate) |
| Logger | `logger` | [Experiment tracking](../training/inspection.md#logs-and-experiment-tracking) |
| Callback | `additional_callbacks` | [Adding callbacks](../training/callbacks.md#add-callbacks) |
| Evaluation metric | A metric group's `selected` and per-metric `params` | [Metric selection](../evaluation/metrics.md#select-metrics-and-parameters) |

<strong class="highlight">Model families, evaluation reductions, clustering methods, and predictability probes are closed to external registration.</strong> Their registries support selection and discovery, but extending them requires changes to the surrounding implementation. Whole-model customization uses [runtime overrides](runtime-implementations.md).

## Registration lifetime and lookup

Registrations belong to the current Python process. Import or execute your registration code before resolving a configuration or launching a wizard that uses it. Repeat that import in each process that needs the registrations; manifests do not restore the implementation code.

Names and aliases follow the [normalization rules](discovery.md#names-aliases-and-availability) and share a namespace within each registry. `register()` rejects existing names, including built-ins. Re-executing a notebook registration cell with the same name therefore raises an error.

For direct registry access, [`get()`][benchrep.assembly.registries.core.Registry.get] returns the entry, [`resolve_key()`][benchrep.assembly.registries.core.Registry.resolve_key] returns its canonical name, and [`create()`][benchrep.assembly.registries.core.Registry.create] constructs the component, unwrapping architecture and loss entries first. Evaluation metric wrappers are retrieved and executed by evaluators.

Registration checks the entry type and applicable interface declarations. Configuration resolution and execution perform further checks on its use and actual values. See the [registry implementation](https://github.com/uhlmanngroup/BenchRep/blob/main/src/benchrep/assembly/registries/core.py) for these registration and lookup mechanisms.